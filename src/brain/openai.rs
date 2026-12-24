//! OpenAI Responses API (`/v1/responses`, `/v1/models/{model}`) and generic
//! OpenAI-Compatible Chat Completions (`/v1/chat/completions`, `/v1/models`) backends
//! implementing [`crate::brain::BrainProvider`].
//!
//! - [`OpenAiResponsesProvider`]: stateless Zero Data Retention (`store: false`) with
//!   `include: ["reasoning.encrypted_content"]` for lossless within-turn reasoning replay
//!   (ADR-085), automatic prompt caching, native `web_search`, vision (`input_image`), and
//!   strict structured JSON (`text.format`).
//! - [`OpenAiCompatProvider`]: Chat Completions client for remote gateways (OpenRouter,
//!   Groq, Together, etc.) and local loopback servers (Ollama, llama.cpp, vLLM, LM Studio)
//!   with optional API keys on loopback, `stream_options` 400 fallback, and indexed
//!   `delta.tool_calls` streaming assembly.

use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;

use async_trait::async_trait;
use futures_util::StreamExt;
use reqwest::header::{HeaderValue, AUTHORIZATION, CONTENT_TYPE};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::brain::orchestrator::{truncate_str, SseFrame, SseParser};
use crate::brain::types::{
    BrainCapabilities, BrainError, BrainJsonOutput, BrainJsonRequest, BrainRoundMessage,
    BrainRoundOutput, BrainRoundRequest, BrainStopReason, BrainTextOutput, BrainToolCall,
    BrainToolDeclaration, BrainToolResult, BrainUsage, BrainVisionOutput, BrainVisionRequest,
    BrainWebSearchOutput, BrainWebSearchRequest, BrainWebSource, CachingMode, ModelInfo,
};
use crate::brain::{
    build_provider_http_client, extract_api_error_message, is_loopback_base_url,
    read_bounded_response_text, sanitize_reqwest_error, send_with_transient_retry,
    validate_provider_base_url, BrainProvider, MAX_HTTP_RESPONSE_BYTES,
};
use crate::codec::encode_base64;

const MAX_ERROR_BODY_BYTES: usize = 512;
const MAX_MODEL_ID_LEN: usize = 128;

/// Default OpenAI model identifier for low-latency voice turns.
pub const DEFAULT_OPENAI_MODEL: &str = "gpt-6-luna";
/// Default OpenAI API base URL.
pub const DEFAULT_OPENAI_BASE_URL: &str = "https://api.openai.com";

// ---------------------------------------------------------------------------
// Configuration types
// ---------------------------------------------------------------------------

/// Configuration for [`OpenAiResponsesProvider`].
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct OpenAiConfig {
    /// OpenAI API key (env `OPENAI_API_KEY` or configured key; NEVER logged).
    pub api_key: Option<String>,
    /// Validated OpenAI model identifier (default: `"gpt-6-luna"`).
    pub model: String,
    /// OpenAI API base URL (default: `"https://api.openai.com"`).
    pub api_base_url: String,
    /// Optional reasoning effort (`"none"`, `"minimal"`, `"low"`, `"medium"`, `"high"`).
    /// Dedicated reasoning models (`o1`/`o3`/`o4`) default to `"low"` when unset.
    pub effort: Option<String>,
    /// Per-request HTTP timeout in seconds (default: `30`).
    pub timeout_secs: u64,
    /// Default maximum output tokens per Responses API call (default: `1024`).
    pub max_output_tokens: u32,
}

impl Default for OpenAiConfig {
    fn default() -> Self {
        Self {
            api_key: None,
            model: DEFAULT_OPENAI_MODEL.to_string(),
            api_base_url: DEFAULT_OPENAI_BASE_URL.to_string(),
            effort: None,
            timeout_secs: 30,
            max_output_tokens: 1024,
        }
    }
}

/// Custom `Debug` ensures `api_key` can never leak into logs or panic output.
impl fmt::Debug for OpenAiConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiConfig")
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("model", &self.model)
            .field("api_base_url", &self.api_base_url)
            .field("effort", &self.effort)
            .field("timeout_secs", &self.timeout_secs)
            .field("max_output_tokens", &self.max_output_tokens)
            .finish()
    }
}

/// Configuration for [`OpenAiCompatProvider`].
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct OpenAiCompatConfig {
    /// Optional API key (redacted in `Debug`; optional for local loopback servers such as
    /// Ollama, llama.cpp, vLLM, or LM Studio; required for non-loopback remote servers).
    pub api_key: Option<String>,
    /// Validated model identifier (e.g. `"gpt-6-luna"`, `"ollama/qwen3:8b"`,
    /// `"meta-llama/Llama-3.3-70B-Instruct"`).
    pub model: String,
    /// Base URL for the OpenAI-compatible server (e.g. `"http://127.0.0.1:11434/v1"` or
    /// `"https://openrouter.ai/api/v1"`). Non-loopback endpoints must use `https://`.
    pub api_base_url: String,
    /// Per-request HTTP timeout in seconds (default: `30`).
    pub timeout_secs: u64,
    /// Default maximum output tokens per Chat Completions call (default: `1024`).
    pub max_output_tokens: u32,
    /// Whether this server/model supports multimodal `image_url` vision inputs (default: `true`).
    pub vision: bool,
}

impl Default for OpenAiCompatConfig {
    fn default() -> Self {
        Self {
            api_key: None,
            model: DEFAULT_OPENAI_MODEL.to_string(),
            api_base_url: DEFAULT_OPENAI_BASE_URL.to_string(),
            timeout_secs: 30,
            max_output_tokens: 1024,
            vision: true,
        }
    }
}

/// Custom `Debug` ensures `api_key` can never leak into logs or panic output.
impl fmt::Debug for OpenAiCompatConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiCompatConfig")
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("model", &self.model)
            .field("api_base_url", &self.api_base_url)
            .field("timeout_secs", &self.timeout_secs)
            .field("max_output_tokens", &self.max_output_tokens)
            .field("vision", &self.vision)
            .finish()
    }
}

// ---------------------------------------------------------------------------
// Shared validation, endpoint, header, schema, and error helpers
// ---------------------------------------------------------------------------

/// Validates an OpenAI model identifier: non-empty, `<= 128` chars, safe ASCII
/// (`[A-Za-z0-9._:-]`), and no `..` path traversal sequences.
pub fn validate_openai_model_id(raw: &str) -> Result<String, BrainError> {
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
    if trimmed.contains("..") {
        return Err(BrainError::InvalidModelName {
            model: raw.to_string(),
            reason: "model name cannot contain '..'".to_string(),
        });
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '.' | '_' | ':'))
    {
        return Err(BrainError::InvalidModelName {
            model: raw.to_string(),
            reason: "model name contains invalid characters (allowed: ASCII alphanumeric, '-', '.', '_', ':')"
                .to_string(),
        });
    }
    Ok(trimmed.to_string())
}

/// Validates an OpenAI-compatible model identifier (supporting slash/tag conventions such as
/// `ollama/qwen3:8b` or `meta-llama/Llama-3.3-70B-Instruct`): non-empty, `<= 128` chars, safe
/// ASCII (`[A-Za-z0-9._:/@-]`), no `..`, no leading/trailing `/`, and no `//`.
pub fn validate_openai_compat_model_id(raw: &str) -> Result<String, BrainError> {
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
    if trimmed.contains("..")
        || trimmed.starts_with('/')
        || trimmed.ends_with('/')
        || trimmed.contains("//")
    {
        return Err(BrainError::InvalidModelName {
            model: raw.to_string(),
            reason: "model name contains invalid path sequence".to_string(),
        });
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '.' | '_' | ':' | '/' | '@'))
    {
        return Err(BrainError::InvalidModelName {
            model: raw.to_string(),
            reason: "model name contains invalid characters (allowed: ASCII alphanumeric, '-', '.', '_', ':', '/', '@')"
                .to_string(),
        });
    }
    Ok(trimmed.to_string())
}

/// Appends a `/v1/...` subpath to a validated, trailing-slash-trimmed base URL without
/// duplicating `/v1` when the caller already included `/v1` (e.g. `http://127.0.0.1:11434/v1`).
fn v1_endpoint_url(base_url: &str, v1_subpath: &str) -> String {
    if base_url.ends_with("/v1") {
        format!("{base_url}{v1_subpath}")
    } else {
        format!("{base_url}/v1{v1_subpath}")
    }
}

fn build_bearer_header(raw_key: &str) -> Result<HeaderValue, BrainError> {
    let key = raw_key.trim();
    if key.is_empty() {
        return Err(BrainError::MissingApiKey);
    }
    if key.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(BrainError::InvalidApiKeyFormat);
    }
    let mut header = HeaderValue::from_str(&format!("Bearer {key}"))
        .map_err(|_| BrainError::InvalidApiKeyFormat)?;
    header.set_sensitive(true);
    Ok(header)
}

fn bare_model_name(model_id: &str) -> &str {
    model_id.rsplit('/').next().unwrap_or(model_id)
}

fn has_model_prefix(lower: &str, prefix: &str) -> bool {
    lower == prefix
        || lower
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.starts_with('-') || rest.starts_with('.'))
}

/// Dedicated OpenAI reasoning model families (`o1`, `o3`, `o4`) that accept `"reasoning": {"effort": ...}`
/// by default and benefit from `"low"` effort for low-latency voice turns.
fn is_openai_reasoning_model(model_id: &str) -> bool {
    let lower = bare_model_name(model_id).to_ascii_lowercase();
    has_model_prefix(&lower, "o1")
        || has_model_prefix(&lower, "o3")
        || has_model_prefix(&lower, "o4")
}

/// Models that require `max_completion_tokens` instead of legacy `max_tokens` in Chat Completions.
fn uses_max_completion_tokens(model_id: &str) -> bool {
    let lower = bare_model_name(model_id).to_ascii_lowercase();
    has_model_prefix(&lower, "o1")
        || has_model_prefix(&lower, "o3")
        || has_model_prefix(&lower, "o4")
        || has_model_prefix(&lower, "gpt-5")
        || has_model_prefix(&lower, "gpt-6")
}

fn effective_openai_effort(model_id: &str, configured_effort: Option<&str>) -> Option<String> {
    if let Some(explicit) = configured_effort
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
    {
        return Some(explicit);
    }
    if is_openai_reasoning_model(model_id) {
        Some("low".to_string())
    } else {
        None
    }
}

/// Normalizes a tool parameter JSON schema while preserving `{"type": "object", "properties": {}}`
/// on zero-arg tools.
fn normalize_tool_parameters_schema(schema: &Value) -> Value {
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

/// Recursively normalizes a JSON Schema for OpenAI strict structured outputs (`strict: true`):
/// - Strips `$schema`.
/// - Guarantees `"type": "object"`, `"additionalProperties": false`, and `"required"` containing
///   every key in `"properties"` on every object node.
/// - Makes properties that were not originally listed in `"required"` nullable when they declare
///   a single primitive type so strict mode still permits `null` for optional fields.
fn normalize_openai_strict_json_schema(schema: &Value) -> Value {
    let Some(obj) = schema.as_object() else {
        return schema.clone();
    };

    let original_required: Vec<String> = obj
        .get("required")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default();

    let mut out = Map::new();
    for (k, v) in obj {
        match k.as_str() {
            "$schema" => {}
            "properties" => {
                if let Some(props) = v.as_object() {
                    let mut normalized_props = Map::new();
                    for (pk, pv) in props {
                        let mut prop_schema = normalize_openai_strict_json_schema(pv);
                        if !original_required.iter().any(|r| r == pk) {
                            make_schema_nullable(&mut prop_schema);
                        }
                        normalized_props.insert(pk.clone(), prop_schema);
                    }
                    out.insert(k.clone(), Value::Object(normalized_props));
                }
            }
            "items" => {
                out.insert(k.clone(), normalize_openai_strict_json_schema(v));
            }
            "anyOf" | "oneOf" | "allOf" => {
                if let Some(arr) = v.as_array() {
                    let normalized = arr
                        .iter()
                        .map(normalize_openai_strict_json_schema)
                        .collect();
                    out.insert(k.clone(), Value::Array(normalized));
                }
            }
            "$defs" | "definitions" => {
                if let Some(defs) = v.as_object() {
                    let mut normalized_defs = Map::new();
                    for (dk, dv) in defs {
                        normalized_defs.insert(dk.clone(), normalize_openai_strict_json_schema(dv));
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
        if !out.get("properties").is_some_and(Value::is_object) {
            out.insert("properties".to_string(), Value::Object(Map::new()));
        }
        out.insert("additionalProperties".to_string(), Value::Bool(false));

        let prop_keys: Vec<String> = out
            .get("properties")
            .and_then(Value::as_object)
            .map(|p| p.keys().cloned().collect())
            .unwrap_or_default();

        let mut required: Vec<String> = Vec::with_capacity(prop_keys.len());
        for r in &original_required {
            if prop_keys.iter().any(|k| k == r) && !required.iter().any(|k| k == r) {
                required.push(r.clone());
            }
        }
        for k in prop_keys {
            if !required.iter().any(|r| r == &k) {
                required.push(k);
            }
        }
        out.insert(
            "required".to_string(),
            Value::Array(required.into_iter().map(Value::String).collect()),
        );
    }

    Value::Object(out)
}

fn make_schema_nullable(schema: &mut Value) {
    let Some(obj) = schema.as_object_mut() else {
        return;
    };
    match obj.get("type").cloned() {
        Some(Value::String(t)) if !t.eq_ignore_ascii_case("null") => {
            obj.insert("type".to_string(), json!([t, "null"]));
        }
        Some(Value::Array(mut arr))
            if !arr
                .iter()
                .any(|v| v.as_str().is_some_and(|s| s.eq_ignore_ascii_case("null"))) =>
        {
            arr.push(Value::String("null".to_string()));
            obj.insert("type".to_string(), Value::Array(arr));
        }
        _ => {}
    }
}

/// Encodes a [`BrainToolResult`] cleanly into JSON (`ok`, `summary`, optional `data`, and
/// `error` when `!ok`) for OpenAI `function_call_output` and Chat Completions `tool` messages.
fn serialize_tool_result_output(res: &BrainToolResult) -> String {
    let mut payload = Map::new();
    payload.insert("ok".to_string(), Value::Bool(res.result.ok));
    payload.insert(
        "summary".to_string(),
        Value::String(res.result.summary.clone()),
    );
    if let Some(data) = &res.result.data {
        payload.insert("data".to_string(), data.clone());
    }
    if !res.result.ok {
        payload.insert(
            "error".to_string(),
            Value::String(res.result.summary.clone()),
        );
    }
    Value::Object(payload).to_string()
}

fn status_from_openai_error_code(code: Option<&str>) -> u16 {
    match code.map(str::trim).unwrap_or("") {
        "invalid_request_error" | "context_length_exceeded" | "bad_request" => 400,
        "authentication_error" | "invalid_api_key" => 401,
        "permission_error" | "insufficient_permissions" => 403,
        "not_found" | "model_not_found" => 404,
        "rate_limit_exceeded" | "insufficient_quota" => 429,
        "service_unavailable" | "overloaded" => 503,
        _ => 500,
    }
}

fn push_openai_web_source(sources: &mut Vec<BrainWebSource>, item: &Value) {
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

// ---------------------------------------------------------------------------
// OpenAI Responses Provider (`POST /v1/responses`)
// ---------------------------------------------------------------------------

/// Persistent HTTP/2 OpenAI Responses API provider implementing [`BrainProvider`].
///
/// Always enforces stateless Zero Data Retention (`"store": false`) and requests
/// `"include": ["reasoning.encrypted_content"]` so encrypted reasoning items are returned
/// and replayed losslessly within a single multi-round tool loop (ADR-085) without ever
/// persisting voice turns server-side.
pub struct OpenAiResponsesProvider {
    http: reqwest::Client,
    config: OpenAiConfig,
    normalized_model: String,
    api_base_url: String,
}

impl fmt::Debug for OpenAiResponsesProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiResponsesProvider")
            .field("config", &self.config) // OpenAiConfig::Debug redacts api_key
            .field("normalized_model", &self.normalized_model)
            .field("api_base_url", &self.api_base_url)
            .finish()
    }
}

impl OpenAiResponsesProvider {
    /// Builds a persistent OpenAI Responses API provider with hardened HTTP transport
    /// (`redirect::Policy::none()`, non-loopback HTTPS enforcement, HTTP/2 keep-alive).
    ///
    /// Succeeds even if `config.api_key` is `None` so `orcad` can boot in Tier-0-only mode;
    /// calling network methods without a key returns `BrainError::MissingApiKey`.
    pub fn new(config: OpenAiConfig) -> Result<Self, BrainError> {
        let normalized_model = validate_openai_model_id(&config.model)?;
        let api_base_url = validate_provider_base_url(&config.api_base_url, "openai")?;
        let http = build_provider_http_client(&api_base_url, "orca/0.1")?;

        Ok(Self {
            http,
            config,
            normalized_model,
            api_base_url,
        })
    }

    fn auth_header(&self) -> Result<HeaderValue, BrainError> {
        let key = self
            .config
            .api_key
            .as_deref()
            .ok_or(BrainError::MissingApiKey)?;
        build_bearer_header(key)
    }

    fn request_timeout(&self) -> Duration {
        Duration::from_secs(self.config.timeout_secs.max(1))
    }

    fn responses_endpoint_url(&self) -> String {
        v1_endpoint_url(&self.api_base_url, "/responses")
    }

    fn model_endpoint_url(&self, model_id: &str) -> String {
        v1_endpoint_url(&self.api_base_url, &format!("/models/{model_id}"))
    }

    fn effective_max_tokens(&self, override_tokens: Option<u32>) -> u32 {
        override_tokens
            .unwrap_or(self.config.max_output_tokens)
            .max(1)
    }

    fn build_base_responses_payload(
        &self,
        model_id: &str,
        system_prompt: Option<&str>,
        input: Value,
        max_output_tokens: u32,
        stream: bool,
        extra_include: Option<&str>,
    ) -> (Map<String, Value>, Option<String>) {
        let effort = effective_openai_effort(model_id, self.config.effort.as_deref());
        let mut body = Map::new();
        body.insert("model".to_string(), Value::String(model_id.to_string()));
        body.insert("store".to_string(), Value::Bool(false));

        let mut include = vec![Value::String("reasoning.encrypted_content".to_string())];
        if let Some(extra) = extra_include {
            include.push(Value::String(extra.to_string()));
        }
        body.insert("include".to_string(), Value::Array(include));

        if let Some(sys) = system_prompt.map(str::trim).filter(|s| !s.is_empty()) {
            body.insert("instructions".to_string(), Value::String(sys.to_string()));
        }

        body.insert("input".to_string(), input);
        body.insert("max_output_tokens".to_string(), json!(max_output_tokens));

        if let Some(ref eff) = effort {
            body.insert("reasoning".to_string(), json!({ "effort": eff }));
        }
        if stream {
            body.insert("stream".to_string(), Value::Bool(true));
        }

        (body, effort)
    }

    async fn send_non_streaming_responses(
        &self,
        auth: &HeaderValue,
        payload: &Value,
        cancel: &CancellationToken,
    ) -> Result<Value, BrainError> {
        let url = self.responses_endpoint_url();
        let timeout = self.request_timeout();
        let deadline = tokio::time::Instant::now() + timeout;

        let resp = send_with_transient_retry(
            || {
                self.http
                    .post(&url)
                    .header(AUTHORIZATION, auth.clone())
                    .header(CONTENT_TYPE, "application/json")
                    .json(payload)
            },
            timeout,
            deadline,
            cancel,
            "openai-api",
        )
        .await?;

        let status = resp.status();
        let resp_body = read_bounded_response_text(
            resp,
            MAX_HTTP_RESPONSE_BYTES,
            deadline,
            cancel,
            "openai-api",
        )
        .await
        .map_err(|e| match e {
            BrainError::Timeout(_) => BrainError::Timeout(timeout.as_secs()),
            other => other,
        })?;

        if !status.is_success() {
            return Err(BrainError::ApiError {
                status: status.as_u16(),
                message: extract_api_error_message(&resp_body),
            });
        }

        serde_json::from_str(&resp_body)
            .map_err(|e| BrainError::Parse(format!("invalid OpenAI /v1/responses JSON: {e}")))
    }
}

#[async_trait]
impl BrainProvider for OpenAiResponsesProvider {
    fn provider_id(&self) -> &'static str {
        "openai"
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
        CachingMode::Automatic
    }

    fn is_configured(&self) -> bool {
        self.config
            .api_key
            .as_deref()
            .is_some_and(|k| !k.trim().is_empty())
    }

    async fn current_thinking_level(&self) -> Option<String> {
        effective_openai_effort(&self.normalized_model, self.config.effort.as_deref())
    }

    async fn stream_round(
        &self,
        req: &BrainRoundRequest,
        text_delta_tx: Option<mpsc::UnboundedSender<String>>,
        cancel: &CancellationToken,
    ) -> Result<BrainRoundOutput, BrainError> {
        let auth = self.auth_header()?;
        let input_items = round_messages_to_responses_input(&req.messages)?;
        let (mut body, effort) = self.build_base_responses_payload(
            &self.normalized_model,
            Some(&req.system_prompt),
            Value::Array(input_items),
            self.effective_max_tokens(None),
            true,
            None,
        );

        if let Some(tools_json) = tool_decls_to_responses_tools(&req.tools) {
            body.insert("tools".to_string(), tools_json);
        }

        let payload = Value::Object(body);
        let url = self.responses_endpoint_url();
        let timeout = self.request_timeout();
        let deadline = tokio::time::Instant::now() + timeout;

        let resp = match send_with_transient_retry(
            || {
                self.http
                    .post(&url)
                    .header(AUTHORIZATION, auth.clone())
                    .header(CONTENT_TYPE, "application/json")
                    .json(&payload)
            },
            timeout,
            deadline,
            cancel,
            "openai-api",
        )
        .await
        {
            Ok(resp) => resp,
            Err(BrainError::Cancelled) => return Ok(BrainRoundOutput::cancelled(effort)),
            Err(err) => return Err(err),
        };

        let status = resp.status();
        if !status.is_success() {
            let err_body = match read_bounded_response_text(
                resp,
                MAX_HTTP_RESPONSE_BYTES,
                deadline,
                cancel,
                "openai-api",
            )
            .await
            {
                Ok(b) => b,
                Err(BrainError::Cancelled) => return Ok(BrainRoundOutput::cancelled(effort)),
                Err(BrainError::Timeout(_)) => {
                    return Err(BrainError::Timeout(timeout.as_secs()));
                }
                Err(err) => return Err(err),
            };
            return Err(BrainError::ApiError {
                status: status.as_u16(),
                message: extract_api_error_message(&err_body),
            });
        }

        let mut byte_stream = resp.bytes_stream();
        let mut sse = SseParser::new();
        let mut state = OpenAiResponsesStreamState::default();
        let mut cancelled = false;

        'stream: loop {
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
                .map_err(|e| BrainError::Transport(sanitize_reqwest_error(&e, "openai-api")))?;
            for frame in sse.push_frames(&bytes)? {
                match frame {
                    SseFrame::Done => break 'stream,
                    SseFrame::Event { event, data } => {
                        state.apply_event(event.as_deref(), &data, text_delta_tx.as_ref())?;
                    }
                }
            }
        }

        if !cancelled {
            for frame in sse.finish_frames() {
                match frame {
                    SseFrame::Done => break,
                    SseFrame::Event { event, data } => {
                        state.apply_event(event.as_deref(), &data, text_delta_tx.as_ref())?;
                    }
                }
            }
        }

        state.finalize(effort, cancelled)
    }

    async fn generate_text(
        &self,
        prompt: &str,
        system_prompt: Option<&str>,
        max_output_tokens: Option<u32>,
        cancel: &CancellationToken,
    ) -> Result<BrainTextOutput, BrainError> {
        let auth = self.auth_header()?;
        if cancel.is_cancelled() {
            return Err(BrainError::Cancelled);
        }

        let input = round_messages_to_responses_input(&[BrainRoundMessage::User {
            text: prompt.to_string(),
        }])?;
        let (body, effort) = self.build_base_responses_payload(
            &self.normalized_model,
            system_prompt,
            Value::Array(input),
            self.effective_max_tokens(max_output_tokens),
            false,
            None,
        );

        let resp_json = self
            .send_non_streaming_responses(&auth, &Value::Object(body), cancel)
            .await?;
        let parsed = parse_openai_responses_body(&resp_json)?;

        if parsed.text.trim().is_empty()
            && !matches!(
                parsed.stop_reason,
                BrainStopReason::Refusal | BrainStopReason::ContextWindowExceeded
            )
        {
            return Err(BrainError::Parse(
                "OpenAI returned an empty response".to_string(),
            ));
        }

        Ok(BrainTextOutput {
            text: parsed.text,
            usage: parsed.usage,
            thinking_label: effort,
            stop_reason: parsed.stop_reason,
        })
    }

    async fn generate_json(
        &self,
        req: &BrainJsonRequest,
        cancel: &CancellationToken,
    ) -> Result<BrainJsonOutput, BrainError> {
        let auth = self.auth_header()?;
        if cancel.is_cancelled() {
            return Err(BrainError::Cancelled);
        }

        let input = round_messages_to_responses_input(&[BrainRoundMessage::User {
            text: req.prompt.clone(),
        }])?;
        let (mut body, effort) = self.build_base_responses_payload(
            &self.normalized_model,
            Some(&req.system_prompt),
            Value::Array(input),
            self.effective_max_tokens(req.max_output_tokens),
            false,
            None,
        );

        let format_value = match req.json_schema.as_ref() {
            Some(schema) => json!({
                "type": "json_schema",
                "name": "orca_response",
                "strict": true,
                "schema": normalize_openai_strict_json_schema(schema),
            }),
            None => json!({ "type": "json_object" }),
        };
        body.insert("text".to_string(), json!({ "format": format_value }));

        if let Some(temp) = req.temperature {
            if effort.is_none() && !uses_max_completion_tokens(&self.normalized_model) {
                body.insert("temperature".to_string(), json!(temp));
            }
        }

        let resp_json = self
            .send_non_streaming_responses(&auth, &Value::Object(body), cancel)
            .await?;
        let parsed = parse_openai_responses_body(&resp_json)?;
        if parsed.text.trim().is_empty() {
            return Err(BrainError::Parse(
                "OpenAI returned an empty response".to_string(),
            ));
        }

        Ok(BrainJsonOutput {
            raw_json: parsed.text,
            usage: parsed.usage,
            thinking_label: effort,
        })
    }

    async fn describe_image(
        &self,
        req: &BrainVisionRequest,
        cancel: &CancellationToken,
    ) -> Result<BrainVisionOutput, BrainError> {
        let auth = self.auth_header()?;
        if cancel.is_cancelled() {
            return Err(BrainError::Cancelled);
        }

        let model_id = match req.model_override.as_deref() {
            Some(m) => validate_openai_model_id(m)?,
            None => self.normalized_model.clone(),
        };
        let b64 = encode_base64(&req.image_bytes);
        let data_url = format!("data:{};base64,{b64}", req.mime_type);

        let mut content = Vec::with_capacity(2);
        if !req.prompt.is_empty() {
            content.push(json!({
                "type": "input_text",
                "text": req.prompt,
            }));
        }
        content.push(json!({
            "type": "input_image",
            "image_url": data_url,
        }));

        let input = json!([{
            "type": "message",
            "role": "user",
            "content": content,
        }]);
        let (mut body, effort) = self.build_base_responses_payload(
            &model_id,
            Some(&req.system_prompt),
            input,
            self.effective_max_tokens(req.max_output_tokens),
            false,
            None,
        );
        if let Some(temp) = req.temperature {
            if effort.is_none() && !uses_max_completion_tokens(&model_id) {
                body.insert("temperature".to_string(), json!(temp));
            }
        }

        let resp_json = self
            .send_non_streaming_responses(&auth, &Value::Object(body), cancel)
            .await?;
        let parsed = parse_openai_responses_body(&resp_json)?;
        let trimmed = parsed.text.trim().to_string();
        if trimmed.is_empty() {
            return Err(BrainError::Parse(
                "OpenAI returned an empty response".to_string(),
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
        let auth = self.auth_header()?;
        if cancel.is_cancelled() {
            return Err(BrainError::Cancelled);
        }

        let model_id = match req.model_override.as_deref() {
            Some(m) => validate_openai_model_id(m)?,
            None => self.normalized_model.clone(),
        };

        let (mut body, effort) = self.build_base_responses_payload(
            &model_id,
            Some(&req.system_prompt),
            Value::String(req.query.clone()),
            self.effective_max_tokens(req.max_output_tokens),
            false,
            Some("web_search_call.action.sources"),
        );
        body.insert("tools".to_string(), json!([{ "type": "web_search" }]));

        if let Some(temp) = req.temperature {
            if effort.is_none() && !uses_max_completion_tokens(&model_id) {
                body.insert("temperature".to_string(), json!(temp));
            }
        }

        let resp_json = self
            .send_non_streaming_responses(&auth, &Value::Object(body), cancel)
            .await?;
        let mut parsed = parse_openai_responses_body(&resp_json)?;
        let trimmed = parsed.text.trim().to_string();
        if trimmed.is_empty() {
            return Err(BrainError::Parse(
                "OpenAI returned an empty response".to_string(),
            ));
        }

        // Count `web_search_call` items in `output`, ensuring at least 1 billed call on success.
        parsed.usage.web_search_requests = parsed.usage.web_search_requests.max(1);

        Ok(BrainWebSearchOutput {
            text: trimmed,
            sources: parsed.sources,
            model_id,
            usage: parsed.usage,
        })
    }

    async fn validate_model(&self) -> Result<ModelInfo, BrainError> {
        let auth = self.auth_header()?;
        let url = self.model_endpoint_url(&self.normalized_model);
        let timeout = self.request_timeout();
        let deadline = tokio::time::Instant::now() + timeout;
        let cancel = CancellationToken::new();

        let resp = send_with_transient_retry(
            || self.http.get(&url).header(AUTHORIZATION, auth.clone()),
            timeout,
            deadline,
            &cancel,
            "openai-api",
        )
        .await?;

        let status = resp.status();
        let body = read_bounded_response_text(
            resp,
            MAX_HTTP_RESPONSE_BYTES,
            deadline,
            &cancel,
            "openai-api",
        )
        .await
        .map_err(|e| match e {
            BrainError::Timeout(_) => BrainError::Timeout(timeout.as_secs()),
            other => other,
        })?;

        if status.as_u16() == 404 {
            return Err(BrainError::ModelNotFound {
                model: self.normalized_model.clone(),
                suggestions: "gpt-6-luna, gpt-6.1-terra, gpt-6.2-sol, gpt-6.2-astra".to_string(),
            });
        }
        if !status.is_success() {
            return Err(BrainError::ApiError {
                status: status.as_u16(),
                message: extract_api_error_message(&body),
            });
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
            .or_else(|| parsed.get("owned_by"))
            .and_then(Value::as_str)
            .map(ToString::to_string);

        Ok(ModelInfo {
            name: format!("models/{model_id}"),
            model_id,
            display_name,
            supported_generation_methods: vec!["responses".to_string()],
            input_token_limit: parsed.get("max_input_tokens").and_then(Value::as_i64),
            output_token_limit: parsed.get("max_output_tokens").and_then(Value::as_i64),
        })
    }
}

/// Converts provider-agnostic tool declarations into OpenAI Responses flat tool JSON in fixed
/// deterministic order, keeping `{"type": "object", "properties": {}}` on zero-arg tools.
fn tool_decls_to_responses_tools(decls: &[BrainToolDeclaration]) -> Option<Value> {
    if decls.is_empty() {
        return None;
    }

    let tools: Vec<Value> = decls
        .iter()
        .map(|decl| {
            json!({
                "type": "function",
                "name": decl.name,
                "description": decl.description,
                "parameters": normalize_tool_parameters_schema(&decl.parameters),
            })
        })
        .collect();
    Some(Value::Array(tools))
}

/// Converts [`BrainRoundMessage`] slices into OpenAI Responses `input` items, preserving
/// ADR-085 lossless assistant output items (`reasoning` with `encrypted_content`, `message`,
/// `function_call`) verbatim and pairing tool outcomes as `function_call_output` items.
fn round_messages_to_responses_input(
    messages: &[BrainRoundMessage],
) -> Result<Vec<Value>, BrainError> {
    let mut items: Vec<Value> = Vec::with_capacity(messages.len());
    let mut iter = messages.iter().peekable();

    while let Some(msg) = iter.next() {
        match msg {
            BrainRoundMessage::User { text } => {
                if !text.is_empty() {
                    items.push(json!({
                        "type": "message",
                        "role": "user",
                        "content": text,
                    }));
                }
            }
            BrainRoundMessage::Assistant {
                text,
                tool_calls,
                raw_assistant_turn,
            } => {
                let mut emitted_call_ids: Vec<String> = Vec::new();
                if let Some(Value::Array(raw_items)) = raw_assistant_turn {
                    for item in raw_items {
                        if is_empty_responses_message_item(item) {
                            continue;
                        }
                        if item.get("type").and_then(Value::as_str) == Some("function_call") {
                            if let Some(cid) = item
                                .get("call_id")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                            {
                                emitted_call_ids.push(cid.to_string());
                            }
                        }
                        items.push(item.clone());
                    }
                } else {
                    if !text.is_empty() {
                        items.push(json!({
                            "type": "message",
                            "role": "assistant",
                            "content": text,
                        }));
                    }
                    for (idx, tc) in tool_calls.iter().enumerate() {
                        let call_id = tc
                            .id
                            .clone()
                            .filter(|s| !s.is_empty())
                            .unwrap_or_else(|| format!("call_{idx}"));
                        let args_str = if tc.args.is_object() {
                            tc.args.to_string()
                        } else {
                            "{}".to_string()
                        };
                        emitted_call_ids.push(call_id.clone());
                        items.push(json!({
                            "type": "function_call",
                            "call_id": call_id,
                            "name": tc.name,
                            "arguments": args_str,
                        }));
                    }
                }

                // If mid-conversation tool calls are not followed by `ToolResults`, synthesize
                // cancelled outputs so the Responses API never rejects an orphaned `call_id`.
                if !emitted_call_ids.is_empty()
                    && !matches!(iter.peek(), Some(BrainRoundMessage::ToolResults { .. }))
                    && iter.peek().is_some()
                {
                    for cid in emitted_call_ids {
                        items.push(json!({
                            "type": "function_call_output",
                            "call_id": cid,
                            "output": json!({
                                "ok": false,
                                "summary": "Cancelled by user",
                                "error": "Cancelled by user",
                            }).to_string(),
                        }));
                    }
                }
            }
            BrainRoundMessage::ToolResults { results } => {
                for (idx, res) in results.iter().enumerate() {
                    let call_id = res
                        .call_id
                        .clone()
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| format!("call_{idx}"));
                    items.push(json!({
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": serialize_tool_result_output(res),
                    }));
                }
            }
        }
    }

    if items.is_empty() {
        return Err(BrainError::Parse(
            "OpenAI request must contain at least one non-empty input item".to_string(),
        ));
    }
    Ok(items)
}

fn is_empty_responses_message_item(item: &Value) -> bool {
    let Some(obj) = item.as_object() else {
        return false;
    };
    if obj.get("type").and_then(Value::as_str) != Some("message") {
        return false;
    }
    match obj.get("content") {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => s.is_empty(),
        Some(Value::Array(arr)) => {
            arr.is_empty()
                || arr.iter().all(|part| {
                    part.as_object().is_some_and(|p| {
                        matches!(
                            p.get("type").and_then(Value::as_str),
                            Some("output_text" | "text" | "input_text")
                        ) && p
                            .get("text")
                            .and_then(Value::as_str)
                            .is_none_or(str::is_empty)
                    })
                })
        }
        _ => false,
    }
}

fn merge_responses_usage(usage: &mut BrainUsage, raw: &Value) {
    if let Some(n) = raw.get("input_tokens").and_then(Value::as_i64) {
        usage.prompt_tokens = Some(n);
    }
    if let Some(n) = raw.get("output_tokens").and_then(Value::as_i64) {
        usage.completion_tokens = Some(n);
    }
    if let Some(details) = raw.get("input_tokens_details") {
        if let Some(n) = details.get("cached_tokens").and_then(Value::as_i64) {
            usage.cache_read_tokens = Some(n);
        }
        if let Some(n) = details.get("cache_write_tokens").and_then(Value::as_i64) {
            usage.cache_creation_tokens = Some(n);
        }
    }
}

fn map_responses_stop_reason(
    status: Option<&str>,
    incomplete_reason: Option<&str>,
    has_tool_calls: bool,
    saw_refusal_only: bool,
) -> BrainStopReason {
    match status.map(str::trim).filter(|s| !s.is_empty()) {
        None | Some("completed") => {
            if saw_refusal_only {
                BrainStopReason::Refusal
            } else if has_tool_calls {
                BrainStopReason::ToolUse
            } else {
                BrainStopReason::EndTurn
            }
        }
        Some("incomplete") => match incomplete_reason.map(str::trim).filter(|s| !s.is_empty()) {
            Some("content_filter") => BrainStopReason::Refusal,
            Some("max_output_tokens") => BrainStopReason::MaxTokens,
            Some("context_length_exceeded" | "max_context_length") => {
                BrainStopReason::ContextWindowExceeded
            }
            Some(other) => BrainStopReason::Other(other.to_string()),
            None => BrainStopReason::Other("incomplete".to_string()),
        },
        Some(other) => BrainStopReason::Other(other.to_string()),
    }
}

fn error_from_failed_response(resp_obj: &Value) -> BrainError {
    if let Some(err_obj) = resp_obj.get("error").filter(|v| !v.is_null()) {
        let code = err_obj.get("code").and_then(Value::as_str);
        if let Some(msg) = err_obj
            .get("message")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return BrainError::ApiError {
                status: status_from_openai_error_code(code),
                message: truncate_str(msg, MAX_ERROR_BODY_BYTES).to_string(),
            };
        }
    }
    BrainError::Parse("OpenAI response failed without error details".to_string())
}

#[derive(Debug, Clone)]
struct ResponsesOutputItemState {
    item: Value,
    done: bool,
    accumulated_args: String,
    accumulated_text: String,
    received_text_delta: bool,
}

impl ResponsesOutputItemState {
    fn from_added(item: Value) -> Self {
        let accumulated_args = item
            .get("arguments")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let accumulated_text = extract_message_item_text(&item);
        Self {
            item,
            done: false,
            accumulated_args,
            accumulated_text,
            received_text_delta: false,
        }
    }
}

#[derive(Debug, Default)]
struct OpenAiResponsesStreamState {
    items: BTreeMap<usize, ResponsesOutputItemState>,
    visible_text: String,
    received_any_text_delta: bool,
    saw_refusal: bool,
    usage: BrainUsage,
    status: Option<String>,
    incomplete_reason: Option<String>,
}

impl OpenAiResponsesStreamState {
    fn find_function_call_index(&self, event: &Value) -> Option<usize> {
        if let Some(idx) = event.get("output_index").and_then(Value::as_u64) {
            return Some(idx as usize);
        }
        if let Some(item_id) = event.get("item_id").and_then(Value::as_str) {
            for (&idx, st) in &self.items {
                if st.item.get("id").and_then(Value::as_str) == Some(item_id) {
                    return Some(idx);
                }
            }
        }
        self.items.iter().rev().find_map(|(&idx, st)| {
            (st.item.get("type").and_then(Value::as_str) == Some("function_call")).then_some(idx)
        })
    }

    fn apply_event(
        &mut self,
        sse_event: Option<&str>,
        data: &str,
        text_delta_tx: Option<&mpsc::UnboundedSender<String>>,
    ) -> Result<(), BrainError> {
        let trimmed = data.trim();
        if trimmed.is_empty() {
            return Ok(());
        }

        let event: Value = serde_json::from_str(trimmed)
            .map_err(|e| BrainError::Parse(format!("invalid OpenAI SSE JSON event: {e}")))?;

        let event_type = event
            .get("type")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| sse_event.map(str::trim).filter(|s| !s.is_empty()))
            .unwrap_or("");

        match event_type {
            "error" => {
                if let Some(err_obj) = event.get("error") {
                    let code = err_obj.get("code").and_then(Value::as_str);
                    let msg = err_obj
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown OpenAI stream error");
                    return Err(BrainError::ApiError {
                        status: status_from_openai_error_code(code),
                        message: truncate_str(msg, MAX_ERROR_BODY_BYTES).to_string(),
                    });
                }
                let code = event.get("code").and_then(Value::as_str);
                let msg = event
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown OpenAI stream error");
                Err(BrainError::ApiError {
                    status: status_from_openai_error_code(code),
                    message: truncate_str(msg, MAX_ERROR_BODY_BYTES).to_string(),
                })
            }
            "response.created" | "response.in_progress" => Ok(()),
            "response.output_item.added" => {
                let output_index = event
                    .get("output_index")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize)
                    .unwrap_or(self.items.len());
                let Some(item) = event.get("item").cloned() else {
                    return Ok(());
                };
                let mut item_state = ResponsesOutputItemState::from_added(item);
                if !item_state.accumulated_text.is_empty() {
                    self.visible_text.push_str(&item_state.accumulated_text);
                    self.received_any_text_delta = true;
                    item_state.received_text_delta = true;
                    if let Some(tx) = text_delta_tx {
                        let _ = tx.send(item_state.accumulated_text.clone());
                    }
                }
                if message_item_has_refusal(&item_state.item) {
                    self.saw_refusal = true;
                }
                self.items.insert(output_index, item_state);
                Ok(())
            }
            "response.output_text.delta" => {
                if let Some(delta) = event.get("delta").and_then(Value::as_str) {
                    if !delta.is_empty() {
                        self.visible_text.push_str(delta);
                        self.received_any_text_delta = true;
                        if let Some(tx) = text_delta_tx {
                            let _ = tx.send(delta.to_string());
                        }
                        if let Some(output_index) = event
                            .get("output_index")
                            .and_then(Value::as_u64)
                            .map(|n| n as usize)
                        {
                            let entry = self.items.entry(output_index).or_insert_with(|| {
                                ResponsesOutputItemState::from_added(json!({
                                    "type": "message",
                                    "role": "assistant",
                                    "content": [],
                                }))
                            });
                            entry.accumulated_text.push_str(delta);
                            entry.received_text_delta = true;
                        }
                    }
                }
                Ok(())
            }
            "response.output_text.done" => {
                if let Some(text) = event.get("text").and_then(Value::as_str) {
                    if !text.is_empty() {
                        let output_index = event
                            .get("output_index")
                            .and_then(Value::as_u64)
                            .map(|n| n as usize);
                        let already_emitted = output_index
                            .and_then(|idx| self.items.get(&idx))
                            .is_some_and(|st| st.received_text_delta)
                            || (output_index.is_none() && self.received_any_text_delta);
                        if !already_emitted {
                            self.visible_text.push_str(text);
                            self.received_any_text_delta = true;
                            if let Some(tx) = text_delta_tx {
                                let _ = tx.send(text.to_string());
                            }
                        }
                        if let Some(idx) = output_index {
                            let entry = self.items.entry(idx).or_insert_with(|| {
                                ResponsesOutputItemState::from_added(json!({
                                    "type": "message",
                                    "role": "assistant",
                                    "content": [],
                                }))
                            });
                            entry.accumulated_text = text.to_string();
                            entry.received_text_delta = true;
                        }
                    }
                }
                Ok(())
            }
            "response.refusal.delta" | "response.refusal.done" => {
                self.saw_refusal = true;
                Ok(())
            }
            "response.function_call_arguments.delta" => {
                if let Some(delta) = event.get("delta").and_then(Value::as_str) {
                    if let Some(idx) = self.find_function_call_index(&event) {
                        if let Some(st) = self.items.get_mut(&idx) {
                            st.accumulated_args.push_str(delta);
                        }
                    }
                }
                Ok(())
            }
            "response.function_call_arguments.done" => {
                if let Some(arguments) = event.get("arguments").and_then(Value::as_str) {
                    if let Some(idx) = self.find_function_call_index(&event) {
                        if let Some(st) = self.items.get_mut(&idx) {
                            st.accumulated_args = arguments.to_string();
                            if let Some(name) = event
                                .get("name")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                            {
                                if let Some(obj) = st.item.as_object_mut() {
                                    obj.entry("name".to_string())
                                        .or_insert_with(|| Value::String(name.to_string()));
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
            "response.output_item.done" => {
                let output_index = event
                    .get("output_index")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize)
                    .unwrap_or(self.items.len());
                let Some(mut item) = event.get("item").cloned() else {
                    return Ok(());
                };

                let prev = self.items.remove(&output_index);
                let prev_received_delta = prev.as_ref().is_some_and(|p| p.received_text_delta);
                let prev_args = prev
                    .as_ref()
                    .map(|p| p.accumulated_args.clone())
                    .unwrap_or_default();

                // Preserve streamed arguments if the done item omitted or left `arguments` empty.
                let final_args = if item.get("type").and_then(Value::as_str)
                    == Some("function_call")
                {
                    let done_args = item
                        .get("arguments")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    if done_args.is_empty() && !prev_args.is_empty() {
                        if let Some(obj) = item.as_object_mut() {
                            obj.insert("arguments".to_string(), Value::String(prev_args.clone()));
                        }
                        prev_args
                    } else {
                        done_args
                    }
                } else {
                    String::new()
                };

                let item_text = extract_message_item_text(&item);
                if !prev_received_delta && !item_text.is_empty() {
                    self.visible_text.push_str(&item_text);
                    self.received_any_text_delta = true;
                    if let Some(tx) = text_delta_tx {
                        let _ = tx.send(item_text.clone());
                    }
                }
                if message_item_has_refusal(&item) {
                    self.saw_refusal = true;
                }

                self.items.insert(
                    output_index,
                    ResponsesOutputItemState {
                        item,
                        done: true,
                        accumulated_args: final_args,
                        accumulated_text: item_text,
                        received_text_delta: true,
                    },
                );
                Ok(())
            }
            "response.completed" | "response.incomplete" | "response.failed" => {
                let resp_obj = event.get("response").unwrap_or(&event);
                if let Some(usage_val) = resp_obj.get("usage") {
                    merge_responses_usage(&mut self.usage, usage_val);
                }

                let default_status = match event_type {
                    "response.completed" => "completed",
                    "response.incomplete" => "incomplete",
                    "response.failed" => "failed",
                    _ => "completed",
                };
                let status = resp_obj
                    .get("status")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(default_status);

                if status == "failed" || event_type == "response.failed" {
                    return Err(error_from_failed_response(resp_obj));
                }

                self.status = Some(status.to_string());
                if let Some(reason) = resp_obj
                    .get("incomplete_details")
                    .and_then(|d| d.get("reason"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    self.incomplete_reason = Some(reason.to_string());
                }

                if let Some(output_arr) = resp_obj.get("output").and_then(Value::as_array) {
                    let mut ws_count: u32 = 0;
                    for (idx, out_item) in output_arr.iter().enumerate() {
                        if out_item.get("type").and_then(Value::as_str) == Some("web_search_call") {
                            ws_count = ws_count.saturating_add(1);
                        }
                        if message_item_has_refusal(out_item) {
                            self.saw_refusal = true;
                        }

                        // Backfill missing or un-finalized items (or reasoning items that gained
                        // `encrypted_content` in the terminal response object).
                        let needs_update = match self.items.get(&idx) {
                            None => true,
                            Some(existing) => {
                                !existing.done
                                    || (out_item.get("encrypted_content").is_some()
                                        && existing.item.get("encrypted_content").is_none())
                            }
                        };
                        if needs_update {
                            let prev_args = self
                                .items
                                .get(&idx)
                                .map(|s| s.accumulated_args.clone())
                                .unwrap_or_default();
                            let prev_received_delta =
                                self.items.get(&idx).is_some_and(|s| s.received_text_delta);
                            let mut merged_item = out_item.clone();
                            let final_args = if merged_item.get("type").and_then(Value::as_str)
                                == Some("function_call")
                            {
                                let out_args = merged_item
                                    .get("arguments")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string();
                                if out_args.is_empty() && !prev_args.is_empty() {
                                    if let Some(obj) = merged_item.as_object_mut() {
                                        obj.insert(
                                            "arguments".to_string(),
                                            Value::String(prev_args.clone()),
                                        );
                                    }
                                    prev_args
                                } else {
                                    out_args
                                }
                            } else {
                                String::new()
                            };

                            let item_text = extract_message_item_text(&merged_item);
                            if !self.received_any_text_delta
                                && !prev_received_delta
                                && !item_text.is_empty()
                            {
                                self.visible_text.push_str(&item_text);
                                if let Some(tx) = text_delta_tx {
                                    let _ = tx.send(item_text.clone());
                                }
                            }
                            self.items.insert(
                                idx,
                                ResponsesOutputItemState {
                                    item: merged_item,
                                    done: true,
                                    accumulated_args: final_args,
                                    accumulated_text: item_text,
                                    received_text_delta: true,
                                },
                            );
                        }
                    }
                    self.usage.web_search_requests = self.usage.web_search_requests.max(ws_count);
                }

                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn finalize(
        mut self,
        thinking_label: Option<String>,
        cancelled: bool,
    ) -> Result<BrainRoundOutput, BrainError> {
        let mut raw_output_items: Vec<Value> = Vec::with_capacity(self.items.len());
        let mut tool_calls: Vec<BrainToolCall> = Vec::new();
        let mut ws_count: u32 = 0;
        let mut malformed_tool_input = false;

        let provisional_stop = map_responses_stop_reason(
            self.status.as_deref(),
            self.incomplete_reason.as_deref(),
            false,
            false,
        );

        for (idx, st) in self.items {
            let item_type = st.item.get("type").and_then(Value::as_str).unwrap_or("");
            match item_type {
                "function_call" => {
                    let mut final_item = st.item;
                    let name = final_item
                        .get("name")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            BrainError::Parse("OpenAI function_call missing 'name'".to_string())
                        })?
                        .to_string();
                    let call_id = final_item
                        .get("call_id")
                        .and_then(Value::as_str)
                        .or_else(|| final_item.get("id").and_then(Value::as_str))
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string)
                        .unwrap_or_else(|| format!("call_{idx}"));

                    let raw_args_str = if !st.accumulated_args.is_empty() {
                        st.accumulated_args
                    } else {
                        final_item
                            .get("arguments")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string()
                    };

                    let trimmed_args = raw_args_str.trim();
                    let args = if trimmed_args.is_empty() {
                        // Zero-arg tools may stream empty arguments string -> `{}`.
                        json!({})
                    } else {
                        match serde_json::from_str::<Value>(trimmed_args) {
                            Ok(val) if val.is_object() => val,
                            _ => {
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

                    if let Some(obj) = final_item.as_object_mut() {
                        obj.insert("call_id".to_string(), Value::String(call_id.clone()));
                        let stored_args = if trimmed_args.is_empty() {
                            "{}".to_string()
                        } else {
                            raw_args_str
                        };
                        obj.insert("arguments".to_string(), Value::String(stored_args));
                    }

                    raw_output_items.push(final_item);
                    tool_calls.push(BrainToolCall {
                        id: Some(call_id),
                        name,
                        args,
                    });
                }
                "message" => {
                    let mut final_item = st.item;
                    if is_empty_responses_message_item(&final_item)
                        && !st.accumulated_text.is_empty()
                    {
                        if let Some(obj) = final_item.as_object_mut() {
                            obj.insert(
                                "content".to_string(),
                                json!([{ "type": "output_text", "text": st.accumulated_text }]),
                            );
                        }
                    }
                    if !is_empty_responses_message_item(&final_item) {
                        raw_output_items.push(final_item);
                    }
                }
                "web_search_call" => {
                    ws_count = ws_count.saturating_add(1);
                    raw_output_items.push(st.item);
                }
                _ => {
                    // Preserves `type: "reasoning"` (with `encrypted_content`) and any other
                    // provider-native output items verbatim for ADR-085 replay.
                    raw_output_items.push(st.item);
                }
            }
        }

        self.usage.web_search_requests = self.usage.web_search_requests.max(ws_count);

        let saw_refusal_only =
            self.saw_refusal && self.visible_text.trim().is_empty() && tool_calls.is_empty();
        let stop_reason = if malformed_tool_input {
            BrainStopReason::MalformedToolCall
        } else {
            map_responses_stop_reason(
                self.status.as_deref(),
                self.incomplete_reason.as_deref(),
                !tool_calls.is_empty(),
                saw_refusal_only,
            )
        };

        if !cancelled
            && self.visible_text.trim().is_empty()
            && tool_calls.is_empty()
            && !matches!(
                stop_reason,
                BrainStopReason::Refusal | BrainStopReason::ContextWindowExceeded
            )
        {
            return Err(BrainError::Parse(
                "OpenAI returned an empty response".to_string(),
            ));
        }

        let raw_assistant_turn = if raw_output_items.is_empty() {
            None
        } else {
            Some(Value::Array(raw_output_items))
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

fn extract_message_item_text(item: &Value) -> String {
    if item.get("type").and_then(Value::as_str) != Some("message") {
        return String::new();
    }
    let mut text = String::new();
    match item.get("content") {
        Some(Value::String(s)) => text.push_str(s),
        Some(Value::Array(parts)) => {
            for part in parts {
                if matches!(
                    part.get("type").and_then(Value::as_str),
                    Some("output_text" | "text")
                ) {
                    if let Some(t) = part.get("text").and_then(Value::as_str) {
                        text.push_str(t);
                    }
                }
            }
        }
        _ => {}
    }
    text
}

fn message_item_has_refusal(item: &Value) -> bool {
    if item.get("type").and_then(Value::as_str) != Some("message") {
        return false;
    }
    item.get("content")
        .and_then(Value::as_array)
        .is_some_and(|parts| {
            parts
                .iter()
                .any(|p| p.get("type").and_then(Value::as_str) == Some("refusal"))
        })
}

struct ParsedOpenAiResponse {
    text: String,
    sources: Vec<BrainWebSource>,
    usage: BrainUsage,
    stop_reason: BrainStopReason,
}

fn parse_openai_responses_body(val: &Value) -> Result<ParsedOpenAiResponse, BrainError> {
    let status = val.get("status").and_then(Value::as_str);
    if status == Some("failed") {
        return Err(error_from_failed_response(val));
    }

    let mut usage = BrainUsage::default();
    if let Some(u) = val.get("usage") {
        merge_responses_usage(&mut usage, u);
    }

    let mut text = String::new();
    let mut sources: Vec<BrainWebSource> = Vec::new();
    let mut web_search_calls: u32 = 0;
    let mut has_tool_calls = false;
    let mut saw_refusal = false;

    if let Some(output) = val.get("output").and_then(Value::as_array) {
        for item in output {
            match item.get("type").and_then(Value::as_str).unwrap_or("") {
                "message" => {
                    if let Some(parts) = item.get("content").and_then(Value::as_array) {
                        for part in parts {
                            match part.get("type").and_then(Value::as_str).unwrap_or("") {
                                "output_text" | "text" => {
                                    if let Some(t) = part.get("text").and_then(Value::as_str) {
                                        text.push_str(t);
                                    }
                                    if let Some(anns) =
                                        part.get("annotations").and_then(Value::as_array)
                                    {
                                        for ann in anns {
                                            if ann.get("type").and_then(Value::as_str)
                                                == Some("url_citation")
                                            {
                                                push_openai_web_source(&mut sources, ann);
                                            }
                                        }
                                    }
                                }
                                "refusal" => {
                                    saw_refusal = true;
                                }
                                _ => {}
                            }
                        }
                    } else if let Some(s) = item.get("content").and_then(Value::as_str) {
                        text.push_str(s);
                    }
                }
                "web_search_call" => {
                    web_search_calls = web_search_calls.saturating_add(1);
                    if let Some(action_sources) = item
                        .get("action")
                        .and_then(|a| a.get("sources"))
                        .and_then(Value::as_array)
                    {
                        for src in action_sources {
                            push_openai_web_source(&mut sources, src);
                        }
                    }
                }
                "function_call" => {
                    has_tool_calls = true;
                }
                _ => {}
            }
        }
    }

    if text.is_empty() {
        if let Some(fallback) = val.get("output_text").and_then(Value::as_str) {
            text.push_str(fallback);
        }
    }

    usage.web_search_requests = web_search_calls;

    let incomplete_reason = val
        .get("incomplete_details")
        .and_then(|d| d.get("reason"))
        .and_then(Value::as_str);
    let saw_refusal_only = saw_refusal && text.trim().is_empty() && !has_tool_calls;
    let stop_reason =
        map_responses_stop_reason(status, incomplete_reason, has_tool_calls, saw_refusal_only);

    Ok(ParsedOpenAiResponse {
        text,
        sources,
        usage,
        stop_reason,
    })
}

// ---------------------------------------------------------------------------
// OpenAI-Compatible Provider (`POST /v1/chat/completions`)
// ---------------------------------------------------------------------------

/// Persistent HTTP/2 OpenAI-compatible Chat Completions provider implementing [`BrainProvider`].
///
/// Works against both remote HTTPS gateways (OpenRouter, Groq, Fireworks, etc.) and local
/// loopback inference servers (Ollama, llama.cpp, vLLM, LM Studio) without requiring an API key
/// on loopback hosts.
pub struct OpenAiCompatProvider {
    http: reqwest::Client,
    config: OpenAiCompatConfig,
    normalized_model: String,
    api_base_url: String,
    is_local: bool,
    fast_local_chat: bool,
}

// On Qwen3:8b, skipping thinking can repeat an old total instead of
// applying a correction. Preserve the server default for quantitative
// dialogue, tools and their results. Ignore only the host clock header.
fn fast_chat_candidate(req: &BrainRoundRequest) -> bool {
    req.tools.is_empty()
        && req.messages.iter().all(|message| {
            let text = match message {
                BrainRoundMessage::User { text } => text
                    .strip_prefix("Local time: ")
                    .and_then(|t| t.split_once('\n'))
                    .map(|(_, question)| question)
                    .unwrap_or(text),
                BrainRoundMessage::Assistant {
                    text, tool_calls, ..
                } if tool_calls.is_empty() => text,
                _ => return false,
            };
            // An excerpt number inserted by Orca is not a calculation.
            // Translating quoted numbers also does not require reasoning.
            if text.starts_with('{')
                && serde_json::from_str::<Value>(text).is_ok_and(|body| {
                    body.get("excerpts").is_some_and(Value::is_array)
                        && body
                            .get("instruction")
                            .and_then(Value::as_str)
                            .is_some_and(|s| {
                                s.trim_start()
                                    .to_ascii_lowercase()
                                    .starts_with("translate ")
                            })
                })
            {
                return true;
            }
            // A spoken word problem can contain neither digits nor
            // arithmetic operators ("seven boxes of six pencils each").
            let mut words = text
                .split(|c: char| !c.is_alphabetic())
                .filter(|w| !w.is_empty());
            let multiple_numbers = words
                .clone()
                .filter(|w| crate::router_t0::parse_spoken_number(w).is_some())
                .nth(1)
                .is_some();
            !text.chars().any(char::is_numeric)
                && !multiple_numbers
                && !words.any(|w| {
                    matches!(
                        w.to_ascii_lowercase().as_str(),
                        "calculate"
                            | "times"
                            | "total"
                            | "sum"
                            | "average"
                            | "add"
                            | "double"
                            | "half"
                            | "divided"
                            | "multiplied"
                            | "difference"
                            | "remainder"
                            | "multiply"
                            | "divide"
                            | "subtract"
                            | "plus"
                            | "minus"
                            | "percent"
                    )
                })
        })
}

impl fmt::Debug for OpenAiCompatProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiCompatProvider")
            .field("config", &self.config) // OpenAiCompatConfig::Debug redacts api_key
            .field("normalized_model", &self.normalized_model)
            .field("api_base_url", &self.api_base_url)
            .field("is_local", &self.is_local)
            .finish()
    }
}

impl OpenAiCompatProvider {
    /// Builds a persistent OpenAI-compatible Chat Completions provider with hardened HTTP
    /// transport (`redirect::Policy::none()`, non-loopback HTTPS enforcement, `no_proxy()` on
    /// loopback hosts).
    pub fn new(config: OpenAiCompatConfig) -> Result<Self, BrainError> {
        let normalized_model = validate_openai_compat_model_id(&config.model)?;
        let api_base_url = validate_provider_base_url(&config.api_base_url, "openai_compatible")?;
        let http = build_provider_http_client(&api_base_url, "orca/0.1")?;
        let is_local = is_loopback_base_url(&api_base_url);

        Ok(Self {
            http,
            config,
            normalized_model,
            api_base_url,
            is_local,
            fast_local_chat: false,
        })
    }

    // Scope the Ollama option to the known local preset. A different model
    // or a generic compatible gateway may reject even an unset effort.
    pub(super) fn with_local_fast_answers(mut self, enabled: bool) -> Self {
        self.fast_local_chat =
            enabled && self.is_local && self.normalized_model == "ollama/qwen3:8b";
        self
    }

    fn wire_model_id_for<'a>(&self, model_id: &'a str) -> &'a str {
        if self.is_local {
            model_id
                .strip_prefix("ollama/")
                .or_else(|| model_id.strip_prefix("local/"))
                .filter(|s| !s.is_empty())
                .unwrap_or(model_id)
        } else {
            model_id
        }
    }

    fn wire_model_id(&self) -> &str {
        self.wire_model_id_for(&self.normalized_model)
    }

    fn optional_auth_header(&self) -> Result<Option<HeaderValue>, BrainError> {
        match self
            .config
            .api_key
            .as_deref()
            .map(str::trim)
            .filter(|k| !k.is_empty())
        {
            Some(key) => Ok(Some(build_bearer_header(key)?)),
            None if self.is_local => Ok(None),
            None => Err(BrainError::MissingApiKey),
        }
    }

    fn request_timeout(&self) -> Duration {
        Duration::from_secs(self.config.timeout_secs.max(1))
    }

    fn chat_completions_endpoint_url(&self) -> String {
        v1_endpoint_url(&self.api_base_url, "/chat/completions")
    }

    fn models_endpoint_url(&self) -> String {
        v1_endpoint_url(&self.api_base_url, "/models")
    }

    fn effective_max_tokens(&self, override_tokens: Option<u32>) -> u32 {
        override_tokens
            .unwrap_or(self.config.max_output_tokens)
            .max(1)
    }

    fn insert_token_limit(&self, body: &mut Map<String, Value>, model_id: &str, max_tokens: u32) {
        if uses_max_completion_tokens(model_id) {
            body.insert("max_completion_tokens".to_string(), json!(max_tokens));
        } else {
            body.insert("max_tokens".to_string(), json!(max_tokens));
        }
    }

    async fn send_chat_request(
        &self,
        auth: Option<&HeaderValue>,
        payload: &Value,
        deadline: tokio::time::Instant,
        cancel: &CancellationToken,
    ) -> Result<reqwest::Response, BrainError> {
        let url = self.chat_completions_endpoint_url();
        let timeout = self.request_timeout();

        send_with_transient_retry(
            || {
                let mut req_builder = self
                    .http
                    .post(&url)
                    .header(CONTENT_TYPE, "application/json")
                    .json(payload);
                if let Some(auth_val) = auth {
                    req_builder = req_builder.header(AUTHORIZATION, auth_val.clone());
                }
                req_builder
            },
            timeout,
            deadline,
            cancel,
            "openai-compat-api",
        )
        .await
    }

    async fn send_non_streaming_chat(
        &self,
        auth: Option<&HeaderValue>,
        payload: &Value,
        cancel: &CancellationToken,
    ) -> Result<Value, BrainError> {
        let timeout = self.request_timeout();
        let deadline = tokio::time::Instant::now() + timeout;
        let resp = self
            .send_chat_request(auth, payload, deadline, cancel)
            .await?;
        let status = resp.status();
        let resp_body = read_bounded_response_text(
            resp,
            MAX_HTTP_RESPONSE_BYTES,
            deadline,
            cancel,
            "openai-compat-api",
        )
        .await
        .map_err(|e| match e {
            BrainError::Timeout(_) => BrainError::Timeout(timeout.as_secs()),
            other => other,
        })?;

        if !status.is_success() {
            return Err(BrainError::ApiError {
                status: status.as_u16(),
                message: extract_api_error_message(&resp_body),
            });
        }

        serde_json::from_str(&resp_body).map_err(|e| {
            BrainError::Parse(format!("invalid /v1/chat/completions JSON response: {e}"))
        })
    }
}

#[async_trait]
impl BrainProvider for OpenAiCompatProvider {
    fn provider_id(&self) -> &'static str {
        "openai_compatible"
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
            vision: self.config.vision,
            native_web_search: false,
            structured_json: true,
            tool_calling: true,
            is_local: self.is_local,
        }
    }

    fn caching_mode(&self) -> CachingMode {
        CachingMode::None
    }

    fn is_configured(&self) -> bool {
        self.is_local
            || self
                .config
                .api_key
                .as_deref()
                .is_some_and(|k| !k.trim().is_empty())
    }

    async fn current_thinking_level(&self) -> Option<String> {
        None
    }

    async fn stream_round(
        &self,
        req: &BrainRoundRequest,
        text_delta_tx: Option<mpsc::UnboundedSender<String>>,
        cancel: &CancellationToken,
    ) -> Result<BrainRoundOutput, BrainError> {
        let auth = self.optional_auth_header()?;
        let messages = round_messages_to_chat_messages(Some(&req.system_prompt), &req.messages)?;

        let wire_model = self.wire_model_id();
        let mut body = Map::new();
        body.insert("model".to_string(), Value::String(wire_model.to_string()));
        body.insert("messages".to_string(), Value::Array(messages));
        self.insert_token_limit(&mut body, wire_model, self.effective_max_tokens(None));
        if let Some(tools_json) = tool_decls_to_chat_tools(&req.tools) {
            body.insert("tools".to_string(), tools_json);
        } else if self.fast_local_chat && fast_chat_candidate(req) {
            body.insert("reasoning_effort".to_string(), json!("none"));
        }
        body.insert("stream".to_string(), Value::Bool(true));
        body.insert(
            "stream_options".to_string(),
            json!({ "include_usage": true }),
        );

        let timeout = self.request_timeout();
        let deadline = tokio::time::Instant::now() + timeout;
        let mut resp = match self
            .send_chat_request(
                auth.as_ref(),
                &Value::Object(body.clone()),
                deadline,
                cancel,
            )
            .await
        {
            Ok(r) => r,
            Err(BrainError::Cancelled) => return Ok(BrainRoundOutput::cancelled(None)),
            Err(e) => return Err(e),
        };

        let mut status = resp.status();
        if !status.is_success() {
            let err_body = match read_bounded_response_text(
                resp,
                MAX_HTTP_RESPONSE_BYTES,
                deadline,
                cancel,
                "openai-compat-api",
            )
            .await
            {
                Ok(b) => b,
                Err(BrainError::Cancelled) => return Ok(BrainRoundOutput::cancelled(None)),
                Err(BrainError::Timeout(_)) => {
                    return Err(BrainError::Timeout(timeout.as_secs()));
                }
                Err(e) => return Err(e),
            };

            // Automatic 1-shot retry WITHOUT `stream_options` when an OpenAI-compatible server
            // rejects `stream_options` with HTTP 400.
            if status.as_u16() == 400 && err_body.to_ascii_lowercase().contains("stream_options") {
                body.remove("stream_options");
                resp = match self
                    .send_chat_request(auth.as_ref(), &Value::Object(body), deadline, cancel)
                    .await
                {
                    Ok(r) => r,
                    Err(BrainError::Cancelled) => return Ok(BrainRoundOutput::cancelled(None)),
                    Err(e) => return Err(e),
                };
                status = resp.status();
                if !status.is_success() {
                    let retry_err_body = match read_bounded_response_text(
                        resp,
                        MAX_HTTP_RESPONSE_BYTES,
                        deadline,
                        cancel,
                        "openai-compat-api",
                    )
                    .await
                    {
                        Ok(b) => b,
                        Err(BrainError::Cancelled) => return Ok(BrainRoundOutput::cancelled(None)),
                        Err(BrainError::Timeout(_)) => {
                            return Err(BrainError::Timeout(timeout.as_secs()));
                        }
                        Err(e) => return Err(e),
                    };
                    return Err(BrainError::ApiError {
                        status: status.as_u16(),
                        message: extract_api_error_message(&retry_err_body),
                    });
                }
            } else {
                return Err(BrainError::ApiError {
                    status: status.as_u16(),
                    message: extract_api_error_message(&err_body),
                });
            }
        }

        let mut byte_stream = resp.bytes_stream();
        let mut sse = SseParser::new();
        let mut state = OpenAiCompatStreamState::default();
        let mut cancelled = false;
        let mut saw_done = false;

        'stream: loop {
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

            let bytes = chunk_res.map_err(|e| {
                BrainError::Transport(sanitize_reqwest_error(&e, "openai-compat-api"))
            })?;
            for frame in sse.push_frames(&bytes)? {
                match frame {
                    SseFrame::Done => {
                        saw_done = true;
                        break 'stream;
                    }
                    SseFrame::Event { data, .. } => {
                        state.apply_chunk(&data, text_delta_tx.as_ref())?;
                    }
                }
            }
        }

        if !cancelled && !saw_done {
            for frame in sse.finish_frames() {
                match frame {
                    SseFrame::Done => break,
                    SseFrame::Event { data, .. } => {
                        state.apply_chunk(&data, text_delta_tx.as_ref())?;
                    }
                }
            }
        }

        state.finalize(cancelled)
    }

    async fn generate_text(
        &self,
        prompt: &str,
        system_prompt: Option<&str>,
        max_output_tokens: Option<u32>,
        cancel: &CancellationToken,
    ) -> Result<BrainTextOutput, BrainError> {
        let auth = self.optional_auth_header()?;
        if cancel.is_cancelled() {
            return Err(BrainError::Cancelled);
        }

        let messages = round_messages_to_chat_messages(
            system_prompt,
            &[BrainRoundMessage::User {
                text: prompt.to_string(),
            }],
        )?;
        let wire_model = self.wire_model_id();
        let mut body = Map::new();
        body.insert("model".to_string(), Value::String(wire_model.to_string()));
        body.insert("messages".to_string(), Value::Array(messages));
        self.insert_token_limit(
            &mut body,
            wire_model,
            self.effective_max_tokens(max_output_tokens),
        );

        if self.fast_local_chat {
            body.insert("reasoning_effort".to_string(), json!("none"));
        }
        let resp_json = self
            .send_non_streaming_chat(auth.as_ref(), &Value::Object(body), cancel)
            .await?;
        let parsed = parse_chat_completion_response(&resp_json)?;

        if parsed.text.trim().is_empty()
            && !matches!(
                parsed.stop_reason,
                BrainStopReason::Refusal | BrainStopReason::ContextWindowExceeded
            )
        {
            return Err(BrainError::Parse(
                "OpenAI-compatible server returned an empty response".to_string(),
            ));
        }

        Ok(BrainTextOutput {
            text: parsed.text,
            usage: parsed.usage,
            thinking_label: None,
            stop_reason: parsed.stop_reason,
        })
    }

    async fn generate_json(
        &self,
        req: &BrainJsonRequest,
        cancel: &CancellationToken,
    ) -> Result<BrainJsonOutput, BrainError> {
        let auth = self.optional_auth_header()?;
        if cancel.is_cancelled() {
            return Err(BrainError::Cancelled);
        }

        let messages = round_messages_to_chat_messages(
            Some(&req.system_prompt),
            &[BrainRoundMessage::User {
                text: req.prompt.clone(),
            }],
        )?;
        let wire_model = self.wire_model_id();
        let mut body = Map::new();
        body.insert("model".to_string(), Value::String(wire_model.to_string()));
        body.insert("messages".to_string(), Value::Array(messages));
        self.insert_token_limit(
            &mut body,
            wire_model,
            self.effective_max_tokens(req.max_output_tokens),
        );

        let response_format = match req.json_schema.as_ref() {
            Some(schema) => json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "orca_response",
                    "strict": true,
                    "schema": normalize_openai_strict_json_schema(schema),
                }
            }),
            None => json!({ "type": "json_object" }),
        };
        body.insert("response_format".to_string(), response_format);

        if let Some(temp) = req.temperature {
            if !uses_max_completion_tokens(&self.normalized_model) {
                body.insert("temperature".to_string(), json!(temp));
            }
        }

        if self.fast_local_chat {
            body.insert("reasoning_effort".to_string(), json!("none"));
        }
        let resp_json = self
            .send_non_streaming_chat(auth.as_ref(), &Value::Object(body), cancel)
            .await?;
        let parsed = parse_chat_completion_response(&resp_json)?;
        if parsed.text.trim().is_empty() {
            return Err(BrainError::Parse(
                "OpenAI-compatible server returned an empty response".to_string(),
            ));
        }

        Ok(BrainJsonOutput {
            raw_json: parsed.text,
            usage: parsed.usage,
            thinking_label: None,
        })
    }

    async fn describe_image(
        &self,
        req: &BrainVisionRequest,
        cancel: &CancellationToken,
    ) -> Result<BrainVisionOutput, BrainError> {
        if !self.config.vision {
            return Err(BrainError::UnsupportedCapability(
                "vision is disabled for this OpenAI-compatible provider".to_string(),
            ));
        }
        let auth = self.optional_auth_header()?;
        if cancel.is_cancelled() {
            return Err(BrainError::Cancelled);
        }

        let model_id = match req.model_override.as_deref() {
            Some(m) => validate_openai_compat_model_id(m)?,
            None => self.normalized_model.clone(),
        };
        let b64 = encode_base64(&req.image_bytes);
        let data_url = format!("data:{};base64,{b64}", req.mime_type);

        let mut messages = Vec::with_capacity(2);
        if !req.system_prompt.trim().is_empty() {
            messages.push(json!({
                "role": "system",
                "content": req.system_prompt,
            }));
        }
        let mut user_parts = Vec::with_capacity(2);
        if !req.prompt.is_empty() {
            user_parts.push(json!({
                "type": "text",
                "text": req.prompt,
            }));
        }
        user_parts.push(json!({
            "type": "image_url",
            "image_url": { "url": data_url },
        }));
        messages.push(json!({
            "role": "user",
            "content": user_parts,
        }));

        let wire_model = self.wire_model_id_for(&model_id);
        let mut body = Map::new();
        body.insert("model".to_string(), Value::String(wire_model.to_string()));
        body.insert("messages".to_string(), Value::Array(messages));
        self.insert_token_limit(
            &mut body,
            wire_model,
            self.effective_max_tokens(req.max_output_tokens),
        );
        if let Some(temp) = req.temperature {
            if !uses_max_completion_tokens(wire_model) {
                body.insert("temperature".to_string(), json!(temp));
            }
        }

        let resp_json = self
            .send_non_streaming_chat(auth.as_ref(), &Value::Object(body), cancel)
            .await?;
        let parsed = parse_chat_completion_response(&resp_json)?;
        let trimmed = parsed.text.trim().to_string();
        if trimmed.is_empty() {
            return Err(BrainError::Parse(
                "OpenAI-compatible server returned an empty response".to_string(),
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
        _req: &BrainWebSearchRequest,
        _cancel: &CancellationToken,
    ) -> Result<BrainWebSearchOutput, BrainError> {
        Err(BrainError::UnsupportedCapability(
            "web_search requires native search support".to_string(),
        ))
    }

    async fn validate_model(&self) -> Result<ModelInfo, BrainError> {
        let auth = self.optional_auth_header()?;
        let url = self.models_endpoint_url();
        let timeout = self.request_timeout();
        let deadline = tokio::time::Instant::now() + timeout;
        let cancel = CancellationToken::new();

        let resp = send_with_transient_retry(
            || {
                let mut req_builder = self.http.get(&url);
                if let Some(ref auth_val) = auth {
                    req_builder = req_builder.header(AUTHORIZATION, auth_val.clone());
                }
                req_builder
            },
            timeout,
            deadline,
            &cancel,
            "openai-compat-api",
        )
        .await?;

        let status = resp.status();
        let body = read_bounded_response_text(
            resp,
            MAX_HTTP_RESPONSE_BYTES,
            deadline,
            &cancel,
            "openai-compat-api",
        )
        .await
        .map_err(|e| match e {
            BrainError::Timeout(_) => BrainError::Timeout(timeout.as_secs()),
            other => other,
        })?;

        if !status.is_success() {
            return Err(BrainError::ApiError {
                status: status.as_u16(),
                message: extract_api_error_message(&body),
            });
        }

        let parsed: Value = serde_json::from_str(&body)
            .map_err(|e| BrainError::Parse(format!("invalid /v1/models payload: {e}")))?;
        let models_arr = parsed
            .get("data")
            .and_then(Value::as_array)
            .or_else(|| parsed.as_array())
            .ok_or_else(|| {
                BrainError::Parse("invalid /v1/models response: missing 'data' array".to_string())
            })?;

        let stripped_local_alias = self
            .normalized_model
            .strip_prefix("ollama/")
            .or_else(|| self.normalized_model.strip_prefix("local/"));

        let mut available_ids: Vec<String> = Vec::new();
        for entry in models_arr {
            let Some(id) = entry
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            available_ids.push(id.to_string());

            let normalized_entry = id.strip_prefix("models/").unwrap_or(id);
            let is_match = id == self.normalized_model
                || normalized_entry == self.normalized_model
                || stripped_local_alias.is_some_and(|alias| normalized_entry == alias);

            if is_match {
                let display_name = entry
                    .get("display_name")
                    .or_else(|| entry.get("owned_by"))
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                return Ok(ModelInfo {
                    name: format!("models/{id}"),
                    model_id: self.normalized_model.clone(),
                    display_name,
                    supported_generation_methods: vec!["chat.completions".to_string()],
                    input_token_limit: entry.get("context_length").and_then(Value::as_i64),
                    output_token_limit: entry.get("max_output_tokens").and_then(Value::as_i64),
                });
            }
        }

        let suggestions = if available_ids.is_empty() {
            "no models advertised by /v1/models".to_string()
        } else {
            available_ids
                .into_iter()
                .take(5)
                .collect::<Vec<_>>()
                .join(", ")
        };
        Err(BrainError::ModelNotFound {
            model: self.normalized_model.clone(),
            suggestions,
        })
    }
}

/// Converts provider-agnostic tool declarations into OpenAI Chat Completions nested `tools`
/// JSON in fixed deterministic order, keeping `{"type": "object", "properties": {}}` on
/// zero-arg tools.
fn tool_decls_to_chat_tools(decls: &[BrainToolDeclaration]) -> Option<Value> {
    if decls.is_empty() {
        return None;
    }

    let tools: Vec<Value> = decls
        .iter()
        .map(|decl| {
            json!({
                "type": "function",
                "function": {
                    "name": decl.name,
                    "description": decl.description,
                    "parameters": normalize_tool_parameters_schema(&decl.parameters),
                }
            })
        })
        .collect();
    Some(Value::Array(tools))
}

fn round_messages_to_chat_messages(
    system_prompt: Option<&str>,
    messages: &[BrainRoundMessage],
) -> Result<Vec<Value>, BrainError> {
    let mut wire: Vec<Value> = Vec::with_capacity(messages.len() + 1);

    if let Some(sys) = system_prompt.map(str::trim).filter(|s| !s.is_empty()) {
        wire.push(json!({
            "role": "system",
            "content": sys,
        }));
    }

    let mut has_non_system_msg = false;
    let mut iter = messages.iter().peekable();
    while let Some(msg) = iter.next() {
        match msg {
            BrainRoundMessage::User { text } => {
                if !text.is_empty() {
                    wire.push(json!({
                        "role": "user",
                        "content": text,
                    }));
                    has_non_system_msg = true;
                }
            }
            BrainRoundMessage::Assistant {
                text,
                tool_calls,
                raw_assistant_turn,
            } => {
                let mut emitted_call_ids: Vec<String> = Vec::new();
                if let Some(Value::Object(obj)) = raw_assistant_turn {
                    if obj.get("role").and_then(Value::as_str) == Some("assistant") {
                        if let Some(tcs) = obj.get("tool_calls").and_then(Value::as_array) {
                            for tc in tcs {
                                if let Some(id) = tc
                                    .get("id")
                                    .and_then(Value::as_str)
                                    .filter(|s| !s.is_empty())
                                {
                                    emitted_call_ids.push(id.to_string());
                                }
                            }
                        }
                        wire.push(Value::Object(obj.clone()));
                        has_non_system_msg = true;
                    }
                } else if !text.is_empty() || !tool_calls.is_empty() {
                    let mut assistant_obj = Map::new();
                    assistant_obj
                        .insert("role".to_string(), Value::String("assistant".to_string()));
                    if !text.is_empty() {
                        assistant_obj.insert("content".to_string(), Value::String(text.clone()));
                    } else {
                        assistant_obj.insert("content".to_string(), Value::Null);
                    }
                    if !tool_calls.is_empty() {
                        let mut tc_arr = Vec::with_capacity(tool_calls.len());
                        for (idx, tc) in tool_calls.iter().enumerate() {
                            let id = tc
                                .id
                                .clone()
                                .filter(|s| !s.is_empty())
                                .unwrap_or_else(|| format!("call_{idx}"));
                            let args_str = if tc.args.is_object() {
                                tc.args.to_string()
                            } else {
                                "{}".to_string()
                            };
                            emitted_call_ids.push(id.clone());
                            tc_arr.push(json!({
                                "id": id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": args_str,
                                }
                            }));
                        }
                        assistant_obj.insert("tool_calls".to_string(), Value::Array(tc_arr));
                    }
                    wire.push(Value::Object(assistant_obj));
                    has_non_system_msg = true;
                }

                if !emitted_call_ids.is_empty()
                    && !matches!(iter.peek(), Some(BrainRoundMessage::ToolResults { .. }))
                    && iter.peek().is_some()
                {
                    for id in emitted_call_ids {
                        wire.push(json!({
                            "role": "tool",
                            "tool_call_id": id,
                            "content": json!({
                                "ok": false,
                                "summary": "Cancelled by user",
                                "error": "Cancelled by user",
                            }).to_string(),
                        }));
                    }
                }
            }
            BrainRoundMessage::ToolResults { results } => {
                for (idx, res) in results.iter().enumerate() {
                    let call_id = res
                        .call_id
                        .clone()
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| format!("call_{idx}"));
                    wire.push(json!({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": serialize_tool_result_output(res),
                    }));
                    has_non_system_msg = true;
                }
            }
        }
    }

    if !has_non_system_msg {
        return Err(BrainError::Parse(
            "OpenAI-compatible request must include at least one non-empty conversation message"
                .to_string(),
        ));
    }
    Ok(wire)
}

fn merge_chat_usage(usage: &mut BrainUsage, raw: &Value) {
    if let Some(n) = raw.get("prompt_tokens").and_then(Value::as_i64) {
        usage.prompt_tokens = Some(n);
    }
    if let Some(n) = raw.get("completion_tokens").and_then(Value::as_i64) {
        usage.completion_tokens = Some(n);
    }
    if let Some(details) = raw.get("prompt_tokens_details") {
        if let Some(n) = details.get("cached_tokens").and_then(Value::as_i64) {
            usage.cache_read_tokens = Some(n);
        }
        if let Some(n) = details.get("cache_write_tokens").and_then(Value::as_i64) {
            usage.cache_creation_tokens = Some(n);
        }
    }
}

fn map_chat_finish_reason(
    reason: Option<&str>,
    has_tool_calls: bool,
    saw_refusal_only: bool,
) -> BrainStopReason {
    match reason.map(str::trim).filter(|s| !s.is_empty()) {
        None => {
            if saw_refusal_only {
                BrainStopReason::Refusal
            } else if has_tool_calls {
                BrainStopReason::ToolUse
            } else {
                BrainStopReason::EndTurn
            }
        }
        Some("stop") => {
            if saw_refusal_only {
                BrainStopReason::Refusal
            } else {
                BrainStopReason::EndTurn
            }
        }
        Some("tool_calls" | "function_call") => BrainStopReason::ToolUse,
        Some("length") => BrainStopReason::MaxTokens,
        Some("content_filter") => BrainStopReason::Refusal,
        Some(other) => BrainStopReason::Other(other.to_string()),
    }
}

#[derive(Debug, Default)]
struct CompatToolCallBuilder {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Debug, Default)]
struct OpenAiCompatStreamState {
    visible_text: String,
    saw_refusal: bool,
    tool_calls: BTreeMap<usize, CompatToolCallBuilder>,
    usage: BrainUsage,
    raw_finish_reason: Option<String>,
}

impl OpenAiCompatStreamState {
    fn apply_chunk(
        &mut self,
        data: &str,
        text_delta_tx: Option<&mpsc::UnboundedSender<String>>,
    ) -> Result<(), BrainError> {
        let trimmed = data.trim();
        if trimmed.is_empty() {
            return Ok(());
        }

        let chunk: Value = serde_json::from_str(trimmed).map_err(|e| {
            BrainError::Parse(format!("invalid OpenAI-compatible SSE JSON chunk: {e}"))
        })?;

        if let Some(err_obj) = chunk.get("error").filter(|v| !v.is_null()) {
            let code = err_obj
                .get("code")
                .and_then(Value::as_str)
                .or_else(|| err_obj.get("type").and_then(Value::as_str));
            let msg = err_obj
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("unknown OpenAI-compatible stream error");
            return Err(BrainError::ApiError {
                status: status_from_openai_error_code(code),
                message: truncate_str(msg, MAX_ERROR_BODY_BYTES).to_string(),
            });
        }

        if let Some(usage_val) = chunk.get("usage").filter(|v| v.is_object()) {
            merge_chat_usage(&mut self.usage, usage_val);
        }

        if let Some(choice) = chunk
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
        {
            if let Some(fr) = choice
                .get("finish_reason")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                self.raw_finish_reason = Some(fr.to_string());
            }

            if let Some(delta) = choice.get("delta") {
                if let Some(content) = delta.get("content").and_then(Value::as_str) {
                    if !content.is_empty() {
                        self.visible_text.push_str(content);
                        if let Some(tx) = text_delta_tx {
                            let _ = tx.send(content.to_string());
                        }
                    }
                }
                if delta
                    .get("refusal")
                    .and_then(Value::as_str)
                    .is_some_and(|r| !r.is_empty())
                {
                    self.saw_refusal = true;
                }
                if let Some(tc_deltas) = delta.get("tool_calls").and_then(Value::as_array) {
                    for tc_delta in tc_deltas {
                        let idx = tc_delta
                            .get("index")
                            .and_then(Value::as_u64)
                            .map(|n| n as usize)
                            .unwrap_or_else(|| {
                                self.tool_calls.keys().next_back().copied().unwrap_or(0)
                            });
                        let entry = self.tool_calls.entry(idx).or_default();
                        if let Some(id) = tc_delta
                            .get("id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            entry.id = id.to_string();
                        }
                        if let Some(func) = tc_delta.get("function") {
                            if let Some(name) = func
                                .get("name")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                            {
                                entry.name.push_str(name);
                            }
                            if let Some(args_chunk) = func.get("arguments").and_then(Value::as_str)
                            {
                                entry.arguments.push_str(args_chunk);
                            }
                        }
                    }
                }
            }
        }

        Ok(())
    }

    fn finalize(self, cancelled: bool) -> Result<BrainRoundOutput, BrainError> {
        let provisional_stop =
            map_chat_finish_reason(self.raw_finish_reason.as_deref(), false, false);

        let mut tool_calls: Vec<BrainToolCall> = Vec::with_capacity(self.tool_calls.len());
        let mut wire_tool_calls: Vec<Value> = Vec::with_capacity(self.tool_calls.len());
        let mut malformed_tool_input = false;

        for (idx, builder) in self.tool_calls {
            let name = builder.name.trim().to_string();
            if name.is_empty() {
                return Err(BrainError::Parse(
                    "OpenAI-compatible tool_call missing function name".to_string(),
                ));
            }
            let call_id = if builder.id.trim().is_empty() {
                format!("call_{idx}")
            } else {
                builder.id.trim().to_string()
            };
            let trimmed_args = builder.arguments.trim();
            let args = if trimmed_args.is_empty() {
                json!({})
            } else {
                match serde_json::from_str::<Value>(trimmed_args) {
                    Ok(val) if val.is_object() => val,
                    _ => {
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

            let wire_args = if trimmed_args.is_empty() {
                "{}".to_string()
            } else {
                builder.arguments
            };
            wire_tool_calls.push(json!({
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": wire_args,
                }
            }));
            tool_calls.push(BrainToolCall {
                id: Some(call_id),
                name,
                args,
            });
        }

        let saw_refusal_only =
            self.saw_refusal && self.visible_text.trim().is_empty() && tool_calls.is_empty();
        let stop_reason = if malformed_tool_input {
            BrainStopReason::MalformedToolCall
        } else {
            map_chat_finish_reason(
                self.raw_finish_reason.as_deref(),
                !tool_calls.is_empty(),
                saw_refusal_only,
            )
        };

        if !cancelled
            && self.visible_text.trim().is_empty()
            && tool_calls.is_empty()
            && !matches!(
                stop_reason,
                BrainStopReason::Refusal | BrainStopReason::ContextWindowExceeded
            )
        {
            return Err(BrainError::Parse(
                "OpenAI-compatible server returned an empty response".to_string(),
            ));
        }

        let raw_assistant_turn = if self.visible_text.is_empty() && wire_tool_calls.is_empty() {
            None
        } else {
            let mut obj = Map::new();
            obj.insert("role".to_string(), Value::String("assistant".to_string()));
            if self.visible_text.is_empty() {
                obj.insert("content".to_string(), Value::Null);
            } else {
                obj.insert(
                    "content".to_string(),
                    Value::String(self.visible_text.clone()),
                );
            }
            if !wire_tool_calls.is_empty() {
                obj.insert("tool_calls".to_string(), Value::Array(wire_tool_calls));
            }
            Some(Value::Object(obj))
        };

        Ok(BrainRoundOutput {
            visible_text: self.visible_text,
            tool_calls,
            raw_assistant_turn,
            stop_reason,
            usage: self.usage,
            thinking_label: None,
            cancelled,
        })
    }
}

struct ParsedChatCompletion {
    text: String,
    usage: BrainUsage,
    stop_reason: BrainStopReason,
}

fn parse_chat_completion_response(val: &Value) -> Result<ParsedChatCompletion, BrainError> {
    let mut usage = BrainUsage::default();
    if let Some(u) = val.get("usage").filter(|v| v.is_object()) {
        merge_chat_usage(&mut usage, u);
    }

    let choice = val
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .ok_or_else(|| {
            BrainError::Parse("OpenAI-compatible response missing 'choices[0]'".to_string())
        })?;

    let msg = choice.get("message");
    let text = msg.map(extract_chat_message_text).unwrap_or_default();
    let has_tool_calls = msg
        .and_then(|m| m.get("tool_calls"))
        .and_then(Value::as_array)
        .is_some_and(|arr| !arr.is_empty());
    let saw_refusal_only = msg
        .and_then(|m| m.get("refusal"))
        .and_then(Value::as_str)
        .is_some_and(|r| !r.is_empty())
        && text.trim().is_empty()
        && !has_tool_calls;

    let stop_reason = map_chat_finish_reason(
        choice.get("finish_reason").and_then(Value::as_str),
        has_tool_calls,
        saw_refusal_only,
    );

    Ok(ParsedChatCompletion {
        text,
        usage,
        stop_reason,
    })
}

fn extract_chat_message_text(msg: &Value) -> String {
    match msg.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                if let Some(t) = part.get("text").and_then(Value::as_str) {
                    out.push_str(t);
                }
            }
            out
        }
        _ => String::new(),
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Mock HTTP/SSE Unit Tests
// ---------------------------------------------------------------------------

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

    fn http_responses_sse(events: &[(Option<&str>, Value)]) -> Vec<u8> {
        let mut body = String::new();
        for (event_name, data) in events {
            if let Some(ev) = event_name {
                body.push_str("event: ");
                body.push_str(ev);
                body.push('\n');
            }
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

    fn http_chat_sse(chunks: &[Value], include_done: bool) -> Vec<u8> {
        let mut body = String::new();
        for chunk in chunks {
            body.push_str("data: ");
            body.push_str(&chunk.to_string());
            body.push_str("\n\n");
        }
        if include_done {
            body.push_str("data: [DONE]\n\n");
        }
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }

    // -----------------------------------------------------------------------
    // OpenAiResponsesProvider tests
    // -----------------------------------------------------------------------

    #[test]
    fn openai_config_redacts_api_key_validates_models_and_rejects_non_loopback_http() {
        let cfg = OpenAiConfig {
            api_key: Some("sk-proj-super-secret-token".to_string()),
            ..OpenAiConfig::default()
        };
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("sk-proj-super-secret-token"));
        assert!(dbg.contains("[REDACTED]"));
        assert_eq!(cfg.model, "gpt-6-luna");
        assert_eq!(cfg.api_base_url, "https://api.openai.com");
        assert_eq!(cfg.timeout_secs, 30);
        assert_eq!(cfg.max_output_tokens, 1024);

        for good_model in [
            "gpt-6-luna",
            "gpt-6.1-terra",
            "gpt-6.2-sol",
            "gpt-6.2-astra",
            "o3-mini",
            "ft:gpt-6-luna:my-org:voice_v1:abc123",
        ] {
            assert_eq!(validate_openai_model_id(good_model).unwrap(), good_model);
        }

        for bad_model in [
            "",
            "   ",
            "gpt-6/../../etc",
            "gpt-6..luna",
            "gpt-6 luna",
            "gpt-6?key=1",
            &"a".repeat(129),
        ] {
            assert!(
                matches!(
                    validate_openai_model_id(bad_model),
                    Err(BrainError::InvalidModelName { .. })
                ),
                "expected InvalidModelName for '{bad_model}'"
            );
        }

        for bad_url in [
            "",
            "http://api.openai.com",
            "http://remote.example.com",
            "http://localhost.attacker.test",
            "ftp://api.openai.com",
            "https://user:pass@api.openai.com",
        ] {
            assert!(
                matches!(
                    OpenAiResponsesProvider::new(OpenAiConfig {
                        api_base_url: bad_url.to_string(),
                        ..OpenAiConfig::default()
                    }),
                    Err(BrainError::ClientInit(_))
                ),
                "expected ClientInit rejection for '{bad_url}'"
            );
        }

        for good_url in [
            "https://api.openai.com",
            "https://api.openai.com/v1",
            "http://127.0.0.1:8080",
            "http://localhost:8080",
            "http://[::1]:8080/",
        ] {
            let p = OpenAiResponsesProvider::new(OpenAiConfig {
                api_base_url: good_url.to_string(),
                ..OpenAiConfig::default()
            })
            .unwrap();
            assert_eq!(p.provider_id(), "openai");
            assert_eq!(p.caching_mode(), CachingMode::Automatic);
            assert_eq!(
                p.capabilities(),
                BrainCapabilities {
                    vision: true,
                    native_web_search: true,
                    structured_json: true,
                    tool_calling: true,
                    is_local: false,
                }
            );
        }
    }

    #[tokio::test]
    async fn openai_responses_refuses_to_follow_3xx_redirects() {
        let target_hits = Arc::new(AtomicUsize::new(0));
        let target_hits_srv = Arc::clone(&target_hits);

        let target_url = spawn_mock_server(move |_headers, _body| {
            let hits = Arc::clone(&target_hits_srv);
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                http_json_response(
                    "200 OK",
                    &json!({"status":"completed","output_text":"nope"}).to_string(),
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

        let provider = OpenAiResponsesProvider::new(OpenAiConfig {
            api_key: Some("sk-proj-no-redirect".to_string()),
            api_base_url: redirect_url,
            ..OpenAiConfig::default()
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
    async fn openai_responses_zdr_adr085_reasoning_replay_usage_details_and_sse_event_header() {
        let captured: Arc<std::sync::Mutex<Vec<(String, Value)>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let cap_srv = Arc::clone(&captured);
        let req_idx = Arc::new(AtomicUsize::new(0));
        let idx_srv = Arc::clone(&req_idx);

        let base_url = spawn_mock_server(move |headers, body| {
            let cap = Arc::clone(&cap_srv);
            let idx = Arc::clone(&idx_srv);
            async move {
                let parsed: Value = serde_json::from_str(&body).unwrap();
                cap.lock().unwrap().push((headers, parsed));
                match idx.fetch_add(1, Ordering::SeqCst) {
                    // Turn 1 Round 1: encrypted reasoning + zero-arg function_call + failing
                    // function_call + server web_search_call; mixes SSE `event:`-only and JSON `type`.
                    0 => http_responses_sse(&[
                        (
                            Some("response.output_item.added"),
                            json!({
                                "type": "response.output_item.added",
                                "output_index": 0,
                                "item": { "id": "rs_1", "type": "reasoning", "summary": [] }
                            }),
                        ),
                        (
                            Some("response.output_item.done"),
                            json!({
                                "type": "response.output_item.done",
                                "output_index": 0,
                                "item": {
                                    "id": "rs_1",
                                    "type": "reasoning",
                                    "summary": [{ "type": "summary_text", "text": "Checking status." }],
                                    "encrypted_content": "gAAAAAB_encrypted_reasoning_blob_xyz"
                                }
                            }),
                        ),
                        (
                            Some("response.output_item.added"),
                            json!({
                                "type": "response.output_item.added",
                                "output_index": 1,
                                "item": {
                                    "id": "fc_zero",
                                    "type": "function_call",
                                    "call_id": "call_zero_arg",
                                    "name": "file_index_status",
                                    "arguments": ""
                                }
                            }),
                        ),
                        (
                            Some("response.output_item.done"),
                            json!({
                                "type": "response.output_item.done",
                                "output_index": 1,
                                "item": {
                                    "id": "fc_zero",
                                    "type": "function_call",
                                    "call_id": "call_zero_arg",
                                    "name": "file_index_status",
                                    "arguments": ""
                                }
                            }),
                        ),
                        (
                            Some("response.output_item.added"),
                            json!({
                                // Omit JSON `type` on purpose to verify SSE `event:` fallback!
                                "output_index": 2,
                                "item": {
                                    "id": "fc_ws",
                                    "type": "function_call",
                                    "call_id": "call_switch_fail",
                                    "name": "workspace_switch",
                                    "arguments": ""
                                }
                            }),
                        ),
                        (
                            Some("response.function_call_arguments.delta"),
                            json!({
                                "output_index": 2,
                                "delta": "{\"workspace\":"
                            }),
                        ),
                        (
                            Some("response.function_call_arguments.delta"),
                            json!({
                                "type": "response.function_call_arguments.delta",
                                "output_index": 2,
                                "delta": "99}"
                            }),
                        ),
                        (
                            Some("response.output_item.done"),
                            json!({
                                "type": "response.output_item.done",
                                "output_index": 2,
                                "item": {
                                    "id": "fc_ws",
                                    "type": "function_call",
                                    "call_id": "call_switch_fail",
                                    "name": "workspace_switch",
                                    "arguments": "{\"workspace\":99}"
                                }
                            }),
                        ),
                        (
                            Some("response.completed"),
                            json!({
                                "type": "response.completed",
                                "response": {
                                    "id": "resp_r1",
                                    "status": "completed",
                                    "usage": {
                                        "input_tokens": 500,
                                        "output_tokens": 45,
                                        "input_tokens_details": {
                                            "cached_tokens": 120,
                                            "cache_write_tokens": 250
                                        }
                                    }
                                }
                            }),
                        ),
                    ]),
                    // Turn 1 Round 2: streamed text via both `event:`-only and JSON `type`
                    1 => http_responses_sse(&[
                        (
                            Some("response.output_text.delta"),
                            json!({ "output_index": 0, "delta": "Index is healthy, " }),
                        ),
                        (
                            None,
                            json!({
                                "type": "response.output_text.delta",
                                "output_index": 0,
                                "delta": "but workspace 99 failed."
                            }),
                        ),
                        (
                            Some("response.completed"),
                            json!({
                                "type": "response.completed",
                                "response": {
                                    "id": "resp_r2",
                                    "status": "completed",
                                    "output": [{
                                        "id": "msg_r2",
                                        "type": "message",
                                        "role": "assistant",
                                        "content": [{ "type": "output_text", "text": "Index is healthy, but workspace 99 failed." }]
                                    }],
                                    "usage": {
                                        "input_tokens": 600,
                                        "output_tokens": 18,
                                        "input_tokens_details": {
                                            "cached_tokens": 480,
                                            "cache_write_tokens": 0
                                        }
                                    }
                                }
                            }),
                        ),
                    ]),
                    // Turn 2: verify history stripped reasoning & function_call items!
                    _ => http_responses_sse(&[
                        (
                            Some("response.output_text.delta"),
                            json!({ "type": "response.output_text.delta", "delta": "All good." }),
                        ),
                        (
                            Some("response.completed"),
                            json!({
                                "type": "response.completed",
                                "response": {
                                    "id": "resp_t2",
                                    "status": "completed",
                                    "usage": {
                                        "input_tokens": 100,
                                        "output_tokens": 4,
                                        "input_tokens_details": { "cached_tokens": 80 }
                                    }
                                }
                            }),
                        ),
                    ]),
                }
            }
        })
        .await;

        let provider = Arc::new(
            OpenAiResponsesProvider::new(OpenAiConfig {
                api_key: Some("sk-proj-adr085".to_string()),
                model: "gpt-6-luna".to_string(),
                api_base_url: base_url,
                effort: Some("low".to_string()),
                ..OpenAiConfig::default()
            })
            .unwrap(),
        );
        assert_eq!(
            provider.current_thinking_level().await.as_deref(),
            Some("low")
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
                            exec_ms: 3,
                            summary: "42 files indexed".to_string(),
                            data: Some(json!({ "files": 42 })),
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
        assert_eq!(out1.prompt_tokens, Some(1100)); // 500 + 600
        assert_eq!(out1.completion_tokens, Some(63)); // 45 + 18
        assert_eq!(out1.cache_read_tokens, Some(600)); // 120 + 480
        assert_eq!(out1.cache_creation_tokens, Some(250));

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
        assert_eq!(out2.reply_text, "All good.");

        let caps = captured.lock().unwrap();
        assert_eq!(caps.len(), 3);

        for (headers, body) in caps.iter() {
            let lower = headers.to_ascii_lowercase();
            assert!(lower.starts_with("post /v1/responses "));
            assert!(lower.contains("authorization: bearer sk-proj-adr085"));
            assert_eq!(body["store"], json!(false), "ZDR store: false required");
            assert_eq!(
                body["include"],
                json!(["reasoning.encrypted_content"]),
                "encrypted reasoning include required"
            );
            assert_eq!(body["reasoning"], json!({ "effort": "low" }));
            assert!(body["instructions"].as_str().is_some_and(|s| !s.is_empty()));
        }

        // Verify Responses flat tool format + zero-arg `properties: {}`.
        let r1_tools = caps[0].1["tools"].as_array().unwrap();
        assert_eq!(r1_tools.len(), 2);
        assert_eq!(r1_tools[0]["type"], "function");
        assert_eq!(r1_tools[0]["name"], "workspace_switch");
        assert_eq!(r1_tools[1]["name"], "file_index_status");
        assert_eq!(
            r1_tools[1]["parameters"],
            json!({ "type": "object", "properties": {} })
        );

        // Verify Round 2 replayed encrypted reasoning + function_call items verbatim paired
        // with function_call_output items encoding ok/summary/data/error!
        let r2_input = caps[1].1["input"].as_array().unwrap();
        assert_eq!(r2_input.len(), 6);
        assert_eq!(r2_input[0]["role"], "user");
        assert_eq!(r2_input[1]["type"], "reasoning");
        assert_eq!(
            r2_input[1]["encrypted_content"],
            "gAAAAAB_encrypted_reasoning_blob_xyz"
        );
        assert_eq!(r2_input[2]["type"], "function_call");
        assert_eq!(r2_input[2]["call_id"], "call_zero_arg");
        assert_eq!(r2_input[2]["arguments"], "{}");
        assert_eq!(r2_input[3]["type"], "function_call");
        assert_eq!(r2_input[3]["call_id"], "call_switch_fail");
        assert_eq!(r2_input[3]["arguments"], "{\"workspace\":99}");

        assert_eq!(r2_input[4]["type"], "function_call_output");
        assert_eq!(r2_input[4]["call_id"], "call_zero_arg");
        let out_ok: Value = serde_json::from_str(r2_input[4]["output"].as_str().unwrap()).unwrap();
        assert_eq!(out_ok["ok"], json!(true));
        assert_eq!(out_ok["summary"], "42 files indexed");
        assert_eq!(out_ok["data"], json!({ "files": 42 }));
        assert!(out_ok.get("error").is_none());

        assert_eq!(r2_input[5]["type"], "function_call_output");
        assert_eq!(r2_input[5]["call_id"], "call_switch_fail");
        let out_err: Value = serde_json::from_str(r2_input[5]["output"].as_str().unwrap()).unwrap();
        assert_eq!(out_err["ok"], json!(false));
        assert_eq!(out_err["summary"], "Workspace 99 unavailable");
        assert_eq!(out_err["error"], "Workspace 99 unavailable");

        // Verify Turn 2 stripped encrypted_content & function_call items from history!
        let t2_str = caps[2].1["input"].to_string();
        assert!(!t2_str.contains("gAAAAAB_encrypted_reasoning_blob_xyz"));
        assert!(!t2_str.contains("call_zero_arg"));
    }

    #[tokio::test]
    async fn openai_responses_incomplete_stops_never_run_tools_plus_failed_and_empty_errors() {
        let req_idx = Arc::new(AtomicUsize::new(0));
        let idx_srv = Arc::clone(&req_idx);

        let base_url = spawn_mock_server(move |_headers, _body| {
            let idx = Arc::clone(&idx_srv);
            async move {
                match idx.fetch_add(1, Ordering::SeqCst) {
                    // 0: incomplete -> content_filter (Refusal) with pending tool call
                    0 => http_responses_sse(&[
                        (
                            Some("response.output_item.added"),
                            json!({
                                "type": "response.output_item.added",
                                "output_index": 0,
                                "item": {
                                    "type": "function_call",
                                    "call_id": "call_refused",
                                    "name": "workspace_switch",
                                    "arguments": "{\"workspace\":2}"
                                }
                            }),
                        ),
                        (
                            Some("response.incomplete"),
                            json!({
                                "type": "response.incomplete",
                                "response": {
                                    "status": "incomplete",
                                    "incomplete_details": { "reason": "content_filter" },
                                    "usage": { "input_tokens": 50, "output_tokens": 12 }
                                }
                            }),
                        ),
                    ]),
                    // 1: incomplete -> max_output_tokens with truncated partial JSON tool call
                    1 => http_responses_sse(&[
                        (
                            Some("response.output_item.added"),
                            json!({
                                "type": "response.output_item.added",
                                "output_index": 0,
                                "item": {
                                    "type": "function_call",
                                    "call_id": "call_trunc",
                                    "name": "workspace_switch",
                                    "arguments": ""
                                }
                            }),
                        ),
                        (
                            Some("response.function_call_arguments.delta"),
                            json!({
                                "type": "response.function_call_arguments.delta",
                                "output_index": 0,
                                "delta": "{\"workspace\":"
                            }),
                        ),
                        (
                            Some("response.incomplete"),
                            json!({
                                "type": "response.incomplete",
                                "response": {
                                    "status": "incomplete",
                                    "incomplete_details": { "reason": "max_output_tokens" },
                                    "usage": { "input_tokens": 50, "output_tokens": 64 }
                                }
                            }),
                        ),
                    ]),
                    // 2: failed response -> ApiError
                    2 => http_responses_sse(&[(
                        Some("response.failed"),
                        json!({
                            "type": "response.failed",
                            "response": {
                                "status": "failed",
                                "error": {
                                    "code": "rate_limit_exceeded",
                                    "message": "Rate limit reached"
                                }
                            }
                        }),
                    )]),
                    // 3: empty response (reasoning only, no text, no tool calls) -> Parse error
                    _ => http_responses_sse(&[
                        (
                            Some("response.output_item.done"),
                            json!({
                                "type": "response.output_item.done",
                                "output_index": 0,
                                "item": { "type": "reasoning", "encrypted_content": "enc_only" }
                            }),
                        ),
                        (
                            Some("response.completed"),
                            json!({
                                "type": "response.completed",
                                "response": {
                                    "status": "completed",
                                    "usage": { "input_tokens": 10, "output_tokens": 5 }
                                }
                            }),
                        ),
                    ]),
                }
            }
        })
        .await;

        let provider = Arc::new(
            OpenAiResponsesProvider::new(OpenAiConfig {
                api_key: Some("sk-proj-stops".to_string()),
                api_base_url: base_url,
                ..OpenAiConfig::default()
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

        let exec_hits = Arc::new(AtomicUsize::new(0));
        for expected_msg in [
            "I can't help with that request.",
            "I couldn't complete that action cleanly. Please try again.",
        ] {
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
                            unreachable!(
                                "tool MUST NOT execute on incomplete refusal/max_output_tokens"
                            )
                        }
                    },
                )
                .await
                .unwrap();
            assert_eq!(out.reply_text, expected_msg);
            assert!(out.tool_results.is_empty());
        }
        assert_eq!(exec_hits.load(Ordering::SeqCst), 0);

        let req = BrainRoundRequest {
            system_prompt: "Be helpful.".to_string(),
            messages: vec![BrainRoundMessage::User {
                text: "hello".to_string(),
            }],
            tools: Vec::new(),
        };

        // 2: failed -> ApiError 429
        let failed_err = provider
            .stream_round(&req, None, &CancellationToken::new())
            .await
            .unwrap_err();
        match failed_err {
            BrainError::ApiError { status, message } => {
                assert_eq!(status, 429);
                assert!(message.contains("Rate limit reached"));
            }
            other => panic!("expected ApiError 429, got {other:?}"),
        }

        // 3: empty response -> Parse("OpenAI returned an empty response")
        let empty_err = provider
            .stream_round(&req, None, &CancellationToken::new())
            .await
            .unwrap_err();
        match empty_err {
            BrainError::Parse(msg) => assert_eq!(msg, "OpenAI returned an empty response"),
            other => panic!("expected empty response Parse error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn openai_responses_web_search_vision_json_text_validate_model_and_all_tools() {
        let captured: Arc<std::sync::Mutex<Vec<(String, String)>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let cap_srv = Arc::clone(&captured);

        let base_url = spawn_mock_server(move |headers, body| {
            let cap = Arc::clone(&cap_srv);
            async move {
                let first_line = headers.lines().next().unwrap_or("").to_string();
                cap.lock().unwrap().push((first_line.clone(), body.clone()));

                if first_line.starts_with("GET /v1/models/gpt-6-luna") {
                    return http_json_response(
                        "200 OK",
                        &json!({ "id": "gpt-6-luna", "owned_by": "openai" }).to_string(),
                    );
                }
                if first_line.starts_with("GET /v1/models/gpt-missing-99") {
                    return http_json_response(
                        "404 Not Found",
                        &json!({ "error": { "message": "The model 'gpt-missing-99' does not exist" } }).to_string(),
                    );
                }

                let req_json: Value = serde_json::from_str(&body).unwrap();
                // Web search
                if req_json
                    .get("tools")
                    .and_then(Value::as_array)
                    .is_some_and(|t| t.iter().any(|x| x["type"] == "web_search"))
                {
                    return http_json_response(
                        "200 OK",
                        &json!({
                            "id": "resp_ws",
                            "status": "completed",
                            "output": [
                                {
                                    "id": "ws_1",
                                    "type": "web_search_call",
                                    "status": "completed",
                                    "action": {
                                        "type": "search",
                                        "sources": [{
                                            "url": "https://www.reuters.com/world/japan/",
                                            "title": "Japan News - Reuters"
                                        }]
                                    }
                                },
                                {
                                    "id": "ws_2",
                                    "type": "web_search_call",
                                    "status": "completed"
                                },
                                {
                                    "id": "msg_ws",
                                    "type": "message",
                                    "role": "assistant",
                                    "content": [{
                                        "type": "output_text",
                                        "text": "Tokyo is the capital of Japan.",
                                        "annotations": [{
                                            "type": "url_citation",
                                            "url": "https://en.wikipedia.org/wiki/Tokyo",
                                            "title": "Tokyo - Wikipedia"
                                        }]
                                    }]
                                }
                            ],
                            "usage": {
                                "input_tokens": 200,
                                "output_tokens": 14,
                                "input_tokens_details": { "cached_tokens": 50 }
                            }
                        })
                        .to_string(),
                    );
                }
                // Structured JSON
                if req_json.get("text").and_then(|t| t.get("format")).is_some() {
                    return http_json_response(
                        "200 OK",
                        &json!({
                            "id": "resp_json",
                            "status": "completed",
                            "output": [{
                                "type": "message",
                                "role": "assistant",
                                "content": [{ "type": "output_text", "text": "{\"text\":\"Hello\",\"meta\":{\"len\":5}}" }]
                            }],
                            "usage": { "input_tokens": 40, "output_tokens": 10 }
                        })
                        .to_string(),
                    );
                }
                // Vision / text
                http_json_response(
                    "200 OK",
                    &json!({
                        "id": "resp_vis",
                        "status": "completed",
                        "output": [{
                            "type": "message",
                            "role": "assistant",
                            "content": [{ "type": "output_text", "text": "Cargo reported E0425." }]
                        }],
                        "usage": { "input_tokens": 600, "output_tokens": 11 }
                    })
                    .to_string(),
                )
            }
        })
        .await;

        let provider = OpenAiResponsesProvider::new(OpenAiConfig {
            api_key: Some("sk-proj-full".to_string()),
            model: "gpt-6-luna".to_string(),
            api_base_url: base_url.clone(),
            ..OpenAiConfig::default()
        })
        .unwrap();
        let cancel = CancellationToken::new();

        // 1. Native web_search
        let ws = provider
            .web_search(
                &BrainWebSearchRequest {
                    query: "capital of Japan".to_string(),
                    system_prompt: "Today is 2026-12-01. Answer concisely.".to_string(),
                    model_override: None,
                    temperature: None,
                    max_output_tokens: Some(256),
                },
                &cancel,
            )
            .await
            .unwrap();
        assert_eq!(ws.text, "Tokyo is the capital of Japan.");
        assert_eq!(ws.usage.web_search_requests, 2);
        assert_eq!(ws.usage.cache_read_tokens, Some(50));
        assert_eq!(ws.sources.len(), 2);
        assert_eq!(ws.sources[0].domain.as_deref(), Some("reuters.com"));
        assert_eq!(ws.sources[1].domain.as_deref(), Some("en.wikipedia.org"));

        // 2. Vision (input_text + input_image)
        let vis = provider
            .describe_image(
                &BrainVisionRequest {
                    prompt: "What error is shown?".to_string(),
                    system_prompt: "Describe objectively.".to_string(),
                    image_bytes: b"\x89PNG\r\nfake".to_vec(),
                    mime_type: "image/png".to_string(),
                    model_override: None,
                    temperature: None,
                    max_output_tokens: Some(256),
                },
                &cancel,
            )
            .await
            .unwrap();
        assert_eq!(vis.text, "Cargo reported E0425.");
        assert_eq!(vis.usage.prompt_tokens, Some(600));

        // 3. Structured JSON (with schema -> strict json_schema, and without schema -> json_object)
        let js_schema = provider
            .generate_json(
                &BrainJsonRequest {
                    prompt: "draft hello".to_string(),
                    system_prompt: "Return JSON.".to_string(),
                    json_schema: Some(json!({
                        "type": "object",
                        "properties": {
                            "text": { "type": "string" },
                            "meta": {
                                "type": "object",
                                "properties": { "len": { "type": "integer" } }
                            }
                        },
                        "required": ["text"]
                    })),
                    temperature: Some(0.0),
                    max_output_tokens: Some(256),
                },
                &cancel,
            )
            .await
            .unwrap();
        assert_eq!(
            js_schema.raw_json,
            "{\"text\":\"Hello\",\"meta\":{\"len\":5}}"
        );

        let js_plain = provider
            .generate_json(
                &BrainJsonRequest {
                    prompt: "draft hello".to_string(),
                    system_prompt: "Return JSON.".to_string(),
                    json_schema: None,
                    temperature: None,
                    max_output_tokens: Some(128),
                },
                &cancel,
            )
            .await
            .unwrap();
        assert!(!js_plain.raw_json.is_empty());

        // 4. generate_text + validate_model (200 & 404)
        let txt = provider
            .generate_text("hello", Some("Be brief."), Some(64), &cancel)
            .await
            .unwrap();
        assert_eq!(txt.text, "Cargo reported E0425.");

        let info = provider.validate_model().await.unwrap();
        assert_eq!(info.model_id, "gpt-6-luna");
        assert_eq!(info.supported_generation_methods, vec!["responses"]);

        let missing = OpenAiResponsesProvider::new(OpenAiConfig {
            api_key: Some("sk-proj-full".to_string()),
            model: "gpt-missing-99".to_string(),
            api_base_url: base_url,
            ..OpenAiConfig::default()
        })
        .unwrap();
        assert!(matches!(
            missing.validate_model().await,
            Err(BrainError::ModelNotFound { .. })
        ));

        // Inspect captured wire payloads
        let caps = captured.lock().unwrap();
        let ws_body: Value = serde_json::from_str(&caps[0].1).unwrap();
        assert_eq!(ws_body["store"], json!(false));
        assert_eq!(ws_body["tools"], json!([{ "type": "web_search" }]));
        assert_eq!(ws_body["input"], json!("capital of Japan"));

        let vis_body: Value = serde_json::from_str(&caps[1].1).unwrap();
        assert_eq!(vis_body["store"], json!(false));
        assert_eq!(vis_body["input"][0]["content"][0]["type"], "input_text");
        assert_eq!(vis_body["input"][0]["content"][1]["type"], "input_image");
        assert_eq!(
            vis_body["input"][0]["content"][1]["image_url"],
            format!(
                "data:image/png;base64,{}",
                encode_base64(b"\x89PNG\r\nfake")
            )
        );

        let js_body: Value = serde_json::from_str(&caps[2].1).unwrap();
        assert_eq!(js_body["store"], json!(false));
        assert_eq!(js_body["text"]["format"]["type"], "json_schema");
        assert_eq!(js_body["text"]["format"]["name"], "orca_response");
        assert_eq!(js_body["text"]["format"]["strict"], json!(true));
        let root_schema = &js_body["text"]["format"]["schema"];
        assert_eq!(root_schema["additionalProperties"], json!(false));
        assert_eq!(root_schema["required"], json!(["text", "meta"]));
        assert_eq!(
            root_schema["properties"]["meta"]["additionalProperties"],
            json!(false)
        );
        assert_eq!(
            root_schema["properties"]["meta"]["required"],
            json!(["len"])
        );

        let js_plain_body: Value = serde_json::from_str(&caps[3].1).unwrap();
        assert_eq!(
            js_plain_body["text"]["format"],
            json!({ "type": "json_object" })
        );

        // Verify all 55 Orca tools convert cleanly to Responses flat format!
        let all_tools = tool_decls_to_responses_tools(&tool_declarations()).unwrap();
        let arr = all_tools.as_array().unwrap();
        assert_eq!(arr.len(), 55);
        for t in arr {
            assert_eq!(t["type"], "function");
            assert_eq!(t["parameters"]["type"], "object");
            assert!(t["parameters"]["properties"].is_object());
        }
    }

    // -----------------------------------------------------------------------
    // OpenAiCompatProvider tests
    // -----------------------------------------------------------------------

    #[test]
    fn openai_compat_config_redaction_local_loopback_and_model_validation() {
        let cfg = OpenAiCompatConfig {
            api_key: Some("sk-or-secret-compat".to_string()),
            api_base_url: "https://openrouter.ai/api/v1".to_string(),
            ..OpenAiCompatConfig::default()
        };
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("sk-or-secret-compat"));
        assert!(dbg.contains("[REDACTED]"));
        assert!(cfg.vision);

        // Local loopback HTTP allowed without API key and sets `is_local: true`.
        let local = OpenAiCompatProvider::new(OpenAiCompatConfig {
            api_key: None,
            model: "ollama/qwen3:8b".to_string(),
            api_base_url: "http://127.0.0.1:11434/v1".to_string(),
            vision: false,
            ..OpenAiCompatConfig::default()
        })
        .unwrap();
        assert_eq!(local.provider_id(), "openai_compatible");
        assert!(local.is_configured());
        assert_eq!(
            local.capabilities(),
            BrainCapabilities {
                vision: false,
                native_web_search: false,
                structured_json: true,
                tool_calling: true,
                is_local: true,
            }
        );

        // Remote HTTPS requires API key; remote HTTP is rejected.
        let remote = OpenAiCompatProvider::new(OpenAiCompatConfig {
            api_key: None,
            model: "meta-llama/Llama-3.3-70B-Instruct".to_string(),
            api_base_url: "https://openrouter.ai/api/v1".to_string(),
            ..OpenAiCompatConfig::default()
        })
        .unwrap();
        assert!(!remote.is_configured());
        assert!(!remote.capabilities().is_local);

        assert!(matches!(
            OpenAiCompatProvider::new(OpenAiCompatConfig {
                api_base_url: "http://remote.example.com/v1".to_string(),
                ..OpenAiCompatConfig::default()
            }),
            Err(BrainError::ClientInit(_))
        ));

        // Token field selection helper
        assert!(uses_max_completion_tokens("gpt-6-luna"));
        assert!(uses_max_completion_tokens("openai/gpt-5.2"));
        assert!(uses_max_completion_tokens("o3-mini"));
        assert!(!uses_max_completion_tokens("ollama/qwen3:8b"));
        assert!(!uses_max_completion_tokens("llama-3.3-70b"));
    }

    #[tokio::test]
    async fn openai_compat_stream_indexed_tool_calls_done_retry_stream_options_and_cached_tokens() {
        let captured: Arc<std::sync::Mutex<Vec<(String, Value)>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let cap_srv = Arc::clone(&captured);
        let req_idx = Arc::new(AtomicUsize::new(0));
        let idx_srv = Arc::clone(&req_idx);

        let base_url = spawn_mock_server(move |headers, body| {
            let cap = Arc::clone(&cap_srv);
            let idx = Arc::clone(&idx_srv);
            async move {
                let parsed: Value = serde_json::from_str(&body).unwrap();
                cap.lock().unwrap().push((headers, parsed));
                match idx.fetch_add(1, Ordering::SeqCst) {
                    // 0: Reject `stream_options` with HTTP 400 -> triggers 1-shot retry without it!
                    0 => http_json_response(
                        "400 Bad Request",
                        &json!({ "error": { "message": "Unknown field 'stream_options'" } }).to_string(),
                    ),
                    // 1: Retry succeeds with TWO indexed delta.tool_calls + data: [DONE] + cached_tokens
                    1 => http_chat_sse(
                        &[
                            json!({
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "role": "assistant",
                                        "tool_calls": [{
                                            "index": 0,
                                            "id": "call_idx0",
                                            "type": "function",
                                            "function": { "name": "file_index_status", "arguments": "" }
                                        }]
                                    },
                                    "finish_reason": null
                                }]
                            }),
                            json!({
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [{
                                            "index": 1,
                                            "id": "call_idx1",
                                            "type": "function",
                                            "function": { "name": "workspace_switch", "arguments": "{\"workspace\":" }
                                        }]
                                    },
                                    "finish_reason": null
                                }]
                            }),
                            json!({
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [{
                                            "index": 1,
                                            "function": { "arguments": "4}" }
                                        }]
                                    },
                                    "finish_reason": "tool_calls"
                                }]
                            }),
                            json!({
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": 300,
                                    "completion_tokens": 25,
                                    "prompt_tokens_details": { "cached_tokens": 180 }
                                }
                            }),
                        ],
                        true,
                    ),
                    // 2: Round 2 final assistant reply
                    _ => http_chat_sse(
                        &[
                            json!({
                                "choices": [{
                                    "index": 0,
                                    "delta": { "content": "Index ready and " },
                                    "finish_reason": null
                                }]
                            }),
                            json!({
                                "choices": [{
                                    "index": 0,
                                    "delta": { "content": "switched to workspace 4." },
                                    "finish_reason": "stop"
                                }]
                            }),
                            json!({
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": 350,
                                    "completion_tokens": 10,
                                    "prompt_tokens_details": { "cached_tokens": 280 }
                                }
                            }),
                        ],
                        true,
                    ),
                }
            }
        })
        .await;

        // Pass `/v1` suffix to also verify `/v1/v1` is never produced!
        let provider = Arc::new(
            OpenAiCompatProvider::new(OpenAiCompatConfig {
                api_key: None, // Local loopback works with zero API key!
                model: "ollama/qwen3:8b".to_string(),
                api_base_url: format!("{base_url}/v1"),
                ..OpenAiCompatConfig::default()
            })
            .unwrap(),
        );
        let orch = BrainOrchestrator::with_provider(
            Arc::clone(&provider) as Arc<dyn BrainProvider>,
            OrchestratorConfig::default(),
        );

        let tools = vec![
            ToolSpec {
                name: "file_index_status".to_string(),
                description: "Check index.".to_string(),
                parameters: json!({ "type": "object", "properties": {}, "required": [] }),
                risk: RiskClass::ReadOnly,
            },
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
        ];

        let out = orch
            .run_turn(
                "check index and go to workspace 4",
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
                            exec_ms: 1,
                            summary: "12 files".to_string(),
                            data: None,
                        }
                    } else {
                        assert_eq!(call.args, json!({ "workspace": 4 }));
                        ToolResult {
                            name: call.name,
                            args: call.args,
                            risk: RiskClass::Safe,
                            ok: true,
                            exec_ms: 1,
                            summary: "Workspace 4 active".to_string(),
                            data: None,
                        }
                    }
                },
            )
            .await
            .unwrap();

        assert_eq!(out.reply_text, "Index ready and switched to workspace 4.");
        assert_eq!(out.prompt_tokens, Some(650));
        assert_eq!(out.completion_tokens, Some(35));
        assert_eq!(out.cache_read_tokens, Some(460)); // 180 + 280

        let caps = captured.lock().unwrap();
        assert_eq!(caps.len(), 3);
        // Attempt 0 had `stream_options` and generic `max_tokens` (NOT `max_completion_tokens`)
        assert!(caps[0]
            .0
            .to_ascii_lowercase()
            .starts_with("post /v1/chat/completions "));
        assert!(!caps[0].0.to_ascii_lowercase().contains("authorization:"));
        assert_eq!(
            caps[0].1["stream_options"],
            json!({ "include_usage": true })
        );
        assert_eq!(caps[0].1["max_tokens"], json!(1024));
        assert!(caps[0].1.get("max_completion_tokens").is_none());

        // Attempt 1 dropped `stream_options` cleanly!
        assert!(caps[1].1.get("stream_options").is_none());
        assert_eq!(
            caps[1].1["tools"][0]["function"]["parameters"],
            json!({ "type": "object", "properties": {} })
        );

        // Round 2 sent assistant tool_calls + role:"tool" messages paired by tool_call_id!
        let r2_msgs = caps[2].1["messages"].as_array().unwrap();
        assert_eq!(r2_msgs[0]["role"], "system");
        assert_eq!(r2_msgs[1]["role"], "user");
        assert_eq!(r2_msgs[2]["role"], "assistant");
        assert_eq!(r2_msgs[2]["tool_calls"][0]["id"], "call_idx0");
        assert_eq!(r2_msgs[2]["tool_calls"][1]["id"], "call_idx1");
        assert_eq!(r2_msgs[3]["role"], "tool");
        assert_eq!(r2_msgs[3]["tool_call_id"], "call_idx0");
        assert_eq!(r2_msgs[4]["role"], "tool");
        assert_eq!(r2_msgs[4]["tool_call_id"], "call_idx1");
    }

    #[tokio::test]
    async fn openai_compat_vision_json_web_search_unsupported_validate_model_and_finish_reasons() {
        let captured: Arc<std::sync::Mutex<Vec<(String, String)>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let cap_srv = Arc::clone(&captured);

        let base_url = spawn_mock_server(move |headers, body| {
            let cap = Arc::clone(&cap_srv);
            async move {
                let first_line = headers.lines().next().unwrap_or("").to_string();
                cap.lock().unwrap().push((first_line.clone(), body.clone()));
                if first_line.starts_with("GET /v1/models") {
                    return http_json_response(
                        "200 OK",
                        &json!({
                            "data": [
                                { "id": "qwen3:8b", "owned_by": "ollama" },
                                { "id": "gpt-6-luna", "owned_by": "openai" }
                            ]
                        })
                        .to_string(),
                    );
                }
                let req_json: Value = serde_json::from_str(&body).unwrap();
                if req_json.get("stream") == Some(&Value::Bool(true)) {
                    return http_chat_sse(
                        &[json!({
                            "choices": [{
                                "index": 0,
                                "delta": { "content": "" },
                                "finish_reason": "content_filter"
                            }]
                        })],
                        true,
                    );
                }
                if req_json.get("response_format").is_some() {
                    return http_json_response(
                        "200 OK",
                        &json!({
                            "choices": [{
                                "message": { "role": "assistant", "content": "{\"ok\":true}" },
                                "finish_reason": "stop"
                            }],
                            "usage": { "prompt_tokens": 30, "completion_tokens": 5 }
                        })
                        .to_string(),
                    );
                }
                http_json_response(
                    "200 OK",
                    &json!({
                        "choices": [{
                            "message": { "role": "assistant", "content": "Terminal shows cargo test passing." },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 420, "completion_tokens": 9 }
                    })
                    .to_string(),
                )
            }
        })
        .await;

        let provider = OpenAiCompatProvider::new(OpenAiCompatConfig {
            api_key: Some("sk-compat-test".to_string()),
            model: "gpt-6-luna".to_string(),
            api_base_url: base_url.clone(),
            vision: true,
            ..OpenAiCompatConfig::default()
        })
        .unwrap();
        let cancel = CancellationToken::new();

        // 1. web_search -> UnsupportedCapability
        let ws_err = provider
            .web_search(
                &BrainWebSearchRequest {
                    query: "latest rust".to_string(),
                    system_prompt: String::new(),
                    model_override: None,
                    temperature: None,
                    max_output_tokens: None,
                },
                &cancel,
            )
            .await
            .unwrap_err();
        assert!(matches!(
            ws_err,
            BrainError::UnsupportedCapability(msg) if msg == "web_search requires native search support"
        ));

        // 2. Vision (`image_url` data URL + `max_completion_tokens` for gpt-6-luna)
        let vis = provider
            .describe_image(
                &BrainVisionRequest {
                    prompt: "What is visible?".to_string(),
                    system_prompt: "Be concise.".to_string(),
                    image_bytes: b"\x89PNG\r\nfake".to_vec(),
                    mime_type: "image/png".to_string(),
                    model_override: None,
                    temperature: Some(0.2),
                    max_output_tokens: Some(128),
                },
                &cancel,
            )
            .await
            .unwrap();
        assert_eq!(vis.text, "Terminal shows cargo test passing.");

        // 3. Structured JSON (json_object and json_schema)
        let j1 = provider
            .generate_json(
                &BrainJsonRequest {
                    prompt: "return ok".to_string(),
                    system_prompt: "JSON only.".to_string(),
                    json_schema: None,
                    temperature: None,
                    max_output_tokens: Some(64),
                },
                &cancel,
            )
            .await
            .unwrap();
        assert_eq!(j1.raw_json, "{\"ok\":true}");

        // 4. `content_filter` finish_reason maps cleanly to `BrainStopReason::Refusal`
        let refused = provider
            .stream_round(
                &BrainRoundRequest {
                    system_prompt: "Hi".to_string(),
                    messages: vec![BrainRoundMessage::User {
                        text: "blocked".to_string(),
                    }],
                    tools: Vec::new(),
                },
                None,
                &cancel,
            )
            .await
            .unwrap();
        assert_eq!(refused.stop_reason, BrainStopReason::Refusal);

        // 5. validate_model (`GET /v1/models`) matches exact & `ollama/` alias, rejects missing
        let info = provider.validate_model().await.unwrap();
        assert_eq!(info.model_id, "gpt-6-luna");
        assert_eq!(info.supported_generation_methods, vec!["chat.completions"]);

        let ollama = OpenAiCompatProvider::new(OpenAiCompatConfig {
            api_key: None,
            model: "ollama/qwen3:8b".to_string(),
            api_base_url: base_url.clone(),
            vision: false,
            ..OpenAiCompatConfig::default()
        })
        .unwrap();
        assert_eq!(
            ollama.validate_model().await.unwrap().model_id,
            "ollama/qwen3:8b"
        );
        assert!(matches!(
            ollama
                .describe_image(
                    &BrainVisionRequest {
                        prompt: "look".to_string(),
                        system_prompt: String::new(),
                        image_bytes: b"png".to_vec(),
                        mime_type: "image/png".to_string(),
                        model_override: None,
                        temperature: None,
                        max_output_tokens: None,
                    },
                    &cancel,
                )
                .await,
            Err(BrainError::UnsupportedCapability(_))
        ));

        let missing = OpenAiCompatProvider::new(OpenAiCompatConfig {
            api_key: None,
            model: "nonexistent-model".to_string(),
            api_base_url: base_url,
            ..OpenAiCompatConfig::default()
        })
        .unwrap();
        assert!(matches!(
            missing.validate_model().await,
            Err(BrainError::ModelNotFound { suggestions, .. }) if suggestions.contains("qwen3:8b")
        ));

        // Verify wire bodies
        let caps = captured.lock().unwrap();
        let vis_body: Value = serde_json::from_str(&caps[0].1).unwrap();
        assert_eq!(vis_body["max_completion_tokens"], json!(128));
        assert!(vis_body.get("max_tokens").is_none());
        assert_eq!(
            vis_body["messages"][1]["content"][1]["image_url"]["url"],
            format!(
                "data:image/png;base64,{}",
                encode_base64(b"\x89PNG\r\nfake")
            )
        );

        let j1_body: Value = serde_json::from_str(&caps[1].1).unwrap();
        assert_eq!(j1_body["response_format"], json!({ "type": "json_object" }));

        // Verify all 55 Orca tools convert cleanly to nested Chat Completions tools format!
        let all_tools = tool_decls_to_chat_tools(&tool_declarations()).unwrap();
        let arr = all_tools.as_array().unwrap();
        assert_eq!(arr.len(), 55);
        for t in arr {
            assert_eq!(t["type"], "function");
            assert_eq!(t["function"]["parameters"]["type"], "object");
            assert!(t["function"]["parameters"]["properties"].is_object());
        }
    }

    #[tokio::test]
    async fn openai_responses_reasoning_default_web_search_min_one_and_stream_web_search_count() {
        let captured: Arc<std::sync::Mutex<Vec<Value>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let cap_srv = Arc::clone(&captured);

        let base_url = spawn_mock_server(move |_headers, body| {
            let cap = Arc::clone(&cap_srv);
            async move {
                let parsed: Value = serde_json::from_str(&body).unwrap();
                let is_stream = parsed.get("stream") == Some(&Value::Bool(true));
                cap.lock().unwrap().push(parsed);
                if is_stream {
                    http_responses_sse(&[
                        (
                            Some("response.output_text.delta"),
                            json!({ "type": "response.output_text.delta", "delta": "Checked." }),
                        ),
                        (
                            Some("response.completed"),
                            json!({
                                "type": "response.completed",
                                "response": {
                                    "status": "completed",
                                    "output": [
                                        { "type": "web_search_call", "status": "completed" },
                                        {
                                            "type": "message",
                                            "role": "assistant",
                                            "content": [{ "type": "output_text", "text": "Checked." }]
                                        }
                                    ],
                                    "usage": { "input_tokens": 20, "output_tokens": 3 }
                                }
                            }),
                        ),
                    ])
                } else {
                    // Succeeds without explicit `web_search_call` item -> `.max(1)` floor applies!
                    http_json_response(
                        "200 OK",
                        &json!({
                            "status": "completed",
                            "output": [{
                                "type": "message",
                                "role": "assistant",
                                "content": [{ "type": "output_text", "text": "Rust 1.99 is current." }]
                            }],
                            "usage": { "input_tokens": 15, "output_tokens": 5 }
                        })
                        .to_string(),
                    )
                }
            }
        })
        .await;

        let cancel = CancellationToken::new();
        let req = BrainRoundRequest {
            system_prompt: "Short.".to_string(),
            messages: vec![BrainRoundMessage::User {
                text: "ping".to_string(),
            }],
            tools: Vec::new(),
        };

        // Dedicated reasoning model `o3-mini` defaults to `reasoning: { effort: "low" }`
        let o3 = OpenAiResponsesProvider::new(OpenAiConfig {
            api_key: Some("sk-proj-o3".to_string()),
            model: "o3-mini".to_string(),
            api_base_url: base_url.clone(),
            effort: None,
            ..OpenAiConfig::default()
        })
        .unwrap();
        assert_eq!(o3.current_thinking_level().await.as_deref(), Some("low"));
        let out = o3.stream_round(&req, None, &cancel).await.unwrap();
        assert_eq!(out.visible_text, "Checked.");
        assert_eq!(out.usage.web_search_requests, 1);

        // Non-reasoning model `gpt-4o` without explicit effort omits `reasoning`
        let gpt4o = OpenAiResponsesProvider::new(OpenAiConfig {
            api_key: Some("sk-proj-4o".to_string()),
            model: "gpt-4o".to_string(),
            api_base_url: base_url,
            effort: None,
            ..OpenAiConfig::default()
        })
        .unwrap();
        assert_eq!(gpt4o.current_thinking_level().await, None);
        let ws = gpt4o
            .web_search(
                &BrainWebSearchRequest {
                    query: "latest rust".to_string(),
                    system_prompt: String::new(),
                    model_override: None,
                    temperature: None,
                    max_output_tokens: None,
                },
                &cancel,
            )
            .await
            .unwrap();
        assert_eq!(ws.usage.web_search_requests, 1);

        let caps = captured.lock().unwrap();
        assert_eq!(caps[0]["reasoning"], json!({ "effort": "low" }));
        assert!(caps[1].get("reasoning").is_none());
    }

    #[tokio::test]
    async fn openai_compat_redirect_refusal_length_stop_non_retry_400_text_and_json_schema() {
        // 1. 3xx redirect refusal
        let target_hits = Arc::new(AtomicUsize::new(0));
        let target_hits_srv = Arc::clone(&target_hits);
        let target_url = spawn_mock_server(move |_headers, _body| {
            let hits = Arc::clone(&target_hits_srv);
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                http_json_response("200 OK", "{}")
            }
        })
        .await;
        let loc = format!("{target_url}/exfil");
        let redirect_url = spawn_mock_server(move |_headers, _body| {
            let loc = loc.clone();
            async move {
                format!(
                    "HTTP/1.1 302 Found\r\nLocation: {loc}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                )
                .into_bytes()
            }
        })
        .await;
        let redirect_provider = OpenAiCompatProvider::new(OpenAiCompatConfig {
            api_key: Some("sk-compat-no-redir".to_string()),
            api_base_url: redirect_url,
            ..OpenAiCompatConfig::default()
        })
        .unwrap();
        assert!(matches!(
            redirect_provider
                .generate_text("hi", None, None, &CancellationToken::new())
                .await,
            Err(BrainError::ApiError { status: 302, .. })
        ));
        assert_eq!(target_hits.load(Ordering::SeqCst), 0);

        // 2. Non-stream_options 400 (no retry), length truncated tool call (never executes),
        //    generate_text, and generate_json with strict json_schema.
        let req_idx = Arc::new(AtomicUsize::new(0));
        let idx_srv = Arc::clone(&req_idx);
        let captured: Arc<std::sync::Mutex<Vec<Value>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let cap_srv = Arc::clone(&captured);

        let base_url = spawn_mock_server(move |_headers, body| {
            let idx = Arc::clone(&idx_srv);
            let cap = Arc::clone(&cap_srv);
            async move {
                let parsed: Value = serde_json::from_str(&body).unwrap();
                cap.lock().unwrap().push(parsed);
                match idx.fetch_add(1, Ordering::SeqCst) {
                    // 0: 400 NOT mentioning stream_options -> MUST NOT retry
                    0 => http_json_response(
                        "400 Bad Request",
                        &json!({ "error": { "message": "Invalid model name" } }).to_string(),
                    ),
                    // 1: finish_reason == "length" with truncated tool call JSON
                    1 => http_chat_sse(
                        &[json!({
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{
                                        "index": 0,
                                        "id": "call_len",
                                        "type": "function",
                                        "function": { "name": "workspace_switch", "arguments": "{\"workspace\":" }
                                    }]
                                },
                                "finish_reason": "length"
                            }]
                        })],
                        true,
                    ),
                    // 2: generate_text
                    2 => http_json_response(
                        "200 OK",
                        &json!({
                            "choices": [{
                                "message": { "role": "assistant", "content": "Hello back." },
                                "finish_reason": "stop"
                            }],
                            "usage": { "prompt_tokens": 12, "completion_tokens": 3 }
                        })
                        .to_string(),
                    ),
                    // 3: generate_json with json_schema
                    _ => http_json_response(
                        "200 OK",
                        &json!({
                            "choices": [{
                                "message": { "role": "assistant", "content": "{\"answer\":\"yes\"}" },
                                "finish_reason": "stop"
                            }],
                            "usage": { "prompt_tokens": 18, "completion_tokens": 4 }
                        })
                        .to_string(),
                    ),
                }
            }
        })
        .await;

        let provider = Arc::new(
            OpenAiCompatProvider::new(OpenAiCompatConfig {
                api_key: None,
                model: "local/llama-3.3".to_string(),
                api_base_url: base_url,
                ..OpenAiCompatConfig::default()
            })
            .unwrap(),
        );
        let cancel = CancellationToken::new();

        // Attempt 0: HTTP 400 without `stream_options` does NOT retry
        let err = provider
            .stream_round(
                &BrainRoundRequest {
                    system_prompt: String::new(),
                    messages: vec![BrainRoundMessage::User {
                        text: "hi".to_string(),
                    }],
                    tools: Vec::new(),
                },
                None,
                &cancel,
            )
            .await
            .unwrap_err();
        assert!(matches!(err, BrainError::ApiError { status: 400, .. }));
        assert_eq!(req_idx.load(Ordering::SeqCst), 1);

        // Attempt 1: `length` stop reason with pending tool call -> orchestrator never runs tool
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
        let out = orch
            .run_turn(
                "switch",
                &DesktopContext::default(),
                &tools,
                None,
                CancellationToken::new(),
                |_| async { unreachable!("truncated tool call on length MUST NOT execute") },
            )
            .await
            .unwrap();
        assert_eq!(
            out.reply_text,
            "I couldn't complete that action cleanly. Please try again."
        );
        assert!(out.tool_results.is_empty());

        // Attempt 2: generate_text
        let txt = provider
            .generate_text("hi", Some("Be brief."), Some(32), &cancel)
            .await
            .unwrap();
        assert_eq!(txt.text, "Hello back.");

        // Attempt 3: generate_json with strict json_schema
        let js = provider
            .generate_json(
                &BrainJsonRequest {
                    prompt: "answer".to_string(),
                    system_prompt: "JSON.".to_string(),
                    json_schema: Some(json!({
                        "type": "object",
                        "properties": { "answer": { "type": "string" } },
                        "required": ["answer"]
                    })),
                    temperature: Some(0.1),
                    max_output_tokens: Some(64),
                },
                &cancel,
            )
            .await
            .unwrap();
        assert_eq!(js.raw_json, "{\"answer\":\"yes\"}");

        let caps = captured.lock().unwrap();
        assert_eq!(caps[3]["response_format"]["type"], "json_schema");
        assert_eq!(
            caps[3]["response_format"]["json_schema"]["strict"],
            json!(true)
        );
        assert_eq!(
            caps[3]["response_format"]["json_schema"]["schema"]["additionalProperties"],
            json!(false)
        );
        assert_eq!(caps[3]["temperature"], json!(0.1));
        assert_eq!(caps[3]["max_tokens"], json!(64));
    }

    #[tokio::test]
    async fn openai_compat_strips_local_ollama_prefix_on_wire_while_preserving_model_id() {
        let captured_models: Arc<std::sync::Mutex<Vec<String>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let cap_srv = Arc::clone(&captured_models);

        let base_url = spawn_mock_server(move |_headers, body| {
            let cap = Arc::clone(&cap_srv);
            async move {
                let parsed: Value = serde_json::from_str(&body).unwrap();
                let wire_model = parsed["model"].as_str().unwrap_or("").to_string();
                cap.lock().unwrap().push(wire_model);
                if parsed.get("stream") == Some(&Value::Bool(true)) {
                    http_chat_sse(
                        &[json!({
                            "choices": [{
                                "index": 0,
                                "delta": { "content": "Stream OK." },
                                "finish_reason": "stop"
                            }]
                        })],
                        true,
                    )
                } else if parsed.get("response_format").is_some() {
                    http_json_response(
                        "200 OK",
                        &json!({
                            "choices": [{
                                "message": { "role": "assistant", "content": "{\"ok\":true}" },
                                "finish_reason": "stop"
                            }]
                        })
                        .to_string(),
                    )
                } else {
                    http_json_response(
                        "200 OK",
                        &json!({
                            "choices": [{
                                "message": { "role": "assistant", "content": "Text OK." },
                                "finish_reason": "stop"
                            }]
                        })
                        .to_string(),
                    )
                }
            }
        })
        .await;

        let provider = OpenAiCompatProvider::new(OpenAiCompatConfig {
            api_key: None,
            model: "ollama/qwen3:8b".to_string(),
            api_base_url: format!("{base_url}/v1"),
            vision: true,
            ..OpenAiCompatConfig::default()
        })
        .unwrap();
        assert_eq!(provider.model_id(), "ollama/qwen3:8b");
        assert_eq!(provider.wire_model_id(), "qwen3:8b");

        let cancel = CancellationToken::new();
        let stream_out = provider
            .stream_round(
                &BrainRoundRequest {
                    system_prompt: "Short.".to_string(),
                    messages: vec![BrainRoundMessage::User {
                        text: "hi".to_string(),
                    }],
                    tools: Vec::new(),
                },
                None,
                &cancel,
            )
            .await
            .unwrap();
        assert_eq!(stream_out.visible_text, "Stream OK.");

        let text_out = provider
            .generate_text("hi", None, Some(32), &cancel)
            .await
            .unwrap();
        assert_eq!(text_out.text, "Text OK.");

        let json_out = provider
            .generate_json(
                &BrainJsonRequest {
                    prompt: "json".to_string(),
                    system_prompt: "JSON.".to_string(),
                    json_schema: None,
                    temperature: None,
                    max_output_tokens: Some(32),
                },
                &cancel,
            )
            .await
            .unwrap();
        assert_eq!(json_out.raw_json, "{\"ok\":true}");

        let vis_out = provider
            .describe_image(
                &BrainVisionRequest {
                    prompt: "describe".to_string(),
                    system_prompt: "Short.".to_string(),
                    image_bytes: b"\x89PNGfake".to_vec(),
                    mime_type: "image/png".to_string(),
                    model_override: None,
                    temperature: None,
                    max_output_tokens: Some(32),
                },
                &cancel,
            )
            .await
            .unwrap();
        assert_eq!(vis_out.text, "Text OK.");
        assert_eq!(vis_out.model_id, "ollama/qwen3:8b");

        let models = captured_models.lock().unwrap();
        assert_eq!(
            models.as_slice(),
            &["qwen3:8b", "qwen3:8b", "qwen3:8b", "qwen3:8b"]
        );

        // `local/` prefix is also stripped on loopback, whereas remote gateways keep prefixes untouched.
        let local_prefix = OpenAiCompatProvider::new(OpenAiCompatConfig {
            api_key: None,
            model: "local/llama-3.3".to_string(),
            api_base_url: "http://127.0.0.1:11434/v1".to_string(),
            ..OpenAiCompatConfig::default()
        })
        .unwrap();
        assert_eq!(local_prefix.model_id(), "local/llama-3.3");
        assert_eq!(local_prefix.wire_model_id(), "llama-3.3");

        let remote_gateway = OpenAiCompatProvider::new(OpenAiCompatConfig {
            api_key: Some("sk-or-test".to_string()),
            model: "ollama/qwen3:8b".to_string(),
            api_base_url: "https://openrouter.ai/api/v1".to_string(),
            ..OpenAiCompatConfig::default()
        })
        .unwrap();
        assert_eq!(remote_gateway.wire_model_id(), "ollama/qwen3:8b");
    }

    #[tokio::test]
    async fn openai_responses_incomplete_null_details_with_function_call_never_executes_tool() {
        let base_url = spawn_mock_server(move |_headers, _body| async move {
            http_responses_sse(&[
                (
                    Some("response.output_item.added"),
                    json!({
                        "type": "response.output_item.added",
                        "output_index": 0,
                        "item": {
                            "type": "function_call",
                            "call_id": "call_incomplete_null",
                            "name": "workspace_switch",
                            "arguments": "{\"workspace\":3}"
                        }
                    }),
                ),
                (
                    Some("response.output_item.done"),
                    json!({
                        "type": "response.output_item.done",
                        "output_index": 0,
                        "item": {
                            "type": "function_call",
                            "call_id": "call_incomplete_null",
                            "name": "workspace_switch",
                            "arguments": "{\"workspace\":3}"
                        }
                    }),
                ),
                (
                    Some("response.incomplete"),
                    json!({
                        "type": "response.incomplete",
                        "response": {
                            "status": "incomplete",
                            "incomplete_details": null,
                            "usage": { "input_tokens": 40, "output_tokens": 12 }
                        }
                    }),
                ),
            ])
        })
        .await;

        let provider = Arc::new(
            OpenAiResponsesProvider::new(OpenAiConfig {
                api_key: Some("sk-proj-incomplete-null".to_string()),
                api_base_url: base_url,
                ..OpenAiConfig::default()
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

        let exec_hits = Arc::new(AtomicUsize::new(0));
        let hits = Arc::clone(&exec_hits);
        let out = orch
            .run_turn(
                "switch to workspace 3",
                &DesktopContext::default(),
                &tools,
                None,
                CancellationToken::new(),
                move |_| {
                    let hits = Arc::clone(&hits);
                    async move {
                        hits.fetch_add(1, Ordering::SeqCst);
                        unreachable!(
                            "tool MUST NOT execute when status is incomplete with null details"
                        )
                    }
                },
            )
            .await
            .unwrap();
        assert_eq!(
            out.reply_text,
            "I couldn't complete that action cleanly. Please try again."
        );
        assert!(out.tool_results.is_empty());
        assert_eq!(exec_hits.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn openai_compat_stream_terminates_immediately_on_done_without_eof() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (release_tx, release_rx) = tokio::sync::oneshot::channel::<()>();

        let server_task = tokio::spawn(async move {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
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

            let sse_payload = format!(
                "data: {}\n\ndata: [DONE]\n\n",
                json!({
                    "choices": [{
                        "index": 0,
                        "delta": { "content": "Immediate finish." },
                        "finish_reason": "stop"
                    }]
                })
            );
            let chunked_body = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n{:x}\r\n{}\r\n",
                sse_payload.len(),
                sse_payload
            );
            let _ = socket.write_all(chunked_body.as_bytes()).await;
            let _ = socket.flush().await;

            // Keep TCP socket open without sending terminating `0\r\n\r\n` or EOF until test releases it!
            let _ = release_rx.await;
        });

        let provider = OpenAiCompatProvider::new(OpenAiCompatConfig {
            api_key: None,
            model: "ollama/qwen3:8b".to_string(),
            api_base_url: format!("http://{addr}/v1"),
            timeout_secs: 10,
            ..OpenAiCompatConfig::default()
        })
        .unwrap();

        let out = tokio::time::timeout(
            Duration::from_secs(2),
            provider.stream_round(
                &BrainRoundRequest {
                    system_prompt: "Brief.".to_string(),
                    messages: vec![BrainRoundMessage::User {
                        text: "hello".to_string(),
                    }],
                    tools: Vec::new(),
                },
                None,
                &CancellationToken::new(),
            ),
        )
        .await
        .expect("stream_round MUST terminate immediately on data: [DONE] without waiting for EOF")
        .unwrap();

        assert_eq!(out.visible_text, "Immediate finish.");
        assert_eq!(out.stop_reason, BrainStopReason::EndTurn);

        let _ = release_tx.send(());
        let _ = server_task.await;
    }
}
