//! Canonical provider-agnostic types for Orca's cloud and local brain layer.
//!
//! Designed to support Gemini, Anthropic Messages, OpenAI Responses, and OpenAI-compatible
//! local/remote backends behind the unified [`crate::brain::BrainProvider`] trait while
//! preserving lossless within-turn replay (ADR-085) and full `GeminiError` API compatibility.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::types::{ToolResult, ToolSpec};

/// Errors returned by brain providers and the brain turn orchestrator.
///
/// Re-exported as [`GeminiError`] so existing callers matching on `GeminiError::*`
/// continue compiling unchanged.
#[derive(Debug, Error)]
pub enum BrainError {
    #[error("Brain API key is not configured. Configure your provider API key via environment variable or ~/.config/orca/config.toml.")]
    MissingApiKey,

    #[error("Invalid brain API key header format.")]
    InvalidApiKeyFormat,

    #[error("Invalid brain model identifier '{model}': {reason}")]
    InvalidModelName { model: String, reason: String },

    #[error("Configured brain model '{model}' was not found or is unsupported. Try one of: {suggestions}")]
    ModelNotFound { model: String, suggestions: String },

    #[error("Failed to initialize brain HTTP client: {0}")]
    ClientInit(String),

    #[error("Brain API error (HTTP {status}): {message}")]
    ApiError { status: u16, message: String },

    #[error("Brain network/transport error: {0}")]
    Transport(String),

    #[error("Brain request timed out after {0}s")]
    Timeout(u64),

    #[error("Failed to parse brain response: {0}")]
    Parse(String),

    #[error("Brain request cancelled")]
    Cancelled,

    #[error("Capability unsupported by brain provider: {0}")]
    UnsupportedCapability(String),
}

/// Compatibility alias preserving every `GeminiError::*` match across the crate.
pub type GeminiError = BrainError;

/// Metadata for a validated model returned by a provider's model listing endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    /// Full API resource name (e.g. `"models/gemini-3.8-flash"`).
    pub name: String,
    /// Normalized model ID without any provider prefix (e.g. `"gemini-3.8-flash"`).
    pub model_id: String,
    pub display_name: Option<String>,
    pub supported_generation_methods: Vec<String>,
    pub input_token_limit: Option<i64>,
    pub output_token_limit: Option<i64>,
}

/// Role of a message within a provider-agnostic conversation round.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrainRole {
    User,
    Assistant,
    Tool,
}

/// A provider-agnostic tool/function invocation emitted by a brain model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrainToolCall {
    pub id: Option<String>,
    pub name: String,
    pub args: Value,
}

/// A tool execution outcome paired with its originating tool call identifier and name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrainToolResult {
    pub call_id: Option<String>,
    pub name: String,
    pub result: ToolResult,
}

/// Provider-agnostic tool declaration sent to a brain provider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrainToolDeclaration {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

impl From<&ToolSpec> for BrainToolDeclaration {
    fn from(spec: &ToolSpec) -> Self {
        Self {
            name: spec.name.clone(),
            description: spec.description.clone(),
            parameters: spec.parameters.clone(),
        }
    }
}

impl From<ToolSpec> for BrainToolDeclaration {
    fn from(spec: ToolSpec) -> Self {
        Self {
            name: spec.name,
            description: spec.description,
            parameters: spec.parameters,
        }
    }
}

/// Normalized stop / finish reason returned by a brain round.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BrainStopReason {
    #[default]
    EndTurn,
    ToolUse,
    MaxTokens,
    Refusal,
    ContextWindowExceeded,
    MalformedToolCall,
    Other(String),
}

/// Provider-agnostic token and grounding usage metrics for a single round or helper call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrainUsage {
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub cache_read_tokens: Option<i64>,
    pub cache_creation_tokens: Option<i64>,
    pub web_search_requests: u32,
}

/// Feature capabilities advertised by a [`crate::brain::BrainProvider`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrainCapabilities {
    pub vision: bool,
    pub native_web_search: bool,
    pub structured_json: bool,
    pub tool_calling: bool,
    pub is_local: bool,
}

/// Prompt-caching mechanism supported by a [`crate::brain::BrainProvider`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CachingMode {
    ExplicitSystemPrefix,
    Automatic,
    Implicit,
    #[default]
    None,
}

/// A single turn or tool-result message inside a multi-round [`BrainRoundRequest`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BrainRoundMessage {
    User {
        text: String,
    },
    Assistant {
        text: String,
        tool_calls: Vec<BrainToolCall>,
        /// Optional lossless provider-native assistant turn payload (ADR-085) replayed verbatim
        /// within a single multi-round tool loop (e.g. Gemini's coalesced `parts` preserving
        /// `thoughtSignature`, Anthropic thinking+tool_use blocks, or OpenAI output items).
        raw_assistant_turn: Option<Value>,
    },
    ToolResults {
        results: Vec<BrainToolResult>,
    },
}

impl BrainRoundMessage {
    /// Returns the canonical [`BrainRole`] for this message.
    pub fn role(&self) -> BrainRole {
        match self {
            Self::User { .. } => BrainRole::User,
            Self::Assistant { .. } => BrainRole::Assistant,
            Self::ToolResults { .. } => BrainRole::Tool,
        }
    }
}

/// Provider-agnostic input to a single streaming model round.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrainRoundRequest {
    pub system_prompt: String,
    pub messages: Vec<BrainRoundMessage>,
    pub tools: Vec<BrainToolDeclaration>,
}

/// Output of a single streaming model round from [`crate::brain::BrainProvider::stream_round`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrainRoundOutput {
    pub visible_text: String,
    pub tool_calls: Vec<BrainToolCall>,
    pub raw_assistant_turn: Option<Value>,
    pub stop_reason: BrainStopReason,
    pub usage: BrainUsage,
    pub thinking_label: Option<String>,
    pub cancelled: bool,
}

impl BrainRoundOutput {
    /// Constructs a cancelled round outcome preserving the active thinking telemetry label.
    pub fn cancelled(thinking_label: Option<String>) -> Self {
        Self {
            visible_text: String::new(),
            tool_calls: Vec::new(),
            raw_assistant_turn: None,
            stop_reason: BrainStopReason::EndTurn,
            usage: BrainUsage::default(),
            thinking_label,
            cancelled: true,
        }
    }
}

/// Request payload for a single-shot non-streaming text generation call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrainTextRequest {
    pub prompt: String,
    pub system_prompt: Option<String>,
    pub max_output_tokens: Option<u32>,
}

/// Output of a single-shot non-streaming text generation call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrainTextOutput {
    pub text: String,
    pub usage: BrainUsage,
    pub thinking_label: Option<String>,
    pub stop_reason: BrainStopReason,
}

/// Request payload for structured JSON generation (e.g. browser field typing).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrainJsonRequest {
    pub prompt: String,
    pub system_prompt: String,
    pub json_schema: Option<Value>,
    pub temperature: Option<f64>,
    pub max_output_tokens: Option<u32>,
}

/// Output of a structured JSON generation call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrainJsonOutput {
    pub raw_json: String,
    pub usage: BrainUsage,
    pub thinking_label: Option<String>,
}

/// Request payload for multimodal image description (`screen_inspect`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrainVisionRequest {
    pub prompt: String,
    pub system_prompt: String,
    pub image_bytes: Vec<u8>,
    pub mime_type: String,
    pub model_override: Option<String>,
    pub temperature: Option<f64>,
    pub max_output_tokens: Option<u32>,
}

/// Output of a multimodal image description call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrainVisionOutput {
    pub text: String,
    pub model_id: String,
    pub usage: BrainUsage,
}

/// Grounded web search citation returned by [`crate::brain::BrainProvider::web_search`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrainWebSource {
    pub title: String,
    pub domain: Option<String>,
}

/// Request payload for native grounded web search (`web_search`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrainWebSearchRequest {
    pub query: String,
    pub system_prompt: String,
    pub model_override: Option<String>,
    pub temperature: Option<f64>,
    pub max_output_tokens: Option<u32>,
}

/// Output of a native grounded web search call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrainWebSearchOutput {
    pub text: String,
    pub sources: Vec<BrainWebSource>,
    pub model_id: String,
    pub usage: BrainUsage,
}

/// Optional compact per-turn context extras injected alongside desktop metadata.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TurnPromptContext {
    /// Compact allowlisted workspace & project folder list (e.g. `"~/Work (projects: orca, test)"`).
    pub workdirs_hint: Option<String>,
    /// Compact 1-line `<prior_context>...</prior_context>` hint for topic-shift turns.
    pub prior_context_hint: Option<String>,
    /// Prior **user-only** transcripts from the active `SessionService` thread (used ONLY for
    /// `LlmTurnPolicy` URL host matching; never injected into prompts).
    pub user_thread_transcripts: Vec<String>,
    /// Currently active browser tab's normalized `http`/`https` origin (used ONLY for
    /// `LlmTurnPolicy` same-origin `browser_act(start_url=...)` validation; never injected into prompts).
    pub active_browser_origin: Option<String>,
    /// Optional bounded `<user_memory>...</user_memory>` block from private local memories
    /// (already formatted & omitted when `privacy_mode` is enabled).
    pub user_memory: Option<String>,
}

/// Output of a multi-round streaming + tool-calling brain turn (`src/brain/orchestrator.rs`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TurnOutput {
    pub model_id: String,
    pub thinking_level: Option<String>,
    pub reply_text: String,
    pub tool_results: Vec<ToolResult>,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    #[serde(default)]
    pub cache_read_tokens: Option<i64>,
    #[serde(default)]
    pub cache_creation_tokens: Option<i64>,
    #[serde(default)]
    pub web_search_requests: u32,
    pub latency_route_ms: i64,
    pub latency_exec_ms: i64,
    pub cancelled: bool,
}

impl From<TurnOutput> for crate::types::GeminiTurnOutput {
    fn from(out: TurnOutput) -> Self {
        Self {
            model_id: out.model_id,
            thinking_level: out.thinking_level,
            reply_text: out.reply_text,
            tool_results: out.tool_results,
            prompt_tokens: out.prompt_tokens,
            completion_tokens: out.completion_tokens,
            latency_route_ms: out.latency_route_ms,
            latency_exec_ms: out.latency_exec_ms,
            cancelled: out.cancelled,
        }
    }
}
