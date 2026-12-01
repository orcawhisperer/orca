//! Provider-agnostic brain abstraction (`BrainProvider`), multi-round turn orchestration
//! (`BrainOrchestrator`), and concrete backend implementations (`gemini`).

pub mod gemini;
pub mod orchestrator;
pub mod types;

use async_trait::async_trait;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

pub use gemini::{tool_specs_to_gemini_tools, GeminiClient, GeminiProvider};
pub use orchestrator::{
    format_executed_tools_summary, format_local_time_context, format_user_turn_prompt,
    format_user_turn_prompt_full, format_user_turn_prompt_full_at,
    format_user_turn_prompt_with_privacy, guard_failed_browser_act_reply,
    guard_failed_file_open_reply, guard_unminted_approval_reply, has_only_failed_browser_act,
    has_only_failed_file_open, inject_history_context_into_prompt, join_heard_sentences,
    parse_browser_field_text_json, reply_admits_failure, reply_claims_approval_overlay,
    synthesize_fallback_reply, tool_declarations, watch_to_cancel_token, BrainOrchestrator,
    ConversationHistory, HistoryTurn, OrchestratorConfig, PendingInterruptionContext,
    SentenceSplitter, SseParser, DEFAULT_SYSTEM_PROMPT,
};
pub use types::{
    BrainCapabilities, BrainError, BrainJsonOutput, BrainJsonRequest, BrainRole,
    BrainRoundMessage, BrainRoundOutput, BrainRoundRequest, BrainStopReason, BrainTextOutput,
    BrainTextRequest, BrainToolCall, BrainToolDeclaration, BrainToolResult, BrainUsage,
    BrainVisionOutput, BrainVisionRequest, BrainWebSearchOutput, BrainWebSearchRequest,
    BrainWebSource, CachingMode, GeminiError, ModelInfo, TurnPromptContext,
};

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
