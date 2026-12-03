//! Deprecated compatibility re-export shim for [`crate::brain::gemini`] and
//! [`crate::brain::orchestrator`].
//!
//! Deprecated since `v0.5.0` and scheduled for removal in `v0.6.0`. New callers should import
//! directly from [`crate::brain`].

pub use crate::brain::gemini::{tool_specs_to_gemini_tools, GeminiClient, GeminiProvider};
pub use crate::brain::orchestrator::{
    format_executed_tools_summary, format_local_time_context, format_user_turn_prompt,
    format_user_turn_prompt_full, format_user_turn_prompt_full_at,
    format_user_turn_prompt_with_privacy, guard_failed_browser_act_reply,
    guard_failed_file_open_reply, guard_unminted_approval_reply, has_only_failed_browser_act,
    has_only_failed_file_open, inject_history_context_into_prompt, join_heard_sentences,
    parse_browser_field_text_json, reply_admits_failure, reply_claims_approval_overlay,
    synthesize_fallback_reply, watch_to_cancel_token, BrowserFieldTextRequest, ConversationHistory,
    HistoryTurn, PendingInterruptionContext, SentenceSplitter, SseParser, TurnExecutionInput,
    DEFAULT_SYSTEM_PROMPT,
};
pub use crate::brain::types::{BrainError, GeminiError, ModelInfo, TurnPromptContext};
