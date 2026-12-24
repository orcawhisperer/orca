//! Typed `gemini-4-live` `BidiGenerateContent` WebSocket wire protocol.
//!
//! Enforces Gemini 4 Live protocol invariants:
//! - Model identifiers are normalized with the required `"models/"` prefix.
//! - `thinkingConfig` is emitted ONLY for `LOW`, `MEDIUM`, or `HIGH` (omitted for `MINIMAL`);
//!   `thinkingBudget` and `XHIGH` are NEVER emitted.
//! - Function declarations carry `"behavior": "NON_BLOCKING"` by default (required for deeper
//!   thinking levels `LOW`/`MEDIUM`/`HIGH` and supported in `MINIMAL`) with Gemini-sanitized JSON
//!   Schemas.
//! - `functionResponses[].scheduling` is strictly omitted whenever `thinkingLevel` is
//!   `LOW`/`MEDIUM`/`HIGH`.
//! - `speechConfig` supports both prebuilt voice names (`voiceConfig.prebuiltVoiceConfig.voiceName`)
//!   and custom voice IDs (`voice_...` / `voicekey_...` in `voiceConfig.voice`).

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::audio::i16_slice_to_le_bytes;
use crate::codec::encode_base64;
use crate::types::{ToolResult, ToolSpec};

use super::LiveError;

/// Canonical Gemini Live `v1beta` `BidiGenerateContent` WebSocket endpoint.
pub const DEFAULT_LIVE_WS_ENDPOINT: &str = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent";

/// Required input microphone PCM sample rate for Gemini Live (16 kHz mono S16_LE).
pub const LIVE_INPUT_SAMPLE_RATE_HZ: u32 = 16_000;

/// Output PCM sample rate emitted by Gemini Live audio turns (24 kHz mono S16_LE).
pub const LIVE_OUTPUT_SAMPLE_RATE_HZ: u32 = 24_000;

/// MIME type declared on outbound `realtimeInput.audio` blobs.
pub const LIVE_INPUT_MIME_TYPE: &str = "audio/pcm;rate=16000";

/// Normalizes a Gemini Live model identifier so it always carries the required `"models/"` prefix.
///
/// Examples:
/// - `"gemini-4-live"` -> `"models/gemini-4-live"`
/// - `"models/gemini-4-live"` -> `"models/gemini-4-live"`
pub fn normalize_live_model(model: &str) -> String {
    let trimmed = model.trim();
    if trimmed.is_empty() {
        return "models/gemini-4-live".to_string();
    }
    if trimmed.starts_with("models/") {
        trimmed.to_string()
    } else {
        format!("models/{trimmed}")
    }
}

/// Validated thinking level for `gemini-4-live`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LiveThinkingLevel {
    #[default]
    Minimal,
    Low,
    Medium,
    High,
}

impl LiveThinkingLevel {
    /// Parses a configured thinking level (`MINIMAL`, `LOW`, `MEDIUM`, `HIGH`), rejecting `XHIGH`
    /// and any unrecognized value.
    pub fn parse(raw: &str) -> Result<Self, LiveError> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "" | "MINIMAL" => Ok(Self::Minimal),
            "LOW" => Ok(Self::Low),
            "MEDIUM" => Ok(Self::Medium),
            "HIGH" => Ok(Self::High),
            other => Err(LiveError::InvalidConfig(format!(
                "unsupported live_thinking_level '{other}' (allowed: MINIMAL, LOW, MEDIUM, HIGH)"
            ))),
        }
    }

    /// Canonical uppercase label for telemetry and ledger storage.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Minimal => "MINIMAL",
            Self::Low => "LOW",
            Self::Medium => "MEDIUM",
            Self::High => "HIGH",
        }
    }

    /// Returns the wire `thinkingLevel` string when `thinkingConfig` should be emitted, or `None`
    /// for `MINIMAL` (which omits `thinkingConfig` altogether).
    pub fn to_wire_level(self) -> Option<&'static str> {
        match self {
            Self::Minimal => None,
            Self::Low => Some("LOW"),
            Self::Medium => Some("MEDIUM"),
            Self::High => Some("HIGH"),
        }
    }

    /// Returns `true` for deeper thinking modes (`LOW`, `MEDIUM`, `HIGH`), where function response
    /// `scheduling` MUST NOT be emitted.
    pub fn is_deeper_thinking(self) -> bool {
        !matches!(self, Self::Minimal)
    }
}

/// Optional function response scheduling hint (permitted ONLY when `thinkingLevel` is `MINIMAL`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum FunctionResponseScheduling {
    Silent,
    WhenIdle,
    Interrupt,
}

/// Function execution behavior declared on Gemini Live tool schemas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FunctionBehavior {
    #[default]
    NonBlocking,
    Blocking,
}

impl FunctionBehavior {
    pub fn as_wire_str(self) -> &'static str {
        match self {
            Self::NonBlocking => "NON_BLOCKING",
            Self::Blocking => "BLOCKING",
        }
    }
}

/// Session setup configuration sent as the first message on a `BidiGenerateContent` WebSocket.
#[derive(Debug, Clone, PartialEq)]
pub struct BidiSetup {
    /// Only true for a recording with explicit start and release.
    pub manual_activity: bool,
    pub model: String,
    pub voice: Option<String>,
    pub thinking_level: LiveThinkingLevel,
    pub system_instruction: String,
    pub tools: Vec<ToolSpec>,
    pub function_behavior: FunctionBehavior,
}

impl BidiSetup {
    /// Serializes this setup into the exact `{"setup": ...}` JSON object expected by Gemini Live.
    pub fn to_wire_json(&self) -> Value {
        let model = normalize_live_model(&self.model);

        let mut gen_cfg = Map::new();
        gen_cfg.insert("responseModalities".to_string(), json!(["AUDIO"]));

        if let Some(voice) = self
            .voice
            .as_deref()
            .map(str::trim)
            .filter(|v| !v.is_empty())
        {
            gen_cfg.insert("speechConfig".to_string(), build_speech_config_json(voice));
        }

        if let Some(level) = self.thinking_level.to_wire_level() {
            gen_cfg.insert(
                "thinkingConfig".to_string(),
                json!({ "thinkingLevel": level }),
            );
        }

        let mut setup = Map::new();
        setup.insert("model".to_string(), Value::String(model));
        setup.insert("generationConfig".to_string(), Value::Object(gen_cfg));
        setup.insert(
            "systemInstruction".to_string(),
            json!({
                "parts": [{ "text": self.system_instruction }]
            }),
        );

        // Defense-in-depth: Gemini 4 Live deeper thinking modes (LOW/MEDIUM/HIGH) require
        // NON_BLOCKING function declarations regardless of caller overrides.
        let effective_behavior = if self.thinking_level.is_deeper_thinking() {
            FunctionBehavior::NonBlocking
        } else {
            self.function_behavior
        };
        let declarations = build_live_function_declarations(&self.tools, effective_behavior);
        if !declarations.is_empty() {
            setup.insert(
                "tools".to_string(),
                json!([{ "functionDeclarations": declarations }]),
            );
        }

        setup.insert("inputAudioTranscription".to_string(), json!({}));
        setup.insert("outputAudioTranscription".to_string(), json!({}));
        // A key release already marks the end of a complete recording.
        // Server VAD can otherwise ignore a short command or split a pause.
        let detection = if self.manual_activity {
            json!({"disabled":true})
        } else {
            json!({
                "disabled": false,
                "prefixPaddingMs": 300,
                "endOfSpeechSensitivity": "END_SENSITIVITY_LOW",
                "silenceDurationMs": 900
            })
        };
        setup.insert(
            "realtimeInputConfig".to_string(),
            json!({"automaticActivityDetection":detection}),
        );

        json!({ "setup": Value::Object(setup) })
    }
}

/// Builds `speechConfig`, routing custom `voice_...` / `voicekey_...` identifiers to
/// `voiceConfig.voice` and preset names (e.g. `"Aoede"`) to
/// `voiceConfig.prebuiltVoiceConfig.voiceName`.
pub fn build_speech_config_json(voice: &str) -> Value {
    let trimmed = voice.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("voice_") || lower.starts_with("voicekey_") {
        json!({
            "voiceConfig": {
                "voice": trimmed
            }
        })
    } else {
        json!({
            "voiceConfig": {
                "prebuiltVoiceConfig": {
                    "voiceName": trimmed
                }
            }
        })
    }
}

/// Converts Orca [`ToolSpec`] entries into Gemini Live `functionDeclarations` JSON objects with
/// Gemini-compatible uppercase JSON Schema types and explicit `"behavior"`.
pub fn build_live_function_declarations(
    specs: &[ToolSpec],
    behavior: FunctionBehavior,
) -> Vec<Value> {
    specs
        .iter()
        .map(|spec| {
            let mut decl = Map::new();
            decl.insert("name".to_string(), Value::String(spec.name.clone()));
            decl.insert(
                "description".to_string(),
                Value::String(spec.description.clone()),
            );
            decl.insert(
                "behavior".to_string(),
                Value::String(behavior.as_wire_str().to_string()),
            );
            if let Some(sanitized) = sanitize_gemini_parameters(&spec.parameters) {
                decl.insert("parameters".to_string(), sanitized);
            }
            Value::Object(decl)
        })
        .collect()
}

fn sanitize_gemini_parameters(schema: &Value) -> Option<Value> {
    let obj = schema.as_object()?;
    let props_empty = obj
        .get("properties")
        .and_then(Value::as_object)
        .is_none_or(Map::is_empty);
    if props_empty {
        return None;
    }
    Some(sanitize_schema_node(schema))
}

fn sanitize_schema_node(node: &Value) -> Value {
    let Some(obj) = node.as_object() else {
        return node.clone();
    };
    let mut out = Map::new();
    for (k, v) in obj {
        match k.as_str() {
            "additionalProperties" | "$schema" | "$ref" | "title" | "default" | "examples" => {}
            "type" => {
                if let Some(s) = v.as_str() {
                    out.insert(k.clone(), Value::String(s.to_ascii_uppercase()));
                }
            }
            "properties" => {
                if let Some(props) = v.as_object() {
                    let mut clean_props = Map::new();
                    for (pk, pv) in props {
                        clean_props.insert(pk.clone(), sanitize_schema_node(pv));
                    }
                    out.insert(k.clone(), Value::Object(clean_props));
                }
            }
            "items" => {
                out.insert(k.clone(), sanitize_schema_node(v));
            }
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
    Value::Object(out)
}

/// Real-time microphone audio chunk or audio-stream-end signal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BidiRealtimeInput {
    pub audio_base64: Option<String>,
    pub mime_type: String,
    pub audio_stream_end: bool,
}

impl BidiRealtimeInput {
    /// Encodes a 16 kHz mono `i16` PCM slice into a base64 `realtimeInput.audio` payload.
    pub fn from_pcm_i16(samples: &[i16]) -> Self {
        let bytes = i16_slice_to_le_bytes(samples);
        Self {
            audio_base64: Some(encode_base64(&bytes)),
            mime_type: LIVE_INPUT_MIME_TYPE.to_string(),
            audio_stream_end: false,
        }
    }

    /// Signals end-of-audio-stream so server VAD flushes any buffered speech immediately.
    pub fn audio_stream_end() -> Self {
        Self {
            audio_base64: None,
            mime_type: LIVE_INPUT_MIME_TYPE.to_string(),
            audio_stream_end: true,
        }
    }

    pub fn to_wire_json(&self) -> Value {
        let mut inner = Map::new();
        if let Some(ref data) = self.audio_base64 {
            inner.insert(
                "audio".to_string(),
                json!({
                    "mimeType": self.mime_type,
                    "data": data,
                }),
            );
        }
        if self.audio_stream_end {
            inner.insert("audioStreamEnd".to_string(), Value::Bool(true));
        }
        json!({ "realtimeInput": Value::Object(inner) })
    }
}

/// Optional text turn / context fallback sent via `clientContent`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BidiClientContent {
    pub text: String,
    pub turn_complete: bool,
}

impl BidiClientContent {
    pub fn user_text(text: impl Into<String>, turn_complete: bool) -> Self {
        Self {
            text: text.into(),
            turn_complete,
        }
    }

    pub fn to_wire_json(&self) -> Value {
        json!({
            "clientContent": {
                "turns": [{
                    "role": "user",
                    "parts": [{ "text": self.text }]
                }],
                "turnComplete": self.turn_complete,
            }
        })
    }
}

/// Single function execution response sent back to Gemini Live.
#[derive(Debug, Clone, PartialEq)]
pub struct BidiFunctionResponse {
    pub id: String,
    pub name: String,
    pub response: Value,
    pub scheduling: Option<FunctionResponseScheduling>,
}

impl BidiFunctionResponse {
    /// Builds a wire `BidiFunctionResponse` from an Orca [`ToolResult`], automatically stripping
    /// `scheduling` whenever `thinking_level` is `LOW`, `MEDIUM`, or `HIGH`.
    pub fn from_tool_result(
        id: impl Into<String>,
        result: &ToolResult,
        thinking_level: LiveThinkingLevel,
        scheduling: Option<FunctionResponseScheduling>,
    ) -> Self {
        let mut payload = Map::new();
        payload.insert("ok".to_string(), Value::Bool(result.ok));
        let field_failed = result.name == "browser_act" && !result.ok
            && result.data.as_ref().is_some_and(|data|
                data["status"] == "blocked" && data["steps"] == 0
                && data["aborted_injection"] == false && data["approval_requested"] == false
                && data["summary"].as_str().is_some_and(|s|
                    s.contains("Stopped: rejected invalid browser step (type_text target")
                    || s.contains("Stopped: rejected invalid browser step (conflicting 'type_text_target'")));
        if field_failed {
            // No valid target, no action and no permission decision. Keep raw
            // page content out of the conversation in this case.
            payload.insert("output".into(), Value::String(
                "I couldn't identify the text field. Nothing was typed or submitted. Ask the user to open the composer and try again.".into()));
        } else {
            payload.insert("output".to_string(), Value::String(result.summary.clone()));
            if let Some(ref data) = result.data {
                payload.insert("data".to_string(), data.clone());
            }
        }
        let effective_scheduling = if thinking_level.is_deeper_thinking() {
            None
        } else {
            scheduling
        };
        Self {
            id: id.into(),
            name: result.name.clone(),
            response: Value::Object(payload),
            scheduling: effective_scheduling,
        }
    }

    fn to_wire_json(&self, thinking_level: LiveThinkingLevel) -> Value {
        let mut obj = Map::new();
        obj.insert("id".to_string(), Value::String(self.id.clone()));
        obj.insert("name".to_string(), Value::String(self.name.clone()));
        obj.insert("response".to_string(), self.response.clone());
        if !thinking_level.is_deeper_thinking() {
            if let Some(sched) = self.scheduling {
                if let Ok(val) = serde_json::to_value(sched) {
                    obj.insert("scheduling".to_string(), val);
                }
            }
        }
        Value::Object(obj)
    }
}

/// Batch of tool responses sent via `toolResponse`.
#[derive(Debug, Clone, PartialEq)]
pub struct BidiToolResponse {
    pub function_responses: Vec<BidiFunctionResponse>,
    pub thinking_level: LiveThinkingLevel,
}

impl BidiToolResponse {
    pub fn single(resp: BidiFunctionResponse, thinking_level: LiveThinkingLevel) -> Self {
        Self {
            function_responses: vec![resp],
            thinking_level,
        }
    }

    pub fn to_wire_json(&self) -> Value {
        let list: Vec<Value> = self
            .function_responses
            .iter()
            .map(|r| r.to_wire_json(self.thinking_level))
            .collect();
        json!({
            "toolResponse": {
                "functionResponses": list
            }
        })
    }
}

/// Mid-session context/instruction refresh (`BidiGenerateContentContextUpdate`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BidiContextUpdate {
    pub text: String,
}

impl BidiContextUpdate {
    pub fn new(text: impl Into<String>) -> Self {
        Self { text: text.into() }
    }

    pub fn to_wire_json(&self) -> Value {
        json!({
            "contextUpdate": {
                "systemInstruction": {
                    "parts": [{ "text": self.text }]
                }
            }
        })
    }
}

/// Outbound `BidiGenerateContent` client message.
#[derive(Debug, Clone, PartialEq)]
pub enum BidiClientMessage {
    Setup(Box<BidiSetup>),
    RealtimeInput(BidiRealtimeInput),
    ActivityStart,
    ActivityEnd,
    ClientContent(BidiClientContent),
    ToolResponse(BidiToolResponse),
    ContextUpdate(BidiContextUpdate),
}

impl BidiClientMessage {
    /// Converts this client message to its canonical Gemini Live JSON representation.
    pub fn to_wire_json(&self) -> Value {
        match self {
            Self::Setup(setup) => setup.to_wire_json(),
            Self::RealtimeInput(input) => input.to_wire_json(),
            Self::ActivityStart => json!({"realtimeInput":{"activityStart":{}}}),
            Self::ActivityEnd => json!({"realtimeInput":{"activityEnd":{}}}),
            Self::ClientContent(content) => content.to_wire_json(),
            Self::ToolResponse(resp) => resp.to_wire_json(),
            Self::ContextUpdate(update) => update.to_wire_json(),
        }
    }

    /// Serializes this client message to compact JSON text for WebSocket transmission.
    pub fn to_json_string(&self) -> Result<String, LiveError> {
        serde_json::to_string(&self.to_wire_json())
            .map_err(|e| LiveError::Protocol(format!("failed to serialize client message: {e}")))
    }
}

/// Single tool invocation emitted by Gemini Live in a `toolCall` message.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveFunctionCall {
    pub id: String,
    pub name: String,
    pub args: Value,
}

/// Parsed content payload from a `serverContent` message.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BidiServerContent {
    pub audio_chunks: Vec<Vec<u8>>,
    pub text_parts: Vec<String>,
    pub turn_complete: bool,
    pub interrupted: bool,
    pub generation_complete: bool,
    pub input_transcription: Option<String>,
    pub output_transcription: Option<String>,
    pub interaction_status: Option<String>,
}

/// Token usage metadata emitted by Gemini Live (standalone or attached to `serverContent`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LiveUsageMetadata {
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub total_tokens: Option<i64>,
    pub cached_tokens: Option<i64>,
    pub breakdown: crate::types::LiveTokenBreakdown,
}

impl LiveUsageMetadata {
    /// Metadata frames can report input and output separately. A newer
    /// cumulative count replaces the previous value for that side only.
    pub(super) fn update(&mut self, latest: Self) {
        if latest.prompt_tokens.is_some() {
            self.prompt_tokens = latest.prompt_tokens;
            self.breakdown.input_text = latest.breakdown.input_text;
            self.breakdown.input_visual = latest.breakdown.input_visual;
            self.breakdown.input_audio = latest.breakdown.input_audio;
        }
        if latest.completion_tokens.is_some() {
            self.completion_tokens = latest.completion_tokens;
            self.breakdown.output_text = latest.breakdown.output_text;
            self.breakdown.output_audio = latest.breakdown.output_audio;
        }
        self.cached_tokens = latest.cached_tokens.or(self.cached_tokens);
        self.total_tokens = latest.total_tokens.or(self.total_tokens);
    }

    /// Separate completed generations (for example, a tool request followed by
    /// a reply) can belong to one user turn. Each has its own context and usage.
    pub(super) fn include_generation(&mut self, next: Self) {
        fn sum(a: Option<i64>, b: Option<i64>) -> Option<i64> {
            match (a, b) {
                (Some(a), Some(b)) => Some(a.saturating_add(b)),
                _ => a.or(b),
            }
        }
        self.prompt_tokens = sum(self.prompt_tokens, next.prompt_tokens);
        self.completion_tokens = sum(self.completion_tokens, next.completion_tokens);
        self.total_tokens = sum(self.total_tokens, next.total_tokens);
        self.cached_tokens = sum(self.cached_tokens, next.cached_tokens);
        self.breakdown.accumulate(next.breakdown);
    }
}

/// Inbound `BidiGenerateContent` server message.
#[derive(Debug, Clone, PartialEq)]
pub enum BidiServerMessage {
    SetupComplete,
    ServerContent(BidiServerContent),
    ToolCall(Vec<LiveFunctionCall>),
    ToolCallCancellation(Vec<String>),
    GoAway { time_left: Option<String> },
    UsageMetadata(LiveUsageMetadata),
}

/// Parses a single JSON text frame from Gemini Live into one or more typed [`BidiServerMessage`]s.
///
/// A single envelope may legitimately contain both `serverContent` and `usageMetadata`; both are
/// returned in order. Unknown forward-compatible top-level keys are ignored cleanly.
pub fn parse_server_messages(raw_json: &str) -> Result<Vec<BidiServerMessage>, LiveError> {
    let val: Value = serde_json::from_str(raw_json)
        .map_err(|e| LiveError::Protocol(format!("invalid Gemini Live server JSON: {e}")))?;
    let Some(obj) = val.as_object() else {
        return Err(LiveError::Protocol(
            "Gemini Live server message must be a JSON object".to_string(),
        ));
    };

    let mut out = Vec::new();

    if obj.contains_key("setupComplete") || obj.contains_key("setup_complete") {
        out.push(BidiServerMessage::SetupComplete);
    }

    if let Some(sc) = obj
        .get("serverContent")
        .or_else(|| obj.get("server_content"))
    {
        out.push(BidiServerMessage::ServerContent(parse_server_content(sc)?));
    }

    if let Some(tc) = obj.get("toolCall").or_else(|| obj.get("tool_call")) {
        let calls = parse_tool_calls(tc);
        if !calls.is_empty() {
            out.push(BidiServerMessage::ToolCall(calls));
        }
    }

    if let Some(cancel) = obj
        .get("toolCallCancellation")
        .or_else(|| obj.get("tool_call_cancellation"))
    {
        let ids: Vec<String> = cancel
            .get("ids")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        if !ids.is_empty() {
            out.push(BidiServerMessage::ToolCallCancellation(ids));
        }
    }

    if let Some(ga) = obj.get("goAway").or_else(|| obj.get("go_away")) {
        let time_left = ga
            .get("timeLeft")
            .or_else(|| ga.get("time_left"))
            .and_then(Value::as_str)
            .map(str::to_string);
        out.push(BidiServerMessage::GoAway { time_left });
    }

    if let Some(usage) = obj
        .get("usageMetadata")
        .or_else(|| obj.get("usage_metadata"))
    {
        out.push(BidiServerMessage::UsageMetadata(parse_usage_metadata(
            usage,
        )));
    }

    Ok(out)
}

fn parse_server_content(sc: &Value) -> Result<BidiServerContent, LiveError> {
    let mut content = BidiServerContent {
        turn_complete: sc
            .get("turnComplete")
            .or_else(|| sc.get("turn_complete"))
            .and_then(Value::as_bool)
            .unwrap_or(false),
        interrupted: sc
            .get("interrupted")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        generation_complete: sc
            .get("generationComplete")
            .or_else(|| sc.get("generation_complete"))
            .and_then(Value::as_bool)
            .unwrap_or(false),
        input_transcription: sc
            .get("inputTranscription")
            .or_else(|| sc.get("input_transcription"))
            .and_then(|t| t.get("text"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        output_transcription: sc
            .get("outputTranscription")
            .or_else(|| sc.get("output_transcription"))
            .and_then(|t| t.get("text"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        interaction_status: sc
            .get("interactionStatus")
            .or_else(|| sc.get("interaction_status"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().to_string()),
        ..BidiServerContent::default()
    };

    if let Some(parts) = sc
        .get("modelTurn")
        .or_else(|| sc.get("model_turn"))
        .and_then(|mt| mt.get("parts"))
        .and_then(Value::as_array)
    {
        for part in parts {
            let is_thought = part
                .get("thought")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if is_thought {
                continue;
            }
            if let Some(text) = part
                .get("text")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                content.text_parts.push(text.to_string());
            }
            if let Some(inline) = part.get("inlineData").or_else(|| part.get("inline_data")) {
                let mime = inline
                    .get("mimeType")
                    .or_else(|| inline.get("mime_type"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if mime.to_ascii_lowercase().starts_with("audio/pcm") {
                    if let Some(data_b64) = inline.get("data").and_then(Value::as_str) {
                        if !data_b64.is_empty() {
                            let bytes = decode_base64(data_b64)?;
                            if !bytes.is_empty() {
                                content.audio_chunks.push(bytes);
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(content)
}

fn parse_tool_calls(tc: &Value) -> Vec<LiveFunctionCall> {
    let Some(arr) = tc
        .get("functionCalls")
        .or_else(|| tc.get("function_calls"))
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|item| {
            let name = item
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())?
                .to_string();
            let id = item
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("call-{}", uuid::Uuid::new_v4()));
            let args = item
                .get("args")
                .cloned()
                .unwrap_or_else(|| Value::Object(Map::new()));
            Some(LiveFunctionCall { id, name, args })
        })
        .collect()
}

fn parse_usage_metadata(usage: &Value) -> LiveUsageMetadata {
    let field = |camel: &str, snake: &str| usage.get(camel).or_else(|| usage.get(snake));
    let count = |camel, snake| {
        field(camel, snake)
            .and_then(Value::as_i64)
            .filter(|&n| n >= 0)
    };
    let prompt_tokens = count("promptTokenCount", "prompt_token_count");
    let response = count("responseTokenCount", "response_token_count")
        .or_else(|| count("candidatesTokenCount", "candidates_token_count"));
    let thoughts = count("thoughtsTokenCount", "thoughts_token_count");
    let total_tokens = count("totalTokenCount", "total_token_count");
    let cached_tokens = count("cachedContentTokenCount", "cached_content_token_count");
    let billed_thoughts = match (total_tokens, prompt_tokens) {
        (Some(total), Some(prompt)) => thoughts.unwrap_or(0).min(
            total
                .saturating_sub(prompt)
                .saturating_sub(response.unwrap_or(0))
                .max(0),
        ),
        _ => thoughts.unwrap_or(0),
    };
    let completion_tokens = response
        .or(thoughts)
        .map(|_| response.unwrap_or(0).saturating_add(billed_thoughts));

    // https://aistudio.google.com/api-reference/live#LiveUsageMetadata
    let details = |camel, snake| {
        let mut counts = [0_u64; 3];
        for row in field(camel, snake)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let Some(n) = row
                .get("tokenCount")
                .or_else(|| row.get("token_count"))
                .and_then(Value::as_u64)
            else {
                continue;
            };
            let slot = match row.get("modality").and_then(Value::as_str) {
                Some("TEXT" | "text") => 0,
                Some("AUDIO" | "audio") => 1,
                Some("IMAGE" | "VIDEO" | "image" | "video") => 2,
                _ => continue,
            };
            counts[slot] = counts[slot].saturating_add(n);
        }
        counts
    };
    let [input_text, input_audio, input_visual] =
        details("promptTokensDetails", "prompt_tokens_details");
    let [text, output_audio, _] = details("responseTokensDetails", "response_tokens_details");
    let mut breakdown = crate::types::LiveTokenBreakdown {
        input_text,
        input_audio,
        input_visual,
        output_text: text.saturating_add(billed_thoughts as u64),
        output_audio,
    };
    // Inconsistent details must not inflate an otherwise valid total.
    if breakdown.input_count() > prompt_tokens.unwrap_or(0) as u64 {
        (
            breakdown.input_text,
            breakdown.input_audio,
            breakdown.input_visual,
        ) = (0, 0, 0);
    }
    if breakdown.output_count() > completion_tokens.unwrap_or(0) as u64 {
        (breakdown.output_text, breakdown.output_audio) = (0, 0);
    }
    LiveUsageMetadata {
        prompt_tokens,
        completion_tokens,
        total_tokens,
        cached_tokens,
        breakdown,
    }
}

/// Pure-Rust RFC 4648 standard Base64 decoder (zero external crates, zero `unsafe`).
pub fn decode_base64(input: &str) -> Result<Vec<u8>, LiveError> {
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    if !clean.len().is_multiple_of(4) {
        return Err(LiveError::Protocol(
            "invalid base64 length (must be a multiple of 4)".to_string(),
        ));
    }

    let decode_sextet = |b: u8| -> Result<u8, LiveError> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            other => Err(LiveError::Protocol(format!(
                "invalid base64 byte 0x{other:02x}"
            ))),
        }
    };

    let (chunks, _) = clean.as_chunks::<4>();
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for (idx, chunk) in chunks.iter().enumerate() {
        let is_last = (idx + 1) * 4 == clean.len();
        if chunk[0] == b'=' || chunk[1] == b'=' {
            return Err(LiveError::Protocol("invalid base64 padding".to_string()));
        }
        let a = decode_sextet(chunk[0])?;
        let b = decode_sextet(chunk[1])?;
        out.push((a << 2) | (b >> 4));

        if chunk[2] == b'=' {
            if !is_last || chunk[3] != b'=' {
                return Err(LiveError::Protocol("invalid base64 padding".to_string()));
            }
        } else {
            let c = decode_sextet(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] == b'=' {
                if !is_last {
                    return Err(LiveError::Protocol("invalid base64 padding".to_string()));
                }
            } else {
                let d = decode_sextet(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool_policy::gemini_tool_declarations;
    use crate::types::RiskClass;

    #[test]
    fn live_cost_metadata_keeps_modality_counts_and_limits_inconsistent_details() {
        let mut usage = parse_usage_metadata(&serde_json::json!({
            "promptTokenCount": 120,
            "promptTokensDetails": [
                {"modality":"TEXT","tokenCount":80},
                {"modality":"AUDIO","tokenCount":20},
                {"modality":"IMAGE","tokenCount":15},
                {"modality":"VIDEO","tokenCount":5}
            ]
        }));
        usage.update(parse_usage_metadata(&serde_json::json!({
            "response_token_count": 14, "thoughts_token_count": 8,
            "response_tokens_details": [
                {"modality":"audio","token_count":10},
                {"modality":"text","token_count":4}
            ]
        })));
        assert_eq!(usage.prompt_tokens, Some(120));
        assert_eq!(usage.completion_tokens, Some(22));
        assert_eq!(
            usage.breakdown,
            crate::types::LiveTokenBreakdown {
                input_text: 80,
                input_audio: 20,
                input_visual: 20,
                output_audio: 10,
                output_text: 12,
            }
        );
        let inconsistent = parse_usage_metadata(&serde_json::json!({
            "promptTokenCount": 100, "responseTokenCount": 12, "totalTokenCount": 112,
            "thoughtsTokenCount": 6, "promptTokensDetails": [{"modality":"TEXT","tokenCount":1000}]
        }));
        assert_eq!(inconsistent.completion_tokens, Some(12));
        assert_eq!(inconsistent.breakdown.input_count(), 0);
    }

    #[test]
    fn normalize_model_and_thinking_level_rules() {
        assert_eq!(
            normalize_live_model("gemini-4-live"),
            "models/gemini-4-live"
        );
        assert_eq!(
            normalize_live_model("models/gemini-4-live"),
            "models/gemini-4-live"
        );
        assert_eq!(normalize_live_model("   "), "models/gemini-4-live");

        assert_eq!(
            LiveThinkingLevel::parse("MINIMAL").unwrap(),
            LiveThinkingLevel::Minimal
        );
        assert_eq!(LiveThinkingLevel::Minimal.to_wire_level(), None);
        assert!(!LiveThinkingLevel::Minimal.is_deeper_thinking());

        for (raw, expected) in [
            ("low", LiveThinkingLevel::Low),
            ("MEDIUM", LiveThinkingLevel::Medium),
            ("High", LiveThinkingLevel::High),
        ] {
            let parsed = LiveThinkingLevel::parse(raw).unwrap();
            assert_eq!(parsed, expected);
            assert!(parsed.to_wire_level().is_some());
            assert!(parsed.is_deeper_thinking());
        }

        // XHIGH and invalid thinking levels must be rejected
        assert!(LiveThinkingLevel::parse("XHIGH").is_err());
        assert!(LiveThinkingLevel::parse("BUDGET_0").is_err());
    }

    #[test]
    fn setup_json_minimal_vs_deeper_thinking_and_voice_variants() {
        let tools = gemini_tool_declarations();
        assert!(!tools.is_empty());

        // 1. MINIMAL mode: omits thinkingConfig, uses prebuiltVoiceConfig for preset names,
        //    sets behavior=NON_BLOCKING on every function declaration, no thinkingBudget.
        let minimal = BidiSetup {
            manual_activity: false,
            model: "gemini-4-live".to_string(),
            voice: Some("Aoede".to_string()),
            thinking_level: LiveThinkingLevel::Minimal,
            system_instruction: "You are Orca.".to_string(),
            tools: tools.clone(),
            function_behavior: FunctionBehavior::NonBlocking,
        };
        let min_json = minimal.to_wire_json();
        let mut manual = minimal.clone();
        manual.manual_activity = true;
        assert_eq!(
            manual.to_wire_json()["setup"]["realtimeInputConfig"],
            json!({"automaticActivityDetection":{"disabled":true}})
        );
        let min_str = serde_json::to_string(&min_json).unwrap();
        assert!(!min_str.contains("thinkingBudget"));
        assert!(!min_str.contains("XHIGH"));
        assert_eq!(min_json["setup"]["model"], "models/gemini-4-live");
        assert_eq!(
            min_json["setup"]["generationConfig"]["responseModalities"],
            json!(["AUDIO"])
        );
        assert_eq!(
            min_json["setup"]["generationConfig"]["speechConfig"]["voiceConfig"]
                ["prebuiltVoiceConfig"]["voiceName"],
            "Aoede"
        );
        assert!(min_json["setup"]["generationConfig"]
            .get("thinkingConfig")
            .is_none());
        assert_eq!(min_json["setup"]["inputAudioTranscription"], json!({}));
        assert_eq!(min_json["setup"]["outputAudioTranscription"], json!({}));
        assert_eq!(
            min_json["setup"]["realtimeInputConfig"]["automaticActivityDetection"],
            json!({
                "disabled": false,
                "prefixPaddingMs": 300,
                "endOfSpeechSensitivity": "END_SENSITIVITY_LOW",
                "silenceDurationMs": 900
            })
        );

        let decls = min_json["setup"]["tools"][0]["functionDeclarations"]
            .as_array()
            .unwrap();
        assert_eq!(decls.len(), tools.len());
        for decl in decls {
            assert_eq!(decl["behavior"], "NON_BLOCKING");
            if let Some(params) = decl.get("parameters") {
                assert_eq!(params["type"], "OBJECT");
                assert!(params.get("additionalProperties").is_none());
            }
        }

        // 2. Deeper thinking mode (MEDIUM) + custom voice ID (`voice_...` & `voicekey_...`),
        //    verifying defense-in-depth forces behavior=NON_BLOCKING even if Blocking was passed.
        let med = BidiSetup {
            manual_activity: false,
            model: "models/gemini-4-live".to_string(),
            voice: Some("voice_abc123".to_string()),
            thinking_level: LiveThinkingLevel::Medium,
            system_instruction: "You are Orca.".to_string(),
            tools: tools.into_iter().take(1).collect(),
            function_behavior: FunctionBehavior::Blocking,
        };
        let med_json = med.to_wire_json();
        assert_eq!(
            med_json["setup"]["generationConfig"]["thinkingConfig"],
            json!({ "thinkingLevel": "MEDIUM" })
        );
        assert_eq!(
            med_json["setup"]["generationConfig"]["speechConfig"],
            json!({ "voiceConfig": { "voice": "voice_abc123" } })
        );
        assert_eq!(
            med_json["setup"]["tools"][0]["functionDeclarations"][0]["behavior"],
            "NON_BLOCKING"
        );

        let empty_tools_setup = BidiSetup {
            manual_activity: false,
            model: "models/gemini-4-live".to_string(),
            voice: None,
            thinking_level: LiveThinkingLevel::Low,
            system_instruction: "You are Orca.".to_string(),
            tools: Vec::new(),
            function_behavior: FunctionBehavior::NonBlocking,
        };
        assert!(empty_tools_setup.to_wire_json()["setup"]
            .get("tools")
            .is_none());

        assert_eq!(
            build_speech_config_json("voicekey_xyz"),
            json!({ "voiceConfig": { "voice": "voicekey_xyz" } })
        );
    }

    #[test]
    fn tool_response_omits_scheduling_in_deeper_thinking_mode() {
        let tr = ToolResult {
            name: "window_list".to_string(),
            args: json!({}),
            risk: RiskClass::ReadOnly,
            ok: true,
            exec_ms: 4,
            summary: "2 windows open".to_string(),
            data: Some(json!({ "count": 2 })),
        };

        // In MINIMAL mode, explicit scheduling is preserved if requested
        let min_resp = BidiToolResponse::single(
            BidiFunctionResponse::from_tool_result(
                "call-1",
                &tr,
                LiveThinkingLevel::Minimal,
                Some(FunctionResponseScheduling::WhenIdle),
            ),
            LiveThinkingLevel::Minimal,
        );
        let min_wire = min_resp.to_wire_json();
        assert_eq!(
            min_wire["toolResponse"]["functionResponses"][0]["scheduling"],
            "WHEN_IDLE"
        );
        assert_eq!(
            min_wire["toolResponse"]["functionResponses"][0]["response"]["output"],
            "2 windows open"
        );

        // In LOW / MEDIUM / HIGH mode, scheduling MUST NEVER be emitted
        for level in [
            LiveThinkingLevel::Low,
            LiveThinkingLevel::Medium,
            LiveThinkingLevel::High,
        ] {
            let resp = BidiToolResponse::single(
                BidiFunctionResponse::from_tool_result(
                    "call-2",
                    &tr,
                    level,
                    Some(FunctionResponseScheduling::Interrupt),
                ),
                level,
            );
            let wire = resp.to_wire_json();
            assert!(
                wire["toolResponse"]["functionResponses"][0]
                    .get("scheduling")
                    .is_none(),
                "scheduling leaked in {level:?} mode"
            );
        }
    }

    #[test]
    fn invalid_composer_reports_no_action_without_exposing_the_page() {
        let mut result = ToolResult {
            name: "browser_act".into(),
            args: json!({}),
            risk: RiskClass::Safe,
            ok: false,
            exec_ms: 2,
            summary: "blocked".into(),
            data: Some(json!({"status":"blocked", "steps":0,
                "approval_requested":false,"aborted_injection":false,"final_title":"private title",
                "summary":"Stopped: rejected invalid browser step (type_text target '25' is not in current snapshot allowlist)."})),
        };
        let response = |r: &ToolResult| {
            BidiFunctionResponse::from_tool_result("call", r, LiveThinkingLevel::Minimal, None)
                .response
        };
        assert!(response(&result)["output"]
            .as_str()
            .unwrap()
            .contains("Nothing was typed"));
        assert!(response(&result).get("data").is_none());
        result.data.as_mut().unwrap()["approval_requested"] = json!(true);
        assert_eq!(response(&result)["output"], "blocked");
    }

    #[test]
    fn parses_all_server_message_variants_and_base64_audio() {
        let pcm = vec![1000i16, -1000i16, 32767i16, -32768i16];
        let pcm_bytes = i16_slice_to_le_bytes(&pcm);
        let b64 = encode_base64(&pcm_bytes);
        assert_eq!(decode_base64(&b64).unwrap(), pcm_bytes);
        assert!(decode_base64("abc").is_err());
        assert!(decode_base64("ab=c").is_err());
        assert!(decode_base64("!!!!").is_err());

        let raw = json!({
            "serverContent": {
                "modelTurn": {
                    "parts": [
                        { "thought": true, "text": "hidden chain of thought" },
                        { "text": "Hello!" },
                        { "inlineData": { "mimeType": "audio/pcm;rate=24000", "data": b64 } }
                    ]
                },
                "turnComplete": true,
                "interrupted": false,
                "generationComplete": true,
                "inputTranscription": { "text": "hey there" },
                "outputTranscription": { "text": "Hello!" },
                "interactionStatus": "INTERACTION_STATUS_SPEAKING"
            },
            "usageMetadata": {
                "promptTokenCount": 42,
                "responseTokenCount": 19,
                "totalTokenCount": 61
            }
        })
        .to_string();

        let msgs = parse_server_messages(&raw).unwrap();
        assert_eq!(msgs.len(), 2);
        match &msgs[0] {
            BidiServerMessage::ServerContent(sc) => {
                assert!(sc.turn_complete);
                assert!(sc.generation_complete);
                assert!(!sc.interrupted);
                assert_eq!(sc.audio_chunks, vec![pcm_bytes]);
                assert_eq!(sc.text_parts, vec!["Hello!".to_string()]);
                assert_eq!(sc.input_transcription.as_deref(), Some("hey there"));
                assert_eq!(sc.output_transcription.as_deref(), Some("Hello!"));
                assert_eq!(
                    sc.interaction_status.as_deref(),
                    Some("INTERACTION_STATUS_SPEAKING")
                );
            }
            other => panic!("expected ServerContent, got {other:?}"),
        }
        assert_eq!(
            msgs[1],
            BidiServerMessage::UsageMetadata(LiveUsageMetadata {
                prompt_tokens: Some(42),
                completion_tokens: Some(19),
                total_tokens: Some(61),
                cached_tokens: None,
                breakdown: Default::default(),
            })
        );

        let cancel_msgs =
            parse_server_messages(r#"{"toolCallCancellation":{"ids":["c1","c2"]}}"#).unwrap();
        assert_eq!(
            cancel_msgs,
            vec![BidiServerMessage::ToolCallCancellation(vec![
                "c1".to_string(),
                "c2".to_string()
            ])]
        );

        let go_away = parse_server_messages(r#"{"goAway":{"timeLeft":"15s"}}"#).unwrap();
        assert_eq!(
            go_away,
            vec![BidiServerMessage::GoAway {
                time_left: Some("15s".to_string())
            }]
        );
    }
}
