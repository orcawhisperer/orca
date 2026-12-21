//! Native `gemini-4-live` bidirectional voice engine (`Cloud` runtime mode).
//!
//! Architecture:
//! - [`ws`]: Zero-new-crate, zero-`unsafe` RFC 6455 client-only WebSocket over `tokio-rustls` +
//!   `rustls` (`ring`) + `webpki-roots` (`wss://` strictly enforced in production, API key passed
//!   only via `x-goog-api-key` header).
//! - [`protocol`]: Typed `BidiGenerateContent` setup, realtime PCM audio, tool calling, context
//!   update, and server content messages enforcing `gemini-4-live` thinking & scheduling rules.
//! - [`session`]: Pure Sans-IO deterministic [`session::LiveSessionMachine`] enforcing the
//!   `1008`-safe blocking-call mic-gating invariant, barge-in interruption, tool cancellation,
//!   voice mode-switch / exit detection, and idle teardown.
//! - [`bridge`]: Full-duplex PipeWire (`pw-record` 16 kHz / `pw-play` 24 kHz) + local
//!   `LlmTurnPolicy` + `ActionExecutor` + UI/ledger bridge with hard `Cloud`-mode gating.
//!
//! Module DAG invariant: no module inside `src/lib.rs` may import `crate::live`; only `src/daemon/`
//! consumes this subsystem.

pub mod bridge;
mod continuity;
mod interactions;
pub mod protocol;
mod review;
pub use review::PostListener;
pub mod session;
pub mod ws;

use std::time::Duration;

use thiserror::Error;

use crate::types::RuntimeMode;

pub use bridge::{
    connect_and_setup_live_session, run_cloud_live_session, LiveBridgeParams, LivePrewarmParams,
    PrewarmedLiveSession, DEFAULT_PREWARM_MAX_AGE, DEFAULT_SETUP_TIMEOUT,
};
pub use continuity::{LiveContinuity, LiveThreadView};
pub use protocol::{
    BidiClientMessage, BidiServerMessage, BidiSetup, LiveThinkingLevel, DEFAULT_LIVE_WS_ENDPOINT,
};
pub use session::{LiveCloseReason, LiveEffect, LiveMachineConfig, LiveSessionMachine};

/// Typed error for the native `gemini-4-live` voice engine.
///
/// Security invariant: error messages NEVER contain raw API keys or secrets.
#[derive(Debug, Error)]
pub enum LiveError {
    #[error("cloud live mode is not active (refusing network access outside RuntimeMode::Cloud)")]
    NotInCloudMode,
    #[error("GEMINI_API_KEY is missing or empty")]
    MissingApiKey,
    #[error("invalid live session configuration: {0}")]
    InvalidConfig(String),
    #[error("live WebSocket connection failed: {0}")]
    Connect(String),
    #[error("live WebSocket TLS error: {0}")]
    Tls(String),
    #[error("live WebSocket handshake rejected with HTTP {status}: {reason}")]
    HttpHandshakeStatus { status: u16, reason: String },
    #[error("live WebSocket protocol error: {0}")]
    Protocol(String),
    #[error("live WebSocket transport error: {0}")]
    Transport(String),
    #[error("timed out waiting for Gemini Live setupComplete")]
    SetupTimeout,
    #[error("Gemini Live closed before setupComplete (code={code:?}): {reason}")]
    ClosedBeforeSetup { code: Option<u16>, reason: String },
    #[error("live audio pipeline error: {0}")]
    Audio(String),
}

impl LiveError {
    /// Returns `true` when the failure occurred BEFORE `setupComplete` was acknowledged, meaning
    /// the daemon can seamlessly fall back to the local ASR + `BrainProvider` + local TTS Hybrid
    /// pipeline with zero lost user audio.
    pub fn is_pre_setup_failure(&self) -> bool {
        matches!(
            self,
            Self::NotInCloudMode
                | Self::MissingApiKey
                | Self::InvalidConfig(_)
                | Self::Connect(_)
                | Self::Tls(_)
                | Self::HttpHandshakeStatus { .. }
                | Self::SetupTimeout
                | Self::ClosedBeforeSetup { .. }
        )
    }
}

/// High-level configuration snapshot for a `gemini-4-live` session (secret-free `Debug`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveSessionConfig {
    pub endpoint_url: String,
    pub model: String,
    pub voice: String,
    pub thinking_level: LiveThinkingLevel,
    pub idle_timeout: Duration,
    pub connect_timeout: Duration,
    pub setup_timeout: Duration,
    pub single_turn: bool,
}

impl Default for LiveSessionConfig {
    fn default() -> Self {
        Self {
            endpoint_url: DEFAULT_LIVE_WS_ENDPOINT.to_string(),
            model: "gemini-4-live".to_string(),
            voice: "Aoede".to_string(),
            thinking_level: LiveThinkingLevel::Minimal,
            idle_timeout: Duration::from_secs(45),
            connect_timeout: ws::DEFAULT_CONNECT_TIMEOUT,
            setup_timeout: Duration::from_secs(5),
            single_turn: false,
        }
    }
}

/// Clean terminal outcome returned by [`run_cloud_live_session`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiveSessionOutcome {
    IdleTimeout {
        turns_completed: u32,
    },
    ExitPhrase {
        turns_completed: u32,
    },
    ConversationDisabled {
        turns_completed: u32,
    },
    SingleTurnComplete {
        turns_completed: u32,
    },
    ModeSwitch {
        target_mode: RuntimeMode,
        turns_completed: u32,
    },
    UserCancelled {
        turns_completed: u32,
    },
    GoAway {
        time_left: Option<String>,
        turns_completed: u32,
    },
    RemoteClosed {
        code: Option<u16>,
        reason: String,
        turns_completed: u32,
    },
}

impl LiveSessionOutcome {
    pub fn from_close_reason(reason: LiveCloseReason, turns_completed: u32) -> Self {
        match reason {
            LiveCloseReason::IdleTimeout => Self::IdleTimeout { turns_completed },
            LiveCloseReason::ExitPhrase => Self::ExitPhrase { turns_completed },
            LiveCloseReason::ConversationDisabled => Self::ConversationDisabled { turns_completed },
            LiveCloseReason::SingleTurnComplete => Self::SingleTurnComplete { turns_completed },
            LiveCloseReason::ModeSwitch(target_mode) => Self::ModeSwitch {
                target_mode,
                turns_completed,
            },
            LiveCloseReason::UserCancelled => Self::UserCancelled { turns_completed },
            LiveCloseReason::GoAway { time_left } => Self::GoAway {
                time_left,
                turns_completed,
            },
            LiveCloseReason::RemoteClosed { code, reason } => Self::RemoteClosed {
                code,
                reason,
                turns_completed,
            },
        }
    }
}
