pub mod a2ui;
pub mod actions;
pub mod activity;
pub mod asr;
pub mod audio;
pub mod audio_level;
pub mod boottime;
pub mod brain;
pub mod browser;
pub mod codec;
pub mod config;
pub mod context;
pub mod decisions;
pub mod discourse;
pub mod duplex;
pub mod embed;
pub mod endpointing;
pub mod events;
pub mod files;
pub mod fs_safe;
#[deprecated(
    since = "0.5.0",
    note = "Use `orca::brain` directly; legacy `orca::gemini` compatibility shim is scheduled for removal in v0.6.0."
)]
pub mod gemini;
pub mod guide;
pub mod harness;
pub mod ipc;
pub mod jobs;
pub mod ledger;
pub mod live;
pub mod memory;
mod memory_intent;
pub mod metrics;
pub mod ort_runtime;
pub mod os_tools;
pub mod proc;
pub mod projects;
pub mod quota;
pub mod router_t0;
pub mod timing;
pub mod tool_policy;
pub mod tts;
pub mod types;
pub mod ui_state;
mod utterance;
pub mod vision;
pub mod wake;
pub mod worktree;
