//! Cohesive internal modules backing the `orcad` voice assistant daemon.

pub(crate) mod bridges;
pub(crate) mod calculation;
pub(crate) mod chat_note;
pub(crate) mod crash_triage;
pub(crate) mod draft;
pub(crate) mod file_surfaces;
pub(crate) mod input;
pub(crate) mod ipc_handler;
pub(crate) mod memory_review;
pub(crate) mod state;
pub(crate) mod surfaces;
pub(crate) mod turn;
pub(crate) mod ui_actions;
pub(crate) mod voice;

#[cfg(test)]
mod tests;
