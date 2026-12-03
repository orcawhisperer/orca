//! Layer-0 Trusted Computing Base (TCB) re-exports from [`orca_tcb::fs_safe`] plus
//! thin `tokio::process::Command` adapter wrapper.
//!
//! Architectural invariant: this module is a pure Layer-0 leaf (`Ce = 0` internal crate
//! dependencies). It NEVER imports any other `crate::*` module, and its core implementation
//! lives in the separate `orca-tcb` workspace crate so `rustc` mechanically enforces the
//! zero-upward-dependency boundary.

pub use orca_tcb::fs_safe::*;

/// Attaches `PR_SET_PDEATHSIG(SIGKILL)` via `pre_exec` on Linux so a child subprocess is
/// terminated immediately by the kernel if its parent dies unexpectedly.
#[cfg(target_os = "linux")]
pub fn attach_pdeathsig_sigkill(cmd: &mut tokio::process::Command) {
    orca_tcb::fs_safe::attach_pdeathsig_sigkill_std(cmd.as_std_mut());
}
