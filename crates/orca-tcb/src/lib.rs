//! Layer-0 Trusted Computing Base (TCB) for Orca.
//!
//! Compiler-enforced architectural boundary: this crate depends ONLY on `std` and `libc` and can
//! NEVER import higher-level modules from the root `orca` crate.

pub mod codec;
pub mod fs_safe;
pub mod socket_paths;
