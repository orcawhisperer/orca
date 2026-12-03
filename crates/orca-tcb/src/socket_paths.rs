//! Canonical Layer-0 Unix domain socket path resolution for `orcad` and `orca-browser-host`.
//!
//! Architectural invariant: zero upward dependencies (depends ONLY on `std` and
//! [`crate::fs_safe`]).

use std::path::PathBuf;

/// Returns the calling process's effective Unix user ID (`geteuid(2)` on Unix, `1000` elsewhere).
pub fn current_effective_uid() -> u32 {
    #[cfg(unix)]
    {
        crate::fs_safe::current_euid()
    }
    #[cfg(not(unix))]
    {
        1000
    }
}

/// Returns the default Unix domain socket path for the `orcad` <-> `orca-browser-host` bridge:
/// `$XDG_RUNTIME_DIR/orca/browser.sock`, falling back to `/tmp/orca-<euid>/browser.sock`.
pub fn default_browser_socket_path() -> PathBuf {
    if let Ok(runtime) = std::env::var("XDG_RUNTIME_DIR") {
        if !runtime.is_empty() {
            return PathBuf::from(runtime).join("orca").join("browser.sock");
        }
    }
    PathBuf::from(format!("/tmp/orca-{}", current_effective_uid())).join("browser.sock")
}

/// Returns the default Unix domain socket path for `orcad` <-> `orca-ctl` IPC:
/// `$XDG_RUNTIME_DIR/orca.sock`, falling back to `/tmp/orca.sock`.
pub fn default_socket_path() -> PathBuf {
    if let Ok(runtime) = std::env::var("XDG_RUNTIME_DIR") {
        if !runtime.is_empty() {
            return PathBuf::from(runtime).join("orca.sock");
        }
    }
    PathBuf::from("/tmp/orca.sock")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn socket_paths_end_with_expected_filenames() {
        let browser = default_browser_socket_path();
        assert_eq!(
            browser.file_name().and_then(|n| n.to_str()),
            Some("browser.sock")
        );

        let daemon = default_socket_path();
        assert_eq!(
            daemon.file_name().and_then(|n| n.to_str()),
            Some("orca.sock")
        );
    }

    #[cfg(unix)]
    #[test]
    fn current_effective_uid_matches_fs_safe_euid() {
        assert_eq!(current_effective_uid(), crate::fs_safe::current_euid());
    }
}
