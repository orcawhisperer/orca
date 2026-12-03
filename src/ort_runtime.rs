//! Layer-0 ONNX Runtime dynamic loader, shared model download specification, and glibc heap
//! trimming helper.
//!
//! Architectural invariant: this module is a pure Layer-0 leaf (`Ce = 0` internal crate
//! dependencies). It NEVER imports any other `crate::*` module.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use tracing::info;

/// System ONNX Runtime shared library path (preferred over third-party app bundles).
pub const SYSTEM_ORT_DYLIB_PATH: &str = "/usr/lib/libonnxruntime.so";

/// Bundled Superwhisper ONNX Runtime shared library path (used only as final fallback).
pub const DEFAULT_ORT_DYLIB_PATH: &str = "/opt/superwhisper/lib/libonnxruntime.so";

static ORT_INIT_RESULT: OnceLock<Result<PathBuf, String>> = OnceLock::new();

/// Metadata for downloading an ONNX model file on user command.
#[derive(Debug, Clone, Copy)]
pub struct ModelDownloadSpec {
    pub filename: &'static str,
    pub url: &'static str,
    pub description: &'static str,
}

/// Initializes ONNX Runtime dynamically once per process.
///
/// Resolution order:
/// 1. `ORT_DYLIB_PATH` environment variable (if set and non-empty)
/// 2. Explicit `configured_path` (if non-empty)
/// 3. `/usr/lib/libonnxruntime.so` (system ONNX Runtime package)
/// 4. `~/.local/share/orca/lib/libonnxruntime.so` (user-local Orca ORT copy)
/// 5. `/opt/superwhisper/lib/libonnxruntime.so` (Superwhisper fallback)
pub fn ensure_ort_initialized(configured_path: &Path) -> Result<PathBuf, String> {
    ORT_INIT_RESULT
        .get_or_init(|| {
            let candidates = resolve_ort_candidates(configured_path);
            let Some(chosen) = candidates.iter().find(|p| p.is_file()).cloned() else {
                let checked = candidates
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(format!("libonnxruntime.so not found (checked {checked})"));
            };

            let builder = ort::init_from(&chosen).map_err(|err| {
                format!(
                    "failed to load ONNX Runtime from {}: {err}",
                    chosen.display()
                )
            })?;
            let _ = builder.with_name("orca").commit();
            info!(ort_dylib = %chosen.display(), "initialized ONNX Runtime dynamically");
            Ok(chosen)
        })
        .clone()
}

/// Returns the cached fatal ONNX Runtime initialization error, if [`ensure_ort_initialized`]
/// has already failed in this process. Never triggers dynamic library loading.
pub fn ort_init_error() -> Option<String> {
    ORT_INIT_RESULT
        .get()
        .and_then(|res| res.as_ref().err().cloned())
}

/// Computes the ordered `libonnxruntime.so` candidate paths for dynamic loading.
pub fn resolve_ort_candidates(configured_path: &Path) -> Vec<PathBuf> {
    resolve_ort_candidates_with_env(
        configured_path,
        std::env::var("ORT_DYLIB_PATH").ok().as_deref(),
        std::env::var("XDG_DATA_HOME").ok().as_deref(),
        std::env::var("HOME").ok().as_deref(),
    )
}

/// Pure helper computing ordered `libonnxruntime.so` candidates from explicit environment values.
pub(crate) fn resolve_ort_candidates_with_env(
    configured_path: &Path,
    env_ort_path: Option<&str>,
    xdg_data_home: Option<&str>,
    home: Option<&str>,
) -> Vec<PathBuf> {
    let mut out = Vec::with_capacity(5);
    let mut push_unique = |path: PathBuf| {
        if !path.as_os_str().is_empty() && !out.contains(&path) {
            out.push(path);
        }
    };

    if let Some(env_path) = env_ort_path.map(str::trim).filter(|s| !s.is_empty()) {
        push_unique(PathBuf::from(env_path));
    }
    if !configured_path.as_os_str().is_empty() {
        push_unique(configured_path.to_path_buf());
    }
    push_unique(PathBuf::from(SYSTEM_ORT_DYLIB_PATH));

    if let Some(xdg) = xdg_data_home.map(str::trim).filter(|s| !s.is_empty()) {
        push_unique(
            PathBuf::from(xdg)
                .join("orca")
                .join("lib")
                .join("libonnxruntime.so"),
        );
    } else if let Some(h) = home.map(str::trim).filter(|s| !s.is_empty()) {
        push_unique(
            PathBuf::from(h)
                .join(".local")
                .join("share")
                .join("orca")
                .join("lib")
                .join("libonnxruntime.so"),
        );
    }

    push_unique(PathBuf::from(DEFAULT_ORT_DYLIB_PATH));
    out
}

/// Returns freed glibc heap pages back to the OS immediately after dropping a heavy ONNX
/// Runtime session so idle RSS does not stay pinned in glibc arenas (no-op on non-glibc targets).
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub fn trim_glibc_heap() {
    // SAFETY: `libc::malloc_trim(0)` is a thread-safe glibc heap-trimming hint taking no pointers.
    unsafe {
        let _ = libc::malloc_trim(0);
    }
}

/// No-op heap trim fallback on non-glibc targets.
#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
pub fn trim_glibc_heap() {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_ort_candidates_respects_precedence_and_deduplicates() {
        let candidates = resolve_ort_candidates_with_env(
            Path::new("/custom/libonnxruntime.so"),
            Some("/env/libonnxruntime.so"),
            None,
            Some("/home/tester"),
        );
        assert_eq!(
            candidates,
            vec![
                PathBuf::from("/env/libonnxruntime.so"),
                PathBuf::from("/custom/libonnxruntime.so"),
                PathBuf::from(SYSTEM_ORT_DYLIB_PATH),
                PathBuf::from("/home/tester/.local/share/orca/lib/libonnxruntime.so"),
                PathBuf::from(DEFAULT_ORT_DYLIB_PATH),
            ]
        );
    }

    #[test]
    fn trim_glibc_heap_is_safe_and_idempotent() {
        trim_glibc_heap();
        trim_glibc_heap();
    }
}
