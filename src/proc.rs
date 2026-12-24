//! Centralized scrubbed subprocess constructors for `orcad`.
//!
//! Every child process spawned by Orca outside the harness-specific sandbox builder MUST go
//! through [`tokio_command`] or [`std_command`] (or apply [`scrub_orca_env_tokio`] /
//! [`scrub_orca_env_std`]) so Orca's provider API keys, all `ORCA_*` internal environment
//! variables, and any configured custom `[brain].api_key_env` secret are never leaked to
//! launched desktop apps, browsers, terminals, audio utilities, or OS tools.
//!
//! Normal desktop session variables (`WAYLAND_DISPLAY`, `XDG_*`, `PATH`, `HOME`,
//! `SSH_AUTH_SOCK`, etc.) are intentionally preserved here so user-launched desktop apps
//! continue working normally.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};

// As with credential environment names, protection lasts for the process
// lifetime. Changing providers cannot expose the old provider's key to a
// subsequent search or worker. Only validated, canonical paths are registered.
static PROVIDER_FILES: OnceLock<RwLock<Vec<PathBuf>>> = OnceLock::new();

pub(crate) fn register_provider_file(path: PathBuf) {
    let mut files = PROVIDER_FILES
        .get_or_init(Default::default)
        .write()
        .unwrap_or_else(|e| e.into_inner());
    if !files.contains(&path) {
        files.push(path);
    }
}

pub(crate) fn protected_files() -> Vec<PathBuf> {
    PROVIDER_FILES
        .get()
        .map(|files| files.read().unwrap_or_else(|e| e.into_inner()).clone())
        .unwrap_or_default()
}

pub(crate) fn is_provider_file(canonical: &Path) -> bool {
    PROVIDER_FILES.get().is_some_and(|files| {
        files
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|file| file == canonical)
    })
}

/// Static provider secret environment variable names scrubbed from every child process.
pub const ORCA_SCRUBBED_ENV_KEYS: &[&str] = &[
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_WORKSPACE_ID",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "OLLAMA_API_KEY",
];

static EXTRA_SCRUBBED_ENV_VARS: OnceLock<RwLock<Vec<String>>> = OnceLock::new();

fn extra_scrubbed_env_lock() -> &'static RwLock<Vec<String>> {
    EXTRA_SCRUBBED_ENV_VARS.get_or_init(|| RwLock::new(Vec::new()))
}

/// Registers an additional environment variable name (such as a custom `[brain].api_key_env`)
/// to be scrubbed from every child process spawned via [`tokio_command`] / [`std_command`] or
/// [`scrub_orca_env_tokio`] / [`scrub_orca_env_std`].
///
/// Blank or malformed names (containing `=` or NUL) are ignored; duplicate names are deduplicated.
pub fn register_extra_scrubbed_env_var(name: impl AsRef<str>) {
    let trimmed = name.as_ref().trim();
    if trimmed.is_empty() || trimmed.contains('=') || trimmed.contains('\0') {
        return;
    }
    if ORCA_SCRUBBED_ENV_KEYS.contains(&trimmed) {
        return;
    }
    let mut guard = extra_scrubbed_env_lock()
        .write()
        .unwrap_or_else(|e| e.into_inner());
    if !guard.iter().any(|existing| existing == trimmed) {
        guard.push(trimmed.to_string());
    }
}

fn is_orca_env_key(key: &OsStr) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        key.as_bytes().starts_with(b"ORCA_")
    }
    #[cfg(not(unix))]
    {
        key.to_string_lossy().starts_with("ORCA_")
    }
}

fn push_unique_os_key(keys: &mut Vec<OsString>, key: OsString) {
    if !keys.iter().any(|existing| existing == &key) {
        keys.push(key);
    }
}

/// Collects every environment variable name scrubbed by [`scrub_orca_env_tokio`] and
/// [`scrub_orca_env_std`]: all [`ORCA_SCRUBBED_ENV_KEYS`], every currently set `ORCA_*`
/// variable, and every name registered via [`register_extra_scrubbed_env_var`].
pub fn collect_orca_scrubbed_env_keys() -> Vec<OsString> {
    let extras: Vec<String> = extra_scrubbed_env_lock()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();

    let mut keys = Vec::with_capacity(ORCA_SCRUBBED_ENV_KEYS.len() + extras.len() + 4);
    for &key in ORCA_SCRUBBED_ENV_KEYS {
        push_unique_os_key(&mut keys, OsString::from(key));
    }
    for key in extras {
        push_unique_os_key(&mut keys, OsString::from(key));
    }
    for (key, _) in std::env::vars_os() {
        if is_orca_env_key(&key) {
            push_unique_os_key(&mut keys, key);
        }
    }
    keys
}

/// Removes Orca's provider API keys, every currently set `ORCA_*` variable, and any registered
/// extra scrubbed env var from a [`tokio::process::Command`].
pub fn scrub_orca_env_tokio(cmd: &mut tokio::process::Command) {
    for key in collect_orca_scrubbed_env_keys() {
        cmd.env_remove(key);
    }
}

/// Removes Orca's provider API keys, every currently set `ORCA_*` variable, and any registered
/// extra scrubbed env var from a [`std::process::Command`].
pub fn scrub_orca_env_std(cmd: &mut std::process::Command) {
    for key in collect_orca_scrubbed_env_keys() {
        cmd.env_remove(key);
    }
}

/// Constructs a [`tokio::process::Command`] for `program` with Orca's secret environment
/// variables immediately scrubbed via [`scrub_orca_env_tokio`].
pub fn tokio_command(program: impl AsRef<OsStr>) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new(program);
    scrub_orca_env_tokio(&mut cmd);
    cmd
}

/// Audio children must also die on an ungraceful daemon exit. Tokio's
/// kill_on_drop alone cannot run after SIGKILL.
pub(crate) fn audio_command(program: impl AsRef<OsStr>) -> tokio::process::Command {
    let mut cmd = tokio_command(program);
    #[cfg(target_os = "linux")]
    crate::fs_safe::attach_pdeathsig_sigkill(&mut cmd);
    cmd
}

/// Constructs a [`std::process::Command`] for `program` with Orca's secret environment
/// variables immediately scrubbed via [`scrub_orca_env_std`].
pub fn std_command(program: impl AsRef<OsStr>) -> std::process::Command {
    let mut cmd = std::process::Command::new(program);
    scrub_orca_env_std(&mut cmd);
    cmd
}

#[cfg(test)]
pub(crate) static ENV_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct EnvRestoreGuard {
        saved: Vec<(String, Option<OsString>)>,
    }

    impl EnvRestoreGuard {
        fn set_vars(pairs: &[(&str, &str)]) -> Self {
            let mut saved = Vec::with_capacity(pairs.len());
            for &(k, v) in pairs {
                saved.push((k.to_string(), std::env::var_os(k)));
                std::env::set_var(k, v);
            }
            Self { saved }
        }
    }

    impl Drop for EnvRestoreGuard {
        fn drop(&mut self) {
            for (k, prev) in self.saved.drain(..).rev() {
                match prev {
                    Some(val) => std::env::set_var(&k, val),
                    None => std::env::remove_var(&k),
                }
            }
        }
    }

    fn parse_env_output(stdout: &str) -> HashMap<String, String> {
        stdout
            .lines()
            .filter_map(|line| {
                let (k, v) = line.split_once('=')?;
                Some((k.to_string(), v.to_string()))
            })
            .collect()
    }

    #[tokio::test]
    async fn tokio_and_std_commands_scrub_secrets_and_preserve_desktop_session() {
        let custom_key = "CUSTOM_BRAIN_API_KEY_PROC_UNIT_TEST";

        let expected_removed = [
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_WORKSPACE_ID",
            "OPENAI_API_KEY",
            "OPENROUTER_API_KEY",
            "OLLAMA_API_KEY",
            "ORCA_TEST_SECRET",
            custom_key,
        ];

        let (tokio_child, std_out) = {
            let _lock = ENV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            register_extra_scrubbed_env_var(custom_key);
            register_extra_scrubbed_env_var(custom_key);
            register_extra_scrubbed_env_var("");
            register_extra_scrubbed_env_var("BAD=KEY");
            register_extra_scrubbed_env_var("BAD\0KEY");

            let _env = EnvRestoreGuard::set_vars(&[
                ("GEMINI_API_KEY", "fake-gemini-secret-proc"),
                ("GOOGLE_API_KEY", "fake-google-secret-proc"),
                ("ANTHROPIC_API_KEY", "fake-anthropic-secret-proc"),
                ("ANTHROPIC_WORKSPACE_ID", "fake-workspace-id-proc"),
                ("OPENAI_API_KEY", "fake-openai-secret-proc"),
                ("OPENROUTER_API_KEY", "fake-openrouter-secret-proc"),
                ("OLLAMA_API_KEY", "fake-ollama-secret-proc"),
                ("ORCA_TEST_SECRET", "fake-orca-internal-secret"),
                (custom_key, "fake-custom-brain-secret"),
                ("WAYLAND_DISPLAY", "wayland-test-0"),
                ("XDG_SESSION_TYPE", "wayland"),
                ("SSH_AUTH_SOCK", "/tmp/test-ssh-auth.sock"),
                ("HARMLESS_DESKTOP_MARKER", "keep-me-123"),
            ]);

            let mut tokio_cmd = tokio_command("env");
            tokio_cmd
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
            let tokio_child = tokio_cmd.spawn().expect("tokio_command(env) should spawn");

            let std_out = std_command("env")
                .output()
                .expect("std_command(env) should execute");

            (tokio_child, std_out)
        };

        let tokio_out = tokio_child
            .wait_with_output()
            .await
            .expect("tokio_command(env) should execute");
        assert!(tokio_out.status.success());
        let tokio_stdout = String::from_utf8_lossy(&tokio_out.stdout);
        let tokio_map = parse_env_output(&tokio_stdout);

        assert!(std_out.status.success());
        let std_stdout = String::from_utf8_lossy(&std_out.stdout);
        let std_map = parse_env_output(&std_stdout);

        for (label, map, raw) in [
            ("tokio_command", &tokio_map, tokio_stdout.as_ref()),
            ("std_command", &std_map, std_stdout.as_ref()),
        ] {
            for key in expected_removed {
                assert!(
                    !map.contains_key(key),
                    "{label} leaked scrubbed env key {key}"
                );
            }
            assert!(
                !raw.contains("fake-gemini-secret-proc"),
                "{label} leaked value"
            );
            assert!(
                !raw.contains("fake-anthropic-secret-proc"),
                "{label} leaked value"
            );
            assert!(
                !raw.contains("fake-openai-secret-proc"),
                "{label} leaked value"
            );
            assert!(
                !raw.contains("fake-orca-internal-secret"),
                "{label} leaked value"
            );
            assert!(
                !raw.contains("fake-custom-brain-secret"),
                "{label} leaked value"
            );

            // Desktop session variables MUST be preserved.
            assert_eq!(
                map.get("WAYLAND_DISPLAY").map(String::as_str),
                Some("wayland-test-0")
            );
            assert_eq!(
                map.get("XDG_SESSION_TYPE").map(String::as_str),
                Some("wayland")
            );
            assert_eq!(
                map.get("SSH_AUTH_SOCK").map(String::as_str),
                Some("/tmp/test-ssh-auth.sock")
            );
            assert_eq!(
                map.get("HARMLESS_DESKTOP_MARKER").map(String::as_str),
                Some("keep-me-123")
            );
            assert!(map.contains_key("PATH"), "{label} must preserve PATH");
        }
    }
}
