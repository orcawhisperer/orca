//! Child environment scrubbing and `orcad`-owned per-harness credential allow/deny policy.

use std::ffi::{OsStr, OsString};

use crate::types::is_valid_env_var_name;

use super::{HarnessKind, SandboxConfig};

/// Computed environment-scrubbing and optional dedicated-key injection plan for a child process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HarnessEnvPlan {
    /// Environment variable names to remove via `Command::env_remove` and `bwrap --unsetenv`.
    pub remove_keys: Vec<OsString>,
    /// Optional value injected strictly via `Command::env("GEMINI_API_KEY", ...)` (NEVER in argv)
    /// when `agy_gemini_api_key_env` provides a dedicated key for `HarnessKind::Agy`.
    pub inject_gemini_api_key: Option<OsString>,
}

fn push_unique_os_key(keys: &mut Vec<OsString>, key: OsString) {
    if !keys.iter().any(|existing| existing == &key) {
        keys.push(key);
    }
}

/// Computes the strict `orcad`-owned environment plan for `harness` given `config`:
/// - ALWAYS strips `GOOGLE_API_KEY`, `ANTHROPIC_WORKSPACE_ID`, `OPENROUTER_API_KEY`,
///   `OLLAMA_API_KEY`, and every currently set `ORCA_*` key.
/// - ALWAYS strips any configured `agy_gemini_api_key_env` key from ALL harnesses (except when
///   `agy_gemini_api_key_env == "GEMINI_API_KEY"` for `Agy`).
/// - Strips `GEMINI_API_KEY` for `Claude`, `Codex`, `None`, and default `Agy`.
/// - For `HarnessKind::Agy` ONLY:
///   - If `agy_gemini_api_key_env` is configured (valid ASCII `[A-Z0-9_]+`): reads that dedicated
///     host env var; if non-empty, injects its value as `GEMINI_API_KEY` (replacing any parent
///     `GEMINI_API_KEY` without ever leaking it on argv); if unset/empty, fails closed and scrubs
///     `GEMINI_API_KEY` so `orcad`'s primary key is never silently exposed.
///   - Else if `agy_pass_gemini_api_key` is `true`: preserves parent `GEMINI_API_KEY`.
/// - Strips `ANTHROPIC_API_KEY` for ALL harnesses and plain children unless
///   `harness == Some(HarnessKind::Claude) && config.claude_pass_anthropic_api_key`.
/// - Strips `OPENAI_API_KEY` for ALL harnesses and plain children unless
///   `harness == Some(HarnessKind::Codex) && config.codex_pass_openai_api_key`.
/// - Strips every validated entry in `config.extra_scrub_env_vars` (deduplicated) unless equal to
///   an explicitly opted-in pass-through key for that exact harness.
/// - When `harness.is_some()` (delegated coding harnesses `agy`/`claude`/`codex`), ALSO strips
///   `GITHUB_TOKEN`, `GH_TOKEN`, `SSH_AUTH_SOCK`, and every currently set ambient environment
///   variable matching `AWS_*`, `*_API_KEY`, `*_SECRET`, `*_SECRET_KEY`, `*_ACCESS_KEY`, or
///   `*_TOKEN` (excluding opted-in pass-through keys for that harness and `XDG_*` session vars).
pub fn resolve_harness_env_plan(
    harness: Option<HarnessKind>,
    config: &SandboxConfig,
) -> HarnessEnvPlan {
    let dedicated_name = config.validated_agy_gemini_api_key_env();

    let (preserve_gemini_key, inject_gemini_api_key) = if harness == Some(HarnessKind::Agy) {
        if let Some(var_name) = dedicated_name {
            match std::env::var_os(var_name)
                .filter(|v| !v.is_empty() && v.to_str().is_none_or(|s| !s.trim().is_empty()))
            {
                Some(val) => (true, Some(val)),
                None => (false, None),
            }
        } else {
            (config.agy_pass_gemini_api_key, None)
        }
    } else {
        (false, None)
    };

    let preserve_anthropic_key =
        harness == Some(HarnessKind::Claude) && config.claude_pass_anthropic_api_key;
    let preserve_openai_key =
        harness == Some(HarnessKind::Codex) && config.codex_pass_openai_api_key;

    let is_opted_in_passthrough = |name: &str| -> bool {
        (preserve_gemini_key && name == "GEMINI_API_KEY")
            || (preserve_anthropic_key && name == "ANTHROPIC_API_KEY")
            || (preserve_openai_key && name == "OPENAI_API_KEY")
    };

    let mut remove_keys: Vec<OsString> = Vec::with_capacity(12 + config.extra_scrub_env_vars.len());
    if !preserve_gemini_key {
        push_unique_os_key(&mut remove_keys, OsString::from("GEMINI_API_KEY"));
    }
    push_unique_os_key(&mut remove_keys, OsString::from("GOOGLE_API_KEY"));
    if !preserve_anthropic_key {
        push_unique_os_key(&mut remove_keys, OsString::from("ANTHROPIC_API_KEY"));
    }
    push_unique_os_key(&mut remove_keys, OsString::from("ANTHROPIC_WORKSPACE_ID"));
    if !preserve_openai_key {
        push_unique_os_key(&mut remove_keys, OsString::from("OPENAI_API_KEY"));
    }
    push_unique_os_key(&mut remove_keys, OsString::from("OPENROUTER_API_KEY"));
    push_unique_os_key(&mut remove_keys, OsString::from("OLLAMA_API_KEY"));
    if let Some(var_name) = dedicated_name {
        if !(preserve_gemini_key && var_name == "GEMINI_API_KEY") {
            push_unique_os_key(&mut remove_keys, OsString::from(var_name));
        }
    }
    for var_name in &config.extra_scrub_env_vars {
        if is_valid_env_var_name(var_name) && !is_opted_in_passthrough(var_name) {
            push_unique_os_key(&mut remove_keys, OsString::from(var_name));
        }
    }

    // Union all daemon-wide Orca scrubbed keys from `crate::proc` (base provider keys, `ORCA_*`,
    // and any custom `[brain].api_key_env` / `[jobs].agy_gemini_api_key_env` registered via
    // `crate::proc::register_extra_scrubbed_env_var`), while honoring opted-in harness
    // pass-throughs for the active harness.
    for key in crate::proc::collect_orca_scrubbed_env_keys() {
        let exempted = key.to_str().is_some_and(is_opted_in_passthrough);
        if !exempted {
            push_unique_os_key(&mut remove_keys, key);
        }
    }

    let scrub_delegated_ambient = harness.is_some();
    if scrub_delegated_ambient {
        for key in ["GITHUB_TOKEN", "GH_TOKEN", "SSH_AUTH_SOCK"] {
            push_unique_os_key(&mut remove_keys, OsString::from(key));
        }
    }

    for (k, _) in std::env::vars_os() {
        if is_orca_env_key(&k) {
            push_unique_os_key(&mut remove_keys, k);
            continue;
        }
        if scrub_delegated_ambient && is_delegated_ambient_secret_key(&k) {
            let exempted = k.to_str().is_some_and(is_opted_in_passthrough);
            if !exempted {
                push_unique_os_key(&mut remove_keys, k);
            }
        }
    }

    HarnessEnvPlan {
        remove_keys,
        inject_gemini_api_key,
    }
}

/// Collects environment variable names that MUST be stripped for a child process according to
/// `orcad`-owned [`SandboxConfig`].
pub fn collect_scrubbed_env_keys_for_harness(
    harness: Option<HarnessKind>,
    config: &SandboxConfig,
) -> Vec<OsString> {
    resolve_harness_env_plan(harness, config).remove_keys
}

/// Collects all environment variable names that MUST be stripped from every non-allowlisted child:
/// `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`, `ANTHROPIC_WORKSPACE_ID`,
/// `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`, and every currently set `ORCA_*` key.
pub fn collect_scrubbed_env_keys() -> Vec<OsString> {
    collect_scrubbed_env_keys_for_harness(None, &SandboxConfig::default())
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

/// Returns `true` when an ambient environment variable name matches a sensitive credential pattern
/// (`AWS_*`, `*_API_KEY`, `*_SECRET`, `*_SECRET_KEY`, `*_ACCESS_KEY`, `*_TOKEN`) that must be
/// stripped from delegated coding harness subprocesses, while preserving non-secret desktop/session
/// variables such as `XDG_SESSION_TOKEN` and `XDG_ACTIVATION_TOKEN`.
fn is_delegated_ambient_secret_key(key: &OsStr) -> bool {
    let Some(name) = key.to_str() else {
        return false;
    };
    let upper = name.to_ascii_uppercase();
    if upper.starts_with("XDG_") {
        return false;
    }
    upper.starts_with("AWS_")
        || upper.ends_with("_API_KEY")
        || upper.ends_with("_SECRET")
        || upper.ends_with("_SECRET_KEY")
        || upper.ends_with("_ACCESS_KEY")
        || upper.ends_with("_TOKEN")
}

pub(super) fn apply_harness_env_plan(cmd: &mut tokio::process::Command, plan: &HarnessEnvPlan) {
    for key in &plan.remove_keys {
        cmd.env_remove(key);
    }
    if let Some(ref val) = plan.inject_gemini_api_key {
        cmd.env("GEMINI_API_KEY", val);
    }
}

fn apply_std_harness_env_plan(cmd: &mut std::process::Command, plan: &HarnessEnvPlan) {
    for key in &plan.remove_keys {
        cmd.env_remove(key);
    }
    if let Some(ref val) = plan.inject_gemini_api_key {
        cmd.env("GEMINI_API_KEY", val);
    }
}

/// Strips `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
/// `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`, and every `ORCA_*` environment variable from a
/// `tokio::process::Command`. Applied unconditionally even when `WorkerSandboxMode::Off`.
pub fn scrub_child_env(cmd: &mut tokio::process::Command) {
    for key in collect_scrubbed_env_keys() {
        cmd.env_remove(key);
    }
}

/// Harness-aware variant of [`scrub_child_env`]: enforces `orcad`-owned [`SandboxConfig`] policy,
/// always stripping `GOOGLE_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`, `ORCA_*`, any
/// dedicated `agy_gemini_api_key_env` var, and any custom `extra_scrub_env_vars`, while passing
/// `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, or `OPENAI_API_KEY` ONLY into their respective harness
/// when explicitly opted in.
pub fn scrub_child_env_for_harness(
    cmd: &mut tokio::process::Command,
    harness: Option<HarnessKind>,
    config: &SandboxConfig,
) {
    let plan = resolve_harness_env_plan(harness, config);
    apply_harness_env_plan(cmd, &plan);
}

/// Strips `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
/// `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`, and every `ORCA_*` environment variable from a
/// `std::process::Command`.
pub fn scrub_std_child_env(cmd: &mut std::process::Command) {
    for key in collect_scrubbed_env_keys() {
        cmd.env_remove(key);
    }
}

/// Harness-aware variant of [`scrub_std_child_env`].
pub fn scrub_std_child_env_for_harness(
    cmd: &mut std::process::Command,
    harness: Option<HarnessKind>,
    config: &SandboxConfig,
) {
    let plan = resolve_harness_env_plan(harness, config);
    apply_std_harness_env_plan(cmd, &plan);
}
