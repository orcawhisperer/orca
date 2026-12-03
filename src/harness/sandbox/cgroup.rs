//! Transient `systemd-run --user --scope` OOM cgroup isolation and Linux `PR_SET_PDEATHSIG`
//! child lifecycle wrapping for delegated harness workers.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use tracing::{debug, info};

#[cfg(target_os = "linux")]
use crate::fs_safe;
use crate::fs_safe::resolve_true_bin;
use crate::harness::{find_in_path, is_executable_file};

use super::env::scrub_std_child_env;
use super::HarnessKind;

/// Cached one-time availability probe for user `systemd-run --user --scope` isolation.
static SYSTEMD_SCOPE_PROBE: OnceLock<Option<PathBuf>> = OnceLock::new();

/// Maximum duration to wait for the one-time `systemd-run --user --scope` smoke probe.
const SYSTEMD_SCOPE_PROBE_TIMEOUT: Duration = Duration::from_secs(2);

/// Scope unit properties applied to every delegated worker transient `.scope` so `systemd-oomd`
/// reaps a runaway worker without killing `orcad.service`.
///
/// NOTE: Do NOT add `OOMScoreAdjust=...` — `systemd-run --scope` rejects `OOMScoreAdjust` as an
/// unknown assignment on `.scope` units.
const SYSTEMD_SCOPE_OOM_PROPERTIES: &[&str] = &[
    "--property=ManagedOOMSwap=kill",
    "--property=ManagedOOMMemoryPressure=kill",
    "--property=OOMPolicy=kill",
];

fn has_non_empty_xdg_runtime_dir() -> bool {
    std::env::var_os("XDG_RUNTIME_DIR")
        .is_some_and(|v| !v.is_empty() && v.to_str().is_none_or(|s| !s.trim().is_empty()))
}

/// Resolves the host `systemd-run` binary (`/usr/bin/systemd-run` or `$PATH` lookup).
pub fn resolve_systemd_run_bin() -> Option<PathBuf> {
    let standard = PathBuf::from("/usr/bin/systemd-run");
    if is_executable_file(&standard) {
        return Some(standard);
    }
    find_in_path("systemd-run")
}

pub(super) fn build_systemd_scope_probe_command(systemd_run_bin: &Path) -> std::process::Command {
    let mut cmd = std::process::Command::new(systemd_run_bin);
    cmd.args(["--user", "--scope", "--quiet", "--expand-environment=no"])
        .args(SYSTEMD_SCOPE_OOM_PROPERTIES)
        .arg("--")
        .arg(resolve_true_bin())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    scrub_std_child_env(&mut cmd);
    cmd
}

/// Runs a fast, bounded smoke probe (`systemd-run --user --scope --quiet --expand-environment=no ... -- /usr/bin/true`)
/// to verify transient user `.scope` cgroup isolation with `--expand-environment=no` and OOM
/// properties works on this host.
///
/// Including `--expand-environment=no` in the probe ensures older systemd (< 254) that rejects
/// the flag fails the probe cleanly and falls back to running without a scope wrapper instead of
/// failing later at job launch.
pub fn probe_systemd_scope_binary(systemd_run_bin: &Path) -> bool {
    if !is_executable_file(systemd_run_bin) || !has_non_empty_xdg_runtime_dir() {
        return false;
    }
    let mut cmd = build_systemd_scope_probe_command(systemd_run_bin);

    let Ok(mut child) = cmd.spawn() else {
        return false;
    };
    let deadline = Instant::now() + SYSTEMD_SCOPE_PROBE_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return status.success(),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return false;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return false;
            }
        }
    }
}

/// Probes host `systemd-run --user --scope` availability once and caches the resolved binary path.
///
/// Returns `Some(systemd_run_bin)` iff `XDG_RUNTIME_DIR` is non-empty and the bounded transient
/// `.scope` probe exits `0`; otherwise returns `None` so CI, containers, and non-systemd hosts
/// fall back gracefully with zero errors.
pub fn probe_systemd_scope_available() -> Option<PathBuf> {
    SYSTEMD_SCOPE_PROBE
        .get_or_init(|| {
            if !has_non_empty_xdg_runtime_dir() {
                debug!("XDG_RUNTIME_DIR unset or empty; disabling systemd user scope wrapper");
                return None;
            }
            let Some(bin) = resolve_systemd_run_bin() else {
                debug!("systemd-run not found; disabling systemd user scope wrapper");
                return None;
            };
            if probe_systemd_scope_binary(&bin) {
                info!(
                    systemd_run = %bin.display(),
                    "systemd user transient scope cgroup isolation enabled for delegated workers"
                );
                Some(bin)
            } else {
                debug!(
                    systemd_run = %bin.display(),
                    "systemd user transient scope probe failed; falling back without scope wrapper"
                );
                None
            }
        })
        .clone()
}

/// Warms the one-time `systemd-run --user --scope` availability probe (`OnceLock`).
///
/// Intended to be called inside `tokio::task::spawn_blocking` during daemon startup so the
/// bounded (up to 2s) probe does not block a Tokio worker thread on the first delegated job.
pub fn warmup_systemd_scope_probe() {
    let _ = probe_systemd_scope_available();
}

/// Attaches `PR_SET_PDEATHSIG(SIGKILL)` via `pre_exec` on Linux so a child subprocess is
/// terminated immediately by the kernel if its parent dies unexpectedly.
#[cfg(target_os = "linux")]
pub(super) fn attach_pdeathsig(cmd: &mut tokio::process::Command) {
    fs_safe::attach_pdeathsig_sigkill(cmd);
}

/// Wraps `inner_cmd` in an isolated transient user systemd `.scope` via
/// `systemd-run --user --scope --quiet --expand-environment=no` with a static
/// `--description=Orca <harness> worker` so `systemd-oomd` reaps a runaway worker without killing
/// `orcad.service`, systemd >= 258 never expands `$VAR`/`${VAR}`/`$$` in delegated arguments, and
/// plaintext delegated goals are never leaked to the persistent systemd journal.
///
/// Copies `inner_cmd`'s program, arguments, `current_dir`, and ALL `env` / `env_remove` mutations
/// verbatim onto the wrapper command (preserving both secret scrubbing and user systemd bus env),
/// and re-attaches `PR_SET_PDEATHSIG(SIGKILL)` on Linux so parent-death cleanup is preserved.
pub fn wrap_command_with_systemd_scope(
    systemd_run_bin: &Path,
    harness: HarnessKind,
    inner_cmd: tokio::process::Command,
) -> tokio::process::Command {
    let mut uuid_buf = uuid::Uuid::encode_buffer();
    let short_id = &uuid::Uuid::new_v4().simple().encode_lower(&mut uuid_buf)[..8];
    let unit_name = format!("orca-worker-{}-{short_id}", harness.as_str());
    let description = format!("Orca {} worker", harness.as_str());

    let std_inner = inner_cmd.as_std();
    let mut wrapped = tokio::process::Command::new(systemd_run_bin);
    wrapped
        .args(["--user", "--scope", "--quiet", "--expand-environment=no"])
        .arg(format!("--unit={unit_name}"))
        .arg(format!("--description={description}"))
        .args(SYSTEMD_SCOPE_OOM_PROPERTIES)
        .arg("--")
        .arg(std_inner.get_program())
        .args(std_inner.get_args());

    if let Some(cwd) = std_inner.get_current_dir() {
        wrapped.current_dir(cwd);
    }

    for (key, val) in std_inner.get_envs() {
        match val {
            Some(v) => {
                wrapped.env(key, v);
            }
            None => {
                wrapped.env_remove(key);
            }
        }
    }

    #[cfg(target_os = "linux")]
    attach_pdeathsig(&mut wrapped);

    info!(
        unit = %unit_name,
        harness = harness.as_str(),
        "wrapping delegated worker in transient systemd scope"
    );

    wrapped
}
