//! Unprivileged `/usr/bin/pasta` loopback network isolation, [`PastaNetGuard`] RAII cleanup,
//! and the `NoNewPrivileges`-safe `bwrap` `--info-fd` / `--block-fd` PID-attach handshake.

#[cfg(target_os = "linux")]
use std::ffi::OsStr;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use tracing::{info, warn};

use crate::fs_safe::resolve_true_bin;
#[cfg(target_os = "linux")]
use crate::fs_safe::{self, probe_bwrap_available};
#[cfg(target_os = "linux")]
use crate::harness::HarnessError;
use crate::harness::{find_in_path, is_executable_file};

#[cfg(target_os = "linux")]
use super::bwrap::{build_bwrap_command_with_overlay, BwrapBuildOptions};
#[cfg(target_os = "linux")]
use super::cgroup::attach_pdeathsig;
#[cfg(all(target_os = "linux", not(test)))]
use super::cgroup::{probe_systemd_scope_available, wrap_command_with_systemd_scope};
#[cfg(unix)]
use super::current_euid;
use super::env::scrub_std_child_env;
#[cfg(any(target_os = "linux", test))]
use super::staging::create_private_dir;
#[cfg(target_os = "linux")]
use super::staging::open_regular_file_nofollow;
use super::SandboxSpec;
#[cfg(target_os = "linux")]
use super::{ChildStdio, SpawnedSandboxedChild};

/// Cached one-time availability probe for `/usr/bin/pasta` loopback network isolation.
static PASTA_PROBE: OnceLock<Option<PathBuf>> = OnceLock::new();

/// Maximum duration to wait for the one-time `pasta` smoke probe.
const PASTA_PROBE_TIMEOUT: Duration = Duration::from_secs(2);

/// Maximum duration to wait for `bwrap --info-fd` to report `{"child-pid": N}`.
const BWRAP_INFO_FD_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum duration to wait for PID-attached `pasta` to configure `tap0` and daemonize.
const PASTA_ATTACH_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum bytes read from `bwrap --info-fd` (64 KiB).
const MAX_BWRAP_INFO_BYTES: usize = 64 * 1024;

/// Arguments passed to `/usr/bin/pasta` to create an unprivileged isolated network namespace with
/// outbound internet access while blocking ALL host loopback and gateway-remapped port access:
/// - `--config-net`: configure the tap interface, IP addresses, and default route inside the netns.
/// - `--no-map-gw`: prevent gateway IP traffic from being redirected to host `127.0.0.1` / `::1`.
/// - `--tcp-ports none`, `--udp-ports none`: disable host -> namespace port forwarding.
/// - `--tcp-ns none`, `--udp-ns none`: disable namespace -> host loopback port forwarding
///   (`pasta` defaults `-T`/`-U` to `auto`, which would otherwise expose host loopback listeners
///   such as Brave DevTools `127.0.0.1:9222`!).
/// - `--dns none`: suppress noisy `Couldn't get any nameserver address` stderr warnings when host
///   `/etc/resolv.conf` points at `systemd-resolved`'s loopback stub (`127.0.0.53`).
/// - `--quiet`: suppress informational output on stderr.
const PASTA_ISOLATION_FLAGS: &[&str] = &[
    "--config-net",
    "--no-map-gw",
    "--tcp-ports",
    "none",
    "--udp-ports",
    "none",
    "--tcp-ns",
    "none",
    "--udp-ns",
    "none",
    "--dns",
    "none",
    "--quiet",
];

/// Resolves the host `pasta` binary (`/usr/bin/pasta` or `$PATH` lookup) for unprivileged
/// loopback network isolation.
pub fn resolve_pasta_bin(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return is_executable_file(p).then(|| p.to_path_buf());
    }
    let standard = PathBuf::from("/usr/bin/pasta");
    if is_executable_file(&standard) {
        return Some(standard);
    }
    find_in_path("pasta")
}

pub(super) fn build_pasta_probe_command(pasta_bin: &Path) -> std::process::Command {
    let mut cmd = std::process::Command::new(pasta_bin);
    cmd.args(PASTA_ISOLATION_FLAGS)
        .arg("--")
        .arg(resolve_true_bin())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    scrub_std_child_env(&mut cmd);
    cmd
}

#[cfg(target_os = "linux")]
fn create_cloexec_pipe() -> io::Result<(std::os::fd::OwnedFd, std::os::fd::OwnedFd)> {
    fs_safe::create_cloexec_pipe()
}

/// Async-signal-safe helper (for `pre_exec`) that clears `FD_CLOEXEC` on `raw_fd`.
#[cfg(target_os = "linux")]
unsafe fn clear_cloexec_raw_fd(raw_fd: std::ffi::c_int) -> io::Result<()> {
    // SAFETY: Caller guarantees `raw_fd` is a valid open descriptor in the forked child.
    unsafe { fs_safe::clear_cloexec_raw_fd(raw_fd) }
}

/// Reads all bytes from `fd` until EOF, bounded by `max_bytes` and `deadline` via `poll(2)`.
#[cfg(target_os = "linux")]
fn read_fd_bounded_with_deadline(
    fd: std::os::fd::OwnedFd,
    max_bytes: usize,
    deadline: Instant,
) -> io::Result<Vec<u8>> {
    fs_safe::read_fd_bounded_with_deadline(fd, max_bytes, deadline, "bwrap --info-fd")
}

/// Writes `b"1"` to `bwrap`'s `--block-fd` pipe and closes the write end on return.
#[cfg(target_os = "linux")]
fn write_unblock_byte(fd: std::os::fd::OwnedFd) -> io::Result<()> {
    let mut file = fs::File::from(fd);
    file.write_all(b"1")
}

/// Parses `"child-pid"` (`u32`, `> 1`, fitting positive `pid_t`) from `bwrap --info-fd` JSON.
#[cfg(any(target_os = "linux", test))]
pub(super) fn parse_bwrap_child_pid(raw: &[u8]) -> Result<u32, String> {
    let val: serde_json::Value =
        serde_json::from_slice(raw).map_err(|e| format!("invalid bwrap --info-fd JSON: {e}"))?;
    let pid_u64 = val
        .get("child-pid")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| "bwrap --info-fd JSON missing integer 'child-pid'".to_string())?;
    let pid = u32::try_from(pid_u64)
        .map_err(|_| format!("bwrap --info-fd child-pid {pid_u64} out of u32 range"))?;
    if pid <= 1 || i32::try_from(pid).is_err() {
        return Err(format!("bwrap --info-fd returned invalid child-pid {pid}"));
    }
    Ok(pid)
}

fn is_private_owned_dir(dir: &Path) -> bool {
    let Ok(meta) = fs::symlink_metadata(dir) else {
        return false;
    };
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        if meta.uid() != current_euid() {
            return false;
        }
        if meta.permissions().mode() & 0o077 != 0 {
            return false;
        }
    }
    true
}

#[cfg(target_os = "linux")]
fn read_pasta_pidfile_bounded(path: &Path) -> Option<u32> {
    let file = open_regular_file_nofollow(path).ok()?;
    let mut buf = Vec::with_capacity(32);
    file.take(64).read_to_end(&mut buf).ok()?;
    let text = std::str::from_utf8(&buf).ok()?;
    text.trim().parse::<u32>().ok()
}

#[cfg(target_os = "linux")]
pub(super) fn proc_comm_starts_with_pasta(pid: u32) -> bool {
    let comm_path = PathBuf::from(format!("/proc/{pid}/comm"));
    let Ok(comm) = fs::read_to_string(&comm_path) else {
        return false;
    };
    comm.trim().starts_with("pasta")
}

#[cfg(any(target_os = "linux", test))]
pub(super) fn cmdline_contains_exact_arg(cmdline: &[u8], expected_arg: &[u8]) -> bool {
    if expected_arg.is_empty() {
        return false;
    }
    cmdline.split(|&b| b == 0).any(|arg| arg == expected_arg)
}

#[cfg(target_os = "linux")]
pub(super) fn proc_cmdline_contains_pidfile(pid: u32, pidfile: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    const MAX_PROC_CMDLINE_BYTES: u64 = 64 * 1024;

    let cmdline_path = PathBuf::from(format!("/proc/{pid}/cmdline"));
    let Ok(file) = fs::File::open(&cmdline_path) else {
        return false;
    };
    let mut buf = Vec::with_capacity(256);
    if file
        .take(MAX_PROC_CMDLINE_BYTES)
        .read_to_end(&mut buf)
        .is_err()
    {
        return false;
    }
    cmdline_contains_exact_arg(&buf, pidfile.as_os_str().as_bytes())
}

/// RAII cleanup guard for a PID-attached `pasta` daemon.
///
/// Normally `pasta` auto-exits as soon as `bwrap`'s network namespace disappears. On [`Drop`],
/// this guard additionally reads its pidfile (bounded, non-symlink), verifies BOTH
/// `/proc/<pid>/comm` starts with `"pasta"` AND `/proc/<pid>/cmdline` contains `self.pidfile` as
/// an exact NUL-separated argv entry to prevent PID-reuse accidents (including same-binary reuse
/// across concurrent workers), sends `SIGTERM` if still alive, and removes the pidfile (plus its
/// private `0700` temp directory when owned).
#[derive(Debug)]
pub(super) struct PastaNetGuard {
    pidfile: PathBuf,
    owned_temp_dir: Option<PathBuf>,
}

impl PastaNetGuard {
    #[cfg(any(target_os = "linux", test))]
    pub(super) fn create_for_staging(
        staging_dir_opt: Option<&Path>,
        staging_mounted: bool,
    ) -> io::Result<Self> {
        if staging_mounted {
            if let Some(stage_dir) = staging_dir_opt {
                if let Some(parent) = stage_dir.parent() {
                    if is_private_owned_dir(parent) {
                        let pidfile = parent.join(format!("pasta-{}.pid", uuid::Uuid::new_v4()));
                        return Ok(Self {
                            pidfile,
                            owned_temp_dir: None,
                        });
                    }
                }
            }
        }

        #[cfg(unix)]
        let dir_name = format!("orca-pasta-{}-{}", current_euid(), uuid::Uuid::new_v4());
        #[cfg(not(unix))]
        let dir_name = format!("orca-pasta-{}", uuid::Uuid::new_v4());

        let temp_dir = std::env::temp_dir().join(dir_name);
        create_private_dir(&temp_dir)?;
        let pidfile = temp_dir.join("pasta.pid");
        Ok(Self {
            pidfile,
            owned_temp_dir: Some(temp_dir),
        })
    }

    #[cfg(any(target_os = "linux", test))]
    pub(super) fn pidfile(&self) -> &Path {
        &self.pidfile
    }
}

impl Drop for PastaNetGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if let Some(pasta_pid) = read_pasta_pidfile_bounded(&self.pidfile) {
            if pasta_pid > 1
                && pasta_pid != std::process::id()
                && proc_comm_starts_with_pasta(pasta_pid)
                && proc_cmdline_contains_pidfile(pasta_pid, &self.pidfile)
            {
                if let Ok(raw_pid) = i32::try_from(pasta_pid) {
                    let _ = fs_safe::send_signal(raw_pid, fs_safe::SIGTERM);
                }
            }
        }

        let _ = fs::remove_file(&self.pidfile);
        if let Some(ref dir) = self.owned_temp_dir {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

/// Builds the scrubbed `pasta` PID-attach command used by [`super::spawn_sandboxed_child`] to attach
/// `tap0` into `bwrap`'s already-created userns + netns before unblocking `--block-fd`.
#[cfg(any(target_os = "linux", test))]
pub(super) fn build_pasta_attach_command(
    pasta_bin: &Path,
    pidfile: &Path,
    child_pid: u32,
) -> tokio::process::Command {
    let mut cmd = crate::proc::tokio_command(pasta_bin);
    cmd.args(PASTA_ISOLATION_FLAGS)
        .arg("-P")
        .arg(pidfile)
        .arg(child_pid.to_string())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    cmd
}

#[cfg(target_os = "linux")]
fn build_pasta_attach_std_command(
    pasta_bin: &Path,
    pidfile: &Path,
    child_pid: u32,
) -> std::process::Command {
    let mut cmd = crate::proc::std_command(pasta_bin);
    cmd.args(PASTA_ISOLATION_FLAGS)
        .arg("-P")
        .arg(pidfile)
        .arg(child_pid.to_string())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    cmd
}

#[cfg(target_os = "linux")]
fn wait_std_child_until(child: &mut std::process::Child, deadline: Instant) -> bool {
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

/// Probes the REAL `NoNewPrivileges`-safe PID-attach `bwrap` + `pasta` handshake:
/// spawns `bwrap --ro-bind / / --unshare-user --uid 0 --gid 0 --unshare-net --unshare-pid
/// --die-with-parent --info-fd <W> --block-fd <R> -- /usr/bin/true`, attaches `pasta -P <pidfile>
/// <child_pid>`, unblocks `--block-fd`, and verifies both exit `0` within `PASTA_PROBE_TIMEOUT`.
#[cfg(target_os = "linux")]
fn probe_pasta_pid_attach(bwrap_bin: &Path, pasta_bin: &Path) -> bool {
    use std::os::fd::AsRawFd;
    use std::os::unix::process::CommandExt;

    let deadline = Instant::now() + PASTA_PROBE_TIMEOUT;
    let Ok((info_r, info_w)) = create_cloexec_pipe() else {
        return false;
    };
    let Ok((blk_r, blk_w)) = create_cloexec_pipe() else {
        return false;
    };
    let Ok(pasta_guard) = PastaNetGuard::create_for_staging(None, false) else {
        return false;
    };

    let info_w_raw = info_w.as_raw_fd();
    let blk_r_raw = blk_r.as_raw_fd();

    let mut bwrap_cmd = std::process::Command::new(bwrap_bin);
    bwrap_cmd
        .args([
            "--ro-bind",
            "/",
            "/",
            "--unshare-user",
            "--uid",
            "0",
            "--gid",
            "0",
            "--unshare-net",
            "--unshare-pid",
            "--die-with-parent",
            "--info-fd",
        ])
        .arg(info_w_raw.to_string())
        .arg("--block-fd")
        .arg(blk_r_raw.to_string())
        .arg("--")
        .arg(resolve_true_bin())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    scrub_std_child_env(&mut bwrap_cmd);
    // SAFETY: Clears `FD_CLOEXEC` only on `info_w_raw` and `blk_r_raw` via async-signal-safe `fcntl`.
    unsafe {
        bwrap_cmd.pre_exec(move || {
            clear_cloexec_raw_fd(info_w_raw)?;
            clear_cloexec_raw_fd(blk_r_raw)?;
            Ok(())
        });
    }

    let Ok(mut bwrap_child) = bwrap_cmd.spawn() else {
        return false;
    };
    drop(info_w);
    drop(blk_r);

    let child_pid = match read_fd_bounded_with_deadline(info_r, MAX_BWRAP_INFO_BYTES, deadline) {
        Ok(bytes) => match parse_bwrap_child_pid(&bytes) {
            Ok(pid) => pid,
            Err(_) => {
                let _ = bwrap_child.kill();
                let _ = bwrap_child.wait();
                drop(blk_w);
                return false;
            }
        },
        Err(_) => {
            let _ = bwrap_child.kill();
            let _ = bwrap_child.wait();
            drop(blk_w);
            return false;
        }
    };

    let mut pasta_cmd = build_pasta_attach_std_command(pasta_bin, pasta_guard.pidfile(), child_pid);
    let Ok(mut pasta_child) = pasta_cmd.spawn() else {
        let _ = bwrap_child.kill();
        let _ = bwrap_child.wait();
        drop(blk_w);
        return false;
    };

    if !wait_std_child_until(&mut pasta_child, deadline) {
        let _ = bwrap_child.kill();
        let _ = bwrap_child.wait();
        drop(blk_w);
        return false;
    }

    if write_unblock_byte(blk_w).is_err() {
        let _ = bwrap_child.kill();
        let _ = bwrap_child.wait();
        return false;
    }

    wait_std_child_until(&mut bwrap_child, deadline)
}

fn probe_pasta_binary_direct(pasta_bin: &Path) -> bool {
    let mut cmd = build_pasta_probe_command(pasta_bin);
    let Ok(mut child) = cmd.spawn() else {
        return false;
    };
    let deadline = Instant::now() + PASTA_PROBE_TIMEOUT;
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

/// Runs a fast, bounded smoke probe to verify unprivileged `pasta` loopback network isolation
/// works on this host and exits cleanly.
///
/// On Linux when host `bwrap` is available, probes the real `NoNewPrivileges`-safe PID-attach
/// handshake (`bwrap --unshare-user --uid 0 --gid 0 --unshare-net --info-fd --block-fd` +
/// `pasta ... -P <pidfile> <child_pid>`); otherwise falls back to the direct `pasta ... -- true`
/// smoke probe.
pub fn probe_pasta_binary(pasta_bin: &Path) -> bool {
    if !is_executable_file(pasta_bin) {
        return false;
    }
    #[cfg(target_os = "linux")]
    if let Some(bwrap_bin) = probe_bwrap_available() {
        return probe_pasta_pid_attach(&bwrap_bin, pasta_bin);
    }
    probe_pasta_binary_direct(pasta_bin)
}

/// Probes host `/usr/bin/pasta` availability once and caches the resolved binary path.
///
/// When unavailable or when unprivileged user/net namespaces fail (e.g., inside a nested sandbox),
/// logs a clear warning and returns `None` so `bwrap` falls back gracefully to the shared host
/// network namespace.
pub fn probe_pasta_available() -> Option<PathBuf> {
    PASTA_PROBE
        .get_or_init(|| {
            let Some(bin) = resolve_pasta_bin(None) else {
                warn!(
                    "pasta binary not found (/usr/bin/pasta); bwrap workers will share the host network namespace and host loopback ports remain reachable (install 'passt' for loopback isolation)"
                );
                return None;
            };
            if probe_pasta_binary(&bin) {
                info!(
                    pasta = %bin.display(),
                    "pasta loopback network isolation enabled for bwrap workers"
                );
                Some(bin)
            } else {
                warn!(
                    pasta = %bin.display(),
                    "pasta loopback isolation probe failed (unprivileged user/net namespaces unavailable); falling back to shared host network namespace for bwrap workers"
                );
                None
            }
        })
        .clone()
}

/// Warms the one-time `/usr/bin/pasta` loopback isolation probe (`OnceLock`).
///
/// Intended to be called inside `tokio::task::spawn_blocking` during daemon startup so the
/// bounded (up to 2s) probe does not block a Tokio worker thread on the first delegated job.
pub fn warmup_pasta_probe() {
    let _ = probe_pasta_available();
}

/// Wraps an inner command in `/usr/bin/pasta` so it executes inside a fresh unprivileged network
/// namespace with outbound internet connectivity while ALL host `127.0.0.1` / `::1` loopback
/// listeners and gateway-remapped loopback traffic are blocked.
///
/// NOTE: Do NOT wrap `bwrap --tmp-overlay` inside `pasta` under `NoNewPrivileges=true` — `pasta`
/// drops `CAP_DAC_OVERRIDE`/`CAP_FOWNER` before `execve("bwrap")`, causing overlay mounts to fail
/// with `Permission denied`. For `bwrap` workers, use [`super::spawn_sandboxed_child`], which attaches
/// `pasta` to `bwrap`'s already-created userns+netns via `--info-fd` / `--block-fd`.
///
/// Copies `inner_cmd`'s program, arguments, `current_dir`, and ALL `env` / `env_remove` mutations
/// verbatim onto the wrapper command, and attaches `PR_SET_PDEATHSIG(SIGKILL)` on Linux.
pub fn wrap_command_with_pasta(
    pasta_bin: &Path,
    inner_cmd: tokio::process::Command,
) -> tokio::process::Command {
    let std_inner = inner_cmd.as_std();
    let mut wrapped = tokio::process::Command::new(pasta_bin);
    wrapped
        .args(PASTA_ISOLATION_FLAGS)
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

    wrapped
}

pub(super) fn resolve_effective_pasta(spec: &SandboxSpec) -> Option<PathBuf> {
    if !spec.config.isolate_worker_loopback {
        return None;
    }
    if let Some(ref explicit) = spec.pasta_bin {
        match resolve_pasta_bin(Some(explicit)).filter(|p| probe_pasta_binary(p)) {
            Some(bin) => Some(bin),
            None => {
                warn!(
                    pasta = %explicit.display(),
                    "configured pasta binary unavailable or failed probe; falling back to shared host network namespace for bwrap worker"
                );
                None
            }
        }
    } else {
        probe_pasta_available()
    }
}

/// When `pasta` isolates loopback (`--tcp-ns none --udp-ns none`), hosts using `systemd-resolved`'s
/// loopback stub (`/etc/resolv.conf` -> `/run/systemd/resolve/stub-resolv.conf` containing
/// `127.0.0.53`) cannot answer direct UDP/TCP DNS queries on `127.0.0.53:53` inside the isolated
/// netns. Overlaying `/run/systemd/resolve/resolv.conf` read-only onto the canonical stub target
/// preserves direct DNS resolution over `pasta`'s outbound NAT while keeping host loopback blocked.
pub(super) fn maybe_push_pasta_dns_resolv_bind(bwrap_args: &mut Vec<OsString>) {
    const STUB_RESOLV: &str = "/run/systemd/resolve/stub-resolv.conf";
    const UPSTREAM_RESOLV: &str = "/run/systemd/resolve/resolv.conf";

    let Ok(canon_etc) = fs::canonicalize("/etc/resolv.conf") else {
        return;
    };
    if canon_etc != Path::new(STUB_RESOLV) {
        return;
    }
    let stub_ok = fs::symlink_metadata(STUB_RESOLV)
        .is_ok_and(|m| m.file_type().is_file() && !m.file_type().is_symlink());
    let upstream_ok = fs::symlink_metadata(UPSTREAM_RESOLV)
        .is_ok_and(|m| m.file_type().is_file() && !m.file_type().is_symlink());
    if stub_ok && upstream_ok {
        bwrap_args.push(OsString::from("--ro-bind"));
        bwrap_args.push(OsString::from(UPSTREAM_RESOLV));
        bwrap_args.push(OsString::from(STUB_RESOLV));
    }
}

#[cfg(target_os = "linux")]
#[derive(Debug, Clone, Copy)]
pub(super) struct PastaBwrapSpawn<'a> {
    pub(super) bwrap_bin: &'a Path,
    pub(super) pasta_bin: &'a Path,
    pub(super) home_override: Option<&'a Path>,
    pub(super) use_tmp_overlay: bool,
}

#[cfg(target_os = "linux")]
async fn child_exited_briefly(child: &mut tokio::process::Child, max_wait: Duration) -> bool {
    let deadline = Instant::now() + max_wait;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return true,
            Ok(None) => {
                if Instant::now() >= deadline {
                    return false;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            Err(_) => return false,
        }
    }
}

#[cfg(target_os = "linux")]
pub(super) async fn spawn_bwrap_with_pasta_attach<S: AsRef<OsStr>>(
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
    attach: PastaBwrapSpawn<'_>,
    stdio: ChildStdio,
) -> Result<SpawnedSandboxedChild, HarnessError> {
    use std::os::fd::AsRawFd;
    use std::os::unix::process::CommandExt;

    let PastaBwrapSpawn {
        bwrap_bin,
        pasta_bin,
        home_override,
        use_tmp_overlay,
    } = attach;
    let ChildStdio {
        stdin,
        stdout,
        stderr,
    } = stdio;

    let (info_r, info_w) = create_cloexec_pipe()?;
    let (blk_r, blk_w) = create_cloexec_pipe()?;
    let info_w_raw = info_w.as_raw_fd();
    let blk_r_raw = blk_r.as_raw_fd();

    let (mut cmd, staging_mounted) = build_bwrap_command_with_overlay(
        bwrap_bin,
        program,
        args,
        spec,
        BwrapBuildOptions {
            home_override,
            pasta_active: true,
            pasta_handshake_fds: Some((info_w_raw, blk_r_raw)),
            use_tmp_overlay,
        },
    )?;

    #[cfg(not(test))]
    if let Some(systemd_run_bin) = probe_systemd_scope_available() {
        cmd = wrap_command_with_systemd_scope(&systemd_run_bin, spec.harness, cmd);
    }

    let pasta_guard =
        PastaNetGuard::create_for_staging(spec.session_staging_dir.as_deref(), staging_mounted)?;

    cmd.stdin(stdin)
        .stdout(stdout)
        .stderr(stderr)
        .kill_on_drop(true);
    cmd.as_std_mut().process_group(0);

    // SAFETY: Runs in the forked child before `execve` (after `setpgid(0, 0)`) and invokes ONLY
    // async-signal-safe `fcntl(fd, F_SETFD, 0)` on `info_w` and `blk_r` so `bwrap` (including
    // through `systemd-run --user --scope`) inherits both handshake FDs while all other pipe ends
    // stay `O_CLOEXEC`.
    unsafe {
        cmd.pre_exec(move || {
            clear_cloexec_raw_fd(info_w_raw)?;
            clear_cloexec_raw_fd(blk_r_raw)?;
            Ok(())
        });
    }

    // Declare `child` AFTER `blk_w` and `pasta_guard` so even if this future is cancelled at an
    // `.await`, Rust's reverse-drop order kills `child` (`kill_on_drop(true)`) BEFORE closing
    // `blk_w`, ensuring `bwrap` can never unblock and `execve(worker)` without `pasta`.
    let mut child = cmd.spawn().map_err(|e| {
        HarnessError::SpawnFailed(format!("failed to spawn {}: {e}", spec.harness.as_str()))
    })?;
    drop(info_w);
    drop(blk_r);
    let bwrap_pid = child.id();

    let info_deadline = Instant::now() + BWRAP_INFO_FD_TIMEOUT;
    let info_read = tokio::task::spawn_blocking(move || {
        read_fd_bounded_with_deadline(info_r, MAX_BWRAP_INFO_BYTES, info_deadline)
    })
    .await;

    let info_bytes = match info_read {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(io_err)) => {
            crate::harness::terminate_process_group(
                &mut child,
                bwrap_pid,
                Duration::from_millis(500),
            )
            .await;
            drop(blk_w);
            drop(pasta_guard);
            return Err(HarnessError::SpawnFailed(format!(
                "bwrap --info-fd handshake failed for {}: {io_err}",
                spec.harness.as_str()
            )));
        }
        Err(join_err) => {
            crate::harness::terminate_process_group(
                &mut child,
                bwrap_pid,
                Duration::from_millis(500),
            )
            .await;
            drop(blk_w);
            drop(pasta_guard);
            return Err(HarnessError::SpawnFailed(format!(
                "bwrap --info-fd reader task failed for {}: {join_err}",
                spec.harness.as_str()
            )));
        }
    };

    if info_bytes.is_empty() {
        // `bwrap` (or `systemd-run`) closed `--info-fd` without emitting JSON — typically because
        // `bwrap` failed during mount setup and exited with an error on stderr. If the child has
        // already exited, return it so the adapter collects `bwrap`'s real stderr cleanly.
        if child_exited_briefly(&mut child, Duration::from_millis(500)).await {
            drop(blk_w);
            drop(pasta_guard);
            return Ok(SpawnedSandboxedChild {
                child,
                staging_mounted,
                _pasta_guard: None,
            });
        }
        crate::harness::terminate_process_group(&mut child, bwrap_pid, Duration::from_millis(500))
            .await;
        drop(blk_w);
        drop(pasta_guard);
        return Err(HarnessError::SpawnFailed(format!(
            "bwrap closed --info-fd without reporting child-pid for {}",
            spec.harness.as_str()
        )));
    }

    let child_pid = match parse_bwrap_child_pid(&info_bytes) {
        Ok(pid) => pid,
        Err(parse_err) => {
            if child_exited_briefly(&mut child, Duration::from_millis(250)).await {
                drop(blk_w);
                drop(pasta_guard);
                return Ok(SpawnedSandboxedChild {
                    child,
                    staging_mounted,
                    _pasta_guard: None,
                });
            }
            crate::harness::terminate_process_group(
                &mut child,
                bwrap_pid,
                Duration::from_millis(500),
            )
            .await;
            drop(blk_w);
            drop(pasta_guard);
            return Err(HarnessError::SpawnFailed(parse_err));
        }
    };

    let mut pasta_cmd = build_pasta_attach_command(pasta_bin, pasta_guard.pidfile(), child_pid);
    let mut pasta_child = match pasta_cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            crate::harness::terminate_process_group(
                &mut child,
                bwrap_pid,
                Duration::from_millis(500),
            )
            .await;
            drop(blk_w);
            drop(pasta_guard);
            return Err(HarnessError::SpawnFailed(format!(
                "failed to spawn pasta '{}': {e}",
                pasta_bin.display()
            )));
        }
    };
    let pasta_stderr_task = pasta_child
        .stderr
        .take()
        .map(crate::harness::spawn_bounded_stderr_drain);

    match tokio::time::timeout(PASTA_ATTACH_TIMEOUT, pasta_child.wait()).await {
        Ok(Ok(status)) if status.success() => {
            // Abort stderr drain immediately once the foreground `pasta` parent exits 0 so we
            // never block waiting for stderr EOF if the background `pasta` daemon kept it open.
            if let Some(task) = pasta_stderr_task {
                task.abort();
            }
        }
        Ok(Ok(status)) => {
            let err_detail = match pasta_stderr_task {
                Some(task) => {
                    crate::harness::collect_stderr_bounded(task, Duration::from_millis(250)).await
                }
                None => String::new(),
            };
            crate::harness::terminate_process_group(
                &mut child,
                bwrap_pid,
                Duration::from_millis(500),
            )
            .await;
            drop(blk_w);
            drop(pasta_guard);
            let detail = if err_detail.is_empty() {
                format!("exit status {status}")
            } else {
                crate::harness::truncate_chars(&err_detail, 512)
            };
            return Err(HarnessError::SpawnFailed(format!(
                "pasta failed attaching loopback isolation to bwrap child pid {child_pid}: {detail}"
            )));
        }
        Ok(Err(e)) => {
            if let Some(task) = pasta_stderr_task {
                task.abort();
            }
            let _ = pasta_child.start_kill();
            let _ = pasta_child.wait().await;
            crate::harness::terminate_process_group(
                &mut child,
                bwrap_pid,
                Duration::from_millis(500),
            )
            .await;
            drop(blk_w);
            drop(pasta_guard);
            return Err(HarnessError::SpawnFailed(format!(
                "failed waiting for pasta attach on bwrap child pid {child_pid}: {e}"
            )));
        }
        Err(_) => {
            if let Some(task) = pasta_stderr_task {
                task.abort();
            }
            let _ = pasta_child.start_kill();
            let _ = tokio::time::timeout(Duration::from_secs(1), pasta_child.wait()).await;
            crate::harness::terminate_process_group(
                &mut child,
                bwrap_pid,
                Duration::from_millis(500),
            )
            .await;
            drop(blk_w);
            drop(pasta_guard);
            return Err(HarnessError::SpawnFailed(format!(
                "pasta timed out after {}s attaching to bwrap child pid {child_pid}",
                PASTA_ATTACH_TIMEOUT.as_secs()
            )));
        }
    }

    // `tap0` is now UP and `127.0.0.1` is isolated in `child_pid`'s netns: unblock `bwrap`!
    if let Err(e) = write_unblock_byte(blk_w) {
        if e.kind() != io::ErrorKind::BrokenPipe {
            crate::harness::terminate_process_group(
                &mut child,
                bwrap_pid,
                Duration::from_millis(500),
            )
            .await;
            drop(pasta_guard);
            return Err(HarnessError::SpawnFailed(format!(
                "failed to unblock bwrap --block-fd after pasta attach: {e}"
            )));
        }
    }

    Ok(SpawnedSandboxedChild {
        child,
        staging_mounted,
        _pasta_guard: Some(pasta_guard),
    })
}
