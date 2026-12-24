//! Layer-0 Trusted Computing Base (TCB) for safe filesystem primitives, POSIX/`libc`
//! syscall wrappers, and unprivileged `bwrap` availability probing.
//!
//! Architectural invariant: this module depends ONLY on `std` and `libc` and can NEVER import
//! higher-level modules from the root `orca` crate.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
#[cfg(target_os = "linux")]
use std::time::Instant;

#[cfg(unix)]
use std::ffi::CString;
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

#[cfg(target_os = "linux")]
use std::ffi::{c_int, c_ulong, c_void};
#[cfg(target_os = "linux")]
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

// ============================================================================
// Canonical POSIX / Linux Constants (backed by `libc`)
// ============================================================================

/// POSIX `O_NOFOLLOW` flag (architecture-accurate via `libc`).
#[cfg(unix)]
pub const O_NOFOLLOW: i32 = libc::O_NOFOLLOW;

/// POSIX `O_NONBLOCK` flag (architecture-accurate via `libc`) so opening a FIFO
/// returns immediately instead of blocking a worker thread.
#[cfg(unix)]
pub const O_NONBLOCK: i32 = libc::O_NONBLOCK;

/// POSIX `ELOOP` errno returned by the kernel when opening a symlink with `O_NOFOLLOW`.
#[cfg(unix)]
pub const ELOOP: i32 = libc::ELOOP;

/// POSIX `SIGTERM` signal number.
#[cfg(unix)]
pub const SIGTERM: i32 = libc::SIGTERM;

/// POSIX `SIGKILL` signal number.
#[cfg(unix)]
pub const SIGKILL: i32 = libc::SIGKILL;

/// Monotonic counter paired with PID + OS entropy for unique atomic temp filenames.
static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Process-wide cached result of probing unprivileged `bwrap` availability.
static AUTO_BWRAP_PROBE: OnceLock<Option<PathBuf>> = OnceLock::new();

// ============================================================================
// Unique Nonce Generation (Zero External Crates Beyond `libc`)
// ============================================================================

/// Generates a 32-character lowercase hexadecimal nonce backed by Linux `getrandom(2)`
/// (falling back to PID + monotonic sequence + wall-clock nanoseconds if unavailable).
pub fn unique_nonce_hex() -> String {
    let mut buf = [0u8; 16];
    #[cfg(target_os = "linux")]
    let filled = {
        // SAFETY: `buf` is a valid writable 16-byte stack buffer.
        let rc = unsafe { libc::getrandom(buf.as_mut_ptr().cast::<c_void>(), buf.len(), 0) };
        rc == buf.len() as isize
    };
    #[cfg(not(target_os = "linux"))]
    let filled = false;

    if !filled {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = u128::from(ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed));
        let pid = u128::from(std::process::id());
        let mixed = nanos ^ seq.rotate_left(32) ^ pid.rotate_left(64);
        buf.copy_from_slice(&mixed.to_le_bytes());
    }

    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(32);
    for b in buf {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

// ============================================================================
// Symlink Refusal & Secure File Helpers
// ============================================================================

/// Returns `true` if `err` represents a kernel `ELOOP` (`O_NOFOLLOW`) symlink refusal.
pub fn is_eloop(err: &io::Error) -> bool {
    #[cfg(unix)]
    {
        err.raw_os_error() == Some(ELOOP)
    }
    #[cfg(not(unix))]
    {
        let _ = err;
        false
    }
}

/// Returns `true` if `err` represents either a kernel `ELOOP` or a `reject_symlink_*`
/// refusal from this module.
pub fn is_symlink_rejection(err: &io::Error) -> bool {
    is_eloop(err)
        || (err.kind() == io::ErrorKind::InvalidInput
            && err.to_string().to_ascii_lowercase().contains("symlink"))
}

/// Validates that `path` is non-empty, contains no NUL or ASCII control bytes (`0x00..=0x1F`,
/// `0x7F`), and contains no parent-directory traversal (`..`) components.
pub fn validate_safe_path(path: &Path) -> io::Result<()> {
    if path.as_os_str().is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "refusing empty path",
        ));
    }
    #[cfg(unix)]
    {
        if path
            .as_os_str()
            .as_bytes()
            .iter()
            .any(|&b| b <= 0x1F || b == 0x7F)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "refusing path containing NUL or control characters",
            ));
        }
    }
    #[cfg(not(unix))]
    {
        if path
            .to_str()
            .is_some_and(|s| s.chars().any(char::is_control))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "refusing path containing NUL or control characters",
            ));
        }
    }
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "refusing path containing parent-directory traversal ('..')",
        ));
    }
    Ok(())
}

/// Rejects any existing symlink component among the ancestors (`path.parent()`) of `path`.
///
/// Missing (`NotFound`) ancestor directories are permitted so callers may inspect a target
/// path before creating parent directories. Any other metadata I/O error is propagated.
pub fn reject_symlink_ancestors(path: &Path) -> io::Result<()> {
    validate_safe_path(path)?;
    let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) else {
        return Ok(());
    };
    let mut prefix = PathBuf::new();
    for comp in parent.components() {
        prefix.push(comp.as_os_str());
        match fs::symlink_metadata(&prefix) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("refusing symlink path component '{}'", prefix.display()),
                    ));
                }
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

/// Rejects any existing symlink along `path`'s ancestor components OR at the leaf `path` itself.
///
/// Missing (`NotFound`) components are permitted (e.g. before creating a new file).
pub fn reject_symlink_path(path: &Path) -> io::Result<()> {
    reject_symlink_ancestors(path)?;
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("refusing symlink path '{}'", path.display()),
                ));
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(err),
    }
    Ok(())
}

/// Opens `path` read-only as a regular non-symlink file using `O_NOFOLLOW | O_NONBLOCK` on Unix.
///
/// - Refuses symlinks at the kernel level (`ELOOP` on Unix).
/// - Never blocks on FIFOs / named pipes (`O_NONBLOCK`), then verifies `file.metadata()?.is_file()`
///   on the opened file descriptor (returning `ErrorKind::InvalidData` for non-regular files).
pub fn open_file_nofollow(path: &Path) -> io::Result<File> {
    validate_safe_path(path)?;
    #[cfg(not(unix))]
    {
        if let Ok(meta) = fs::symlink_metadata(path) {
            if meta.file_type().is_symlink() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("refusing to follow symlink '{}'", path.display()),
                ));
            }
        }
    }

    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        opts.custom_flags(O_NOFOLLOW | O_NONBLOCK);
    }

    let file = opts.open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("refusing non-regular file '{}'", path.display()),
        ));
    }
    Ok(file)
}

/// Creates a brand-new owner-only (`0o600`) regular file atomically using
/// `O_CREAT | O_EXCL | O_NOFOLLOW` on Unix and explicitly enforces `0o600` on the open descriptor.
pub fn create_new_file_0600_nofollow(path: &Path) -> io::Result<File> {
    validate_safe_path(path)?;
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        opts.mode(0o600);
        opts.custom_flags(O_NOFOLLOW);
    }
    let file = opts.open(path)?;
    #[cfg(unix)]
    {
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    Ok(file)
}

/// RAII temporary-file guard that deletes its path on drop unless explicitly disarmed.
struct AtomicTmpGuard {
    path: PathBuf,
    armed: bool,
}

impl AtomicTmpGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for AtomicTmpGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn write_atomic_0600_inner(path: &Path, bytes: &[u8], sync_file: bool) -> io::Result<()> {
    reject_symlink_path(path)?;

    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(dir) = parent {
        let existed = dir.exists();
        fs::create_dir_all(dir)?;
        reject_symlink_path(dir)?;
        #[cfg(unix)]
        if !existed || dir.file_name().and_then(|n| n.to_str()) == Some("orca") {
            fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
        }
    }
    reject_symlink_path(path)?;

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("file");
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(
        ".{file_name}.tmp.{}.{seq}.{}",
        std::process::id(),
        unique_nonce_hex()
    );
    let tmp_path = match parent {
        Some(dir) => dir.join(tmp_name),
        None => PathBuf::from(tmp_name),
    };

    let mut guard = AtomicTmpGuard::new(tmp_path.clone());
    let mut file = create_new_file_0600_nofollow(&tmp_path)?;
    file.write_all(bytes)?;
    file.flush()?;
    if sync_file {
        file.sync_all()?;
    }
    drop(file);

    reject_symlink_path(path)?;
    fs::rename(&tmp_path, path)?;
    guard.disarm();
    if sync_file {
        // The rename has committed. Sync the directory where supported,
        // without reporting a rollback after the file became visible.
        let _ = fs::File::open(parent.unwrap_or(Path::new("."))).and_then(|d| d.sync_all());
    }
    Ok(())
}

/// Atomically writes `bytes` to `path` with owner-only `0o600` permissions:
///
/// - Rejects any symlink along ancestor components or at `path` itself (before parent creation,
///   after parent creation, and immediately before `rename`).
/// - Creates a unique same-directory temporary file with `O_CREAT | O_EXCL | O_NOFOLLOW` and
///   `0o600` mode (with RAII cleanup on every error path).
/// - Atomically renames the temp file over `path`.
pub fn write_atomic_0600(path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_atomic_0600_inner(path, bytes, false)
}

/// Durable variant of [`write_atomic_0600`] that calls `sync_all()` on the temporary file
/// before atomic rename (used for config persistence).
pub fn write_atomic_0600_synced(path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_atomic_0600_inner(path, bytes, true)
}

// ============================================================================
// Safe `libc`-Backed Syscall Wrappers
// ============================================================================

/// Returns the calling process's effective Unix user ID (`geteuid(2)`).
#[cfg(unix)]
pub fn current_euid() -> u32 {
    // SAFETY: `libc::geteuid` is always safe to call and has no preconditions.
    unsafe { libc::geteuid() }
}

/// Sends POSIX signal `sig` to `pid` via `kill(2)` (`pid < 0` targets process group `-pid`).
#[cfg(unix)]
pub fn send_signal(pid: i32, sig: i32) -> io::Result<()> {
    // SAFETY: `libc::kill` is a standard POSIX syscall taking integer PID and signal values.
    let rc = unsafe { libc::kill(pid, sig) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Thin raw `kill(2)` wrapper returning the POSIX exit code (`0` on success, `-1` on error).
#[cfg(unix)]
pub fn kill_raw(pid: i32, sig: i32) -> i32 {
    // SAFETY: `libc::kill` is a standard POSIX syscall taking integer PID and signal values.
    unsafe { libc::kill(pid, sig) }
}

/// Sends signal `sig` to the positive POSIX process group `pgid` (`kill(-pgid, sig)`).
/// Ignores non-positive `pgid` values to prevent accidentally signaling PID 0 or -1.
#[cfg(unix)]
pub fn signal_process_group(pgid: i32, sig: i32) -> io::Result<()> {
    if pgid <= 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("refusing non-positive process group id {pgid}"),
        ));
    }
    send_signal(-pgid, sig)
}

/// Sends `SIGKILL` to the positive POSIX process group `pgid` (`kill(-pgid, SIGKILL)`).
/// Best-effort helper for timeout cleanup; ignores non-positive `pgid` values.
#[cfg(unix)]
pub fn kill_process_group_sigkill(pgid: i32) {
    if pgid > 0 {
        let _ = send_signal(-pgid, SIGKILL);
    }
}

/// Sets the process group ID of `pid` to `pgid` via `setpgid(2)`.
#[cfg(unix)]
pub fn set_process_group(pid: i32, pgid: i32) -> io::Result<()> {
    // SAFETY: `libc::setpgid` is a standard POSIX syscall taking integer PID/PGID values.
    let rc = unsafe { libc::setpgid(pid, pgid) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Creates a named pipe (FIFO) at `path` with `0o600` permissions via `mkfifo(3)`.
#[cfg(unix)]
pub fn mkfifo_0600(path: &Path) -> io::Result<()> {
    let cpath = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL byte in FIFO path"))?;
    // SAFETY: `cpath` is a valid NUL-terminated path string.
    let rc = unsafe { libc::mkfifo(cpath.as_ptr(), 0o600) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Creates a `CLOEXEC` pipe (`pipe2(fds, O_CLOEXEC)`) returning owned `(read_fd, write_fd)`.
#[cfg(target_os = "linux")]
pub fn create_cloexec_pipe() -> io::Result<(OwnedFd, OwnedFd)> {
    let mut fds = [0 as c_int; 2];
    // SAFETY: `fds` points to a valid 2-element `c_int` array.
    if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `pipe2` succeeded and returned two newly opened, exclusively owned file descriptors.
    let read_fd = unsafe { OwnedFd::from_raw_fd(fds[0]) };
    let write_fd = unsafe { OwnedFd::from_raw_fd(fds[1]) };
    Ok((read_fd, write_fd))
}

/// Async-signal-safe helper (for `CommandExt::pre_exec`) that clears `FD_CLOEXEC` on `raw_fd`.
///
/// # Safety
/// Caller must ensure `raw_fd` is a valid, open file descriptor in the current process
/// (typically inherited by a forked child before `execve`).
#[cfg(target_os = "linux")]
pub unsafe fn clear_cloexec_raw_fd(raw_fd: c_int) -> io::Result<()> {
    // SAFETY: Caller guarantees `raw_fd` is a valid open descriptor; `fcntl(F_SETFD, 0)` is
    // async-signal-safe per POSIX.1-2008.
    if unsafe { libc::fcntl(raw_fd, libc::F_SETFD, 0 as c_int) } == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Async-signal-safe helper (for `CommandExt::pre_exec`) setting `PR_SET_NO_NEW_PRIVS = 1`.
///
/// # Safety
/// Intended for invocation inside a forked child prior to `execve`; permanently restricts
/// privilege escalation for the calling thread and its future children.
#[cfg(target_os = "linux")]
pub unsafe fn set_no_new_privs() -> io::Result<()> {
    // SAFETY: `prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)` takes no pointers and is async-signal-safe.
    let rc = unsafe {
        libc::prctl(
            libc::PR_SET_NO_NEW_PRIVS,
            1 as c_ulong,
            0 as c_ulong,
            0 as c_ulong,
            0 as c_ulong,
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Async-signal-safe helper (for `CommandExt::pre_exec`) capping virtual address space (`RLIMIT_AS`).
///
/// # Safety
/// Must be called where mutating the calling process's `RLIMIT_AS` is intended (typically
/// inside a forked child's `pre_exec` hook before `execve`).
#[cfg(target_os = "linux")]
pub unsafe fn set_rlimit_as(bytes: u64) -> io::Result<()> {
    let lim = libc::rlimit {
        rlim_cur: bytes as libc::rlim_t,
        rlim_max: bytes as libc::rlim_t,
    };
    // SAFETY: `lim` is a valid initialized `libc::rlimit` struct on the stack.
    if unsafe { libc::setrlimit(libc::RLIMIT_AS, &lim) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Attaches `PR_SET_PDEATHSIG(SIGKILL)` via `pre_exec` on Linux to a [`std::process::Command`]
/// so a child subprocess is terminated immediately by the kernel if its parent dies unexpectedly.
#[cfg(target_os = "linux")]
pub fn attach_pdeathsig_sigkill_std(cmd: &mut std::process::Command) {
    use std::os::unix::process::CommandExt;

    // Capture the parent PID before `fork()` so we also catch a parent exit in the narrow window
    // between `fork()` and `prctl(PR_SET_PDEATHSIG, SIGKILL)`.
    // SAFETY: `libc::getpid` is always safe to call and has no preconditions.
    let parent_pid = unsafe { libc::getpid() };

    // SAFETY: Runs in the forked child before `execve` and invokes ONLY async-signal-safe
    // syscalls (`prctl`, `getppid`, `_exit`) plus zero-allocation `io::Error::last_os_error()`.
    unsafe {
        cmd.pre_exec(move || {
            if libc::prctl(
                libc::PR_SET_PDEATHSIG,
                libc::SIGKILL as c_ulong,
                0 as c_ulong,
                0 as c_ulong,
                0 as c_ulong,
            ) != 0
            {
                return Err(io::Error::last_os_error());
            }
            if libc::getppid() != parent_pid {
                libc::_exit(128 + libc::SIGKILL);
            }
            Ok(())
        });
    }
}

/// Reads all bytes from `fd` until EOF, bounded by `max_bytes` and `deadline` via `poll(2)`.
#[cfg(target_os = "linux")]
pub fn read_fd_bounded_with_deadline(
    fd: OwnedFd,
    max_bytes: usize,
    deadline: Instant,
    label: &str,
) -> io::Result<Vec<u8>> {
    let raw_fd = fd.as_raw_fd();
    let mut out = Vec::with_capacity(256);
    let mut chunk = [0u8; 1024];

    loop {
        let now = Instant::now();
        if now >= deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!("timed out waiting for {label}"),
            ));
        }
        let rem_ms = deadline
            .saturating_duration_since(now)
            .as_millis()
            .min(i32::MAX as u128) as c_int;
        let timeout_ms = rem_ms.max(1);

        let mut pfd = libc::pollfd {
            fd: raw_fd,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: `pfd` is a valid single-element `libc::pollfd` referencing our owned `raw_fd`.
        let ready = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        if ready < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if ready == 0 {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!("timed out waiting for {label}"),
            ));
        }

        // SAFETY: `chunk` is a valid writable buffer of `chunk.len()` bytes.
        let n = unsafe { libc::read(raw_fd, chunk.as_mut_ptr().cast::<c_void>(), chunk.len()) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if n == 0 {
            return Ok(out);
        }
        let n = n as usize;
        if out.len().saturating_add(n) > max_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{label} exceeded {max_bytes} byte limit"),
            ));
        }
        out.extend_from_slice(&chunk[..n]);
    }
}

/// Queries Linux `statfs(2)` and returns the filesystem magic `f_type` as a `u32`, if available.
#[cfg(target_os = "linux")]
pub fn statfs_filesystem_type(path: &Path) -> Option<u32> {
    let cpath = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut buf = std::mem::MaybeUninit::<libc::statfs>::zeroed();
    // SAFETY: `cpath` is NUL-terminated and `buf` is a properly aligned `libc::statfs`.
    let rc = unsafe { libc::statfs(cpath.as_ptr(), buf.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    // SAFETY: `libc::statfs` succeeded (`rc == 0`), initializing `buf`.
    let stat = unsafe { buf.assume_init() };
    Some(stat.f_type as u32)
}

/// Safe `libc`-backed Linux `inotify` wrapper owning its kernel file descriptor via [`OwnedFd`].
#[cfg(target_os = "linux")]
pub mod inotify {
    use std::ffi::{c_int, c_void, CString};
    use std::io;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    pub const IN_CLOSE_WRITE: u32 = libc::IN_CLOSE_WRITE;
    pub const IN_MOVED_FROM: u32 = libc::IN_MOVED_FROM;
    pub const IN_MOVED_TO: u32 = libc::IN_MOVED_TO;
    pub const IN_CREATE: u32 = libc::IN_CREATE;
    pub const IN_DELETE: u32 = libc::IN_DELETE;
    pub const IN_DELETE_SELF: u32 = libc::IN_DELETE_SELF;
    pub const IN_MOVE_SELF: u32 = libc::IN_MOVE_SELF;
    pub const IN_Q_OVERFLOW: u32 = libc::IN_Q_OVERFLOW;
    pub const IN_IGNORED: u32 = libc::IN_IGNORED;
    pub const IN_ONLYDIR: u32 = libc::IN_ONLYDIR;
    pub const IN_DONT_FOLLOW: u32 = libc::IN_DONT_FOLLOW;
    pub const IN_ISDIR: u32 = libc::IN_ISDIR;

    /// Binary prefix layout of Linux `struct inotify_event` preceding the NUL-padded filename.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct InotifyEventHeader {
        pub wd: c_int,
        pub mask: u32,
        pub cookie: u32,
        pub len: u32,
    }

    /// Owned, non-blocking, close-on-exec Linux `inotify` instance.
    pub struct InotifyHandle {
        fd: OwnedFd,
    }

    impl InotifyHandle {
        /// Initializes a new `IN_NONBLOCK | IN_CLOEXEC` `inotify` descriptor.
        pub fn new() -> io::Result<Self> {
            // SAFETY: Standard Linux syscall; returns `-1` on error with `errno` set.
            let raw = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
            if raw < 0 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: `raw` is a newly created, exclusively owned kernel fd.
            let fd = unsafe { OwnedFd::from_raw_fd(raw) };
            Ok(Self { fd })
        }

        /// Registers an `inotify` watch on `path` with bitmask `mask`, returning its watch descriptor.
        pub fn add_watch(&self, path: &Path, mask: u32) -> io::Result<c_int> {
            let cpath = CString::new(path.as_os_str().as_bytes())
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL in path"))?;
            // SAFETY: `self.fd` is a live inotify fd and `cpath` is a valid NUL-terminated path.
            let wd = unsafe { libc::inotify_add_watch(self.fd.as_raw_fd(), cpath.as_ptr(), mask) };
            if wd < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(wd)
        }

        /// Removes an existing watch descriptor `wd` (best-effort; ignores `EINVAL` if already gone).
        pub fn rm_watch(&self, wd: c_int) {
            // SAFETY: `self.fd` is a live open inotify descriptor.
            unsafe {
                let _ = libc::inotify_rm_watch(self.fd.as_raw_fd(), wd);
            }
        }

        /// Polls the `inotify` descriptor for readability up to `timeout_ms` milliseconds.
        pub fn poll_readable(&self, timeout_ms: c_int) -> bool {
            let mut pfd = libc::pollfd {
                fd: self.fd.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: `pfd` points to 1 valid `libc::pollfd` struct.
            let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
            rc > 0 && (pfd.revents & libc::POLLIN) != 0
        }

        /// Reads raw `inotify_event` records into `buf`, returning the byte count or `-1` on `EAGAIN`/error.
        pub fn read_raw(&self, buf: &mut [u8]) -> isize {
            // SAFETY: `buf` is valid writable memory of `buf.len()` bytes.
            unsafe {
                libc::read(
                    self.fd.as_raw_fd(),
                    buf.as_mut_ptr().cast::<c_void>(),
                    buf.len(),
                )
            }
        }
    }
}

// ============================================================================
// Executable Lookup & Bubblewrap (`bwrap`) Availability Probe
// ============================================================================

/// Returns `true` iff `path` resolves to an existing regular file with executable permission bits.
pub fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Searches `$PATH` for the first executable regular file named `binary`.
pub fn find_in_path(binary: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(binary);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

/// Resolves the default host `bwrap` binary (`/usr/bin/bwrap` or `$PATH` lookup).
pub fn resolve_bwrap_bin(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return is_executable_file(p).then(|| p.to_path_buf());
    }
    let standard = PathBuf::from("/usr/bin/bwrap");
    if is_executable_file(&standard) {
        return Some(standard);
    }
    find_in_path("bwrap")
}

/// Resolves the standard `true` binary path used for lightweight sandbox/scope smoke probes.
pub fn resolve_true_bin() -> &'static str {
    if is_executable_file(Path::new("/usr/bin/true")) {
        "/usr/bin/true"
    } else if is_executable_file(Path::new("/bin/true")) {
        "/bin/true"
    } else {
        "true"
    }
}

/// Runs a lightweight smoke probe
/// (`bwrap --ro-bind / / --unshare-pid --unshare-ipc --unshare-uts --die-with-parent -- true`)
/// with a cleared environment to verify unprivileged user+PID+IPC+UTS namespaces actually work on
/// this host/kernel.
pub fn probe_bwrap_binary(bwrap_bin: &Path) -> bool {
    if !is_executable_file(bwrap_bin) {
        return false;
    }
    let true_bin = resolve_true_bin();
    let mut cmd = std::process::Command::new(bwrap_bin);
    cmd.env_clear()
        .env("PATH", "/usr/bin:/bin")
        .args([
            "--ro-bind",
            "/",
            "/",
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--die-with-parent",
            "--",
            true_bin,
        ])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    cmd.status().is_ok_and(|st| st.success())
}

/// Probes host `bwrap` availability once and caches the resolved binary path.
pub fn probe_bwrap_available() -> Option<PathBuf> {
    AUTO_BWRAP_PROBE
        .get_or_init(|| {
            let bin = resolve_bwrap_bin(None)?;
            probe_bwrap_binary(&bin).then_some(bin)
        })
        .clone()
}

/// Expands a leading `~` or `~/...` against `$HOME` (falling back to `/tmp` when unset/empty).
pub fn expand_tilde_path(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    let home = || {
        std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/tmp"))
    };
    if trimmed == "~" {
        return home();
    }
    if let Some(rest) = trimmed.strip_prefix("~/") {
        return home().join(rest);
    }
    PathBuf::from(trimmed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn reject_symlink_and_open_nofollow_refuse_symlinks_and_fifos() {
        let root = std::env::temp_dir().join(format!("orca-fs-safe-{}", unique_nonce_hex()));
        fs::create_dir_all(&root).unwrap();

        let real = root.join("real.txt");
        fs::write(&real, b"hello").unwrap();
        let sym = root.join("sym.txt");
        std::os::unix::fs::symlink(&real, &sym).unwrap();

        assert!(reject_symlink_path(&real).is_ok());
        assert!(reject_symlink_path(&sym).is_err());

        let dir_real = root.join("dir_real");
        fs::create_dir_all(&dir_real).unwrap();
        let dir_sym = root.join("dir_sym");
        std::os::unix::fs::symlink(&dir_real, &dir_sym).unwrap();
        assert!(reject_symlink_ancestors(&dir_sym.join("child.txt")).is_err());

        assert!(open_file_nofollow(&real).is_ok());
        let sym_err = open_file_nofollow(&sym).unwrap_err();
        assert!(is_eloop(&sym_err), "expected ELOOP, got {sym_err:?}");

        let fifo = root.join("trap.fifo");
        mkfifo_0600(&fifo).unwrap();
        let fifo_err = open_file_nofollow(&fifo).unwrap_err();
        assert_eq!(fifo_err.kind(), io::ErrorKind::InvalidData);

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn write_atomic_0600_enforces_mode_and_refuses_symlink_target() {
        let root = std::env::temp_dir().join(format!("orca-fs-atomic-{}", unique_nonce_hex()));
        let target = root.join("orca").join("state.json");

        write_atomic_0600(&target, br#"{"ok":true}"#).unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), r#"{"ok":true}"#);
        let mode = fs::metadata(&target).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        let dir_mode = fs::metadata(target.parent().unwrap())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(dir_mode, 0o700);

        // Symlink leaf target must be rejected without modifying the target file.
        let victim = root.join("victim.txt");
        fs::write(&victim, b"untouched").unwrap();
        let link = root.join("orca").join("link.json");
        std::os::unix::fs::symlink(&victim, &link).unwrap();
        assert!(write_atomic_0600(&link, b"overwrite").is_err());
        assert_eq!(fs::read_to_string(&victim).unwrap(), "untouched");

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cloexec_pipe_and_bounded_deadline_read_work() {
        let (r, w) = create_cloexec_pipe().unwrap();
        let mut wf = File::from(w);
        wf.write_all(b"ping-pong").unwrap();
        drop(wf);

        let bytes = read_fd_bounded_with_deadline(
            r,
            64,
            Instant::now() + std::time::Duration::from_secs(2),
            "test-pipe",
        )
        .unwrap();
        assert_eq!(bytes, b"ping-pong");
    }

    #[test]
    fn unique_nonce_hex_produces_distinct_32_char_hex_strings() {
        let a = unique_nonce_hex();
        let b = unique_nonce_hex();
        assert_eq!(a.len(), 32);
        assert_eq!(b.len(), 32);
        assert!(a.bytes().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(a, b);
    }

    #[cfg(unix)]
    #[test]
    fn adversarial_symlink_chains_loops_and_dangling_targets_are_rejected() {
        let root = std::env::temp_dir().join(format!("orca-fs-chains-{}", unique_nonce_hex()));
        fs::create_dir_all(&root).unwrap();

        // 1. Multi-hop file symlink chain: link3 -> link2 -> link1 -> real.txt
        let real = root.join("real.txt");
        fs::write(&real, b"original").unwrap();
        let link1 = root.join("link1");
        let link2 = root.join("link2");
        let link3 = root.join("link3");
        std::os::unix::fs::symlink(&real, &link1).unwrap();
        std::os::unix::fs::symlink(&link1, &link2).unwrap();
        std::os::unix::fs::symlink(&link2, &link3).unwrap();

        let err = reject_symlink_path(&link3).unwrap_err();
        assert!(is_symlink_rejection(&err));
        let open_err = open_file_nofollow(&link3).unwrap_err();
        assert!(is_eloop(&open_err));
        assert!(is_symlink_rejection(&open_err));
        let write_err = write_atomic_0600(&link3, b"clobber").unwrap_err();
        assert!(is_symlink_rejection(&write_err));
        assert_eq!(fs::read_to_string(&real).unwrap(), "original");

        // 2. Multi-hop directory symlink chain: dir_link2 -> dir_link1 -> real_dir
        let real_dir = root.join("real_dir");
        fs::create_dir_all(&real_dir).unwrap();
        let dir_link1 = root.join("dir_link1");
        let dir_link2 = root.join("dir_link2");
        std::os::unix::fs::symlink(&real_dir, &dir_link1).unwrap();
        std::os::unix::fs::symlink(&dir_link1, &dir_link2).unwrap();
        let nested_via_chain = dir_link2.join("nested").join("secret.json");
        assert!(is_symlink_rejection(
            &reject_symlink_ancestors(&nested_via_chain).unwrap_err()
        ));
        assert!(is_symlink_rejection(
            &write_atomic_0600(&nested_via_chain, b"x").unwrap_err()
        ));
        assert!(!real_dir.join("nested").exists());

        // 3. Dangling symlink and circular symlink loop
        let missing_target = root.join("does_not_exist.txt");
        let dangling = root.join("dangling.txt");
        std::os::unix::fs::symlink(&missing_target, &dangling).unwrap();
        assert!(is_symlink_rejection(
            &reject_symlink_path(&dangling).unwrap_err()
        ));
        assert!(is_eloop(&open_file_nofollow(&dangling).unwrap_err()));
        assert!(write_atomic_0600(&dangling, b"created").is_err());
        assert!(!missing_target.exists());

        let loop_a = root.join("loop_a");
        let loop_b = root.join("loop_b");
        std::os::unix::fs::symlink(&loop_b, &loop_a).unwrap();
        std::os::unix::fs::symlink(&loop_a, &loop_b).unwrap();
        assert!(is_symlink_rejection(
            &reject_symlink_path(&loop_a).unwrap_err()
        ));
        assert!(is_eloop(&open_file_nofollow(&loop_a).unwrap_err()));

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn adversarial_parent_traversal_and_nul_or_control_paths_are_rejected() {
        let root = std::env::temp_dir().join(format!("orca-fs-trav-{}", unique_nonce_hex()));
        let sub = root.join("sub");
        fs::create_dir_all(&sub).unwrap();
        let victim = root.join("victim.txt");
        fs::write(&victim, b"safe").unwrap();

        // Parent-directory (`..`) traversal cases
        let traversal_paths = [
            sub.join("..").join("victim.txt"),
            PathBuf::from("../etc/passwd"),
            root.join("a").join("..").join("..").join("escape.json"),
        ];
        for p in &traversal_paths {
            let err = validate_safe_path(p).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
            assert!(!is_symlink_rejection(&err));
            assert_eq!(
                reject_symlink_path(p).unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
            assert_eq!(
                open_file_nofollow(p).unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
            assert_eq!(
                write_atomic_0600(p, b"pwn").unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
        }
        assert_eq!(fs::read_to_string(&victim).unwrap(), "safe");

        // Empty, NUL, C0 control, and DEL paths
        let bad_paths = [
            "",
            "/tmp/orca\0nul.txt",
            "/tmp/orca\nnewline.txt",
            "/tmp/orca\rcr.txt",
            "/tmp/orca\x07bell.txt",
            "/tmp/orca\x1besc.txt",
            "/tmp/orca\x7fdel.txt",
        ];
        for raw in bad_paths {
            let p = Path::new(raw);
            assert_eq!(
                validate_safe_path(p).unwrap_err().kind(),
                io::ErrorKind::InvalidInput,
                "expected InvalidInput for {raw:?}"
            );
            assert_eq!(
                write_atomic_0600(p, b"x").unwrap_err().kind(),
                io::ErrorKind::InvalidInput,
                "write_atomic_0600 must reject {raw:?}"
            );
            assert_eq!(
                open_file_nofollow(p).unwrap_err().kind(),
                io::ErrorKind::InvalidInput,
                "open_file_nofollow must reject {raw:?}"
            );
        }

        // Syscall wrappers also reject interior NUL safely
        assert_eq!(
            mkfifo_0600(Path::new("/tmp/orca\0fifo"))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn write_atomic_0600_concurrent_overwrites_never_tear_or_leak_temps() {
        use std::io::Read;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        let root = std::env::temp_dir().join(format!("orca-fs-conc-{}", unique_nonce_hex()));
        let dir = root.join("orca");
        let target = dir.join("state.json");
        write_atomic_0600(&target, br#"{"writer":0,"iter":0,"pad":"init"}"#).unwrap();

        let done = Arc::new(AtomicBool::new(false));
        let reader_done = Arc::clone(&done);
        let reader_target = target.clone();

        std::thread::scope(|scope| {
            // Concurrent reader verifying every snapshot observed is whole, valid, and 0o600.
            let reader = scope.spawn(move || {
                let mut reads = 0usize;
                while !reader_done.load(Ordering::Acquire) || reads < 10 {
                    let mut file = open_file_nofollow(&reader_target).unwrap();
                    let mode = file.metadata().unwrap().permissions().mode() & 0o777;
                    assert_eq!(mode, 0o600, "target file mode must always remain 0o600");
                    let mut content = String::new();
                    file.read_to_string(&mut content).unwrap();
                    assert!(
                        content.starts_with(r#"{"writer":"#) && content.ends_with('}'),
                        "observed torn atomic write: {content:?}"
                    );
                    reads += 1;
                    if reads > 5000 {
                        break;
                    }
                }
            });

            // 6 concurrent writers racing atomic 0600 overwrites.
            let mut writers = Vec::new();
            for writer_id in 1..=6usize {
                let path = target.clone();
                writers.push(scope.spawn(move || {
                    let pad = "x".repeat(writer_id * 37);
                    for iter in 0..25usize {
                        let body =
                            format!(r#"{{"writer":{writer_id},"iter":{iter},"pad":"{pad}"}}"#);
                        write_atomic_0600(&path, body.as_bytes()).unwrap();
                    }
                }));
            }

            for handle in writers {
                handle.join().unwrap();
            }
            done.store(true, Ordering::Release);
            reader.join().unwrap();
        });

        let final_mode = fs::metadata(&target).unwrap().permissions().mode() & 0o777;
        assert_eq!(final_mode, 0o600);
        let entries: Vec<String> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            entries,
            vec!["state.json".to_string()],
            "atomic temp files must never leak after concurrent writes"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
