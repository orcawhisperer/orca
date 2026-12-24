//! Unprivileged `bwrap` (bubblewrap) command builder, `--tmp-overlay` capability probing,
//! sensitive directory/file masking, cross-harness quarantine mounts, and worktree git-admin
//! validation.

use std::collections::HashSet;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;

use tracing::warn;

use crate::fs_safe::resolve_bwrap_bin;
use crate::harness::{is_executable_file, HarnessError};
use crate::types::JobMode;

#[cfg(unix)]
use super::current_euid;
use super::env::{
    apply_harness_env_plan, resolve_harness_env_plan, scrub_std_child_env, HarnessEnvPlan,
};
use super::pasta::maybe_push_pasta_dns_resolv_bind;
use super::staging::AGY_EPHEMERAL_MASK_FILES;
use super::{resolve_effective_home, HarnessKind, SandboxSpec};

/// Sensitive directories under `$HOME` masked unconditionally with `--tmpfs` when present.
const SENSITIVE_HOME_DIRS: &[&str] = &[
    ".ssh",
    ".gnupg",
    ".aws",
    ".kube",
    ".docker",
    ".pki",
    ".password-store",
    ".config/BraveSoftware",
    ".config/chromium",
    ".config/google-chrome",
    ".config/systemd",
    ".config/gh",
    ".config/gcloud",
    ".local/bin",
    ".local/share/keyrings",
];

/// Sensitive individual files under `$HOME` masked unconditionally with `--ro-bind /dev/null`.
const SENSITIVE_HOME_FILES: &[&str] = &[
    "API_KEYS",
    "API_KEY",
    "API KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "OLLAMA_API_KEY",
    ".netrc",
    ".git-credentials",
    ".cargo/credentials.toml",
    ".npmrc",
];

/// Orca's own binaries in `~/.local/bin` that MUST NEVER be re-exposed inside the worker sandbox.
const FORBIDDEN_LOCAL_BIN_NAMES: &[&str] = &["orcad", "orca-ctl", "orca-browser-host"];

/// Maximum byte size permitted when reading git worktree pointer files (`gitdir`, `commondir`, `.git`).
const MAX_GIT_POINTER_FILE_BYTES: u64 = 8 * 1024;

/// Cross-session Claude state directories under `~/.claude` masked with `--tmpfs` when present.
pub(super) const CLAUDE_QUARANTINE_SUBDIRS: &[&str] = &[
    "plans",
    "file-history",
    "todos",
    "tasks",
    "debug",
    "paste-cache",
    "shell-snapshots",
    "backups",
    "jobs",
    "telemetry",
    "daemon",
    "session-env",
    "state",
];

/// Read-only files under `~/.claude` overlaid in legacy `bwrap < 0.9` Plan fallback mode.
const CLAUDE_FALLBACK_RO_FILES: &[&str] = &["settings.json", "settings.local.json", "CLAUDE.md"];

/// Read-only directories under `~/.claude` overlaid in legacy `bwrap < 0.9` Plan fallback mode.
const CLAUDE_FALLBACK_RO_DIRS: &[&str] =
    &["hooks", "plugins", "agents", "commands", "skills", "chrome"];

/// Cross-session Codex state directories under `~/.codex` masked with `--tmpfs` when present.
pub(super) const CODEX_QUARANTINE_SUBDIRS: &[&str] = &[
    "archived_sessions",
    "log",
    "shell_snapshots",
    "memories",
    "sqlite",
    "tmp",
];

/// Read-only files under `~/.codex` overlaid in legacy `bwrap < 0.9` Plan fallback mode.
const CODEX_FALLBACK_RO_FILES: &[&str] = &["config.toml", "hooks.json", "AGENTS.md"];

/// Read-only directories under `~/.codex` overlaid in legacy `bwrap < 0.9` Plan fallback mode.
const CODEX_FALLBACK_RO_DIRS: &[&str] = &["hooks", "skills", "rules", "plugins"];

/// Cross-session Agy state directories under `~/.gemini/antigravity-cli` masked with `--tmpfs` when present.
pub(super) const AGY_QUARANTINE_SUBDIRS: &[&str] = &[
    "daemon",
    "persistent_terminals",
    "worktrees",
    "annotations",
    "implicit",
    "cache",
    "log",
    "crashes",
    "presence",
];

/// Cached one-time feature probe for `bwrap --tmp-overlay` support (>= 0.9.0).
static BWRAP_TMP_OVERLAY_SUPPORT: OnceLock<bool> = OnceLock::new();

pub(super) fn probe_bwrap_tmp_overlay_binary(bwrap_bin: &Path) -> bool {
    if !is_executable_file(bwrap_bin) {
        return false;
    }
    let mut cmd = std::process::Command::new(bwrap_bin);
    cmd.arg("--help")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
    scrub_std_child_env(&mut cmd);
    cmd.output().is_ok_and(|out| {
        out.status.success() && String::from_utf8_lossy(&out.stdout).contains("--tmp-overlay")
    })
}

/// Probes once via `bwrap --help` whether the host `bwrap` binary supports `--tmp-overlay`
/// (>= 0.9.0). Safe offline and inside restricted sandboxes (needs no user namespaces).
pub fn bwrap_supports_tmp_overlay() -> bool {
    *BWRAP_TMP_OVERLAY_SUPPORT.get_or_init(|| {
        resolve_bwrap_bin(None).is_some_and(|bin| probe_bwrap_tmp_overlay_binary(&bin))
    })
}

#[derive(Debug, Clone, Copy)]
pub(super) struct BwrapBuildOptions<'a> {
    pub(super) home_override: Option<&'a Path>,
    pub(super) pasta_active: bool,
    pub(super) pasta_handshake_fds: Option<(i32, i32)>,
    pub(super) use_tmp_overlay: bool,
}

pub(super) fn resolve_effective_tmp_overlay(bwrap_bin: &Path, explicit_bin: bool) -> bool {
    if explicit_bin {
        probe_bwrap_tmp_overlay_binary(bwrap_bin)
    } else {
        bwrap_supports_tmp_overlay()
    }
}

fn read_bounded_regular_file(path: &Path, max_bytes: u64) -> Result<String, HarnessError> {
    let sym_meta = fs::symlink_metadata(path).map_err(|e| {
        HarnessError::InvalidInput(format!(
            "worktree metadata '{}' does not exist: {e}",
            path.display()
        ))
    })?;
    if !sym_meta.file_type().is_file() || sym_meta.file_type().is_symlink() {
        return Err(HarnessError::InvalidInput(format!(
            "worktree metadata '{}' must be a regular non-symlink file",
            path.display()
        )));
    }
    if sym_meta.len() > max_bytes {
        return Err(HarnessError::InvalidInput(format!(
            "worktree metadata '{}' exceeds {} byte limit",
            path.display(),
            max_bytes
        )));
    }
    let file = fs::File::open(path).map_err(|e| {
        HarnessError::InvalidInput(format!(
            "failed to open worktree metadata '{}': {e}",
            path.display()
        ))
    })?;
    let fd_meta = file.metadata().map_err(|e| {
        HarnessError::InvalidInput(format!(
            "failed to stat worktree metadata '{}': {e}",
            path.display()
        ))
    })?;
    if !fd_meta.file_type().is_file() {
        return Err(HarnessError::InvalidInput(format!(
            "opened worktree metadata '{}' is not a regular file",
            path.display()
        )));
    }
    let mut buf = Vec::with_capacity(sym_meta.len().min(max_bytes) as usize);
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| {
            HarnessError::InvalidInput(format!(
                "failed to read worktree metadata '{}': {e}",
                path.display()
            ))
        })?;
    if buf.len() as u64 > max_bytes {
        return Err(HarnessError::InvalidInput(format!(
            "worktree metadata '{}' exceeded {} byte read cap",
            path.display(),
            max_bytes
        )));
    }
    String::from_utf8(buf).map_err(|_| {
        HarnessError::InvalidInput(format!(
            "worktree metadata '{}' is not valid UTF-8",
            path.display()
        ))
    })
}

/// Strictly validates that `admin_dir` is a single registered git worktree admin directory
/// (`<repo_common_dir>/worktrees/<name>`), NEVER a whole `.git` directory, `.git/hooks`,
/// `.git/worktrees` parent, or a symlink.
///
/// Requires `<common_dir>/HEAD` (regular non-symlink file) AND `<common_dir>/objects`
/// (non-symlink directory), bounded non-symlink `gitdir` & `commondir` (with `commondir`
/// resolving strictly to `<common_dir>`), no `config`/`config.worktree`/`hooks` inside
/// `admin_dir`, and non-symlink `index` (when present).
pub fn validate_worktree_git_admin_dir(admin_dir: &Path) -> Result<PathBuf, HarnessError> {
    if !admin_dir.is_absolute() {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' must be absolute",
            admin_dir.display()
        )));
    }
    if admin_dir
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' cannot contain '..'",
            admin_dir.display()
        )));
    }
    let meta = fs::symlink_metadata(admin_dir).map_err(|e| {
        HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' does not exist: {e}",
            admin_dir.display()
        ))
    })?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' must be a non-symlink directory",
            admin_dir.display()
        )));
    }
    let canon = fs::canonicalize(admin_dir).map_err(|e| {
        HarnessError::InvalidInput(format!(
            "failed to canonicalize worktree_git_admin_dir '{}': {e}",
            admin_dir.display()
        ))
    })?;
    let Some(name) = canon.file_name().and_then(OsStr::to_str) else {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' has invalid directory name",
            canon.display()
        )));
    };
    if name.is_empty() || name == "." || name == ".." || name == "hooks" {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' has disallowed leaf name '{name}'",
            canon.display()
        )));
    }
    let Some(parent) = canon.parent() else {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' has no parent directory",
            canon.display()
        )));
    };
    if parent.file_name().and_then(OsStr::to_str) != Some("worktrees") {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' must be a direct child of a 'worktrees' directory (refusing whole .git bind)",
            canon.display()
        )));
    }
    let Some(common_dir) = parent.parent() else {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' has no git common directory grandparent",
            canon.display()
        )));
    };
    let head_ok = fs::symlink_metadata(common_dir.join("HEAD"))
        .is_ok_and(|m| m.file_type().is_file() && !m.file_type().is_symlink());
    let objects_ok = fs::symlink_metadata(common_dir.join("objects"))
        .is_ok_and(|m| m.is_dir() && !m.file_type().is_symlink());
    if !(head_ok && objects_ok) {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' grandparent '{}' is not a valid git common directory (requires HEAD file and objects dir)",
            canon.display(),
            common_dir.display()
        )));
    }

    // Reject injected per-worktree config/hooks inside the admin directory.
    for forbidden in ["config", "config.worktree", "hooks"] {
        if fs::symlink_metadata(canon.join(forbidden)).is_ok() {
            return Err(HarnessError::InvalidInput(format!(
                "worktree_git_admin_dir '{}' contains forbidden entry '{forbidden}'",
                canon.display()
            )));
        }
    }

    // Bounded non-symlink check for `gitdir`.
    let _gitdir_raw = read_bounded_regular_file(&canon.join("gitdir"), MAX_GIT_POINTER_FILE_BYTES)?;

    // Bounded non-symlink check for `commondir`, resolving strictly to `common_dir`.
    let commondir_raw =
        read_bounded_regular_file(&canon.join("commondir"), MAX_GIT_POINTER_FILE_BYTES)?;
    let commondir_lines: Vec<&str> = commondir_raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if commondir_lines.len() != 1 {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' has malformed commondir file",
            canon.display()
        )));
    }
    let resolved_common = {
        let p = PathBuf::from(commondir_lines[0]);
        if p.is_relative() {
            canon.join(p)
        } else {
            p
        }
    };
    let canon_common = fs::canonicalize(common_dir).unwrap_or_else(|_| common_dir.to_path_buf());
    let canon_resolved_common = fs::canonicalize(&resolved_common).map_err(|_| {
        HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' commondir target '{}' cannot be resolved",
            canon.display(),
            commondir_lines[0]
        ))
    })?;
    if canon_resolved_common != canon_common {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' commondir '{}' does not match '{}'",
            canon.display(),
            canon_resolved_common.display(),
            canon_common.display()
        )));
    }

    // If `index` exists, reject symlinks or non-regular files.
    let idx_path = canon.join("index");
    if let Ok(idx_meta) = fs::symlink_metadata(&idx_path) {
        if !idx_meta.file_type().is_file() || idx_meta.file_type().is_symlink() {
            return Err(HarnessError::InvalidInput(format!(
                "worktree_git_admin_dir '{}' index is a symlink or non-regular file",
                canon.display()
            )));
        }
    }

    Ok(canon)
}

/// Verifies mutual linkage between `canon_admin` (`<common_dir>/worktrees/<name>`) and
/// `canon_wt` (`<worktree_path>`): `<canon_admin>/gitdir` points to `<canon_wt>/.git` AND
/// `<canon_wt>/.git` is a regular non-symlink file pointing back to `canon_admin`.
fn verify_admin_matches_worktree(canon_admin: &Path, canon_wt: &Path) -> Result<(), HarnessError> {
    let expected_dot_git = canon_wt.join(".git");
    let raw_gitdir =
        read_bounded_regular_file(&canon_admin.join("gitdir"), MAX_GIT_POINTER_FILE_BYTES)?;
    let target_path = PathBuf::from(raw_gitdir.trim());
    let admin_points_to_wt = target_path == expected_dot_git
        || target_path
            .parent()
            .and_then(|p| fs::canonicalize(p).ok())
            .is_some_and(|p| {
                p == canon_wt && target_path.file_name().and_then(OsStr::to_str) == Some(".git")
            });
    if !admin_points_to_wt {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' gitdir does not match worktree '{}'",
            canon_admin.display(),
            canon_wt.display()
        )));
    }

    let dot_git_raw = read_bounded_regular_file(&expected_dot_git, 4096)?;
    let lines: Vec<&str> = dot_git_raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.len() != 1 {
        return Err(HarnessError::InvalidInput(format!(
            "worktree '{}' .git file has unexpected line count",
            canon_wt.display()
        )));
    }
    let Some(declared_raw) = lines[0].strip_prefix("gitdir:").map(str::trim) else {
        return Err(HarnessError::InvalidInput(format!(
            "worktree '{}' .git file does not start with 'gitdir:'",
            canon_wt.display()
        )));
    };
    let declared_path = {
        let p = PathBuf::from(declared_raw);
        if p.is_relative() {
            canon_wt.join(p)
        } else {
            p
        }
    };
    let canon_declared = fs::canonicalize(&declared_path).map_err(|_| {
        HarnessError::InvalidInput(format!(
            "worktree '{}' .git target '{}' is invalid",
            canon_wt.display(),
            declared_raw
        ))
    })?;
    if canon_declared != canon_admin {
        return Err(HarnessError::InvalidInput(format!(
            "worktree '{}' .git points to '{}', expected '{}'",
            canon_wt.display(),
            canon_declared.display(),
            canon_admin.display()
        )));
    }
    Ok(())
}

/// Bidirectional path overlap check on both raw and canonical paths.
///
/// Returns `true` if `a == b`, `a` is inside `b`, OR `b` is inside `a` (preventing ancestor
/// mounts such as `~/.config` or `~/.local` from shadowing child `--tmpfs` masks).
fn paths_overlap(a: &Path, b: &Path) -> bool {
    let canon_a = fs::canonicalize(a).unwrap_or_else(|_| a.to_path_buf());
    let canon_b = fs::canonicalize(b).unwrap_or_else(|_| b.to_path_buf());
    a == b
        || a.starts_with(b)
        || b.starts_with(a)
        || canon_a == canon_b
        || canon_a.starts_with(&canon_b)
        || canon_b.starts_with(&canon_a)
}

fn is_path_inside_masked(path: &Path, masked_dirs: &HashSet<PathBuf>) -> bool {
    masked_dirs.iter().any(|m| paths_overlap(path, m))
}

fn validate_worktree_bind_path(
    wt: &Path,
    sensitive_paths: &HashSet<PathBuf>,
    allowed_state_roots: &[PathBuf],
    home: &Path,
) -> Result<PathBuf, HarnessError> {
    if !wt.is_absolute() {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_path '{}' must be absolute",
            wt.display()
        )));
    }
    let meta = fs::symlink_metadata(wt).map_err(|e| {
        HarnessError::InvalidInput(format!(
            "worktree_path '{}' does not exist: {e}",
            wt.display()
        ))
    })?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_path '{}' must be a non-symlink directory",
            wt.display()
        )));
    }
    let canon = fs::canonicalize(wt).map_err(|e| {
        HarnessError::InvalidInput(format!(
            "failed to canonicalize worktree_path '{}': {e}",
            wt.display()
        ))
    })?;
    if canon == Path::new("/") || canon == home {
        return Err(HarnessError::InvalidInput(format!(
            "refusing unsafe worktree_path '{}'",
            canon.display()
        )));
    }
    for masked in sensitive_paths {
        if paths_overlap(&canon, masked) {
            // ONLY allow a direct child strictly inside `<orca_state_dir>/worktrees/<job-id>`
            // (never an ancestor like `~/.local` / `~/.local/state` / `~/.local/state/orca`!).
            let allowed_wt_child = allowed_state_roots.iter().any(|state_dir| {
                let wt_root = state_dir.join("worktrees");
                canon.parent() == Some(wt_root.as_path()) && canon != *state_dir
            });
            if !allowed_wt_child {
                return Err(HarnessError::InvalidInput(format!(
                    "refusing worktree_path '{}' overlapping masked directory '{}'",
                    canon.display(),
                    masked.display()
                )));
            }
        }
    }
    Ok(canon)
}

fn push_mask_dir(
    args: &mut Vec<OsString>,
    mounted_masks: &mut HashSet<PathBuf>,
    sensitive_paths: &mut HashSet<PathBuf>,
    path: PathBuf,
) {
    sensitive_paths.insert(path.clone());
    if mounted_masks.contains(&path) {
        return;
    }
    let Ok(sym_meta) = fs::symlink_metadata(&path) else {
        return;
    };
    if sym_meta.is_dir() {
        args.push(OsString::from("--tmpfs"));
        args.push(path.as_os_str().to_os_string());
        mounted_masks.insert(path);
    } else if sym_meta.file_type().is_symlink() {
        if let Ok(target_meta) = fs::metadata(&path) {
            if target_meta.is_dir() {
                args.push(OsString::from("--tmpfs"));
                args.push(path.as_os_str().to_os_string());
                mounted_masks.insert(path);
            } else if target_meta.is_file() {
                args.push(OsString::from("--ro-bind"));
                args.push(OsString::from("/dev/null"));
                args.push(path.as_os_str().to_os_string());
                mounted_masks.insert(path);
            }
        }
    } else if sym_meta.is_file() {
        args.push(OsString::from("--ro-bind"));
        args.push(OsString::from("/dev/null"));
        args.push(path.as_os_str().to_os_string());
        mounted_masks.insert(path);
    }
}

fn push_mask_file(
    args: &mut Vec<OsString>,
    mounted_masks: &mut HashSet<PathBuf>,
    sensitive_paths: &mut HashSet<PathBuf>,
    path: PathBuf,
) {
    sensitive_paths.insert(path.clone());
    if mounted_masks.contains(&path) {
        return;
    }
    let Ok(sym_meta) = fs::symlink_metadata(&path) else {
        return;
    };
    if sym_meta.is_file() {
        args.push(OsString::from("--ro-bind"));
        args.push(OsString::from("/dev/null"));
        args.push(path.as_os_str().to_os_string());
        mounted_masks.insert(path);
    } else if sym_meta.is_dir() {
        args.push(OsString::from("--tmpfs"));
        args.push(path.as_os_str().to_os_string());
        mounted_masks.insert(path);
    } else if sym_meta.file_type().is_symlink() {
        if let Ok(target_meta) = fs::metadata(&path) {
            if target_meta.is_file() {
                args.push(OsString::from("--ro-bind"));
                args.push(OsString::from("/dev/null"));
                args.push(path.as_os_str().to_os_string());
                mounted_masks.insert(path);
            } else if target_meta.is_dir() {
                args.push(OsString::from("--tmpfs"));
                args.push(path.as_os_str().to_os_string());
                mounted_masks.insert(path);
            }
        }
    }
}

fn symlinked_harness_path_err(path: &Path) -> HarnessError {
    HarnessError::InvalidInput(format!(
        "refusing to run sandboxed worker with symlinked harness path '{}'",
        path.display()
    ))
}

/// Safely binds an active harness state directory (strictly non-symlink and non-overlapping
/// with any sensitive mask). Fails closed if `dir` exists as a symlink. Returns `Ok(true)` if
/// `--bind` was emitted.
fn push_active_harness_bind_dir(
    bwrap_args: &mut Vec<OsString>,
    dir: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) -> Result<bool, HarnessError> {
    let meta = match fs::symlink_metadata(dir) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(HarnessError::Io(e)),
    };
    if meta.file_type().is_symlink() {
        return Err(symlinked_harness_path_err(dir));
    }
    if !meta.is_dir() {
        warn!(
            path = %dir.display(),
            "refusing to bind non-directory harness state path"
        );
        return Ok(false);
    }
    if is_path_inside_masked(dir, sensitive_paths) {
        warn!(
            path = %dir.display(),
            "refusing to bind harness state directory overlapping sensitive mask"
        );
        return Ok(false);
    }
    bwrap_args.push(OsString::from("--bind"));
    bwrap_args.push(dir.as_os_str().to_os_string());
    bwrap_args.push(dir.as_os_str().to_os_string());
    Ok(true)
}

/// Mounts an active harness config/state directory on an ephemeral `--tmp-overlay`
/// (`--overlay-src <dir> --tmp-overlay <dir>`) when it exists on host as a real non-symlink
/// directory and does not overlap any sensitive mask. Fails closed if `dir` exists as a symlink.
///
/// Any writes, creations, deletions, or renames inside `<dir>` land strictly in an invisible
/// tmpfs that disappears when `bwrap` exits — NEVER mutating the host directory. Returns
/// `Ok(true)` if the overlay flags were emitted.
fn push_active_harness_tmp_overlay_dir(
    bwrap_args: &mut Vec<OsString>,
    dir: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) -> Result<bool, HarnessError> {
    let meta = match fs::symlink_metadata(dir) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(HarnessError::Io(e)),
    };
    if meta.file_type().is_symlink() {
        return Err(symlinked_harness_path_err(dir));
    }
    if !meta.is_dir() {
        warn!(
            path = %dir.display(),
            "refusing to overlay non-directory harness state path"
        );
        return Ok(false);
    }
    if is_path_inside_masked(dir, sensitive_paths) {
        warn!(
            path = %dir.display(),
            "refusing to overlay harness state directory overlapping sensitive mask"
        );
        return Ok(false);
    }
    bwrap_args.push(OsString::from("--overlay-src"));
    bwrap_args.push(dir.as_os_str().to_os_string());
    bwrap_args.push(OsString::from("--tmp-overlay"));
    bwrap_args.push(dir.as_os_str().to_os_string());
    Ok(true)
}

/// Overlays `path` strictly read-only (`--ro-bind`) when it exists on host as a regular
/// non-symlink file and does not overlap any sensitive mask.
///
/// Checks ONLY via `symlink_metadata` (NEVER opens the file), preventing symlink traversal and
/// FIFO blocking hangs. Does NOT overlay nonexistent paths with `--ro-bind /dev/null`, because
/// `bwrap` creates a persistent empty `0444` mountpoint file on the writable host bind directory
/// when the destination does not exist.
fn push_ro_file_bind_if_regular(
    bwrap_args: &mut Vec<OsString>,
    path: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return;
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        warn!(
            path = %path.display(),
            "skipping read-only file bind because target is a symlink or non-regular file"
        );
        return;
    }
    if is_path_inside_masked(path, sensitive_paths) {
        return;
    }
    bwrap_args.push(OsString::from("--ro-bind"));
    bwrap_args.push(path.as_os_str().to_os_string());
    bwrap_args.push(path.as_os_str().to_os_string());
}

/// Overlays `path` strictly read-only (`--ro-bind`) when it exists on host as a real
/// non-symlink directory and does not overlap any sensitive mask.
fn push_ro_dir_bind_if_real(
    bwrap_args: &mut Vec<OsString>,
    path: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return;
    };
    if meta.file_type().is_symlink() || !meta.is_dir() {
        warn!(
            path = %path.display(),
            "skipping read-only directory bind because target is a symlink or non-directory"
        );
        return;
    }
    if is_path_inside_masked(path, sensitive_paths) {
        return;
    }
    bwrap_args.push(OsString::from("--ro-bind"));
    bwrap_args.push(path.as_os_str().to_os_string());
    bwrap_args.push(path.as_os_str().to_os_string());
}

/// Overlays `path` strictly read-only (`--ro-bind`) when it exists on host as a real
/// non-symlink file or directory and does not overlap any sensitive mask.
fn push_ro_entry_bind_if_real(
    bwrap_args: &mut Vec<OsString>,
    path: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return;
    };
    let ft = meta.file_type();
    if ft.is_symlink() || (!ft.is_dir() && !ft.is_file()) {
        warn!(
            path = %path.display(),
            "skipping read-only bind because target is a symlink or non-regular entry"
        );
        return;
    }
    if is_path_inside_masked(path, sensitive_paths) {
        return;
    }
    bwrap_args.push(OsString::from("--ro-bind"));
    bwrap_args.push(path.as_os_str().to_os_string());
    bwrap_args.push(path.as_os_str().to_os_string());
}

/// Masks an existing real non-symlink directory inside an active harness state dir with `--tmpfs`
/// so cross-session history/state is neither readable nor writable. Fails closed if `path` exists
/// on host as a symlink.
fn push_quarantine_tmpfs_dir_if_real(
    bwrap_args: &mut Vec<OsString>,
    path: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) -> Result<(), HarnessError> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(HarnessError::Io(e)),
    };
    if meta.file_type().is_symlink() {
        return Err(symlinked_harness_path_err(path));
    }
    if !meta.is_dir() {
        warn!(
            path = %path.display(),
            "skipping quarantine tmpfs mask because target is not a directory"
        );
        return Ok(());
    }
    if is_path_inside_masked(path, sensitive_paths) {
        return Ok(());
    }
    bwrap_args.push(OsString::from("--tmpfs"));
    bwrap_args.push(path.as_os_str().to_os_string());
    Ok(())
}

/// Masks a harness directory (such as `~/.claude/sessions`) with `--tmpfs` when it exists as a
/// real non-symlink directory OR when absent under `use_tmp_overlay` (where the mountpoint is
/// created only in the ephemeral overlay upper tmpfs). Fails closed if `dest_dir` exists on host
/// as a symlink.
fn push_quarantine_tmpfs_dir_or_ephemeral(
    bwrap_args: &mut Vec<OsString>,
    dest_dir: &Path,
    use_tmp_overlay: bool,
    sensitive_paths: &HashSet<PathBuf>,
) -> Result<(), HarnessError> {
    match fs::symlink_metadata(dest_dir) {
        Ok(m) => {
            if m.file_type().is_symlink() {
                return Err(symlinked_harness_path_err(dest_dir));
            }
            if !m.is_dir() {
                warn!(
                    path = %dest_dir.display(),
                    "skipping quarantine tmpfs mask because target is not a directory"
                );
                return Ok(());
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if !use_tmp_overlay {
                return Ok(());
            }
        }
        Err(e) => return Err(HarnessError::Io(e)),
    }
    if is_path_inside_masked(dest_dir, sensitive_paths) {
        return Ok(());
    }
    bwrap_args.push(OsString::from("--tmpfs"));
    bwrap_args.push(dest_dir.as_os_str().to_os_string());
    Ok(())
}

/// Quarantines a harness session store (`~/.claude/projects`, `~/.codex/sessions`,
/// `~/.gemini/antigravity-cli/brain`, or `~/.gemini/antigravity-cli/conversations`) by NEVER
/// binding the host directory directly:
/// - If `staging_dir_opt` is `Some(stage)` (validated real non-symlink dir), mounts
///   `--bind <stage> <dest_dir>` and returns `Ok(true)`.
/// - Otherwise mounts `--tmpfs <dest_dir>` so host sessions are neither readable nor writable,
///   returning `Ok(false)`.
///
/// Fails closed if `dest_dir` exists on host as a symlink. Only mounts when `<dest_dir>` exists as
/// a real non-symlink dir on host OR is absent while `use_tmp_overlay` is active (avoiding
/// creating empty dirs on host in `bwrap < 0.9` fallback).
fn push_session_quarantine_mount(
    bwrap_args: &mut Vec<OsString>,
    dest_dir: &Path,
    staging_dir_opt: Option<&Path>,
    use_tmp_overlay: bool,
    sensitive_paths: &HashSet<PathBuf>,
) -> Result<bool, HarnessError> {
    match fs::symlink_metadata(dest_dir) {
        Ok(m) => {
            if m.file_type().is_symlink() {
                return Err(symlinked_harness_path_err(dest_dir));
            }
            if !m.is_dir() {
                warn!(
                    path = %dest_dir.display(),
                    "skipping session quarantine mount because destination is not a directory"
                );
                return Ok(false);
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if !use_tmp_overlay {
                return Ok(false);
            }
        }
        Err(e) => return Err(HarnessError::Io(e)),
    }
    if is_path_inside_masked(dest_dir, sensitive_paths) {
        return Ok(false);
    }

    if let Some(stage) = staging_dir_opt {
        let stage_ok = stage.is_absolute()
            && !stage
                .components()
                .any(|c| matches!(c, Component::ParentDir))
            && fs::symlink_metadata(stage).is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir());
        if stage_ok {
            bwrap_args.push(OsString::from("--bind"));
            bwrap_args.push(stage.as_os_str().to_os_string());
            bwrap_args.push(dest_dir.as_os_str().to_os_string());
            return Ok(true);
        }
        warn!(
            stage = %stage.display(),
            dest = %dest_dir.display(),
            "invalid session_staging_dir; falling back to --tmpfs quarantine"
        );
    }

    bwrap_args.push(OsString::from("--tmpfs"));
    bwrap_args.push(dest_dir.as_os_str().to_os_string());
    Ok(false)
}

/// Quarantines a host prompt history, daemon log, or cross-session SQLite/proto file
/// (`~/.claude/history.jsonl`, `~/.claude/daemon.log`, `~/.codex/history.jsonl`,
/// `~/.gemini/antigravity-cli/history.jsonl`, or Agy summary/state files) when it exists on host
/// as a regular non-symlink file: mounts `empty_history_file` via `--bind` when provided (so reads
/// return 0 bytes and writes/appends succeed ephemerally), or `--ro-bind /dev/null` otherwise.
/// Fails closed if `host_history_file` exists on host as a symlink.
fn push_history_file_quarantine_mount(
    bwrap_args: &mut Vec<OsString>,
    host_history_file: &Path,
    empty_history_file_opt: Option<&Path>,
    sensitive_paths: &HashSet<PathBuf>,
) -> Result<(), HarnessError> {
    let meta = match fs::symlink_metadata(host_history_file) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(HarnessError::Io(e)),
    };
    if meta.file_type().is_symlink() {
        return Err(symlinked_harness_path_err(host_history_file));
    }
    if !meta.file_type().is_file() {
        warn!(
            path = %host_history_file.display(),
            "skipping history quarantine bind because target is not a regular file"
        );
        return Ok(());
    }
    if is_path_inside_masked(host_history_file, sensitive_paths) {
        return Ok(());
    }

    if let Some(empty_file) = empty_history_file_opt {
        let empty_ok = empty_file.is_absolute()
            && !empty_file
                .components()
                .any(|c| matches!(c, Component::ParentDir))
            && fs::symlink_metadata(empty_file)
                .is_ok_and(|m| !m.file_type().is_symlink() && m.file_type().is_file());
        if empty_ok {
            bwrap_args.push(OsString::from("--bind"));
            bwrap_args.push(empty_file.as_os_str().to_os_string());
            bwrap_args.push(host_history_file.as_os_str().to_os_string());
            return Ok(());
        }
        warn!(
            empty_file = %empty_file.display(),
            dest = %host_history_file.display(),
            "invalid empty_history_file; falling back to --ro-bind /dev/null"
        );
    }

    bwrap_args.push(OsString::from("--ro-bind"));
    bwrap_args.push(OsString::from("/dev/null"));
    bwrap_args.push(host_history_file.as_os_str().to_os_string());
    Ok(())
}

fn is_codex_quarantined_sqlite_name(name: &str) -> bool {
    (name.starts_with("state_") || name.starts_with("logs_")) && name.contains(".sqlite")
}

/// Scans top-level `~/.codex` entries non-recursively via `symlink_metadata` and masks any
/// regular `state_*.sqlite*` or `logs_*.sqlite*` files with `--ro-bind /dev/null` so Codex
/// SQLite state/log databases cannot leak cross-session prompts. Fails closed if any matching
/// entry is a symlink.
fn push_codex_quarantined_sqlite_mounts(
    bwrap_args: &mut Vec<OsString>,
    codex_dir: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) -> Result<(), HarnessError> {
    let entries = match fs::read_dir(codex_dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(HarnessError::Io(e)),
    };
    let mut matched: Vec<PathBuf> = Vec::new();
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        if !is_codex_quarantined_sqlite_name(name) {
            continue;
        }
        let path = entry.path();
        let meta = match fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(HarnessError::Io(e)),
        };
        if meta.file_type().is_symlink() {
            return Err(symlinked_harness_path_err(&path));
        }
        if meta.file_type().is_file() && !is_path_inside_masked(&path, sensitive_paths) {
            matched.push(path);
        }
    }
    matched.sort();
    for path in matched {
        bwrap_args.push(OsString::from("--ro-bind"));
        bwrap_args.push(OsString::from("/dev/null"));
        bwrap_args.push(path.as_os_str().to_os_string());
    }
    Ok(())
}

/// Fallback for older `bwrap < 0.9.0` without `--tmp-overlay`: mountpoint-pins
/// `~/.gemini/antigravity-cli` and `~/.gemini/config` (blocking parent renames with `EBUSY`)
/// before overlaying `settings.json`, `mcp`, `bin`, `builtin`, `GEMINI.md`, and `skills` strictly
/// read-only (`--ro-bind`). Fails closed if `antigravity-cli` or `config` is a symlink.
///
/// Checks ONLY via `symlink_metadata` (NEVER opens files), preventing symlink traversal and FIFO
/// blocking hangs.
fn push_agy_ro_config_binds(
    bwrap_args: &mut Vec<OsString>,
    gemini_dir: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) -> Result<(), HarnessError> {
    let agy_dir = gemini_dir.join("antigravity-cli");
    if push_active_harness_bind_dir(bwrap_args, &agy_dir, sensitive_paths)? {
        push_ro_file_bind_if_regular(bwrap_args, &agy_dir.join("settings.json"), sensitive_paths);
        for rel in ["mcp", "bin", "builtin"] {
            push_ro_entry_bind_if_real(bwrap_args, &agy_dir.join(rel), sensitive_paths);
        }
    }

    let cfg_dir = gemini_dir.join("config");
    if push_active_harness_bind_dir(bwrap_args, &cfg_dir, sensitive_paths)? {
        push_ro_file_bind_if_regular(bwrap_args, &cfg_dir.join("GEMINI.md"), sensitive_paths);
        push_ro_entry_bind_if_real(bwrap_args, &cfg_dir.join("skills"), sensitive_paths);
    }
    Ok(())
}

/// Overlays `~/.claude` config, hook, plugin, agent, command, skill, and chrome paths strictly
/// read-only (`--ro-bind`) after `--bind ~/.claude ~/.claude` so sandboxed Claude workers cannot
/// plant or modify host-executed hooks, plugins, skills, native-host binaries, or settings
/// (fallback for older `bwrap < 0.9.0` without `--tmp-overlay`).
///
/// Nonexistent paths are intentionally skipped rather than overlaid with `--ro-bind /dev/null`,
/// which would leave empty `0444` mountpoint files on the host `~/.claude` directory (breaking
/// JSON config parsing); `claude.rs` additionally passes `--setting-sources=` so Claude never
/// loads user/project/local settings files in Orca-launched sessions.
fn push_claude_ro_config_binds(
    bwrap_args: &mut Vec<OsString>,
    claude_dir: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) {
    for rel_file in CLAUDE_FALLBACK_RO_FILES {
        push_ro_file_bind_if_regular(bwrap_args, &claude_dir.join(rel_file), sensitive_paths);
    }
    for rel_dir in CLAUDE_FALLBACK_RO_DIRS {
        push_ro_dir_bind_if_real(bwrap_args, &claude_dir.join(rel_dir), sensitive_paths);
    }
}

/// Overlays `~/.codex` config, hook, rule, plugin, and skill paths strictly read-only
/// (`--ro-bind`) after `--bind ~/.codex ~/.codex` so sandboxed Codex workers cannot tamper with
/// host-executed Codex configuration, hooks, rules, plugins, or skills (fallback for older
/// `bwrap < 0.9.0`).
fn push_codex_ro_config_binds(
    bwrap_args: &mut Vec<OsString>,
    codex_dir: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) {
    for rel_file in CODEX_FALLBACK_RO_FILES {
        push_ro_file_bind_if_regular(bwrap_args, &codex_dir.join(rel_file), sensitive_paths);
    }
    for rel_dir in CODEX_FALLBACK_RO_DIRS {
        push_ro_dir_bind_if_real(bwrap_args, &codex_dir.join(rel_dir), sensitive_paths);
    }
}

/// In no-worktree `JobMode::Execute` mode, overlays `<workdir>/.git` itself strictly read-only
/// (`--ro-bind`) whenever `symlink_metadata(&dot_git)` succeeds and it is a real non-symlink
/// directory or regular non-symlink file (and does not overlap `sensitive_paths`).
///
/// Making `<workdir>/.git` a read-only mountpoint guarantees `mv .git .git.orig` fails with
/// `EBUSY`, creating absent `.git/hooks/` or `.git/config.worktree` fails with `EROFS`, and
/// tampering with `.git/config` or `.git/hooks/*` fails with `EROFS`, while read-only git
/// commands (`git status`, `git diff`, `git log`) keep working.
fn push_no_worktree_git_ro_binds(
    bwrap_args: &mut Vec<OsString>,
    workdir: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) {
    let dot_git = workdir.join(".git");
    let Ok(dot_git_meta) = fs::symlink_metadata(&dot_git) else {
        return;
    };
    let ft = dot_git_meta.file_type();
    if ft.is_symlink() || (!ft.is_dir() && !ft.is_file()) {
        warn!(
            path = %dot_git.display(),
            "skipping read-only .git bind because target is a symlink or non-regular entry"
        );
        return;
    }
    if is_path_inside_masked(&dot_git, sensitive_paths) {
        return;
    }
    bwrap_args.push(OsString::from("--ro-bind"));
    bwrap_args.push(dot_git.as_os_str().to_os_string());
    bwrap_args.push(dot_git.as_os_str().to_os_string());
}

/// Returns `true` if `program` is a safe regular non-symlink harness executable residing inside
/// `<home>/.local/bin` (and its basename is NOT one of Orca's own binaries).
pub(super) fn is_safe_local_bin_harness(program: &Path, home: &Path) -> bool {
    if !program.is_absolute()
        || program
            .components()
            .any(|c| matches!(c, Component::ParentDir))
    {
        return false;
    }
    let local_bin = home.join(".local").join("bin");
    let canon_local_bin = fs::canonicalize(&local_bin).unwrap_or_else(|_| local_bin.clone());
    let Some(parent) = program.parent() else {
        return false;
    };
    let parent_matches = parent == local_bin
        || parent == canon_local_bin
        || fs::canonicalize(parent).is_ok_and(|cp| cp == canon_local_bin);
    if !parent_matches {
        return false;
    }
    let Some(base) = program.file_name().and_then(OsStr::to_str) else {
        return false;
    };
    if FORBIDDEN_LOCAL_BIN_NAMES.contains(&base) {
        return false;
    }
    fs::symlink_metadata(program)
        .is_ok_and(|m| m.file_type().is_file() && !m.file_type().is_symlink())
}

#[cfg(test)]
pub(crate) fn build_bwrap_argv<S: AsRef<OsStr>>(
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
    home_override: Option<&Path>,
) -> Result<Vec<OsString>, HarnessError> {
    build_bwrap_argv_with_tmp_overlay(
        program,
        args,
        spec,
        home_override,
        bwrap_supports_tmp_overlay(),
    )
}

#[cfg(test)]
pub(super) fn build_bwrap_argv_with_tmp_overlay<S: AsRef<OsStr>>(
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
    home_override: Option<&Path>,
    use_tmp_overlay: bool,
) -> Result<Vec<OsString>, HarnessError> {
    spec.config.validate()?;
    let env_plan = resolve_harness_env_plan(Some(spec.harness), &spec.config);
    let (argv, _staging_mounted) = build_bwrap_argv_inner(
        program,
        args,
        spec,
        &env_plan,
        BwrapBuildOptions {
            home_override,
            pasta_active: false,
            pasta_handshake_fds: None,
            use_tmp_overlay,
        },
    )?;
    Ok(argv)
}

pub(super) fn build_bwrap_argv_inner<S: AsRef<OsStr>>(
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
    env_plan: &HarnessEnvPlan,
    opts: BwrapBuildOptions<'_>,
) -> Result<(Vec<OsString>, bool), HarnessError> {
    let BwrapBuildOptions {
        home_override,
        pasta_active,
        pasta_handshake_fds,
        use_tmp_overlay,
    } = opts;
    let home = resolve_effective_home(home_override)?;

    let mut bwrap_args: Vec<OsString> = Vec::with_capacity(128);

    // 1. Base read-only root + isolated /dev, /proc, /tmp, PID/IPC/UTS namespaces, and death signal.
    for tok in [
        "--ro-bind",
        "/",
        "/",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--die-with-parent",
        "--new-session",
    ] {
        bwrap_args.push(OsString::from(tok));
    }

    if let Some((info_w_fd, blk_r_fd)) = pasta_handshake_fds {
        // Inverted `NoNewPrivileges`-safe `pasta` handshake: `bwrap` creates its own userns
        // (`0 -> euid`) + netns + ALL `--tmp-overlay` mounts with full userns capabilities,
        // reports `{"child-pid": N}` on `--info-fd`, and blocks on `--block-fd` while parent
        // PID-attaches `pasta` before unblocking `execve(program)`.
        for tok in [
            "--unshare-user",
            "--uid",
            "0",
            "--gid",
            "0",
            "--unshare-net",
            "--info-fd",
        ] {
            bwrap_args.push(OsString::from(tok));
        }
        bwrap_args.push(OsString::from(info_w_fd.to_string()));
        bwrap_args.push(OsString::from("--block-fd"));
        bwrap_args.push(OsString::from(blk_r_fd.to_string()));
        maybe_push_pasta_dns_resolv_bind(&mut bwrap_args);
    } else if pasta_active {
        maybe_push_pasta_dns_resolv_bind(&mut bwrap_args);
    }

    // 2. Mandatory Masks (applied BEFORE any narrow writable binds!).
    let mut mounted_masks: HashSet<PathBuf> = HashSet::new();
    let mut sensitive_paths: HashSet<PathBuf> = HashSet::new();
    let mut allowed_state_roots: Vec<PathBuf> = Vec::new();

    #[cfg(unix)]
    {
        let euid = current_euid();
        let run_user = PathBuf::from(format!("/run/user/{euid}"));
        push_mask_dir(
            &mut bwrap_args,
            &mut mounted_masks,
            &mut sensitive_paths,
            run_user,
        );
    }
    if home_override.is_none() {
        if let Some(xdg_rt) = std::env::var_os("XDG_RUNTIME_DIR") {
            let p = PathBuf::from(xdg_rt);
            if p.is_absolute() && p != Path::new("/") && p != Path::new("/tmp") {
                push_mask_dir(&mut bwrap_args, &mut mounted_masks, &mut sensitive_paths, p);
            }
        }
    }

    let orca_cfg = home.join(".config").join("orca");
    push_mask_dir(
        &mut bwrap_args,
        &mut mounted_masks,
        &mut sensitive_paths,
        orca_cfg,
    );

    let orca_state = home.join(".local").join("state").join("orca");
    let canon_state = fs::canonicalize(&orca_state).unwrap_or_else(|_| orca_state.clone());
    allowed_state_roots.push(canon_state);
    push_mask_dir(
        &mut bwrap_args,
        &mut mounted_masks,
        &mut sensitive_paths,
        orca_state,
    );

    if home_override.is_none() {
        if let Some(xdg_cfg) = std::env::var_os("XDG_CONFIG_HOME") {
            let p = PathBuf::from(xdg_cfg).join("orca");
            if p.is_absolute() {
                push_mask_dir(&mut bwrap_args, &mut mounted_masks, &mut sensitive_paths, p);
            }
        }
        if let Some(xdg_state) = std::env::var_os("XDG_STATE_HOME") {
            let p = PathBuf::from(xdg_state).join("orca");
            if p.is_absolute() {
                let canon_xdg_state = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
                allowed_state_roots.push(canon_xdg_state);
                push_mask_dir(&mut bwrap_args, &mut mounted_masks, &mut sensitive_paths, p);
            }
        }
    }

    for rel_dir in SENSITIVE_HOME_DIRS {
        push_mask_dir(
            &mut bwrap_args,
            &mut mounted_masks,
            &mut sensitive_paths,
            home.join(rel_dir),
        );
    }
    for rel_file in SENSITIVE_HOME_FILES {
        push_mask_file(
            &mut bwrap_args,
            &mut mounted_masks,
            &mut sensitive_paths,
            home.join(rel_file),
        );
    }

    // A credential file can have an innocuous name anywhere. Also keep
    // its path in the overlap set so a later workdir bind cannot reveal it.
    for path in crate::proc::protected_files() {
        if !mounted_masks.iter().any(|masked| path.starts_with(masked)) {
            push_mask_file(
                &mut bwrap_args,
                &mut mounted_masks,
                &mut sensitive_paths,
                path,
            );
        }
    }

    // Cross-harness isolation: mask the OTHER two harnesses' state directories/files.
    if spec.harness != HarnessKind::Agy {
        push_mask_dir(
            &mut bwrap_args,
            &mut mounted_masks,
            &mut sensitive_paths,
            home.join(".gemini"),
        );
    }
    if spec.harness != HarnessKind::Claude {
        push_mask_dir(
            &mut bwrap_args,
            &mut mounted_masks,
            &mut sensitive_paths,
            home.join(".claude"),
        );
        push_mask_file(
            &mut bwrap_args,
            &mut mounted_masks,
            &mut sensitive_paths,
            home.join(".claude.json"),
        );
    }
    if spec.harness != HarnessKind::Codex {
        push_mask_dir(
            &mut bwrap_args,
            &mut mounted_masks,
            &mut sensitive_paths,
            home.join(".codex"),
        );
    }

    // 3. Narrow Writable (or RO-if-under-/tmp) Mounts (applied AFTER masks!).
    let canon_exec_workdir =
        fs::canonicalize(&spec.exec_workdir).unwrap_or_else(|_| spec.exec_workdir.clone());
    let mut effective_chdir = canon_exec_workdir.clone();
    let mut covered_ro_or_rw_roots: Vec<PathBuf> = Vec::new();

    match spec.job_mode {
        JobMode::Plan => {
            if is_path_inside_masked(&canon_exec_workdir, &sensitive_paths) {
                return Err(HarnessError::InvalidInput(format!(
                    "refusing Plan exec_workdir '{}' overlapping masked sensitive directory",
                    canon_exec_workdir.display()
                )));
            }
            // Keep Plan workdir strictly READ-ONLY. If the workdir happens to reside under `/tmp`
            // (e.g. integration tests), re-expose ONLY that directory strictly read-only over the
            // private `/tmp` tmpfs so `--chdir` succeeds while writes still fail with `EROFS`.
            if canon_exec_workdir.starts_with("/tmp") && canon_exec_workdir.is_dir() {
                bwrap_args.push(OsString::from("--ro-bind"));
                bwrap_args.push(canon_exec_workdir.as_os_str().to_os_string());
                bwrap_args.push(canon_exec_workdir.as_os_str().to_os_string());
                covered_ro_or_rw_roots.push(canon_exec_workdir.clone());
            }
            bwrap_args.push(OsString::from("--setenv"));
            bwrap_args.push(OsString::from("CARGO_TARGET_DIR"));
            bwrap_args.push(OsString::from("/tmp/cargo-target"));
            bwrap_args.push(OsString::from("--setenv"));
            bwrap_args.push(OsString::from("TMPDIR"));
            bwrap_args.push(OsString::from("/tmp"));
            bwrap_args.push(OsString::from("--setenv"));
            bwrap_args.push(OsString::from("MISE_CACHE_DIR"));
            bwrap_args.push(OsString::from("/tmp/mise-cache"));
        }
        JobMode::Execute => {
            if let Some(ref wt_path) = spec.worktree_path {
                let canon_wt = validate_worktree_bind_path(
                    wt_path,
                    &sensitive_paths,
                    &allowed_state_roots,
                    &home,
                )?;
                bwrap_args.push(OsString::from("--bind"));
                bwrap_args.push(canon_wt.as_os_str().to_os_string());
                bwrap_args.push(canon_wt.as_os_str().to_os_string());
                covered_ro_or_rw_roots.push(canon_wt.clone());

                if !canon_exec_workdir.starts_with(&canon_wt) {
                    effective_chdir = canon_wt.clone();
                }

                if let Some(ref admin_dir) = spec.worktree_git_admin_dir {
                    let canon_admin = validate_worktree_git_admin_dir(admin_dir)?;
                    let common_dir =
                        canon_admin.parent().and_then(Path::parent).ok_or_else(|| {
                            HarnessError::InvalidInput(format!(
                                "worktree_git_admin_dir '{}' missing git common dir",
                                canon_admin.display()
                            ))
                        })?;
                    if is_path_inside_masked(&canon_admin, &sensitive_paths)
                        || is_path_inside_masked(common_dir, &sensitive_paths)
                    {
                        return Err(HarnessError::InvalidInput(format!(
                            "refusing worktree_git_admin_dir '{}' overlapping masked sensitive directory",
                            canon_admin.display()
                        )));
                    }
                    verify_admin_matches_worktree(&canon_admin, &canon_wt)?;

                    // If the repo lives under `/tmp` (e.g. unit test), expose its git common dir
                    // strictly read-only BEFORE mounting the ephemeral overlay on `worktrees/<name>`
                    // so `git status` can read objects/HEAD while `.git/hooks` & `.git/config`
                    // remain strictly read-only.
                    if common_dir.starts_with("/tmp") {
                        bwrap_args.push(OsString::from("--ro-bind"));
                        bwrap_args.push(common_dir.as_os_str().to_os_string());
                        bwrap_args.push(common_dir.as_os_str().to_os_string());
                    }

                    // CRITICAL: Mount `<repo_common_dir>/worktrees/<name>` as an ephemeral
                    // `--tmp-overlay` (NEVER RW `--bind`!) so `git status`/`index.lock` succeed
                    // in tmpfs while host `<repo>/.git/worktrees/<name>` is NEVER mutated
                    // (blocking `commondir`/`gitdir`/`index`/`config` tampering escapes!).
                    bwrap_args.push(OsString::from("--overlay-src"));
                    bwrap_args.push(canon_admin.as_os_str().to_os_string());
                    bwrap_args.push(OsString::from("--tmp-overlay"));
                    bwrap_args.push(canon_admin.as_os_str().to_os_string());
                }
            } else {
                if is_path_inside_masked(&canon_exec_workdir, &sensitive_paths) {
                    return Err(HarnessError::InvalidInput(format!(
                        "refusing Execute exec_workdir '{}' overlapping masked sensitive directory",
                        canon_exec_workdir.display()
                    )));
                }
                if canon_exec_workdir == Path::new("/") || canon_exec_workdir == home {
                    return Err(HarnessError::InvalidInput(format!(
                        "refusing unsafe Execute exec_workdir '{}'",
                        canon_exec_workdir.display()
                    )));
                }
                bwrap_args.push(OsString::from("--bind"));
                bwrap_args.push(canon_exec_workdir.as_os_str().to_os_string());
                bwrap_args.push(canon_exec_workdir.as_os_str().to_os_string());
                covered_ro_or_rw_roots.push(canon_exec_workdir.clone());
                push_no_worktree_git_ro_binds(
                    &mut bwrap_args,
                    &canon_exec_workdir,
                    &sensitive_paths,
                );
            }

            bwrap_args.push(OsString::from("--setenv"));
            bwrap_args.push(OsString::from("TMPDIR"));
            bwrap_args.push(OsString::from("/tmp"));
            bwrap_args.push(OsString::from("--setenv"));
            bwrap_args.push(OsString::from("MISE_CACHE_DIR"));
            bwrap_args.push(OsString::from("/tmp/mise-cache"));
        }
    }

    // Re-expose ONLY a single harness binary strictly read-only if installed in `~/.local/bin`
    // (after `--tmpfs ~/.local/bin` hides `orcad`, `orca-ctl`, `orca-browser-host`, etc.).
    let exposed_local_bin_prog = is_safe_local_bin_harness(program, &home);
    if exposed_local_bin_prog {
        let canon_prog = fs::canonicalize(program).unwrap_or_else(|_| program.to_path_buf());
        bwrap_args.push(OsString::from("--ro-bind"));
        bwrap_args.push(canon_prog.as_os_str().to_os_string());
        bwrap_args.push(program.as_os_str().to_os_string());
    } else if program.starts_with("/tmp") {
        // If a test fixture binary lives under `/tmp` outside any already-mounted workdir,
        // expose ONLY that file strictly read-only (never if overlapping a sensitive mask).
        let canon_prog = fs::canonicalize(program).unwrap_or_else(|_| program.to_path_buf());
        let already_covered = covered_ro_or_rw_roots
            .iter()
            .any(|root| canon_prog.starts_with(root));
        if !already_covered
            && canon_prog.is_file()
            && !is_path_inside_masked(&canon_prog, &sensitive_paths)
        {
            bwrap_args.push(OsString::from("--ro-bind"));
            bwrap_args.push(canon_prog.as_os_str().to_os_string());
            bwrap_args.push(canon_prog.as_os_str().to_os_string());
        }
    }

    // 4. Active harness state ONLY (if existing on host, non-symlink, non-overlapping masks).
    // Toolchains (~/.cargo, ~/.rustup, ~/.local/share/mise, ~/.config/mise) remain READ-ONLY.
    // Host session stores (`~/.claude/projects`, `~/.claude/sessions`, `~/.codex/sessions`,
    // `~/.gemini/antigravity-cli/brain`, `~/.gemini/antigravity-cli/conversations`), prompt
    // histories, and cross-session state directories/files are NEVER mounted read-write directly:
    // every job receives private per-job session staging (or `--tmpfs` quarantine when unstaged)
    // plus `--tmpfs` / empty-file masks in BOTH `--tmp-overlay` and `bwrap < 0.9` fallback modes.
    let mut staging_mounted = false;

    match spec.harness {
        HarnessKind::Agy => {
            let gemini_dir = home.join(".gemini");
            let gemini_mounted = if use_tmp_overlay {
                push_active_harness_tmp_overlay_dir(&mut bwrap_args, &gemini_dir, &sensitive_paths)?
            } else if push_active_harness_bind_dir(&mut bwrap_args, &gemini_dir, &sensitive_paths)?
            {
                push_agy_ro_config_binds(&mut bwrap_args, &gemini_dir, &sensitive_paths)?;
                true
            } else {
                false
            };
            if gemini_mounted {
                let cfg_dir = gemini_dir.join("config");
                if let Ok(m) = fs::symlink_metadata(&cfg_dir) {
                    if m.file_type().is_symlink() {
                        return Err(symlinked_harness_path_err(&cfg_dir));
                    }
                }
                let agy_dir = gemini_dir.join("antigravity-cli");
                let (agy_dir_safe, agy_dir_exists) = match fs::symlink_metadata(&agy_dir) {
                    Ok(m) if m.file_type().is_symlink() => {
                        return Err(symlinked_harness_path_err(&agy_dir));
                    }
                    Ok(m) if m.is_dir() => (true, true),
                    Err(e) if e.kind() == io::ErrorKind::NotFound && use_tmp_overlay => {
                        (true, false)
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => (false, false),
                    Err(e) => return Err(HarnessError::Io(e)),
                    Ok(_) => (false, false),
                };
                if agy_dir_safe && !is_path_inside_masked(&agy_dir, &sensitive_paths) {
                    if agy_dir_exists {
                        for rel in AGY_QUARANTINE_SUBDIRS {
                            push_quarantine_tmpfs_dir_if_real(
                                &mut bwrap_args,
                                &agy_dir.join(rel),
                                &sensitive_paths,
                            )?;
                        }
                        push_history_file_quarantine_mount(
                            &mut bwrap_args,
                            &agy_dir.join("history.jsonl"),
                            spec.empty_history_file.as_deref(),
                            &sensitive_paths,
                        )?;
                        let valid_masks_dir = spec.agy_ephemeral_masks_dir.as_deref().filter(|dir| {
                            let ok = dir.is_absolute()
                                && !dir.components().any(|c| matches!(c, Component::ParentDir))
                                && fs::symlink_metadata(dir)
                                    .is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir());
                            if !ok {
                                warn!(
                                    masks_dir = %dir.display(),
                                    "invalid agy_ephemeral_masks_dir; falling back to --ro-bind /dev/null"
                                );
                            }
                            ok
                        });
                        for rel_file in AGY_EPHEMERAL_MASK_FILES {
                            let mask_file = valid_masks_dir.map(|dir| dir.join(rel_file));
                            push_history_file_quarantine_mount(
                                &mut bwrap_args,
                                &agy_dir.join(rel_file),
                                mask_file.as_deref(),
                                &sensitive_paths,
                            )?;
                        }
                    }
                    let brain_mounted = push_session_quarantine_mount(
                        &mut bwrap_args,
                        &agy_dir.join("brain"),
                        spec.session_staging_dir.as_deref(),
                        use_tmp_overlay,
                        &sensitive_paths,
                    )?;
                    let convs_mounted = push_session_quarantine_mount(
                        &mut bwrap_args,
                        &agy_dir.join("conversations"),
                        spec.agy_conversations_staging_dir.as_deref(),
                        use_tmp_overlay,
                        &sensitive_paths,
                    )?;
                    staging_mounted = brain_mounted || convs_mounted;
                }
            }
        }
        HarnessKind::Claude => {
            let claude_dir = home.join(".claude");
            let claude_mounted = if use_tmp_overlay {
                push_active_harness_tmp_overlay_dir(&mut bwrap_args, &claude_dir, &sensitive_paths)?
            } else if push_active_harness_bind_dir(&mut bwrap_args, &claude_dir, &sensitive_paths)?
            {
                push_claude_ro_config_binds(&mut bwrap_args, &claude_dir, &sensitive_paths);
                true
            } else {
                false
            };
            if claude_mounted {
                // Hide all live Claude session `.key`/`.json` files from BOTH reads and writes.
                push_quarantine_tmpfs_dir_or_ephemeral(
                    &mut bwrap_args,
                    &claude_dir.join("sessions"),
                    use_tmp_overlay,
                    &sensitive_paths,
                )?;
                // Hide cross-session Claude state/daemon/session-env directories.
                for rel in CLAUDE_QUARANTINE_SUBDIRS {
                    push_quarantine_tmpfs_dir_if_real(
                        &mut bwrap_args,
                        &claude_dir.join(rel),
                        &sensitive_paths,
                    )?;
                }
                // Quarantine host prompt history (`~/.claude/history.jsonl`) and daemon log.
                push_history_file_quarantine_mount(
                    &mut bwrap_args,
                    &claude_dir.join("history.jsonl"),
                    spec.empty_history_file.as_deref(),
                    &sensitive_paths,
                )?;
                push_history_file_quarantine_mount(
                    &mut bwrap_args,
                    &claude_dir.join("daemon.log"),
                    None,
                    &sensitive_paths,
                )?;
                // Quarantine `~/.claude/projects` via per-job staging (or `--tmpfs`).
                staging_mounted = push_session_quarantine_mount(
                    &mut bwrap_args,
                    &claude_dir.join("projects"),
                    spec.session_staging_dir.as_deref(),
                    use_tmp_overlay,
                    &sensitive_paths,
                )?;
            }
            // NEVER bind ~/.claude.json read-write (prevents mcpServers command persistence).
            push_ro_file_bind_if_regular(
                &mut bwrap_args,
                &home.join(".claude.json"),
                &sensitive_paths,
            );
        }
        HarnessKind::Codex => {
            let codex_dir = home.join(".codex");
            let codex_mounted = if use_tmp_overlay {
                push_active_harness_tmp_overlay_dir(&mut bwrap_args, &codex_dir, &sensitive_paths)?
            } else if push_active_harness_bind_dir(&mut bwrap_args, &codex_dir, &sensitive_paths)? {
                push_codex_ro_config_binds(&mut bwrap_args, &codex_dir, &sensitive_paths);
                true
            } else {
                false
            };
            if codex_mounted {
                for rel in CODEX_QUARANTINE_SUBDIRS {
                    push_quarantine_tmpfs_dir_if_real(
                        &mut bwrap_args,
                        &codex_dir.join(rel),
                        &sensitive_paths,
                    )?;
                }
                push_codex_quarantined_sqlite_mounts(
                    &mut bwrap_args,
                    &codex_dir,
                    &sensitive_paths,
                )?;
                push_history_file_quarantine_mount(
                    &mut bwrap_args,
                    &codex_dir.join("history.jsonl"),
                    spec.empty_history_file.as_deref(),
                    &sensitive_paths,
                )?;
                staging_mounted = push_session_quarantine_mount(
                    &mut bwrap_args,
                    &codex_dir.join("sessions"),
                    spec.session_staging_dir.as_deref(),
                    use_tmp_overlay,
                    &sensitive_paths,
                )?;
            }
        }
    }

    // 5. Belt-and-suspenders `--unsetenv` for every scrubbed key (NEVER passing secret values
    //    on argv!).
    for key in &env_plan.remove_keys {
        bwrap_args.push(OsString::from("--unsetenv"));
        bwrap_args.push(key.clone());
    }

    // 6. Chdir + separator + target program & argv (zero `sh -c`).
    bwrap_args.push(OsString::from("--chdir"));
    bwrap_args.push(effective_chdir.as_os_str().to_os_string());
    bwrap_args.push(OsString::from("--"));
    bwrap_args.push(program.as_os_str().to_os_string());
    for arg in args {
        bwrap_args.push(arg.as_ref().to_os_string());
    }

    Ok((bwrap_args, staging_mounted))
}

#[cfg(test)]
pub(super) fn build_bwrap_command<S: AsRef<OsStr>>(
    bwrap_bin: &Path,
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
    home_override: Option<&Path>,
    pasta_active: bool,
) -> Result<tokio::process::Command, HarnessError> {
    let (cmd, _staging_mounted) = build_bwrap_command_with_overlay(
        bwrap_bin,
        program,
        args,
        spec,
        BwrapBuildOptions {
            home_override,
            pasta_active,
            pasta_handshake_fds: None,
            use_tmp_overlay: bwrap_supports_tmp_overlay(),
        },
    )?;
    Ok(cmd)
}

pub(super) fn build_bwrap_command_with_overlay<S: AsRef<OsStr>>(
    bwrap_bin: &Path,
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
    opts: BwrapBuildOptions<'_>,
) -> Result<(tokio::process::Command, bool), HarnessError> {
    spec.config.validate()?;
    let env_plan = resolve_harness_env_plan(Some(spec.harness), &spec.config);
    let (bwrap_args, staging_mounted) =
        build_bwrap_argv_inner(program, args, spec, &env_plan, opts)?;
    let mut cmd = tokio::process::Command::new(bwrap_bin);
    cmd.args(bwrap_args).current_dir(&spec.exec_workdir);
    apply_harness_env_plan(&mut cmd, &env_plan);
    Ok((cmd, staging_mounted))
}
