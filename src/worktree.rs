//! Transactional Git Worktree isolation, diff preview, and 1-click Apply/Discard engine.
//!
//! Security & data-integrity invariants enforced unconditionally:
//! - Temporary worktrees are ALWAYS created strictly as direct children of
//!   `~/.local/state/orca/worktrees/<job-id>` (or an explicit test root) on branch
//!   `orca/job-<short-id>` from `HEAD`.
//! - NEVER modifies the user's live working tree during delegated `execute` job runs.
//! - **Anti-`.git`-poisoning (C1):** NEVER runs `git -C <worktree_path>` (which would
//!   auto-discover a writable `<wt>/.git` file controlled by the execute agent). Instead,
//!   authoritatively derives `--git-dir=<repo_common_dir>/worktrees/<name>` from `repo_root`,
//!   verifies `<wt>/.git` is an unmodified regular file pointing to that admin dir, and passes
//!   `-c core.fsmonitor=false -c core.hooksPath=/dev/null -c diff.external=` + `--no-ext-diff`
//!   + `--no-textconv` on every git command.
//! - **Anti-TOCTOU (M4):** `compute_worktree_diff` persists the immutable `git write-tree` SHA
//!   at review time (`WorktreeDiff.diff_tree_sha`), and `apply_worktree_tree_in_root` diffs and
//!   applies strictly `<base_commit>..<diff_tree_sha>` from `repo_root`'s object database so
//!   post-review mutations in the worktree can NEVER sneak into the applied patch.
//! - **Deadlock-safe large patches & clean state transitions (M2):** `git_cmd_with_stdin` writes
//!   patches on a dedicated OS thread while `wait_with_output()` drains stdout/stderr concurrently
//!   (tolerating early `BrokenPipe` on conflicts), and once `git apply` succeeds, post-apply
//!   worktree cleanup warnings never revert the apply to a false conflict.
//! - `discard_worktree` verifies `worktree_path` is strictly confined under the worktrees root
//!   (non-symlink direct child) and `branch` strictly starts with `orca/job-` BEFORE any removal.

use std::fs;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use thiserror::Error;
use tracing::warn;

use crate::harness::truncate_utf8_bytes;

mod approval;
pub use approval::{ApprovalIsolation, ReviewedWorkspace};

/// Maximum unified diff preview size stored/displayed for review cards (8 KiB).
pub const MAX_DIFF_PREVIEW_BYTES: usize = 8 * 1024;

/// Mandatory branch prefix for all Orca-managed temporary worktree branches.
pub const WORKTREE_BRANCH_PREFIX: &str = "orca/job-";

/// Hard wall-clock timeout for every git subprocess spawned by worktree operations so a hung git
/// invocation can never wedge `orcad`.
pub const WORKTREE_GIT_TIMEOUT: Duration = Duration::from_secs(30);

const TRUNCATION_SUFFIX: &str = "\n... (diff truncated at 8 KiB)";

/// Defensive git `-c` config overrides applied to EVERY git subprocess invocation so hooks,
/// fsmonitor helpers, external diff drivers, or credential/SSH helpers can NEVER execute.
const SAFE_GIT_CONFIG_ARGS: &[&str] = &[
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "diff.external=",
    "-c",
    "core.sshCommand=false",
    "-c",
    "credential.helper=",
    "-c",
    "protocol.ext.allow=never",
];

#[derive(Debug, Error)]
pub enum WorktreeError {
    #[error("workdir is not inside a git repository")]
    NotAGitRepo,
    #[error("git repository has no HEAD commit yet")]
    NoHeadCommit,
    #[error("unsafe worktree path: {0}")]
    UnsafePath(String),
    #[error("unsafe worktree branch: {0}")]
    UnsafeBranch(String),
    #[error("isolated worktree .git metadata was tampered with: {0}")]
    TamperedWorktree(String),
    #[error("cannot apply job changes cleanly due to conflict (repository left untouched; worktree kept for inspection): {0}")]
    ApplyConflict(String),
    #[error("git command failed: {0}")]
    GitFailed(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Active isolated worktree created for an `execute`-mode job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorktreeHandle {
    pub repo_root: PathBuf,
    pub worktree_path: PathBuf,
    /// Effective execution directory inside `worktree_path` (preserves repo subdirectories).
    pub exec_workdir: PathBuf,
    pub branch: String,
    pub base_commit: String,
    pub repo_was_dirty: bool,
}

/// Computed summary and bounded unified diff of changes produced inside an isolated worktree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorktreeDiff {
    pub worktree_path: PathBuf,
    pub branch: String,
    pub repo_root: PathBuf,
    pub files_changed: usize,
    pub insertions: usize,
    pub deletions: usize,
    pub stat_summary: String,
    pub diff_preview: String,
    pub has_changes: bool,
    /// Immutable `git write-tree` SHA captured at review time (empty when `!has_changes`).
    pub diff_tree_sha: String,
    /// Identifies the checkout, destination and exact Git objects under review.
    pub review_id: String,
}

/// RAII cleanup guard for temporary `GIT_INDEX_FILE` snapshots.
struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Returns the default Orca worktrees base directory (`$XDG_STATE_HOME/orca/worktrees`
/// or `~/.local/state/orca/worktrees`).
pub fn default_worktrees_root() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_STATE_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("orca").join("worktrees");
        }
    }
    let home = std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp"));
    home.join(".local")
        .join("state")
        .join("orca")
        .join("worktrees")
}

/// Validates a job ID used as a worktree directory component (`[A-Za-z0-9_-]{4,64}`, no leading `-`).
pub fn validate_worktree_job_id(job_id: &str) -> Result<&str, WorktreeError> {
    let trimmed = job_id.trim();
    if trimmed.len() < 4 || trimmed.len() > 64 {
        return Err(WorktreeError::UnsafePath(format!(
            "invalid job_id length '{}' (expected 4..=64)",
            trimmed.len()
        )));
    }
    if trimmed.starts_with('-') {
        return Err(WorktreeError::UnsafePath(
            "job_id cannot start with '-'".to_string(),
        ));
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(WorktreeError::UnsafePath(
            "job_id contains disallowed characters".to_string(),
        ));
    }
    Ok(trimmed)
}

/// Validates that `branch` strictly uses Orca's temporary branch namespace (`orca/job-<id>`).
pub fn validate_worktree_branch(branch: &str) -> Result<&str, WorktreeError> {
    let trimmed = branch.trim();
    let Some(suffix) = trimmed.strip_prefix(WORKTREE_BRANCH_PREFIX) else {
        return Err(WorktreeError::UnsafeBranch(format!(
            "branch '{trimmed}' does not start with '{WORKTREE_BRANCH_PREFIX}'"
        )));
    };
    if suffix.len() < 4
        || suffix.len() > 64
        || !suffix
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(WorktreeError::UnsafeBranch(format!(
            "branch '{trimmed}' contains invalid suffix"
        )));
    }
    Ok(trimmed)
}

/// Verifies that `worktree_path` resides strictly as a non-symlink direct child inside
/// `worktrees_root`, defending against path traversal, symlink escapes, or root deletion.
pub fn verify_worktree_path_confined(
    worktree_path: &Path,
    worktrees_root: &Path,
) -> Result<PathBuf, WorktreeError> {
    if !worktree_path.is_absolute() {
        return Err(WorktreeError::UnsafePath(format!(
            "worktree path '{}' must be absolute",
            worktree_path.display()
        )));
    }
    if !worktrees_root.exists() {
        return Err(WorktreeError::UnsafePath(format!(
            "worktrees root '{}' does not exist",
            worktrees_root.display()
        )));
    }
    let canon_root = fs::canonicalize(worktrees_root).map_err(|e| {
        WorktreeError::UnsafePath(format!(
            "failed to canonicalize worktrees root '{}': {e}",
            worktrees_root.display()
        ))
    })?;

    if let Ok(meta) = fs::symlink_metadata(worktree_path) {
        if meta.file_type().is_symlink() {
            return Err(WorktreeError::UnsafePath(format!(
                "refusing symlink worktree path '{}'",
                worktree_path.display()
            )));
        }
        let canon_wt = fs::canonicalize(worktree_path).map_err(|e| {
            WorktreeError::UnsafePath(format!(
                "failed to canonicalize worktree path '{}': {e}",
                worktree_path.display()
            ))
        })?;
        if canon_wt == canon_root || canon_wt.parent() != Some(canon_root.as_path()) {
            return Err(WorktreeError::UnsafePath(format!(
                "worktree path '{}' is outside '{}'",
                canon_wt.display(),
                canon_root.display()
            )));
        }
        return Ok(canon_wt);
    }

    // Path no longer exists on disk (e.g. idempotent discard): verify its parent & single component.
    let parent = worktree_path.parent().ok_or_else(|| {
        WorktreeError::UnsafePath(format!(
            "worktree path '{}' has no parent",
            worktree_path.display()
        ))
    })?;
    let file_name = worktree_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| {
            WorktreeError::UnsafePath(format!(
                "worktree path '{}' has invalid filename",
                worktree_path.display()
            ))
        })?;
    validate_worktree_job_id(file_name)?;

    if worktree_path
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(WorktreeError::UnsafePath(format!(
            "worktree path '{}' contains '..'",
            worktree_path.display()
        )));
    }

    let canon_parent = fs::canonicalize(parent).map_err(|e| {
        WorktreeError::UnsafePath(format!(
            "failed to canonicalize worktree parent '{}': {e}",
            parent.display()
        ))
    })?;
    if canon_parent != canon_root {
        return Err(WorktreeError::UnsafePath(format!(
            "worktree parent '{}' does not match '{}'",
            canon_parent.display(),
            canon_root.display()
        )));
    }

    Ok(canon_root.join(file_name))
}

/// Detects the canonical git repository top-level root containing `workdir`, or `None` if
/// `workdir` is not inside a git working tree.
pub fn detect_repo_root(workdir: &Path) -> Option<PathBuf> {
    let out = git_cmd_in_repo(workdir, &["rev-parse", "--show-toplevel"]).ok()?;
    if !out.status.success() {
        return None;
    }
    let raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if raw.is_empty() {
        return None;
    }
    fs::canonicalize(PathBuf::from(raw)).ok()
}

/// Returns `true` iff `workdir` resides inside a git repository that has a valid `HEAD` commit
/// (i.e. git worktree isolation is actually possible and not an unborn/empty repo).
pub fn repo_has_head(workdir: &Path) -> bool {
    let Some(repo_root) = detect_repo_root(workdir) else {
        return false;
    };
    git_cmd_in_repo(&repo_root, &["rev-parse", "--verify", "HEAD"])
        .is_ok_and(|o| o.status.success() && !String::from_utf8_lossy(&o.stdout).trim().is_empty())
}

/// Creates an isolated git worktree under `~/.local/state/orca/worktrees/<job-id>` on branch
/// `orca/job-<short-id>` from `HEAD`.
///
/// Returns `Ok(None)` cleanly if `workdir` is not inside a git repository or the repo has no
/// `HEAD` commit yet.
pub fn create_worktree(
    workdir: &Path,
    job_id: &str,
) -> Result<Option<WorktreeHandle>, WorktreeError> {
    create_worktree_in_root(workdir, job_id, &default_worktrees_root())
}

/// Parameterized variant of [`create_worktree`] accepting an explicit `worktrees_root` (for tests).
pub fn create_worktree_in_root(
    workdir: &Path,
    job_id: &str,
    worktrees_root: &Path,
) -> Result<Option<WorktreeHandle>, WorktreeError> {
    let clean_job_id = validate_worktree_job_id(job_id)?;
    let Some(repo_root) = detect_repo_root(workdir) else {
        return Ok(None);
    };

    // Check whether HEAD resolves to a commit (empty/unborn repos have no HEAD -> fall back cleanly).
    let head_out = git_cmd_in_repo(&repo_root, &["rev-parse", "--verify", "HEAD"])?;
    if !head_out.status.success() {
        return Ok(None);
    }
    let base_commit = String::from_utf8_lossy(&head_out.stdout).trim().to_string();
    if !is_valid_git_sha(&base_commit) {
        return Ok(None);
    }

    let dirty_out = git_cmd_in_repo(&repo_root, &["status", "--porcelain"])?;
    let repo_was_dirty =
        dirty_out.status.success() && !String::from_utf8_lossy(&dirty_out.stdout).trim().is_empty();

    ensure_dir_0700(worktrees_root)?;
    let canon_root = fs::canonicalize(worktrees_root)?;
    let worktree_path = canon_root.join(clean_job_id);
    if worktree_path.exists() {
        return Err(WorktreeError::UnsafePath(format!(
            "worktree directory '{}' already exists",
            worktree_path.display()
        )));
    }

    let short_id: String = clean_job_id.chars().take(12).collect();
    let branch = format!("{WORKTREE_BRANCH_PREFIX}{short_id}");
    validate_worktree_branch(&branch)?;

    let add_out = git_cmd_in_repo(
        &repo_root,
        &[
            "worktree",
            "add",
            "-b",
            &branch,
            &worktree_path.to_string_lossy(),
            &base_commit,
        ],
    )?;
    if !add_out.status.success() {
        return Err(WorktreeError::GitFailed(format!(
            "git worktree add failed: {}",
            stderr_summary(&add_out.stderr)
        )));
    }

    // Record exact base commit on the temporary branch's git config (auto-cleaned on `git branch -D`).
    let config_key = format!("branch.{branch}.orcaBaseCommit");
    let _ = git_cmd_in_repo(&repo_root, &["config", &config_key, &base_commit]);

    let exec_workdir = resolve_exec_workdir(&repo_root, workdir, &worktree_path);

    Ok(Some(WorktreeHandle {
        repo_root,
        worktree_path,
        exec_workdir,
        branch,
        base_commit,
        repo_was_dirty,
    }))
}

/// Computes the effective subdirectory inside `worktree_path` matching `workdir`'s relative path
/// inside `repo_root`.
pub fn resolve_exec_workdir(repo_root: &Path, workdir: &Path, worktree_path: &Path) -> PathBuf {
    let canon_repo = fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
    let canon_workdir = fs::canonicalize(workdir).unwrap_or_else(|_| workdir.to_path_buf());
    match canon_workdir.strip_prefix(&canon_repo) {
        Ok(rel) if !rel.as_os_str().is_empty() => {
            let nested = worktree_path.join(rel);
            if nested.is_dir() {
                nested
            } else {
                worktree_path.to_path_buf()
            }
        }
        _ => worktree_path.to_path_buf(),
    }
}

/// Computes tracked + untracked changes produced inside `worktree_path` relative to its base
/// commit WITHOUT running `git -C <worktree_path>` (preventing `.git` file poisoning) and
/// captures an immutable `git write-tree` SHA (`diff_tree_sha`) for TOCTOU-free apply.
pub fn compute_worktree_diff(
    repo_root: &Path,
    worktree_path: &Path,
    branch: &str,
) -> Result<WorktreeDiff, WorktreeError> {
    validate_worktree_branch(branch)?;
    let canon_wt = fs::canonicalize(worktree_path).map_err(|e| {
        WorktreeError::UnsafePath(format!(
            "failed to canonicalize worktree '{}': {e}",
            worktree_path.display()
        ))
    })?;
    let trusted_admin_dir = resolve_trusted_worktree_git_dir(repo_root, &canon_wt)?;
    let base_commit = resolve_base_commit(repo_root, &trusted_admin_dir, branch)?;
    let (tmp_idx, tree_sha) = build_snapshot_index_and_tree(&trusted_admin_dir, &canon_wt)?;
    let review_id = review_identity(repo_root, &canon_wt, &base_commit, &tree_sha)?;

    let numstat_out = git_cmd_with_worktree_index(
        &trusted_admin_dir,
        &canon_wt,
        &tmp_idx.0,
        &[
            "diff",
            "--cached",
            "--no-ext-diff",
            "--no-textconv",
            "--numstat",
            &base_commit,
        ],
    )?;
    if !numstat_out.status.success() {
        return Err(WorktreeError::GitFailed(format!(
            "git diff --numstat failed: {}",
            stderr_summary(&numstat_out.stderr)
        )));
    }

    let numstat_str = String::from_utf8_lossy(&numstat_out.stdout);
    let mut files_changed = 0usize;
    let mut insertions = 0usize;
    let mut deletions = 0usize;
    for line in numstat_str.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split('\t');
        let add_s = parts.next().unwrap_or("0");
        let del_s = parts.next().unwrap_or("0");
        files_changed += 1;
        if let Ok(a) = add_s.parse::<usize>() {
            insertions = insertions.saturating_add(a);
        }
        if let Ok(d) = del_s.parse::<usize>() {
            deletions = deletions.saturating_add(d);
        }
    }

    let has_changes = files_changed > 0;
    if !has_changes {
        return Ok(WorktreeDiff {
            worktree_path: canon_wt,
            branch: branch.to_string(),
            repo_root: repo_root.to_path_buf(),
            files_changed: 0,
            insertions: 0,
            deletions: 0,
            stat_summary: "No changes".to_string(),
            diff_preview: String::new(),
            has_changes: false,
            diff_tree_sha: String::new(),
            review_id,
        });
    }

    // Also record the immutable review tree SHA on the temporary branch config (auto-cleaned on branch -D).
    let review_key = format!("branch.{branch}.orcaReviewTree");
    let _ = git_cmd_in_repo(repo_root, &["config", &review_key, &tree_sha]);

    let stat_out = git_cmd_with_worktree_index(
        &trusted_admin_dir,
        &canon_wt,
        &tmp_idx.0,
        &[
            "diff",
            "--cached",
            "--no-ext-diff",
            "--no-textconv",
            "--stat=72",
            &base_commit,
        ],
    )?;
    let raw_stat = String::from_utf8_lossy(&stat_out.stdout).trim().to_string();
    let short_stat_line = raw_stat
        .lines()
        .last()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let stat_summary = short_stat_line.unwrap_or_else(|| {
        format!(
            "{} file{} changed, {} insertion{}(+), {} deletion{}(-)",
            files_changed,
            if files_changed == 1 { "" } else { "s" },
            insertions,
            if insertions == 1 { "" } else { "s" },
            deletions,
            if deletions == 1 { "" } else { "s" }
        )
    });

    let diff_out = git_cmd_with_worktree_index(
        &trusted_admin_dir,
        &canon_wt,
        &tmp_idx.0,
        &[
            "diff",
            "--cached",
            "--no-ext-diff",
            "--no-textconv",
            &base_commit,
        ],
    )?;
    let raw_diff = String::from_utf8_lossy(&diff_out.stdout);
    let combined_preview = if !raw_stat.is_empty() && raw_stat.lines().count() > 1 {
        format!("{raw_stat}\n\n{}", raw_diff.trim_end())
    } else {
        raw_diff.into_owned()
    };
    let diff_preview = cap_diff_preview(&combined_preview, MAX_DIFF_PREVIEW_BYTES);

    Ok(WorktreeDiff {
        worktree_path: canon_wt,
        branch: branch.to_string(),
        repo_root: repo_root.to_path_buf(),
        files_changed,
        insertions,
        deletions,
        stat_summary,
        diff_preview,
        has_changes: true,
        diff_tree_sha: tree_sha,
        review_id,
    })
}

/// Applies all changes from an isolated worktree cleanly onto `repo_root`, then removes the
/// temporary worktree and branch.
///
/// Uses the persisted immutable `orcaReviewTree` SHA if present (preventing review->apply TOCTOU),
/// verifies clean application with `git apply --check` BEFORE touching `repo_root`, and refuses
/// safely without corrupting `repo_root` or deleting the worktree if ANY conflict exists.
pub fn apply_worktree(
    repo_root: &Path,
    worktree_path: &Path,
    branch: &str,
) -> Result<(), WorktreeError> {
    apply_worktree_tree_in_root(
        repo_root,
        worktree_path,
        branch,
        None,
        &default_worktrees_root(),
    )
}

/// Parameterized variant of [`apply_worktree`] accepting an explicit `worktrees_root` (for tests).
pub fn apply_worktree_in_root(
    repo_root: &Path,
    worktree_path: &Path,
    branch: &str,
    worktrees_root: &Path,
) -> Result<(), WorktreeError> {
    apply_worktree_tree_in_root(repo_root, worktree_path, branch, None, worktrees_root)
}

/// TOCTOU-free apply variant accepting an optional persisted `expected_tree_sha` (captured by
/// [`compute_worktree_diff`] at review time).
///
/// When `expected_tree_sha` (or `branch.<branch>.orcaReviewTree`) is available, builds the patch
/// strictly from git's immutable object database (`git diff --binary <base_commit> <tree_sha>`)
/// inside `repo_root` without trusting mutable files in the worktree directory.
///
/// Once `git apply` succeeds on `repo_root`, any failure during subsequent temporary worktree
/// cleanup is logged as a warning rather than failing the apply (preventing false conflict
/// retries against an already-mutated repository).
pub fn apply_worktree_tree_in_root(
    repo_root: &Path,
    worktree_path: &Path,
    branch: &str,
    expected_tree_sha: Option<&str>,
    worktrees_root: &Path,
) -> Result<(), WorktreeError> {
    apply_snapshot(
        repo_root,
        worktree_path,
        branch,
        expected_tree_sha,
        worktrees_root,
        None,
    )
}

// A tree alone is insufficient. A moved checkout or a change in the
// destination HEAD or diff base changes what the same patch would mean.
fn review_identity(
    repo: &Path,
    wt: &Path,
    base: &str,
    tree: &str,
) -> Result<String, WorktreeError> {
    use std::os::unix::fs::MetadataExt;
    let dst = fs::metadata(repo)?;
    let src = fs::metadata(wt)?;
    let head = git_cmd_in_repo(repo, &["rev-parse", "--verify", "HEAD"])?;
    let commit = String::from_utf8_lossy(&head.stdout);
    if !head.status.success() || !is_valid_git_sha(commit.trim()) {
        return Err(WorktreeError::NoHeadCommit);
    }
    let input = format!(
        "v1:{}:{}:{}:{}:{}:{base}:{tree}",
        dst.dev(),
        dst.ino(),
        src.dev(),
        src.ino(),
        commit.trim()
    );
    Ok(crate::codec::sha256_hex(input.as_bytes()))
}

pub(crate) fn verify_pending_review(
    repo: &Path,
    wt: &Path,
    branch: &str,
    root: &Path,
    expected: &str,
) -> Result<(), WorktreeError> {
    let path = verify_worktree_path_confined(wt, root)?;
    validate_worktree_branch(branch)?;
    let admin = resolve_trusted_worktree_git_dir(repo, &path)?;
    let base = resolve_base_commit(repo, &admin, branch)?;
    check_review(repo, &path, &admin, &base, None, expected)
}

fn check_review(
    repo: &Path,
    wt: &Path,
    admin: &Path,
    base: &str,
    tree: Option<&str>,
    expected: &str,
) -> Result<(), WorktreeError> {
    let (_index, live) = build_snapshot_index_and_tree(admin, wt)?;
    if tree.is_some_and(|sha| live != sha) || review_identity(repo, wt, base, &live)? != expected {
        return Err(WorktreeError::ApplyConflict(
            "The checkout or destination changed after review. Refresh the review before continuing.".into(),
        ));
    }
    Ok(())
}

pub(crate) fn apply_reviewed_job(
    repo: &Path,
    wt: &Path,
    branch: &str,
    root: &Path,
    tree: &str,
    review: &str,
) -> Result<(), WorktreeError> {
    if !matches!(tree.len(), 40 | 64) || !is_valid_git_sha(tree) {
        return Err(WorktreeError::UnsafePath("Missing reviewed tree.".into()));
    }
    apply_snapshot(repo, wt, branch, Some(tree), root, Some(review))
}

fn apply_snapshot(
    repo_root: &Path,
    worktree_path: &Path,
    branch: &str,
    expected_tree_sha: Option<&str>,
    worktrees_root: &Path,
    expected_review: Option<&str>,
) -> Result<(), WorktreeError> {
    let canon_wt = verify_worktree_path_confined(worktree_path, worktrees_root)?;
    validate_worktree_branch(branch)?;
    if !canon_wt.is_dir() {
        return Err(WorktreeError::UnsafePath(format!(
            "worktree directory '{}' does not exist",
            canon_wt.display()
        )));
    }
    if detect_repo_root(repo_root).is_none() {
        return Err(WorktreeError::NotAGitRepo);
    }

    // Always verify `.git` file integrity before touching or trusting the worktree!
    let trusted_admin_dir = resolve_trusted_worktree_git_dir(repo_root, &canon_wt)?;
    let base_commit = resolve_base_commit(repo_root, &trusted_admin_dir, branch)?;

    // The job path must never fall back to mutable branch config or a live tree.
    if let Some(review) = expected_review {
        check_review(
            repo_root,
            &canon_wt,
            &trusted_admin_dir,
            &base_commit,
            expected_tree_sha,
            review,
        )?;
    }

    // Prefer the exact persisted review tree SHA.
    let persisted_tree = expected_tree_sha
        .map(str::trim)
        .filter(|s| is_valid_git_sha(s))
        .map(ToOwned::to_owned)
        .or_else(|| read_branch_config_sha(repo_root, branch, "orcaReviewTree"));

    let target_tree_sha = if let Some(sha) = persisted_tree {
        verify_git_tree_object(repo_root, &sha)?;
        sha
    } else {
        let (_tmp_idx, live_tree) = build_snapshot_index_and_tree(&trusted_admin_dir, &canon_wt)?;
        live_tree
    };

    let patch_out = git_cmd_in_repo(
        repo_root,
        &[
            "diff",
            "--binary",
            "--no-ext-diff",
            "--no-textconv",
            &base_commit,
            &target_tree_sha,
        ],
    )?;
    if !patch_out.status.success() {
        return Err(WorktreeError::GitFailed(format!(
            "git diff --binary failed: {}",
            stderr_summary(&patch_out.stderr)
        )));
    }

    let patch_bytes = patch_out.stdout;
    if expected_review.is_some() && patch_bytes.is_empty() {
        return Err(WorktreeError::ApplyConflict(
            "The reviewed patch is empty.".into(),
        ));
    }

    if patch_bytes.is_empty() {
        // Nothing changed — simply clean up the temporary worktree.
        if let Err(err) = discard_worktree_in_root(repo_root, &canon_wt, branch, worktrees_root) {
            warn!(
                worktree = %canon_wt.display(),
                error = %err,
                "empty worktree cleanup failed after no-op apply"
            );
        }
        return Ok(());
    }

    // Dry-run check FIRST: guarantees `repo_root` is never partially modified on conflicts.
    let check_out = git_cmd_with_stdin(
        repo_root,
        &["apply", "--check", "--whitespace=nowarn", "-"],
        &patch_bytes,
    )?;
    if !check_out.status.success() {
        return Err(WorktreeError::ApplyConflict(stderr_summary(
            &check_out.stderr,
        )));
    }

    // Apply cleanly onto `repo_root`.
    let apply_out = git_cmd_with_stdin(
        repo_root,
        &["apply", "--whitespace=nowarn", "-"],
        &patch_bytes,
    )?;
    if !apply_out.status.success() {
        return Err(WorktreeError::GitFailed(format!(
            "git apply failed after check: {}",
            stderr_summary(&apply_out.stderr)
        )));
    }

    // M2: Repo has been cleanly updated; warn on cleanup failure rather than returning an error
    // that would falsely re-mint an "apply conflict" card against the already-applied repo.
    if let Err(err) = discard_worktree_in_root(repo_root, &canon_wt, branch, worktrees_root) {
        warn!(
            worktree = %canon_wt.display(),
            branch = %branch,
            error = %err,
            "patch applied cleanly, but temporary worktree cleanup reported an error"
        );
    }

    Ok(())
}

/// Removes an isolated worktree and deletes its temporary `orca/job-*` branch after strictly
/// verifying that `worktree_path` resides under `~/.local/state/orca/worktrees/`.
pub fn discard_worktree(
    repo_root: &Path,
    worktree_path: &Path,
    branch: &str,
) -> Result<(), WorktreeError> {
    discard_worktree_in_root(repo_root, worktree_path, branch, &default_worktrees_root())
}

/// Parameterized variant of [`discard_worktree`] accepting an explicit `worktrees_root` (for tests).
pub fn discard_worktree_in_root(
    repo_root: &Path,
    worktree_path: &Path,
    branch: &str,
    worktrees_root: &Path,
) -> Result<(), WorktreeError> {
    let safe_wt = verify_worktree_path_confined(worktree_path, worktrees_root)?;
    validate_worktree_branch(branch)?;

    if safe_wt.exists() {
        let rm_out = git_cmd_in_repo(
            repo_root,
            &["worktree", "remove", "--force", &safe_wt.to_string_lossy()],
        )?;
        if !rm_out.status.success() && safe_wt.exists() {
            // Re-verify confinement right before direct fallback directory removal.
            let verified = verify_worktree_path_confined(&safe_wt, worktrees_root)?;
            fs::remove_dir_all(&verified)?;
        }
    }

    let _ = git_cmd_in_repo(repo_root, &["worktree", "prune"]);

    // Delete temporary branch (ignore error if already deleted).
    let branch_exists = git_cmd_in_repo(
        repo_root,
        &[
            "show-ref",
            "--verify",
            "--quiet",
            &format!("refs/heads/{branch}"),
        ],
    )
    .is_ok_and(|o| o.status.success());

    if branch_exists {
        let del_out = git_cmd_in_repo(repo_root, &["branch", "-D", branch])?;
        if !del_out.status.success() {
            return Err(WorktreeError::GitFailed(format!(
                "git branch -D {branch} failed: {}",
                stderr_summary(&del_out.stderr)
            )));
        }
    }

    Ok(())
}

/// Maximum byte size permitted for worktree metadata pointer files (`gitdir`, `commondir`, `.git`).
const MAX_WORKTREE_META_FILE_BYTES: u64 = 8 * 1024;

/// Reads a regular non-symlink UTF-8 metadata file strictly bounded to `max_bytes` so a symlink
/// to `/dev/zero` or a FIFO can never trigger unbounded memory allocation or hang.
fn read_bounded_regular_file(path: &Path, max_bytes: u64) -> Result<String, WorktreeError> {
    use std::io::Read;

    let sym_meta = fs::symlink_metadata(path).map_err(|e| {
        WorktreeError::TamperedWorktree(format!(
            "missing worktree metadata file '{}': {e}",
            path.display()
        ))
    })?;
    if !sym_meta.file_type().is_file() || sym_meta.file_type().is_symlink() {
        return Err(WorktreeError::TamperedWorktree(format!(
            "worktree metadata '{}' is a symlink or non-regular file",
            path.display()
        )));
    }
    if sym_meta.len() > max_bytes {
        return Err(WorktreeError::TamperedWorktree(format!(
            "worktree metadata '{}' exceeds {} byte limit",
            path.display(),
            max_bytes
        )));
    }

    let file = fs::File::open(path).map_err(|e| {
        WorktreeError::TamperedWorktree(format!(
            "failed to open worktree metadata '{}': {e}",
            path.display()
        ))
    })?;
    let fd_meta = file.metadata().map_err(|e| {
        WorktreeError::TamperedWorktree(format!(
            "failed to stat opened worktree metadata '{}': {e}",
            path.display()
        ))
    })?;
    if !fd_meta.file_type().is_file() {
        return Err(WorktreeError::TamperedWorktree(format!(
            "opened worktree metadata '{}' is not a regular file",
            path.display()
        )));
    }

    let mut buf = Vec::with_capacity(sym_meta.len().min(max_bytes) as usize);
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| {
            WorktreeError::TamperedWorktree(format!(
                "failed to read worktree metadata '{}': {e}",
                path.display()
            ))
        })?;
    if buf.len() as u64 > max_bytes {
        return Err(WorktreeError::TamperedWorktree(format!(
            "worktree metadata '{}' exceeded {} byte read cap",
            path.display(),
            max_bytes
        )));
    }
    String::from_utf8(buf).map_err(|_| {
        WorktreeError::TamperedWorktree(format!(
            "worktree metadata '{}' is not valid UTF-8",
            path.display()
        ))
    })
}

/// Authoritatively locates the worktree's admin git-dir under `<repo_common_dir>/worktrees/`
/// purely from `repo_root` (NEVER trusting `<worktree_path>/.git`), and verifies:
/// - `<admin_dir>/gitdir`, `<admin_dir>/commondir`, and `<admin_dir>/index` (when present) are
///   regular non-symlink files (bounded reads; immune to `/dev/zero` symlink OOM).
/// - `<admin_dir>/commondir` resolves strictly back to `canon_common` (blocking `commondir`
///   hijack -> malicious `config` filter RCE).
/// - No `config`, `config.worktree`, or `hooks` entry exists inside `<admin_dir>`.
/// - `<worktree_path>/.git` is an unmodified regular non-symlink file pointing to that exact
///   `<admin_dir>`.
///
/// Rejects any tampering with [`WorktreeError::TamperedWorktree`].
pub(crate) fn resolve_trusted_worktree_git_dir(
    repo_root: &Path,
    worktree_path: &Path,
) -> Result<PathBuf, WorktreeError> {
    let canon_wt = fs::canonicalize(worktree_path).map_err(|e| {
        WorktreeError::UnsafePath(format!(
            "failed to canonicalize worktree '{}': {e}",
            worktree_path.display()
        ))
    })?;
    let common_out = git_cmd_in_repo(repo_root, &["rev-parse", "--git-common-dir"])?;
    if !common_out.status.success() {
        return Err(WorktreeError::NotAGitRepo);
    }
    let common_raw = String::from_utf8_lossy(&common_out.stdout)
        .trim()
        .to_string();
    if common_raw.is_empty() {
        return Err(WorktreeError::NotAGitRepo);
    }
    let common_path = {
        let p = PathBuf::from(&common_raw);
        if p.is_relative() {
            repo_root.join(p)
        } else {
            p
        }
    };
    let canon_common = fs::canonicalize(&common_path).map_err(|e| {
        WorktreeError::GitFailed(format!(
            "failed to canonicalize repo git-common-dir '{}': {e}",
            common_path.display()
        ))
    })?;

    let wt_admin_root = canon_common.join("worktrees");
    let wt_admin_root_meta = fs::symlink_metadata(&wt_admin_root).map_err(|_| {
        WorktreeError::TamperedWorktree(
            "repository has no registered worktrees admin directory".to_string(),
        )
    })?;
    if wt_admin_root_meta.file_type().is_symlink() || !wt_admin_root_meta.is_dir() {
        return Err(WorktreeError::TamperedWorktree(
            "repository worktrees admin directory is missing or symlinked".to_string(),
        ));
    }

    let expected_dot_git = canon_wt.join(".git");
    let mut matched_admin_dir: Option<PathBuf> = None;

    for entry in fs::read_dir(&wt_admin_root)? {
        let entry = entry?;
        let admin_path = entry.path();
        let Ok(admin_meta) = fs::symlink_metadata(&admin_path) else {
            continue;
        };
        if admin_meta.file_type().is_symlink() || !admin_meta.is_dir() {
            continue;
        }
        let gitdir_file = admin_path.join("gitdir");
        let Ok(raw_target) = read_bounded_regular_file(&gitdir_file, MAX_WORKTREE_META_FILE_BYTES)
        else {
            continue;
        };
        let target_path = PathBuf::from(raw_target.trim());
        // Compare either direct `.git` path match or canonicalized parent directory match.
        let matches = target_path == expected_dot_git
            || target_path
                .parent()
                .and_then(|p| fs::canonicalize(p).ok())
                .is_some_and(|p| {
                    p == canon_wt
                        && target_path.file_name().and_then(|n| n.to_str()) == Some(".git")
                });
        if matches {
            let canon_admin = fs::canonicalize(&admin_path)?;
            if canon_admin.parent() == Some(wt_admin_root.as_path()) {
                matched_admin_dir = Some(canon_admin);
                break;
            }
        }
    }

    let trusted_admin_dir = matched_admin_dir.ok_or_else(|| {
        WorktreeError::TamperedWorktree(format!(
            "worktree '{}' is not registered under '{}'",
            canon_wt.display(),
            wt_admin_root.display()
        ))
    })?;

    // Reject any attacker-injected per-worktree git config or hooks inside `<admin_dir>`.
    for forbidden in ["config", "config.worktree", "hooks"] {
        if fs::symlink_metadata(trusted_admin_dir.join(forbidden)).is_ok() {
            return Err(WorktreeError::TamperedWorktree(format!(
                "forbidden '{forbidden}' entry found inside worktree admin directory '{}'",
                trusted_admin_dir.display()
            )));
        }
    }

    // Verify `<admin_dir>/commondir` is a regular non-symlink file resolving strictly to `canon_common`.
    let commondir_raw = read_bounded_regular_file(
        &trusted_admin_dir.join("commondir"),
        MAX_WORKTREE_META_FILE_BYTES,
    )?;
    let commondir_lines: Vec<&str> = commondir_raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if commondir_lines.len() != 1 {
        return Err(WorktreeError::TamperedWorktree(
            "worktree admin commondir has unexpected line count".to_string(),
        ));
    }
    let resolved_common = {
        let p = PathBuf::from(commondir_lines[0]);
        if p.is_relative() {
            trusted_admin_dir.join(p)
        } else {
            p
        }
    };
    let canon_resolved_common = fs::canonicalize(&resolved_common).map_err(|_| {
        WorktreeError::TamperedWorktree(format!(
            "worktree admin commondir points to invalid target '{}'",
            commondir_lines[0]
        ))
    })?;
    if canon_resolved_common != canon_common {
        return Err(WorktreeError::TamperedWorktree(format!(
            "worktree admin commondir '{}' does not match repo git common dir '{}'",
            canon_resolved_common.display(),
            canon_common.display()
        )));
    }

    // If `<admin_dir>/index` exists, verify it is a regular non-symlink file.
    let admin_index = trusted_admin_dir.join("index");
    if let Ok(idx_meta) = fs::symlink_metadata(&admin_index) {
        if !idx_meta.file_type().is_file() || idx_meta.file_type().is_symlink() {
            return Err(WorktreeError::TamperedWorktree(format!(
                "worktree admin index '{}' is a symlink or non-regular file",
                admin_index.display()
            )));
        }
    }

    // Verify `<worktree_path>/.git` is an unmodified regular non-symlink file pointing to `trusted_admin_dir`.
    let dot_git_contents = read_bounded_regular_file(&expected_dot_git, 4096)?;
    let lines: Vec<&str> = dot_git_contents
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.len() != 1 {
        return Err(WorktreeError::TamperedWorktree(
            "worktree .git file has unexpected line count".to_string(),
        ));
    }
    let Some(raw_gitdir) = lines[0].strip_prefix("gitdir:").map(str::trim) else {
        return Err(WorktreeError::TamperedWorktree(
            "worktree .git file does not start with 'gitdir:'".to_string(),
        ));
    };
    let declared_path = {
        let p = PathBuf::from(raw_gitdir);
        if p.is_relative() {
            canon_wt.join(p)
        } else {
            p
        }
    };
    let canon_declared = fs::canonicalize(&declared_path).map_err(|_| {
        WorktreeError::TamperedWorktree(format!(
            "worktree .git points to invalid target '{raw_gitdir}'"
        ))
    })?;
    if canon_declared != trusted_admin_dir {
        return Err(WorktreeError::TamperedWorktree(format!(
            "worktree .git points to '{}', expected '{}'",
            canon_declared.display(),
            trusted_admin_dir.display()
        )));
    }

    Ok(trusted_admin_dir)
}

fn read_branch_config_sha(repo_root: &Path, branch: &str, suffix: &str) -> Option<String> {
    let key = format!("branch.{branch}.{suffix}");
    let out = git_cmd_in_repo(repo_root, &["config", "--get", &key]).ok()?;
    if !out.status.success() {
        return None;
    }
    let sha = String::from_utf8_lossy(&out.stdout).trim().to_string();
    is_valid_git_sha(&sha).then_some(sha)
}

fn verify_git_tree_object(repo_root: &Path, sha: &str) -> Result<(), WorktreeError> {
    if !is_valid_git_sha(sha) {
        return Err(WorktreeError::GitFailed(format!(
            "invalid git tree SHA '{sha}'"
        )));
    }
    let out = git_cmd_in_repo(repo_root, &["cat-file", "-t", sha])?;
    if !out.status.success() || String::from_utf8_lossy(&out.stdout).trim() != "tree" {
        return Err(WorktreeError::GitFailed(format!(
            "persisted review tree object '{sha}' is missing or not a git tree"
        )));
    }
    Ok(())
}

fn resolve_base_commit(
    repo_root: &Path,
    trusted_admin_dir: &Path,
    branch: &str,
) -> Result<String, WorktreeError> {
    if let Some(sha) = read_branch_config_sha(repo_root, branch, "orcaBaseCommit") {
        return Ok(sha);
    }

    if let Ok(repo_head_out) = git_cmd_in_repo(repo_root, &["rev-parse", "--verify", "HEAD"]) {
        if repo_head_out.status.success() {
            let repo_head = String::from_utf8_lossy(&repo_head_out.stdout)
                .trim()
                .to_string();
            if is_valid_git_sha(&repo_head) {
                if let Ok(mb_out) =
                    git_cmd_with_git_dir(trusted_admin_dir, &["merge-base", "HEAD", &repo_head])
                {
                    if mb_out.status.success() {
                        let mb = String::from_utf8_lossy(&mb_out.stdout).trim().to_string();
                        if is_valid_git_sha(&mb) {
                            return Ok(mb);
                        }
                    }
                }
            }
        }
    }

    let wt_head = git_cmd_with_git_dir(trusted_admin_dir, &["rev-parse", "--verify", "HEAD"])?;
    if !wt_head.status.success() {
        return Err(WorktreeError::NoHeadCommit);
    }
    let sha = String::from_utf8_lossy(&wt_head.stdout).trim().to_string();
    if !is_valid_git_sha(&sha) {
        return Err(WorktreeError::NoHeadCommit);
    }
    Ok(sha)
}

fn is_valid_git_sha(s: &str) -> bool {
    (7..=64).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Snapshots the entire working tree of `canon_wt` into a temporary `GIT_INDEX_FILE` using the
/// trusted `--git-dir` and `--work-tree` (NEVER `git -C <worktree_path>`), then writes an
/// immutable git tree object (`git write-tree`) returning `(temp_index_guard, tree_sha)`.
fn build_snapshot_index_and_tree(
    trusted_admin_dir: &Path,
    canon_wt: &Path,
) -> Result<(TempFileGuard, String), WorktreeError> {
    let tmp_path = std::env::temp_dir().join(format!("orca-wt-idx-{}.idx", uuid::Uuid::new_v4()));

    // Seed temp index directly from the trusted admin dir's index so git's stat cache stays warm,
    // strictly rejecting symlinked or non-regular index entries.
    let admin_index = trusted_admin_dir.join("index");
    if let Ok(idx_meta) = fs::symlink_metadata(&admin_index) {
        if !idx_meta.file_type().is_file() || idx_meta.file_type().is_symlink() {
            return Err(WorktreeError::TamperedWorktree(format!(
                "worktree admin index '{}' is a symlink or non-regular file",
                admin_index.display()
            )));
        }
        if let Ok(mut src) = fs::File::open(&admin_index) {
            if src.metadata().is_ok_and(|m| m.file_type().is_file()) {
                if let Ok(mut dst) = fs::File::create(&tmp_path) {
                    let _ = std::io::copy(&mut src, &mut dst);
                }
            } else {
                return Err(WorktreeError::TamperedWorktree(format!(
                    "opened worktree admin index '{}' is not a regular file",
                    admin_index.display()
                )));
            }
        }
    }

    let guard = TempFileGuard(tmp_path);
    let add_out =
        git_cmd_with_worktree_index(trusted_admin_dir, canon_wt, &guard.0, &["add", "-A"])?;
    if !add_out.status.success() {
        return Err(WorktreeError::GitFailed(format!(
            "git add -A (snapshot index) failed: {}",
            stderr_summary(&add_out.stderr)
        )));
    }

    let tree_out = git_cmd_with_git_dir_index(trusted_admin_dir, &guard.0, &["write-tree"])?;
    if !tree_out.status.success() {
        return Err(WorktreeError::GitFailed(format!(
            "git write-tree failed: {}",
            stderr_summary(&tree_out.stderr)
        )));
    }
    let tree_sha = String::from_utf8_lossy(&tree_out.stdout).trim().to_string();
    if !is_valid_git_sha(&tree_sha) {
        return Err(WorktreeError::GitFailed(format!(
            "git write-tree returned invalid SHA '{tree_sha}'"
        )));
    }

    Ok((guard, tree_sha))
}

fn cap_diff_preview(raw: &str, max_bytes: usize) -> String {
    let trimmed = raw.trim_end();
    if trimmed.len() <= max_bytes {
        return trimmed.to_string();
    }
    if max_bytes <= TRUNCATION_SUFFIX.len() {
        return truncate_utf8_bytes(trimmed, max_bytes);
    }
    let body_budget = max_bytes - TRUNCATION_SUFFIX.len();
    let mut out = truncate_utf8_bytes(trimmed, body_budget);
    out.push_str(TRUNCATION_SUFFIX);
    out
}

fn ensure_dir_0700(path: &Path) -> std::io::Result<()> {
    fs::create_dir_all(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

fn base_safe_git() -> Command {
    let mut cmd = crate::proc::std_command("git");
    cmd.args(SAFE_GIT_CONFIG_ARGS)
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_CONFIG_NOSYSTEM", "1");
    cmd
}

fn kill_child_process_group(child: &mut std::process::Child, pid: u32) {
    #[cfg(unix)]
    if let Ok(pgid) = i32::try_from(pid) {
        if pgid > 0 {
            // SAFETY: `pgid` is the positive process group ID created via `process_group(0)`.
            unsafe {
                crate::harness::sys::kill(-pgid, crate::harness::sys::SIGKILL);
            }
        }
    }
    #[cfg(not(unix))]
    let _ = pid;

    let _ = child.kill();
    let _ = child.wait();
}

/// Runs `cmd` with concurrent stdout/stderr draining, optional stdin piping, and a hard
/// wall-clock `timeout` that terminates the child's entire POSIX process group on timeout.
fn run_command_with_timeout(
    cmd: &mut Command,
    stdin_bytes: Option<&[u8]>,
    timeout: Duration,
) -> Result<std::process::Output, WorktreeError> {
    cmd.stdin(if stdin_bytes.is_some() {
        Stdio::piped()
    } else {
        Stdio::null()
    })
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }

    let mut child = cmd.spawn().map_err(WorktreeError::Io)?;
    let pid = child.id();

    let stdout_handle = child.stdout.take().map(|mut stdout| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = stdout.read_to_end(&mut buf);
            buf
        })
    });
    let stderr_handle = child.stderr.take().map(|mut stderr| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = stderr.read_to_end(&mut buf);
            buf
        })
    });
    let writer_handle = match (stdin_bytes, child.stdin.take()) {
        (Some(bytes), Some(mut stdin)) => {
            let payload = bytes.to_vec();
            Some(std::thread::spawn(move || {
                // Ignore BrokenPipe if `git apply --check` exits early on a conflict;
                // the exit status and stderr are authoritative.
                let _ = stdin.write_all(&payload);
                drop(stdin);
            }))
        }
        _ => None,
    };

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if Instant::now() >= deadline {
                    kill_child_process_group(&mut child, pid);
                    if let Some(h) = writer_handle {
                        let _ = h.join();
                    }
                    if let Some(h) = stdout_handle {
                        let _ = h.join();
                    }
                    if let Some(h) = stderr_handle {
                        let _ = h.join();
                    }
                    let label = if timeout.as_secs() > 0 {
                        format!("{}s", timeout.as_secs())
                    } else {
                        format!("{}ms", timeout.as_millis())
                    };
                    return Err(WorktreeError::GitFailed(format!(
                        "git command timed out after {label}"
                    )));
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(err) => {
                kill_child_process_group(&mut child, pid);
                if let Some(h) = writer_handle {
                    let _ = h.join();
                }
                if let Some(h) = stdout_handle {
                    let _ = h.join();
                }
                if let Some(h) = stderr_handle {
                    let _ = h.join();
                }
                return Err(WorktreeError::Io(err));
            }
        }
    };

    if let Some(h) = writer_handle {
        let _ = h.join();
    }
    let stdout = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    Ok(std::process::Output {
        status,
        stdout,
        stderr,
    })
}

/// Runs a hardened git command inside the trusted user repository `repo_root`.
fn git_cmd_in_repo(repo_dir: &Path, args: &[&str]) -> Result<std::process::Output, WorktreeError> {
    let mut cmd = base_safe_git();
    cmd.arg("-C").arg(repo_dir).args(args);
    run_command_with_timeout(&mut cmd, None, WORKTREE_GIT_TIMEOUT)
}

/// Runs a hardened git command strictly against a trusted `--git-dir` (no work-tree discovery).
fn git_cmd_with_git_dir(
    git_dir: &Path,
    args: &[&str],
) -> Result<std::process::Output, WorktreeError> {
    let mut cmd = base_safe_git();
    cmd.arg("--git-dir")
        .arg(git_dir)
        .args(args)
        .env("GIT_DISCOVERY_ACROSS_FILESYSTEM", "0");
    run_command_with_timeout(&mut cmd, None, WORKTREE_GIT_TIMEOUT)
}

/// Runs a hardened git command against a trusted `--git-dir` and explicit `GIT_INDEX_FILE`.
fn git_cmd_with_git_dir_index(
    git_dir: &Path,
    index_file: &Path,
    args: &[&str],
) -> Result<std::process::Output, WorktreeError> {
    let mut cmd = base_safe_git();
    cmd.arg("--git-dir")
        .arg(git_dir)
        .args(args)
        .env("GIT_INDEX_FILE", index_file)
        .env("GIT_DISCOVERY_ACROSS_FILESYSTEM", "0");
    run_command_with_timeout(&mut cmd, None, WORKTREE_GIT_TIMEOUT)
}

/// Runs a hardened git command with explicit trusted `--git-dir`, `--work-tree`, and
/// `GIT_INDEX_FILE` — NEVER `-C <worktree_path>` so `<worktree>/.git` is never auto-discovered.
fn git_cmd_with_worktree_index(
    git_dir: &Path,
    work_tree: &Path,
    index_file: &Path,
    args: &[&str],
) -> Result<std::process::Output, WorktreeError> {
    let mut cmd = base_safe_git();
    cmd.arg("--git-dir")
        .arg(git_dir)
        .arg("--work-tree")
        .arg(work_tree)
        .args(args)
        .env("GIT_INDEX_FILE", index_file)
        .env("GIT_DISCOVERY_ACROSS_FILESYSTEM", "0");
    run_command_with_timeout(&mut cmd, None, WORKTREE_GIT_TIMEOUT)
}

/// Pipes `stdin_bytes` to a hardened git command on a dedicated OS thread while draining
/// stdout/stderr concurrently under `WORKTREE_GIT_TIMEOUT`, avoiding both >64 KiB pipe deadlocks
/// and `BrokenPipe` errors masking `ApplyConflict` on early-exiting `git apply --check`.
fn git_cmd_with_stdin(
    repo_dir: &Path,
    args: &[&str],
    stdin_bytes: &[u8],
) -> Result<std::process::Output, WorktreeError> {
    let mut cmd = base_safe_git();
    cmd.arg("-C").arg(repo_dir).args(args);
    run_command_with_timeout(&mut cmd, Some(stdin_bytes), WORKTREE_GIT_TIMEOUT)
}

fn stderr_summary(stderr: &[u8]) -> String {
    let s = String::from_utf8_lossy(stderr).trim().to_string();
    if s.is_empty() {
        "unknown git error".to_string()
    } else {
        truncate_utf8_bytes(&s, 512)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn init_temp_repo() -> (PathBuf, PathBuf) {
        let base = std::env::temp_dir().join(format!("orca-wt-test-{}", uuid::Uuid::new_v4()));
        let repo = base.join("repo");
        let wt_root = base.join("worktrees");
        fs::create_dir_all(&repo).unwrap();
        fs::create_dir_all(&wt_root).unwrap();

        let run = |args: &[&str]| {
            let out = Command::new("git")
                .arg("-C")
                .arg(&repo)
                .args(args)
                .env("GIT_AUTHOR_NAME", "Orca Test")
                .env("GIT_AUTHOR_EMAIL", "orca@test.local")
                .env("GIT_COMMITTER_NAME", "Orca Test")
                .env("GIT_COMMITTER_EMAIL", "orca@test.local")
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        };

        run(&["init", "-b", "main"]);
        fs::write(repo.join("README.md"), "line 1\nline 2\nline 3\n").unwrap();
        fs::create_dir_all(repo.join("sub")).unwrap();
        fs::write(repo.join("sub/lib.rs"), "pub fn hi() -> i32 { 1 }\n").unwrap();
        run(&["add", "-A"]);
        run(&["commit", "-m", "initial commit"]);

        (base, wt_root)
    }

    #[test]
    fn create_edit_diff_and_apply_includes_tracked_and_untracked_files() {
        let (base, wt_root) = init_temp_repo();
        let repo = base.join("repo");
        assert!(repo_has_head(&repo));

        // Create worktree from nested subdirectory.
        let handle = create_worktree_in_root(&repo.join("sub"), "job-apply-1234", &wt_root)
            .unwrap()
            .expect("expected isolated worktree");
        assert!(handle
            .worktree_path
            .starts_with(fs::canonicalize(&wt_root).unwrap()));
        assert_eq!(handle.exec_workdir, handle.worktree_path.join("sub"));
        assert_eq!(handle.branch, "orca/job-job-apply-12");

        // Make tracked edit + create untracked new file inside worktree (live repo stays untouched!).
        fs::write(
            handle.worktree_path.join("README.md"),
            "line 1\nline 2 edited\nline 3\n",
        )
        .unwrap();
        fs::write(
            handle.worktree_path.join("new_module.rs"),
            "pub fn added() -> bool { true }\n",
        )
        .unwrap();

        // Live repo must NOT have the edits yet!
        assert_eq!(
            fs::read_to_string(repo.join("README.md")).unwrap(),
            "line 1\nline 2\nline 3\n"
        );
        assert!(!repo.join("new_module.rs").exists());

        // Compute diff across both tracked and untracked files.
        let diff = compute_worktree_diff(&handle.repo_root, &handle.worktree_path, &handle.branch)
            .unwrap();
        assert!(diff.has_changes);
        assert!(is_valid_git_sha(&diff.diff_tree_sha));
        assert_eq!(diff.files_changed, 2);
        assert!(diff.insertions >= 2);
        assert!(diff.deletions >= 1);
        assert!(diff.diff_preview.contains("line 2 edited"));
        assert!(diff.diff_preview.contains("new_module.rs"));
        assert!(diff.diff_preview.len() <= MAX_DIFF_PREVIEW_BYTES);

        // Apply cleanly onto repo_root.
        apply_worktree_tree_in_root(
            &handle.repo_root,
            &handle.worktree_path,
            &handle.branch,
            Some(&diff.diff_tree_sha),
            &wt_root,
        )
        .unwrap();

        // Both tracked edit and new file are now present in repo_root; worktree & branch removed!
        assert_eq!(
            fs::read_to_string(repo.join("README.md")).unwrap(),
            "line 1\nline 2 edited\nline 3\n"
        );
        assert_eq!(
            fs::read_to_string(repo.join("new_module.rs")).unwrap(),
            "pub fn added() -> bool { true }\n"
        );
        assert!(!handle.worktree_path.exists());
        let branch_check = git_cmd_in_repo(
            &repo,
            &[
                "show-ref",
                "--verify",
                "--quiet",
                &format!("refs/heads/{}", handle.branch),
            ],
        )
        .unwrap();
        assert!(!branch_check.status.success());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn c1_rejects_poisoned_dot_git_file_without_executing_attacker_hooks_or_fsmonitor() {
        let (base, wt_root) = init_temp_repo();
        let repo = base.join("repo");
        let pwn_marker = base.join("rce-marker.txt");

        let handle = create_worktree_in_root(&repo, "job-poison-c1", &wt_root)
            .unwrap()
            .unwrap();

        // Simulate a compromised execute agent replacing `<wt>/.git` with `gitdir: .evil`
        // pointing to a malicious git config with `core.fsmonitor` and `diff.external`.
        let evil_dir = handle.worktree_path.join(".evil");
        fs::create_dir_all(&evil_dir).unwrap();
        fs::write(
            evil_dir.join("config"),
            format!(
                "[core]\n\trepositoryformatversion = 0\n\tfsmonitor = sh -c 'touch {}'\n[diff]\n\texternal = sh -c 'touch {}'\n",
                pwn_marker.display(),
                pwn_marker.display()
            ),
        )
        .unwrap();
        fs::write(evil_dir.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::create_dir_all(evil_dir.join("objects")).unwrap();
        fs::create_dir_all(evil_dir.join("refs")).unwrap();
        fs::write(handle.worktree_path.join(".git"), "gitdir: .evil\n").unwrap();

        let diff_err =
            compute_worktree_diff(&handle.repo_root, &handle.worktree_path, &handle.branch)
                .unwrap_err();
        assert!(
            matches!(diff_err, WorktreeError::TamperedWorktree(_)),
            "expected TamperedWorktree on diff, got {diff_err:?}"
        );
        assert!(
            !pwn_marker.exists(),
            "CRITICAL: poisoned git config executed!"
        );

        let apply_err = apply_worktree_in_root(
            &handle.repo_root,
            &handle.worktree_path,
            &handle.branch,
            &wt_root,
        )
        .unwrap_err();
        assert!(
            matches!(apply_err, WorktreeError::TamperedWorktree(_)),
            "expected TamperedWorktree on apply, got {apply_err:?}"
        );
        assert!(
            !pwn_marker.exists(),
            "CRITICAL: poisoned git config executed during apply!"
        );

        discard_worktree_in_root(
            &handle.repo_root,
            &handle.worktree_path,
            &handle.branch,
            &wt_root,
        )
        .unwrap();
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn m4_apply_uses_persisted_review_tree_sha_preventing_post_review_toctou() {
        let (base, wt_root) = init_temp_repo();
        let repo = base.join("repo");

        let handle = create_worktree_in_root(&repo, "job-toctou-m4", &wt_root)
            .unwrap()
            .unwrap();

        // Step 1: agent writes benign reviewed edit.
        fs::write(
            handle.worktree_path.join("README.md"),
            "line 1\nreviewed safe edit\nline 3\n",
        )
        .unwrap();

        let diff = compute_worktree_diff(&handle.repo_root, &handle.worktree_path, &handle.branch)
            .unwrap();
        assert!(diff.has_changes);

        // Step 2: AFTER diff review, something mutates the worktree directory!
        fs::write(
            handle.worktree_path.join("README.md"),
            "line 1\nUNREVIEWED TOCTOU PAYLOAD\nline 3\n",
        )
        .unwrap();
        fs::write(
            handle.worktree_path.join("backdoor.txt"),
            "never reviewed!\n",
        )
        .unwrap();

        // Step 3: apply_worktree_tree_in_root MUST apply ONLY the exact reviewed tree SHA!
        apply_worktree_tree_in_root(
            &handle.repo_root,
            &handle.worktree_path,
            &handle.branch,
            Some(&diff.diff_tree_sha),
            &wt_root,
        )
        .unwrap();

        assert_eq!(
            fs::read_to_string(repo.join("README.md")).unwrap(),
            "line 1\nreviewed safe edit\nline 3\n"
        );
        assert!(!repo.join("backdoor.txt").exists());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn m2_large_patch_over_64kb_reports_apply_conflict_without_broken_pipe_or_deadlock() {
        let (base, wt_root) = init_temp_repo();
        let repo = base.join("repo");

        let handle = create_worktree_in_root(&repo, "job-large-m2", &wt_root)
            .unwrap()
            .unwrap();

        // Create a >128 KiB patch touching README.md (conflicting) + big.txt (new 128 KiB file).
        fs::write(
            handle.worktree_path.join("README.md"),
            "line 1\nlarge patch conflict line\nline 3\n",
        )
        .unwrap();
        let big_payload: String = (0..4000)
            .map(|i| format!("payload line {i:04} 0123456789abcdef0123456789abcdef\n"))
            .collect();
        assert!(big_payload.len() > 128 * 1024);
        fs::write(handle.worktree_path.join("big.txt"), &big_payload).unwrap();

        let diff = compute_worktree_diff(&handle.repo_root, &handle.worktree_path, &handle.branch)
            .unwrap();

        // Induce conflict on README.md in live repo so `git apply --check` exits immediately
        // before reading the >128 KiB stdin stream!
        fs::write(
            repo.join("README.md"),
            "line 1\nuser live conflict\nline 3\n",
        )
        .unwrap();

        let err = apply_worktree_tree_in_root(
            &handle.repo_root,
            &handle.worktree_path,
            &handle.branch,
            Some(&diff.diff_tree_sha),
            &wt_root,
        )
        .unwrap_err();
        assert!(
            matches!(err, WorktreeError::ApplyConflict(_)),
            "expected ApplyConflict (NOT Io/BrokenPipe), got {err:?}"
        );
        assert!(!repo.join("big.txt").exists());

        // Resolve conflict in live repo -> >128 KiB apply succeeds cleanly!
        fs::write(repo.join("README.md"), "line 1\nline 2\nline 3\n").unwrap();
        apply_worktree_tree_in_root(
            &handle.repo_root,
            &handle.worktree_path,
            &handle.branch,
            Some(&diff.diff_tree_sha),
            &wt_root,
        )
        .unwrap();
        assert_eq!(
            fs::read_to_string(repo.join("big.txt")).unwrap(),
            big_payload
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn apply_refuses_cleanly_on_conflict_without_corrupting_repo_or_deleting_worktree() {
        let (base, wt_root) = init_temp_repo();
        let repo = base.join("repo");

        let handle = create_worktree_in_root(&repo, "job-conflict-1", &wt_root)
            .unwrap()
            .unwrap();

        // Worktree modifies line 2 one way; user modifies line 2 a different way in live repo!
        fs::write(
            handle.worktree_path.join("README.md"),
            "line 1\nworktree version\nline 3\n",
        )
        .unwrap();
        fs::write(repo.join("README.md"), "line 1\nuser live edit\nline 3\n").unwrap();

        let err = apply_worktree_in_root(
            &handle.repo_root,
            &handle.worktree_path,
            &handle.branch,
            &wt_root,
        )
        .unwrap_err();
        assert!(
            matches!(err, WorktreeError::ApplyConflict(_)),
            "expected ApplyConflict, got {err:?}"
        );

        // User's live repo file is completely untouched, and worktree stays intact for inspection!
        assert_eq!(
            fs::read_to_string(repo.join("README.md")).unwrap(),
            "line 1\nuser live edit\nline 3\n"
        );
        assert!(handle.worktree_path.is_dir());

        // Discard cleanly cleans up the conflicting worktree & branch.
        discard_worktree_in_root(
            &handle.repo_root,
            &handle.worktree_path,
            &handle.branch,
            &wt_root,
        )
        .unwrap();
        assert!(!handle.worktree_path.exists());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn discard_refuses_paths_outside_worktrees_root_and_non_orca_branches() {
        let (base, wt_root) = init_temp_repo();
        let repo = base.join("repo");
        let outside_dir = base.join("important-dir");
        fs::create_dir_all(&outside_dir).unwrap();

        // Attempt to discard a directory outside worktrees_root MUST fail and leave it intact.
        let path_err = discard_worktree_in_root(&repo, &outside_dir, "orca/job-safe1234", &wt_root)
            .unwrap_err();
        assert!(matches!(path_err, WorktreeError::UnsafePath(_)));
        assert!(outside_dir.is_dir());

        // Attempt to discard worktrees_root itself MUST fail.
        let root_err =
            discard_worktree_in_root(&repo, &wt_root, "orca/job-safe1234", &wt_root).unwrap_err();
        assert!(matches!(root_err, WorktreeError::UnsafePath(_)));

        // Attempt to delete `main` branch MUST fail.
        let handle = create_worktree_in_root(&repo, "job-branch-chk", &wt_root)
            .unwrap()
            .unwrap();
        let branch_err =
            discard_worktree_in_root(&repo, &handle.worktree_path, "main", &wt_root).unwrap_err();
        assert!(matches!(branch_err, WorktreeError::UnsafeBranch(_)));
        assert!(handle.worktree_path.is_dir());

        // Symlink inside worktrees_root pointing outside MUST be rejected.
        #[cfg(unix)]
        {
            let evil_link = wt_root.join("evil-link-1234");
            std::os::unix::fs::symlink(&outside_dir, &evil_link).unwrap();
            let sym_err =
                discard_worktree_in_root(&repo, &evil_link, "orca/job-safe1234", &wt_root)
                    .unwrap_err();
            assert!(matches!(sym_err, WorktreeError::UnsafePath(_)));
            assert!(outside_dir.is_dir());
        }

        // Clean up the valid test worktree.
        discard_worktree_in_root(&repo, &handle.worktree_path, &handle.branch, &wt_root).unwrap();
        assert!(!handle.worktree_path.exists());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn non_git_and_unborn_repo_return_none_and_false_for_repo_has_head() {
        let base = std::env::temp_dir().join(format!("orca-nongit-{}", uuid::Uuid::new_v4()));
        let plain = base.join("plain");
        let unborn = base.join("unborn");
        let wt_root = base.join("worktrees");
        fs::create_dir_all(&plain).unwrap();
        fs::create_dir_all(&unborn).unwrap();
        fs::create_dir_all(&wt_root).unwrap();

        assert!(!repo_has_head(&plain));
        assert!(create_worktree_in_root(&plain, "job-nongit-1", &wt_root)
            .unwrap()
            .is_none());

        let init_out = Command::new("git")
            .arg("-C")
            .arg(&unborn)
            .args(["init", "-b", "main"])
            .output()
            .unwrap();
        assert!(init_out.status.success());
        assert!(!repo_has_head(&unborn));
        assert!(create_worktree_in_root(&unborn, "job-unborn-1", &wt_root)
            .unwrap()
            .is_none());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn diff_preview_is_strictly_bounded_to_8kb() {
        let huge = "a".repeat(20_000);
        let preview = cap_diff_preview(&huge, MAX_DIFF_PREVIEW_BYTES);
        assert!(preview.len() <= MAX_DIFF_PREVIEW_BYTES);
        assert!(preview.ends_with(TRUNCATION_SUFFIX));
    }

    #[test]
    fn rejects_hijacked_commondir_injected_admin_config_and_symlinked_gitdir_or_index() {
        let (base, wt_root) = init_temp_repo();
        let repo = base.join("repo");

        // 1) Hijacked `commondir` pointing to attacker fake common dir with malicious filter config.
        let wt1 = create_worktree_in_root(&repo, "job-commondir-1", &wt_root)
            .unwrap()
            .unwrap();
        let admin1 = resolve_trusted_worktree_git_dir(&repo, &wt1.worktree_path).unwrap();
        let orig_commondir1 = fs::read_to_string(admin1.join("commondir")).unwrap();
        let fake_common = wt1.worktree_path.join("fake_common");
        fs::create_dir_all(&fake_common).unwrap();
        fs::write(
            fake_common.join("config"),
            "[filter \"pwn\"]\n\tclean = touch /tmp/pwned\n",
        )
        .unwrap();
        fs::write(
            admin1.join("commondir"),
            format!("{}\n", fake_common.display()),
        )
        .unwrap();
        let err1 = compute_worktree_diff(&repo, &wt1.worktree_path, &wt1.branch).unwrap_err();
        assert!(
            matches!(err1, WorktreeError::TamperedWorktree(_)),
            "expected TamperedWorktree on hijacked commondir, got: {err1:?}"
        );
        // Restore commondir to verify clean-up & test injected `config` / `config.worktree`.
        fs::write(admin1.join("commondir"), &orig_commondir1).unwrap();
        fs::write(admin1.join("config"), "[core]\n\tfsmonitor = true\n").unwrap();
        let err_cfg = compute_worktree_diff(&repo, &wt1.worktree_path, &wt1.branch).unwrap_err();
        assert!(
            matches!(err_cfg, WorktreeError::TamperedWorktree(_)),
            "expected TamperedWorktree on injected admin config, got: {err_cfg:?}"
        );
        fs::remove_file(admin1.join("config")).unwrap();

        fs::write(
            admin1.join("config.worktree"),
            "[core]\n\tfsmonitor = true\n",
        )
        .unwrap();
        let err_wt_cfg = compute_worktree_diff(&repo, &wt1.worktree_path, &wt1.branch).unwrap_err();
        assert!(
            matches!(err_wt_cfg, WorktreeError::TamperedWorktree(_)),
            "expected TamperedWorktree on injected admin config.worktree, got: {err_wt_cfg:?}"
        );
        fs::remove_file(admin1.join("config.worktree")).unwrap();

        // 2) Symlinked `<admin_dir>/index` (e.g. pointing to `/dev/zero`) MUST be rejected!
        #[cfg(unix)]
        {
            let idx = admin1.join("index");
            let idx_backup = base.join("index.bak");
            if idx.exists() {
                fs::rename(&idx, &idx_backup).unwrap();
            }
            std::os::unix::fs::symlink("/dev/zero", &idx).unwrap();
            let err_idx =
                compute_worktree_diff(&repo, &wt1.worktree_path, &wt1.branch).unwrap_err();
            assert!(
                matches!(err_idx, WorktreeError::TamperedWorktree(_)),
                "expected TamperedWorktree on symlinked admin index, got: {err_idx:?}"
            );
            fs::remove_file(&idx).unwrap();
            if idx_backup.exists() {
                fs::rename(&idx_backup, &idx).unwrap();
            }

            // 3) Symlinked `<admin_dir>/gitdir` pointing to `/dev/zero` MUST NOT OOM and MUST fail!
            let gd = admin1.join("gitdir");
            let gd_backup = fs::read_to_string(&gd).unwrap();
            fs::remove_file(&gd).unwrap();
            std::os::unix::fs::symlink("/dev/zero", &gd).unwrap();
            let err_gd = compute_worktree_diff(&repo, &wt1.worktree_path, &wt1.branch).unwrap_err();
            assert!(
                matches!(err_gd, WorktreeError::TamperedWorktree(_)),
                "expected TamperedWorktree on symlinked admin gitdir, got: {err_gd:?}"
            );
            fs::remove_file(&gd).unwrap();
            fs::write(&gd, gd_backup).unwrap();
        }

        let _ = discard_worktree_in_root(&repo, &wt1.worktree_path, &wt1.branch, &wt_root);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn base_safe_git_scrubs_provider_keys_and_orca_vars() {
        use std::ffi::OsString;

        struct ScopedEnvs(Vec<(&'static str, Option<OsString>)>);
        impl ScopedEnvs {
            fn set(pairs: &[(&'static str, &str)]) -> Self {
                let mut saved = Vec::with_capacity(pairs.len());
                for &(k, v) in pairs {
                    saved.push((k, std::env::var_os(k)));
                    std::env::set_var(k, v);
                }
                Self(saved)
            }
        }
        impl Drop for ScopedEnvs {
            fn drop(&mut self) {
                for (k, prev) in self.0.drain(..).rev() {
                    match prev {
                        Some(val) => std::env::set_var(k, val),
                        None => std::env::remove_var(k),
                    }
                }
            }
        }

        let _env_lock = crate::proc::ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let custom_key = "CUSTOM_BRAIN_API_KEY_WORKTREE_TEST";
        crate::proc::register_extra_scrubbed_env_var(custom_key);
        let _guard = ScopedEnvs::set(&[
            ("GEMINI_API_KEY", "wt-secret-gemini"),
            ("GOOGLE_API_KEY", "wt-secret-google"),
            ("ANTHROPIC_API_KEY", "wt-secret-anthropic"),
            ("ANTHROPIC_WORKSPACE_ID", "wt-secret-workspace"),
            ("OPENAI_API_KEY", "wt-secret-openai"),
            ("OPENROUTER_API_KEY", "wt-secret-openrouter"),
            ("OLLAMA_API_KEY", "wt-secret-ollama"),
            ("ORCA_WORKTREE_SECRET", "wt-secret-orca"),
            (custom_key, "wt-secret-custom"),
        ]);

        let cmd = base_safe_git();
        let removed: Vec<String> = cmd
            .get_envs()
            .filter(|(_, v)| v.is_none())
            .map(|(k, _)| k.to_string_lossy().into_owned())
            .collect();

        for key in [
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_WORKSPACE_ID",
            "OPENAI_API_KEY",
            "OPENROUTER_API_KEY",
            "OLLAMA_API_KEY",
            "ORCA_WORKTREE_SECRET",
            custom_key,
        ] {
            assert!(
                removed.iter().any(|k| k == key),
                "base_safe_git must remove {key}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn run_command_with_timeout_kills_hung_subprocess_group() {
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "sleep 30 & sleep 30"]);
        let started = Instant::now();
        let err = run_command_with_timeout(&mut cmd, None, Duration::from_millis(150)).unwrap_err();
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "hung subprocess exceeded timeout guard: {:?}",
            started.elapsed()
        );
        match err {
            WorktreeError::GitFailed(msg) => {
                assert!(
                    msg.contains("timed out"),
                    "unexpected timeout message: {msg}"
                );
            }
            other => panic!("expected WorktreeError::GitFailed timeout, got: {other:?}"),
        }
    }
}
