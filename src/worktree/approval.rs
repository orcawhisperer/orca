//! A pending edit is tied to the directory and form of isolation the user
//! saw. Keep the identities in the daemon. Only labels go to the desktop.
use std::fs::{self, File, OpenOptions};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::{detect_repo_root, git_cmd_in_repo, is_valid_git_sha, WorktreeError, WorktreeHandle};

/// Isolation mode presented on a background edit approval.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalIsolation {
    GitWorktree,
    DirectUnbornRepo,
    DirectWorkspace,
}

#[derive(Debug)]
struct Entry {
    path: PathBuf,
    dev: u64,
    ino: u64,
    // Keep the inode alive until the approval expires, even on delete/recreate.
    _pin: File,
}

impl PartialEq for Entry {
    fn eq(&self, other: &Self) -> bool {
        self.path == other.path && self.dev == other.dev && self.ino == other.ino
    }
}
impl Eq for Entry {}

impl Entry {
    fn open(path: &Path, directory: bool) -> Result<Self, WorktreeError> {
        let pin = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_PATH | libc::O_NOFOLLOW)
            .open(path)?;
        let meta = pin.metadata()?;
        if (!meta.is_dir() && (directory || !meta.is_file())) || fs::canonicalize(path)? != path {
            return Err(changed());
        }
        Ok(Self {
            path: path.to_owned(),
            dev: meta.dev(),
            ino: meta.ino(),
            _pin: pin,
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Repository {
    root: Entry,
    git: Entry,
    head: Option<String>,
}

/// Captured before the card is published. Also binds a follow-up to the
/// existing pending worktree so it cannot silently start in a fresh checkout.
#[derive(Debug)]
pub struct ReviewedWorkspace {
    /// Shared with the running job so cancellation cannot be lost as the
    /// approval leaves the registry and the job reserves a slot.
    pub(crate) launch: tokio_util::sync::CancellationToken,
    identity: WorkspaceIdentity,
}

impl PartialEq for ReviewedWorkspace {
    fn eq(&self, other: &Self) -> bool {
        self.identity == other.identity
    }
}
impl Eq for ReviewedWorkspace {}

#[derive(Debug, PartialEq, Eq)]
struct WorkspaceIdentity {
    dir: Entry,
    repo: Option<Repository>,
    pending: Option<Entry>,
    isolate: bool,
}

fn changed() -> WorktreeError {
    WorktreeError::UnsafePath(
        "The project, revision or isolation changed. Request a fresh review.".into(),
    )
}

impl ReviewedWorkspace {
    pub fn capture(
        dir: &Path,
        isolate: bool,
        pending: Option<&Path>,
    ) -> Result<Arc<Self>, WorktreeError> {
        let dir = Entry::open(dir, true)?;
        let repo = if let Some(path) = detect_repo_root(&dir.path) {
            if !dir.path.starts_with(&path) {
                return Err(changed());
            }
            let root = Entry::open(&path, true)?;
            let git = Entry::open(&path.join(".git"), false)?;
            let out = git_cmd_in_repo(&path, &["rev-parse", "--verify", "HEAD"])?;
            let head = if out.status.success() {
                let id = String::from_utf8_lossy(&out.stdout).trim().to_owned();
                if !is_valid_git_sha(&id) {
                    return Err(changed());
                }
                Some(id)
            } else {
                None
            };
            Some(Repository { root, git, head })
        } else {
            None
        };
        let pending = pending.map(|path| Entry::open(path, true)).transpose()?;
        if pending.is_some() && repo.is_none() {
            return Err(changed());
        }
        Ok(Arc::new(Self {
            launch: Default::default(),
            identity: WorkspaceIdentity {
                dir,
                repo,
                pending,
                isolate,
            },
        }))
    }

    pub fn isolation(&self) -> ApprovalIsolation {
        if self.identity.pending.is_some() {
            return ApprovalIsolation::GitWorktree;
        }
        match &self.identity.repo {
            Some(repo) if self.identity.isolate && repo.head.is_some() => {
                ApprovalIsolation::GitWorktree
            }
            Some(_) if self.identity.isolate => ApprovalIsolation::DirectUnbornRepo,
            _ => ApprovalIsolation::DirectWorkspace,
        }
    }

    pub(crate) fn check_directory(&self) -> Result<(), WorktreeError> {
        if self.identity.dir != Entry::open(&self.identity.dir.path, true)? {
            return Err(changed());
        }
        if let Some(repo) = &self.identity.repo {
            if repo.root != Entry::open(&repo.root.path, true)?
                || repo.git != Entry::open(&repo.git.path, false)?
            {
                return Err(changed());
            }
        }
        Ok(())
    }

    pub(crate) fn validate(
        &self,
        dir: &Path,
        isolate: bool,
        pending: Option<&Path>,
    ) -> Result<(), WorktreeError> {
        if *Self::capture(dir, isolate, pending)? != *self {
            return Err(changed());
        }
        Ok(())
    }

    pub(crate) fn check_execution(
        &self,
        handle: Option<&WorktreeHandle>,
    ) -> Result<(), WorktreeError> {
        self.check_directory()?;
        match (self.isolation(), handle) {
            (ApprovalIsolation::GitWorktree, Some(wt)) => {
                let repo = self.identity.repo.as_ref().ok_or_else(changed)?;
                if repo.root.path != wt.repo_root {
                    return Err(changed());
                }
                if let Some(expected) = &self.identity.pending {
                    if expected != &Entry::open(&wt.worktree_path, true)? {
                        return Err(changed());
                    }
                } else if repo.head.as_ref() != Some(&wt.base_commit) {
                    return Err(changed());
                }
                Ok(())
            }
            (ApprovalIsolation::DirectWorkspace | ApprovalIsolation::DirectUnbornRepo, None) => {
                Ok(())
            }
            _ => Err(changed()),
        }
    }
}
