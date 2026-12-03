//! Per-job `0700` [`SessionStaging`] quarantine, Claude project slug enforcement, single-session
//! seeding, and forged-ID-checked bounded copy-back for `agy`, `claude`, and `codex`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};

use tracing::{debug, info, warn};

use crate::fs_safe;
use crate::harness::{validate_conversation_id, HarnessError, HarnessProgress};

#[cfg(unix)]
use super::current_euid;
use super::{resolve_effective_home, HarnessKind};

/// Maximum total bytes copied back from a job's session staging directory to host (64 MiB).
pub const MAX_SESSION_COPY_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum regular files copied back from a job's session staging directory to host.
pub const MAX_SESSION_COPY_FILES: usize = 1000;

/// Maximum directory nesting depth traversed during session staging copy-back.
pub const MAX_SESSION_COPY_DEPTH: usize = 12;

/// Seeding limits when copying a single prior conversation into per-job session staging.
const MAX_CLAUDE_SEED_JSONL_BYTES: u64 = 32 * 1024 * 1024;
const MAX_CLAUDE_SEED_DIR_BYTES: u64 = 64 * 1024 * 1024;
const MAX_CLAUDE_SEED_DIR_FILES: usize = 512;
const MAX_CLAUDE_SEED_DIR_DEPTH: usize = 8;
const MAX_CODEX_SEED_BYTES: u64 = 32 * 1024 * 1024;
const MAX_CODEX_SEED_FILES: usize = 16;
const MAX_CODEX_WALK_DEPTH: usize = 4;

/// Companion conversation file suffixes stored under `~/.gemini/antigravity-cli/conversations/<id><suffix>`.
const AGY_CONVERSATION_SUFFIXES: &[&str] = &[".db", ".db-wal", ".db-shm", ".pb"];

/// Cross-session Agy SQLite/proto files under `~/.gemini/antigravity-cli` masked with per-job
/// zero-byte regular files (or `--ro-bind /dev/null` when unstaged).
pub(super) const AGY_EPHEMERAL_MASK_FILES: &[&str] = &[
    "conversation_summaries.db",
    "conversation_summaries.db-wal",
    "conversation_summaries.db-shm",
    "jetbox_summaries_proto.pb",
    "jetski_state.pbtxt",
];

/// Summary statistics returned by [`SessionStaging::commit`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionCommitStats {
    pub files_copied: usize,
    pub bytes_copied: u64,
    pub skipped_entries: usize,
}

/// Encodes a working directory path into Claude Code's project session directory slug
/// (matching Claude Code's `sanitizePath` convention): trims trailing `/` unless `"/"`, then
/// replaces every character that is not `is_ascii_alphanumeric()` with `'-'`.
///
/// Examples:
/// - `/home/orca/Work/orca` -> `"-home-orca-Work-orca"`
/// - `/home/orca/.local/state/orca/worktrees/job-1` -> `"-home-orca--local-state-orca-worktrees-job-1"`
pub fn encode_claude_project_slug(dir: &Path) -> String {
    let raw = dir.to_string_lossy();
    let trimmed = raw.trim_end_matches('/');
    let normalized = if trimmed.is_empty() && raw.starts_with('/') {
        "/"
    } else {
        trimmed
    };
    normalized
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect()
}

/// Returns `true` iff `staged_slug` matches `expected_encoded` (or, when
/// `expected_encoded.len() > 200`, starts with `&expected_encoded[..200]` followed by `'-'` and
/// a safe ASCII alphanumeric hash suffix, matching Claude Code's long-path slug truncation).
pub(super) fn claude_slug_matches_expected(staged_slug: &str, expected_encoded: &str) -> bool {
    if staged_slug == expected_encoded {
        return true;
    }
    if expected_encoded.len() > 200 {
        let prefix = &expected_encoded[..200];
        if let Some(rest) = staged_slug.strip_prefix(prefix) {
            if let Some(suffix) = rest.strip_prefix('-') {
                return !suffix.is_empty()
                    && suffix.len() <= 54
                    && suffix.bytes().all(|b| b.is_ascii_alphanumeric());
            }
        }
    }
    false
}

/// Per-job RAII session staging directory that quarantines host session transcripts and prompt
/// history from sandboxed workers during execution, seeds ONLY the single resumed conversation
/// on follow-up turns, safely copies back ONLY that job's own conversation on [`Self::commit`],
/// and removes its private staging tree on [`Drop`].
#[derive(Debug)]
pub struct SessionStaging {
    harness: HarnessKind,
    host_home: PathBuf,
    staging_root: PathBuf,
    session_dir: PathBuf,
    empty_history_file: PathBuf,
    agy_conversations_dir: Option<PathBuf>,
    agy_ephemeral_masks_dir: Option<PathBuf>,
    resume_conversation_id: Option<String>,
    allowed_claude_slugs: Option<Vec<String>>,
    pub(super) seeded_claude_slugs: Vec<String>,
    seeded_agy: bool,
    seeded_agy_conversation_files: HashSet<String>,
    seeded_codex_rel_paths: HashSet<PathBuf>,
}

impl SessionStaging {
    /// Creates a private per-job staging root (`0700`), `session/` directory (`0700`), and
    /// zero-byte `empty_history.jsonl` (`0600`), seeding ONLY `resume_conversation_id` (if `Some`)
    /// from the active user's `$HOME`.
    pub fn prepare(
        harness: HarnessKind,
        job_id: &str,
        resume_conversation_id: Option<&str>,
    ) -> Result<Self, HarnessError> {
        Self::prepare_with_home_and_workdir(harness, job_id, resume_conversation_id, None, None)
    }

    /// Creates a private per-job staging directory tied to `expected_workdir` (so brand-new
    /// Claude jobs can commit ONLY under the project slug corresponding to `expected_workdir`).
    pub fn prepare_for_workdir(
        harness: HarnessKind,
        job_id: &str,
        resume_conversation_id: Option<&str>,
        expected_workdir: &Path,
    ) -> Result<Self, HarnessError> {
        Self::prepare_with_home_and_workdir(
            harness,
            job_id,
            resume_conversation_id,
            None,
            Some(expected_workdir),
        )
    }

    /// Deterministic variant of [`Self::prepare`] accepting an explicit `home_override` (used by
    /// unit and live `bwrap` tests with an isolated fake `$HOME`).
    pub fn prepare_with_home(
        harness: HarnessKind,
        job_id: &str,
        resume_conversation_id: Option<&str>,
        home_override: Option<&Path>,
    ) -> Result<Self, HarnessError> {
        Self::prepare_with_home_and_workdir(
            harness,
            job_id,
            resume_conversation_id,
            home_override,
            None,
        )
    }

    /// Deterministic variant of [`Self::prepare_for_workdir`] accepting both an explicit
    /// `home_override` and optional `expected_workdir`.
    pub fn prepare_with_home_and_workdir(
        harness: HarnessKind,
        job_id: &str,
        resume_conversation_id: Option<&str>,
        home_override: Option<&Path>,
        expected_workdir: Option<&Path>,
    ) -> Result<Self, HarnessError> {
        let validated_resume = match resume_conversation_id {
            Some(raw) => {
                let valid = validate_conversation_id(raw)?;
                if harness == HarnessKind::Claude && valid.eq_ignore_ascii_case("memory") {
                    return Err(HarnessError::InvalidInput(
                        "refusing reserved Claude directory name 'memory' as conversation_id"
                            .to_string(),
                    ));
                }
                if harness == HarnessKind::Codex {
                    validate_codex_session_id(valid)?;
                }
                Some(valid.to_string())
            }
            None => None,
        };

        let allowed_claude_slugs = if harness == HarnessKind::Claude {
            expected_workdir.map(|wd| {
                let mut slugs = Vec::new();
                let raw_slug = encode_claude_project_slug(wd);
                if !raw_slug.is_empty() {
                    slugs.push(raw_slug);
                }
                if let Ok(canon) = fs::canonicalize(wd) {
                    let canon_slug = encode_claude_project_slug(&canon);
                    if !canon_slug.is_empty() && !slugs.iter().any(|s| s == &canon_slug) {
                        slugs.push(canon_slug);
                    }
                }
                slugs
            })
        } else {
            None
        };

        let host_home = resolve_effective_home(home_override)?;
        let safe_job_id = sanitize_job_id_for_staging(job_id);
        let dir_name = format!("{safe_job_id}-{}", uuid::Uuid::new_v4());

        let staging_root =
            create_private_staging_root(&host_home, home_override.is_none(), &dir_name)?;
        let session_dir = staging_root.join("session");
        let empty_history_file = staging_root.join("empty_history.jsonl");
        let (agy_conversations_dir, agy_ephemeral_masks_dir) = if harness == HarnessKind::Agy {
            (
                Some(staging_root.join("conversations")),
                Some(staging_root.join("ephemeral_masks")),
            )
        } else {
            (None, None)
        };

        let mut staging = Self {
            harness,
            host_home,
            staging_root,
            session_dir,
            empty_history_file,
            agy_conversations_dir,
            agy_ephemeral_masks_dir,
            resume_conversation_id: validated_resume,
            allowed_claude_slugs,
            seeded_claude_slugs: Vec::new(),
            seeded_agy: false,
            seeded_agy_conversation_files: HashSet::new(),
            seeded_codex_rel_paths: HashSet::new(),
        };

        create_private_dir(&staging.session_dir)?;
        let _ = open_create_new_file_private(&staging.empty_history_file)?;
        if let Some(ref conv_dir) = staging.agy_conversations_dir {
            create_private_dir(conv_dir)?;
        }
        if let Some(ref masks_dir) = staging.agy_ephemeral_masks_dir {
            create_private_dir(masks_dir)?;
            for mask_name in AGY_EPHEMERAL_MASK_FILES {
                let _ = open_create_new_file_private(&masks_dir.join(mask_name))?;
            }
        }

        if let Some(conv_id) = staging.resume_conversation_id.clone() {
            staging.seed_from_host(&conv_id)?;
        }

        Ok(staging)
    }

    /// Returns the private per-job staging root directory (`0700`, removed on `Drop`).
    pub fn staging_root(&self) -> &Path {
        &self.staging_root
    }

    /// Returns the private `session/` directory mounted over the active harness's session store.
    pub fn session_dir(&self) -> &Path {
        &self.session_dir
    }

    /// Returns the private zero-byte `empty_history.jsonl` mounted over host `history.jsonl`.
    pub fn empty_history_file(&self) -> &Path {
        &self.empty_history_file
    }

    /// Returns the private `conversations/` staging directory (`0700`) for Agy, or `None` for
    /// other harnesses.
    pub fn agy_conversations_dir(&self) -> Option<&Path> {
        self.agy_conversations_dir.as_deref()
    }

    /// Returns the private `ephemeral_masks/` directory (`0700`) containing empty `0600` mask
    /// files for Agy cross-session SQLite/proto state, or `None` for other harnesses.
    pub fn agy_ephemeral_masks_dir(&self) -> Option<&Path> {
        self.agy_ephemeral_masks_dir.as_deref()
    }

    /// Returns `true` if `conv_id` already exists anywhere in the active harness's host session
    /// store (ALL host project slugs in `~/.claude/projects/*/` for Claude;
    /// `~/.gemini/antigravity-cli/brain/<id>` or any
    /// `~/.gemini/antigravity-cli/conversations/<id>.{db,db-wal,db-shm,pb}` for Agy; ALL rollout
    /// files under `~/.codex/sessions/` matching `codex_filename_matches_id` for Codex).
    ///
    /// Conservatively returns `true` if the host session store fails non-symlink safety checks.
    pub fn host_session_exists(&self, conv_id: &str) -> bool {
        let Ok(valid) = validate_conversation_id(conv_id) else {
            return false;
        };
        self.host_session_exists_checked(valid).unwrap_or(true)
    }

    /// Returns `true` iff `conv_id` observed on child stdout may safely be propagated in
    /// [`HarnessProgress`] / [`crate::harness::HarnessRunOutput`] and persisted for this job:
    /// - For follow-up resumed jobs (`resume_conversation_id = Some(resumed)`): returns `true`
    ///   ONLY when `conv_id == resumed`.
    /// - For brand-new jobs (`resume_conversation_id = None`): validates `conv_id` (including
    ///   strict `validate_codex_session_id` for Codex and blocking `"memory"` for Claude) and
    ///   returns `false` if ANY existing host session already owns `conv_id` across the entire
    ///   host session store (or if the host session store fails non-symlink safety validation).
    pub fn accept_observed_conversation_id(&self, conv_id: &str) -> bool {
        let Ok(valid) = validate_conversation_id(conv_id) else {
            return false;
        };
        if let Some(resumed) = self.resume_conversation_id.as_deref() {
            return valid == resumed;
        }
        match self.harness {
            HarnessKind::Claude => {
                if valid.eq_ignore_ascii_case("memory") {
                    return false;
                }
            }
            HarnessKind::Codex => {
                if validate_codex_session_id(valid).is_err() {
                    return false;
                }
            }
            HarnessKind::Agy => {}
        }
        match self.host_session_exists_checked(valid) {
            Ok(exists) => !exists,
            Err(err) => {
                warn!(
                    harness = self.harness.as_str(),
                    conversation_id = %valid,
                    error = %err,
                    "rejecting observed conversation_id because host session store failed safety check"
                );
                false
            }
        }
    }

    fn host_session_exists_checked(&self, valid_id: &str) -> Result<bool, HarnessError> {
        match self.harness {
            HarnessKind::Claude => {
                let Some(host_projects) = checked_existing_non_symlink_dir_chain(
                    &self.host_home,
                    &[".claude", "projects"],
                )?
                else {
                    return Ok(false);
                };
                let entries = fs::read_dir(&host_projects)?;
                let jsonl_name = format!("{valid_id}.jsonl");
                for entry_res in entries {
                    let Ok(entry) = entry_res else {
                        continue;
                    };
                    let slug_path = entry.path();
                    let Ok(slug_meta) = fs::symlink_metadata(&slug_path) else {
                        continue;
                    };
                    if slug_meta.file_type().is_symlink() || !slug_meta.is_dir() {
                        continue;
                    }
                    if fs::symlink_metadata(slug_path.join(&jsonl_name)).is_ok()
                        || fs::symlink_metadata(slug_path.join(valid_id)).is_ok()
                    {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            HarnessKind::Agy => {
                let Some(host_agy) = checked_existing_non_symlink_dir_chain(
                    &self.host_home,
                    &[".gemini", "antigravity-cli"],
                )?
                else {
                    return Ok(false);
                };
                let host_brain = checked_existing_non_symlink_dir_chain(&host_agy, &["brain"])?;
                let host_conversations =
                    checked_existing_non_symlink_dir_chain(&host_agy, &["conversations"])?;
                if let Some(brain_dir) = host_brain {
                    match fs::symlink_metadata(brain_dir.join(valid_id)) {
                        Ok(_) => return Ok(true),
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        Err(e) => return Err(HarnessError::Io(e)),
                    }
                }
                if let Some(conv_dir) = host_conversations {
                    for suffix in AGY_CONVERSATION_SUFFIXES {
                        let candidate = conv_dir.join(format!("{valid_id}{suffix}"));
                        match fs::symlink_metadata(&candidate) {
                            Ok(_) => return Ok(true),
                            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                            Err(e) => return Err(HarnessError::Io(e)),
                        }
                    }
                }
                Ok(false)
            }
            HarnessKind::Codex => {
                if validate_codex_session_id(valid_id).is_err() {
                    return Ok(false);
                }
                let Some(host_sessions) = checked_existing_non_symlink_dir_chain(
                    &self.host_home,
                    &[".codex", "sessions"],
                )?
                else {
                    return Ok(false);
                };
                Ok(codex_tree_contains_matching_rollout(
                    &host_sessions,
                    0,
                    valid_id,
                ))
            }
        }
    }

    fn seed_from_host(&mut self, conv_id: &str) -> Result<(), HarnessError> {
        match self.harness {
            HarnessKind::Claude => self.seed_claude(conv_id),
            HarnessKind::Agy => self.seed_agy(conv_id),
            HarnessKind::Codex => self.seed_codex(conv_id),
        }
    }

    fn seed_claude(&mut self, conv_id: &str) -> Result<(), HarnessError> {
        let Some(host_projects) =
            existing_non_symlink_dir_chain(&self.host_home, &[".claude", "projects"])
        else {
            return Ok(());
        };
        let Ok(entries) = fs::read_dir(&host_projects) else {
            return Ok(());
        };

        let jsonl_name = format!("{conv_id}.jsonl");
        let mut remaining_dir_bytes = MAX_CLAUDE_SEED_DIR_BYTES;
        let mut remaining_dir_files = MAX_CLAUDE_SEED_DIR_FILES;

        for entry_res in entries {
            let Ok(entry) = entry_res else {
                continue;
            };
            let slug_os = entry.file_name();
            let Some(slug_name) = slug_os.to_str() else {
                continue;
            };
            if !is_safe_claude_slug(slug_name) {
                continue;
            }
            let slug_path = entry.path();
            let Ok(slug_meta) = fs::symlink_metadata(&slug_path) else {
                continue;
            };
            if slug_meta.file_type().is_symlink() || !slug_meta.is_dir() {
                continue;
            }

            let src_jsonl = slug_path.join(&jsonl_name);
            let has_jsonl = fs::symlink_metadata(&src_jsonl)
                .is_ok_and(|m| !m.file_type().is_symlink() && m.file_type().is_file());
            let src_conv_dir = slug_path.join(conv_id);
            let has_dir = fs::symlink_metadata(&src_conv_dir)
                .is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir());

            if !has_jsonl && !has_dir {
                continue;
            }

            let dst_slug_dir = self.session_dir.join(slug_name);
            create_private_dir(&dst_slug_dir)?;
            let mut seeded_any = false;

            if has_jsonl {
                let mut jsonl_budget = MAX_CLAUDE_SEED_JSONL_BYTES;
                match copy_file_bounded_create_new(
                    &src_jsonl,
                    &dst_slug_dir.join(&jsonl_name),
                    &mut jsonl_budget,
                ) {
                    Ok(_) => seeded_any = true,
                    Err(err) => {
                        warn!(
                            path = %src_jsonl.display(),
                            error = %err,
                            "skipping Claude seed JSONL file that failed safety/size check"
                        );
                    }
                }
            }

            if has_dir {
                let dst_conv_dir = dst_slug_dir.join(conv_id);
                create_private_dir(&dst_conv_dir)?;
                let mut stats = SessionCommitStats::default();
                if let Err(err) = copy_tree_bounded(
                    &src_conv_dir,
                    &dst_conv_dir,
                    0,
                    &mut CopyTreeBudget {
                        max_depth: MAX_CLAUDE_SEED_DIR_DEPTH,
                        remaining_files: &mut remaining_dir_files,
                        remaining_bytes: &mut remaining_dir_bytes,
                        allow_overwrite: false,
                        stats: &mut stats,
                    },
                ) {
                    warn!(
                        path = %src_conv_dir.display(),
                        error = %err,
                        "truncated Claude seed conversation subtree at safety limit"
                    );
                }
                seeded_any = true;
            }

            if seeded_any {
                self.seeded_claude_slugs.push(slug_name.to_string());
            }
        }

        Ok(())
    }

    fn seed_agy(&mut self, conv_id: &str) -> Result<(), HarnessError> {
        let mut remaining_files = MAX_SESSION_COPY_FILES;
        let mut remaining_bytes = MAX_SESSION_COPY_BYTES;

        // Seed resumable conversation SQLite/proto companion files first so large `brain/`
        // artifacts cannot crowd out the conversation DB under `MAX_SESSION_COPY_BYTES`.
        if let (Some(staging_conv_dir), Some(host_conversations)) = (
            self.agy_conversations_dir.as_deref(),
            existing_non_symlink_dir_chain(
                &self.host_home,
                &[".gemini", "antigravity-cli", "conversations"],
            ),
        ) {
            for suffix in AGY_CONVERSATION_SUFFIXES {
                if remaining_files == 0 {
                    break;
                }
                let file_name = format!("{conv_id}{suffix}");
                let src_file = host_conversations.join(&file_name);
                let meta = match fs::symlink_metadata(&src_file) {
                    Ok(m) => m,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    Err(e) => {
                        warn!(
                            path = %src_file.display(),
                            error = %e,
                            "skipping unreadable host agy conversation file during seeding"
                        );
                        continue;
                    }
                };
                if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                    warn!(
                        path = %src_file.display(),
                        "skipping symlinked or non-regular host agy conversation file during seeding"
                    );
                    continue;
                }
                let dst_file = staging_conv_dir.join(&file_name);
                match copy_file_bounded_create_new(&src_file, &dst_file, &mut remaining_bytes) {
                    Ok(_) => {
                        remaining_files = remaining_files.saturating_sub(1);
                        self.seeded_agy_conversation_files.insert(file_name);
                    }
                    Err(err) => {
                        warn!(
                            path = %src_file.display(),
                            error = %err,
                            "skipping host agy conversation file that failed safety/size check during seeding"
                        );
                    }
                }
            }
        }

        if let Some(host_brain) = existing_non_symlink_dir_chain(
            &self.host_home,
            &[".gemini", "antigravity-cli", "brain"],
        ) {
            let src_conv_dir = host_brain.join(conv_id);
            match fs::symlink_metadata(&src_conv_dir) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() || !meta.is_dir() {
                        warn!(
                            path = %src_conv_dir.display(),
                            "skipping symlinked or non-directory host agy brain conversation during seeding"
                        );
                    } else {
                        let dst_conv_dir = self.session_dir.join(conv_id);
                        create_private_dir(&dst_conv_dir)?;

                        let mut stats = SessionCommitStats::default();
                        if let Err(err) = copy_tree_bounded(
                            &src_conv_dir,
                            &dst_conv_dir,
                            0,
                            &mut CopyTreeBudget {
                                max_depth: MAX_SESSION_COPY_DEPTH,
                                remaining_files: &mut remaining_files,
                                remaining_bytes: &mut remaining_bytes,
                                allow_overwrite: false,
                                stats: &mut stats,
                            },
                        ) {
                            warn!(
                                path = %src_conv_dir.display(),
                                error = %err,
                                "truncated agy seed conversation subtree at safety limit"
                            );
                        }
                        self.seeded_agy = true;
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => {
                    warn!(
                        path = %src_conv_dir.display(),
                        error = %e,
                        "skipping unreadable host agy brain conversation during seeding"
                    );
                }
            }
        }

        Ok(())
    }

    fn seed_codex(&mut self, conv_id: &str) -> Result<(), HarnessError> {
        let valid_id = validate_codex_session_id(conv_id)?;
        let Some(host_sessions) =
            existing_non_symlink_dir_chain(&self.host_home, &[".codex", "sessions"])
        else {
            return Ok(());
        };

        let mut matches: Vec<(PathBuf, PathBuf)> = Vec::new();
        let mut skipped = 0usize;
        collect_codex_rollout_files(
            &host_sessions,
            &PathBuf::new(),
            0,
            valid_id,
            &mut matches,
            &mut skipped,
        );

        let mut remaining_bytes = MAX_CODEX_SEED_BYTES;
        let mut copied_files = 0usize;

        for (rel_path, src_path) in matches {
            if copied_files >= MAX_CODEX_SEED_FILES {
                warn!(
                    limit = MAX_CODEX_SEED_FILES,
                    "reached Codex rollout seed file limit; skipping remaining matches"
                );
                break;
            }
            let parent_rel = rel_path.parent().unwrap_or_else(|| Path::new(""));
            let dst_parent = ensure_staging_rel_dir_chain(&self.session_dir, parent_rel)?;
            let Some(file_name) = rel_path.file_name() else {
                continue;
            };
            let dst_path = dst_parent.join(file_name);
            match copy_file_bounded_create_new(&src_path, &dst_path, &mut remaining_bytes) {
                Ok(_) => {
                    copied_files += 1;
                    self.seeded_codex_rel_paths.insert(rel_path);
                }
                Err(err) => {
                    warn!(
                        path = %src_path.display(),
                        error = %err,
                        "skipping Codex seed rollout file that failed safety/size check"
                    );
                }
            }
        }

        Ok(())
    }

    /// Safely copies back ONLY this job's own conversation from `<staging>/session/` to the host
    /// session store.
    ///
    /// Security invariants:
    /// - On follow-up jobs (`resume_conversation_id = Some(resumed)`), ONLY `resumed` is ever
    ///   committed — any different `observed_conversation_id` emitted by child stdout is ignored.
    /// - On brand-new jobs (`resume_conversation_id = None`), requires `observed_conversation_id`
    ///   to be `Some(id)` passing [`validate_conversation_id`] (and never `"memory"` for Claude)
    ///   and writes strictly create-only (`O_CREAT | O_EXCL` / `mkdir` failing on `EEXIST`) so
    ///   forging an existing host session ID can NEVER overwrite or inject into another session.
    /// - Rejects/skips every symlink, FIFO, socket, device node, or `..` component in staging,
    ///   refuses to traverse any host symlink, reads via `O_NOFOLLOW | O_NONBLOCK` on Linux, and
    ///   enforces strict byte (`64 MiB`), file (`1000`), and depth (`12`) limits.
    pub fn commit(
        &self,
        observed_conversation_id: Option<&str>,
    ) -> Result<SessionCommitStats, HarnessError> {
        let (target_id, is_resume) = match self.resume_conversation_id.as_deref() {
            Some(resumed) => (resumed, true),
            None => match observed_conversation_id {
                Some(obs) => (validate_conversation_id(obs)?, false),
                None => return Ok(SessionCommitStats::default()),
            },
        };

        if self.harness == HarnessKind::Claude && target_id.eq_ignore_ascii_case("memory") {
            return Err(HarnessError::InvalidInput(
                "refusing reserved Claude directory name 'memory' as conversation_id".to_string(),
            ));
        }
        if self.harness == HarnessKind::Codex {
            validate_codex_session_id(target_id)?;
        }

        if !is_resume && self.host_session_exists_checked(target_id)? {
            return Err(HarnessError::InvalidInput(format!(
                "refusing to commit brand-new {} session '{target_id}' because it already exists on host",
                self.harness.as_str()
            )));
        }

        match self.harness {
            HarnessKind::Claude => self.commit_claude(target_id, is_resume),
            HarnessKind::Agy => self.commit_agy(target_id, is_resume),
            HarnessKind::Codex => self.commit_codex(target_id, is_resume),
        }
    }

    /// Invokes [`Self::commit`] and logs a warning on error without aborting the caller's job
    /// result (used by harness adapters on early termination such as cancel, timeout, or stall).
    pub(crate) fn commit_or_warn(&self, observed_conversation_id: Option<&str>, job_id: &str) {
        let _ = self.commit_and_check_output_id(observed_conversation_id, job_id);
    }

    /// Validates `observed_conversation_id` against host session ownership (for brand-new jobs)
    /// BEFORE committing staging to host, commits staging via [`Self::commit`], and returns `true`
    /// iff the caller may safely retain `observed_conversation_id` on its
    /// [`crate::harness::HarnessRunOutput`].
    ///
    /// Returns `false` (instructing the caller to clear `output.conversation_id = None`) whenever:
    /// - a brand-new job emitted an invalid or already-existing host conversation ID (even if
    ///   zero files were written into staging), OR
    /// - [`Self::commit`] returned an error (forged-ID collision, symlink refusal, multi-slug
    ///   refusal, size/depth limit violation, etc.).
    pub(crate) fn commit_and_check_output_id(
        &self,
        observed_conversation_id: Option<&str>,
        job_id: &str,
    ) -> bool {
        if self.resume_conversation_id.is_none() {
            if let Some(obs) = observed_conversation_id {
                if !self.accept_observed_conversation_id(obs) {
                    warn!(
                        job_id = %job_id,
                        harness = self.harness.as_str(),
                        conversation_id = %obs,
                        "rejecting forged or invalid conversation_id on brand-new job; skipping commit and clearing output conversation_id"
                    );
                    return false;
                }
            }
        }
        match self.commit(observed_conversation_id) {
            Ok(stats) => {
                if stats.files_copied > 0 || stats.skipped_entries > 0 {
                    debug!(
                        job_id = %job_id,
                        harness = self.harness.as_str(),
                        files_copied = stats.files_copied,
                        bytes_copied = stats.bytes_copied,
                        skipped_entries = stats.skipped_entries,
                        "committed sandboxed session staging to host"
                    );
                }
                true
            }
            Err(err) => {
                warn!(
                    job_id = %job_id,
                    harness = self.harness.as_str(),
                    error = %err,
                    "refused or failed to commit sandboxed session staging to host"
                );
                false
            }
        }
    }

    fn commit_claude(
        &self,
        target_id: &str,
        is_resume: bool,
    ) -> Result<SessionCommitStats, HarnessError> {
        let mut stats = SessionCommitStats::default();
        if !is_resume && self.host_session_exists_checked(target_id)? {
            return Err(HarnessError::InvalidInput(format!(
                "refusing to commit brand-new Claude session '{target_id}' because it already exists in host ~/.claude/projects"
            )));
        }

        let Ok(entries) = fs::read_dir(&self.session_dir) else {
            return Ok(stats);
        };

        let jsonl_name = format!("{target_id}.jsonl");
        struct StagedClaudeSlug {
            slug_name: String,
            src_jsonl: Option<PathBuf>,
            src_conv_dir: Option<PathBuf>,
            allow_overwrite: bool,
        }
        let mut matched_slugs: Vec<StagedClaudeSlug> = Vec::new();

        for entry_res in entries {
            let Ok(entry) = entry_res else {
                continue;
            };
            let slug_path = entry.path();
            let Ok(slug_meta) = fs::symlink_metadata(&slug_path) else {
                continue;
            };
            if slug_meta.file_type().is_symlink() || !slug_meta.is_dir() {
                stats.skipped_entries += 1;
                continue;
            }
            let slug_os = entry.file_name();
            let Some(slug_name) = slug_os.to_str() else {
                stats.skipped_entries += 1;
                continue;
            };
            if !is_safe_claude_slug(slug_name) {
                stats.skipped_entries += 1;
                continue;
            }
            if is_resume
                && !self.seeded_claude_slugs.is_empty()
                && !self.seeded_claude_slugs.iter().any(|s| s == slug_name)
            {
                stats.skipped_entries += 1;
                continue;
            }

            let src_jsonl_path = slug_path.join(&jsonl_name);
            let src_jsonl = match fs::symlink_metadata(&src_jsonl_path) {
                Ok(m) if !m.file_type().is_symlink() && m.file_type().is_file() => {
                    Some(src_jsonl_path)
                }
                Ok(_) => {
                    warn!(
                        path = %src_jsonl_path.display(),
                        "skipping staged Claude JSONL symlink or non-regular file"
                    );
                    stats.skipped_entries += 1;
                    None
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => None,
                Err(e) => return Err(HarnessError::Io(e)),
            };

            let src_conv_dir_path = slug_path.join(target_id);
            let src_conv_dir = match fs::symlink_metadata(&src_conv_dir_path) {
                Ok(m) if !m.file_type().is_symlink() && m.is_dir() => Some(src_conv_dir_path),
                Ok(_) => {
                    warn!(
                        path = %src_conv_dir_path.display(),
                        "skipping staged Claude conversation dir symlink or non-directory"
                    );
                    stats.skipped_entries += 1;
                    None
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => None,
                Err(e) => return Err(HarnessError::Io(e)),
            };

            if src_jsonl.is_none() && src_conv_dir.is_none() {
                continue;
            }

            let allow_overwrite =
                is_resume && self.seeded_claude_slugs.iter().any(|s| s == slug_name);
            matched_slugs.push(StagedClaudeSlug {
                slug_name: slug_name.to_string(),
                src_jsonl,
                src_conv_dir,
                allow_overwrite,
            });
        }

        if matched_slugs.is_empty() {
            return Ok(stats);
        }

        let enforce_slug_bounds = !is_resume || self.seeded_claude_slugs.is_empty();
        let session_label = if is_resume {
            "unseeded resumed"
        } else {
            "brand-new"
        };

        if enforce_slug_bounds && matched_slugs.len() > 1 {
            return Err(HarnessError::InvalidInput(format!(
                "refusing {session_label} Claude session '{target_id}' spanning {} project slugs (max 1)",
                matched_slugs.len()
            )));
        }

        if enforce_slug_bounds {
            if let Some(ref allowed) = self.allowed_claude_slugs {
                for staged in &matched_slugs {
                    let permitted = allowed
                        .iter()
                        .any(|expected| claude_slug_matches_expected(&staged.slug_name, expected));
                    if !permitted {
                        return Err(HarnessError::InvalidInput(format!(
                            "refusing {session_label} Claude session '{target_id}' under unexpected project slug '{}' (does not match job workdir)",
                            staged.slug_name
                        )));
                    }
                }
            }
        }

        // Pre-validate ALL matched slugs (host non-symlink chains, destination collision/type
        // checks, file counts, total byte limits, and subtree depth limits) BEFORE creating any
        // directory or writing a single file to host.
        let mut pre_remaining_files = MAX_SESSION_COPY_FILES;
        let mut pre_remaining_bytes = MAX_SESSION_COPY_BYTES;
        for staged in &matched_slugs {
            let host_slug_dir = verify_existing_host_dir_chain_non_symlink(
                &self.host_home,
                &[".claude", "projects", staged.slug_name.as_str()],
            )?;
            let host_jsonl = host_slug_dir.join(&jsonl_name);
            let host_conv_dir = host_slug_dir.join(target_id);

            if !staged.allow_overwrite {
                if fs::symlink_metadata(&host_jsonl).is_ok()
                    || fs::symlink_metadata(&host_conv_dir).is_ok()
                {
                    return Err(HarnessError::InvalidInput(format!(
                        "refusing to overwrite existing host Claude session '{target_id}' in project '{}'",
                        staged.slug_name
                    )));
                }
            } else {
                if let Ok(m) = fs::symlink_metadata(&host_jsonl) {
                    if m.file_type().is_symlink() || !m.file_type().is_file() {
                        return Err(HarnessError::InvalidInput(format!(
                            "refusing to overwrite host symlink or non-regular file '{}'",
                            host_jsonl.display()
                        )));
                    }
                }
                if let Ok(m) = fs::symlink_metadata(&host_conv_dir) {
                    if m.file_type().is_symlink() || !m.is_dir() {
                        return Err(HarnessError::InvalidInput(format!(
                            "refusing to traverse host symlink or non-directory '{}'",
                            host_conv_dir.display()
                        )));
                    }
                }
            }

            if let Some(ref src_jsonl) = staged.src_jsonl {
                if pre_remaining_files == 0 {
                    return Err(HarnessError::InvalidInput(format!(
                        "session copy-back exceeded {MAX_SESSION_COPY_FILES} file limit"
                    )));
                }
                let src_file = open_regular_file_nofollow(src_jsonl)?;
                let len = src_file.metadata()?.len();
                if len > pre_remaining_bytes {
                    return Err(HarnessError::InvalidInput(format!(
                        "session file '{}' ({len} bytes) exceeds remaining {pre_remaining_bytes} byte copy limit",
                        src_jsonl.display()
                    )));
                }
                pre_remaining_files -= 1;
                pre_remaining_bytes -= len;
            }

            if let Some(ref src_conv_dir) = staged.src_conv_dir {
                prevalidate_tree_bounded(
                    src_conv_dir,
                    0,
                    MAX_SESSION_COPY_DEPTH,
                    &mut pre_remaining_files,
                    &mut pre_remaining_bytes,
                )?;
            }
        }

        let mut remaining_files = MAX_SESSION_COPY_FILES;
        let mut remaining_bytes = MAX_SESSION_COPY_BYTES;

        for staged in matched_slugs {
            let host_slug_dir = ensure_non_symlink_dir_chain(
                &self.host_home,
                &[".claude", "projects", staged.slug_name.as_str()],
            )?;
            let host_jsonl = host_slug_dir.join(&jsonl_name);
            let host_conv_dir = host_slug_dir.join(target_id);

            if !staged.allow_overwrite {
                if fs::symlink_metadata(&host_jsonl).is_ok()
                    || fs::symlink_metadata(&host_conv_dir).is_ok()
                {
                    return Err(HarnessError::InvalidInput(format!(
                        "refusing to overwrite existing host Claude session '{target_id}' in project '{}'",
                        staged.slug_name
                    )));
                }

                if let Some(ref src_jsonl) = staged.src_jsonl {
                    if remaining_files == 0 {
                        return Err(HarnessError::InvalidInput(format!(
                            "session copy-back exceeded {MAX_SESSION_COPY_FILES} file limit"
                        )));
                    }
                    let n =
                        copy_file_bounded_create_new(src_jsonl, &host_jsonl, &mut remaining_bytes)?;
                    remaining_files -= 1;
                    stats.files_copied += 1;
                    stats.bytes_copied += n;
                }

                if let Some(ref src_conv_dir) = staged.src_conv_dir {
                    create_private_dir(&host_conv_dir).map_err(|e| {
                        if e.kind() == io::ErrorKind::AlreadyExists {
                            HarnessError::InvalidInput(format!(
                                "refusing to overwrite existing host Claude session directory '{target_id}'"
                            ))
                        } else {
                            HarnessError::Io(e)
                        }
                    })?;
                    copy_tree_bounded(
                        src_conv_dir,
                        &host_conv_dir,
                        0,
                        &mut CopyTreeBudget {
                            max_depth: MAX_SESSION_COPY_DEPTH,
                            remaining_files: &mut remaining_files,
                            remaining_bytes: &mut remaining_bytes,
                            allow_overwrite: false,
                            stats: &mut stats,
                        },
                    )?;
                }
            } else {
                if let Some(ref src_jsonl) = staged.src_jsonl {
                    if remaining_files == 0 {
                        return Err(HarnessError::InvalidInput(format!(
                            "session copy-back exceeded {MAX_SESSION_COPY_FILES} file limit"
                        )));
                    }
                    let n = copy_file_bounded_atomic_overwrite(
                        src_jsonl,
                        &host_jsonl,
                        &mut remaining_bytes,
                    )?;
                    remaining_files -= 1;
                    stats.files_copied += 1;
                    stats.bytes_copied += n;
                }

                if let Some(ref src_conv_dir) = staged.src_conv_dir {
                    ensure_existing_or_create_non_symlink_dir(&host_conv_dir)?;
                    copy_tree_bounded(
                        src_conv_dir,
                        &host_conv_dir,
                        0,
                        &mut CopyTreeBudget {
                            max_depth: MAX_SESSION_COPY_DEPTH,
                            remaining_files: &mut remaining_files,
                            remaining_bytes: &mut remaining_bytes,
                            allow_overwrite: true,
                            stats: &mut stats,
                        },
                    )?;
                }
            }
        }

        Ok(stats)
    }

    fn commit_agy(
        &self,
        target_id: &str,
        is_resume: bool,
    ) -> Result<SessionCommitStats, HarnessError> {
        let mut stats = SessionCommitStats::default();
        if !is_resume && self.host_session_exists_checked(target_id)? {
            return Err(HarnessError::InvalidInput(format!(
                "refusing to commit brand-new Agy session '{target_id}' because it already exists on host"
            )));
        }

        let src_brain_candidate = self.session_dir.join(target_id);
        let staged_brain = match fs::symlink_metadata(&src_brain_candidate) {
            Ok(m) => {
                if m.file_type().is_symlink() || !m.is_dir() {
                    return Err(HarnessError::InvalidInput(format!(
                        "staged agy conversation '{}' is a symlink or non-directory",
                        src_brain_candidate.display()
                    )));
                }
                Some(src_brain_candidate)
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => return Err(HarnessError::Io(e)),
        };

        struct StagedAgyConvFile {
            file_name: String,
            src_path: PathBuf,
            allow_overwrite: bool,
        }
        let mut staged_conv_files: Vec<StagedAgyConvFile> = Vec::new();
        if let Some(staging_conv_dir) = self.agy_conversations_dir.as_deref() {
            for suffix in AGY_CONVERSATION_SUFFIXES {
                let file_name = format!("{target_id}{suffix}");
                let src_path = staging_conv_dir.join(&file_name);
                match fs::symlink_metadata(&src_path) {
                    Ok(m) => {
                        if m.file_type().is_symlink() || !m.file_type().is_file() {
                            return Err(HarnessError::InvalidInput(format!(
                                "staged agy conversation file '{}' is a symlink or non-regular file",
                                src_path.display()
                            )));
                        }
                        let allow_overwrite =
                            is_resume && self.seeded_agy_conversation_files.contains(&file_name);
                        staged_conv_files.push(StagedAgyConvFile {
                            file_name,
                            src_path,
                            allow_overwrite,
                        });
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(HarnessError::Io(e)),
                }
            }
        }

        if staged_brain.is_none() && staged_conv_files.is_empty() {
            return Ok(stats);
        }

        // Pre-validate ALL host ancestor chains, destination collision/type checks, and combined
        // file/byte/depth limits across BOTH `brain/<target_id>/` and
        // `conversations/<target_id>.{db,db-wal,db-shm,pb}` BEFORE creating any directory or
        // writing a single byte to host.
        let allow_overwrite_brain = is_resume && self.seeded_agy;
        let _ = verify_existing_host_dir_chain_non_symlink(
            &self.host_home,
            &[".gemini", "antigravity-cli"],
        )?;

        if staged_brain.is_some() {
            let host_brain_dir = verify_existing_host_dir_chain_non_symlink(
                &self.host_home,
                &[".gemini", "antigravity-cli", "brain"],
            )?;
            let host_brain_target = host_brain_dir.join(target_id);
            if !allow_overwrite_brain {
                match fs::symlink_metadata(&host_brain_target) {
                    Ok(_) => {
                        return Err(HarnessError::InvalidInput(format!(
                            "refusing to overwrite existing host agy conversation '{target_id}'"
                        )));
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(HarnessError::Io(e)),
                }
            } else {
                match fs::symlink_metadata(&host_brain_target) {
                    Ok(m) if m.file_type().is_symlink() || !m.is_dir() => {
                        return Err(HarnessError::InvalidInput(format!(
                            "refusing to traverse host symlink or non-directory '{}'",
                            host_brain_target.display()
                        )));
                    }
                    Ok(_) => {}
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(HarnessError::Io(e)),
                }
            }
        }

        if !staged_conv_files.is_empty() {
            let host_conv_dir = verify_existing_host_dir_chain_non_symlink(
                &self.host_home,
                &[".gemini", "antigravity-cli", "conversations"],
            )?;
            if !is_resume {
                for suffix in AGY_CONVERSATION_SUFFIXES {
                    let candidate = host_conv_dir.join(format!("{target_id}{suffix}"));
                    match fs::symlink_metadata(&candidate) {
                        Ok(_) => {
                            return Err(HarnessError::InvalidInput(format!(
                                "refusing to overwrite existing host agy conversation file '{}'",
                                candidate.display()
                            )));
                        }
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        Err(e) => return Err(HarnessError::Io(e)),
                    }
                }
            }
            for staged in &staged_conv_files {
                let host_file = host_conv_dir.join(&staged.file_name);
                if !staged.allow_overwrite {
                    match fs::symlink_metadata(&host_file) {
                        Ok(_) => {
                            return Err(HarnessError::InvalidInput(format!(
                                "refusing to overwrite existing host agy conversation file '{}'",
                                host_file.display()
                            )));
                        }
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        Err(e) => return Err(HarnessError::Io(e)),
                    }
                } else {
                    match fs::symlink_metadata(&host_file) {
                        Ok(m) if m.file_type().is_symlink() || !m.file_type().is_file() => {
                            return Err(HarnessError::InvalidInput(format!(
                                "refusing to overwrite host symlink or non-regular file '{}'",
                                host_file.display()
                            )));
                        }
                        Ok(_) => {}
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        Err(e) => return Err(HarnessError::Io(e)),
                    }
                }
            }
        }

        let mut pre_files = MAX_SESSION_COPY_FILES;
        let mut pre_bytes = MAX_SESSION_COPY_BYTES;
        if let Some(ref src_brain_dir) = staged_brain {
            prevalidate_tree_bounded(
                src_brain_dir,
                0,
                MAX_SESSION_COPY_DEPTH,
                &mut pre_files,
                &mut pre_bytes,
            )?;
        }
        for staged in &staged_conv_files {
            if pre_files == 0 {
                return Err(HarnessError::InvalidInput(format!(
                    "session copy-back exceeded {MAX_SESSION_COPY_FILES} file limit"
                )));
            }
            let src_file = open_regular_file_nofollow(&staged.src_path)?;
            let len = src_file.metadata()?.len();
            if len > pre_bytes {
                return Err(HarnessError::InvalidInput(format!(
                    "session file '{}' ({len} bytes) exceeds remaining {pre_bytes} byte copy limit",
                    staged.src_path.display()
                )));
            }
            pre_files -= 1;
            pre_bytes -= len;
        }

        let mut remaining_files = MAX_SESSION_COPY_FILES;
        let mut remaining_bytes = MAX_SESSION_COPY_BYTES;

        if let Some(ref src_brain_dir) = staged_brain {
            let host_brain_dir = ensure_non_symlink_dir_chain(
                &self.host_home,
                &[".gemini", "antigravity-cli", "brain"],
            )?;
            let host_conv_dir = host_brain_dir.join(target_id);
            if !allow_overwrite_brain {
                create_private_dir(&host_conv_dir).map_err(|e| {
                    if e.kind() == io::ErrorKind::AlreadyExists {
                        HarnessError::InvalidInput(format!(
                            "refusing to overwrite existing host agy conversation '{target_id}'"
                        ))
                    } else {
                        HarnessError::Io(e)
                    }
                })?;
                copy_tree_bounded(
                    src_brain_dir,
                    &host_conv_dir,
                    0,
                    &mut CopyTreeBudget {
                        max_depth: MAX_SESSION_COPY_DEPTH,
                        remaining_files: &mut remaining_files,
                        remaining_bytes: &mut remaining_bytes,
                        allow_overwrite: false,
                        stats: &mut stats,
                    },
                )?;
            } else {
                ensure_existing_or_create_non_symlink_dir(&host_conv_dir)?;
                copy_tree_bounded(
                    src_brain_dir,
                    &host_conv_dir,
                    0,
                    &mut CopyTreeBudget {
                        max_depth: MAX_SESSION_COPY_DEPTH,
                        remaining_files: &mut remaining_files,
                        remaining_bytes: &mut remaining_bytes,
                        allow_overwrite: true,
                        stats: &mut stats,
                    },
                )?;
            }
        }

        if !staged_conv_files.is_empty() {
            let host_conv_dir = ensure_non_symlink_dir_chain(
                &self.host_home,
                &[".gemini", "antigravity-cli", "conversations"],
            )?;
            for staged in &staged_conv_files {
                if remaining_files == 0 {
                    return Err(HarnessError::InvalidInput(format!(
                        "session copy-back exceeded {MAX_SESSION_COPY_FILES} file limit"
                    )));
                }
                let host_file = host_conv_dir.join(&staged.file_name);
                let copied = if staged.allow_overwrite {
                    copy_file_bounded_atomic_overwrite(
                        &staged.src_path,
                        &host_file,
                        &mut remaining_bytes,
                    )?
                } else {
                    copy_file_bounded_create_new(
                        &staged.src_path,
                        &host_file,
                        &mut remaining_bytes,
                    )?
                };
                remaining_files -= 1;
                stats.files_copied += 1;
                stats.bytes_copied += copied;
            }

            // If `.db` was updated cleanly on resume without `-wal`/`-shm` present in staging
            // (SQLite checkpointed and removed them), delete stale regular non-symlink host
            // `-wal`/`-shm` sidecars so SQLite never replays an older WAL over the newer `.db`.
            let db_name = format!("{target_id}.db");
            let staged_has_db = staged_conv_files.iter().any(|f| f.file_name == db_name);
            if is_resume && staged_has_db && self.seeded_agy_conversation_files.contains(&db_name) {
                for wal_suffix in [".db-wal", ".db-shm"] {
                    let stale_name = format!("{target_id}{wal_suffix}");
                    let present_in_staging =
                        staged_conv_files.iter().any(|f| f.file_name == stale_name);
                    if !present_in_staging {
                        let host_stale = host_conv_dir.join(&stale_name);
                        match fs::symlink_metadata(&host_stale) {
                            Ok(m) if !m.file_type().is_symlink() && m.file_type().is_file() => {
                                if let Err(err) = fs::remove_file(&host_stale) {
                                    if err.kind() != io::ErrorKind::NotFound {
                                        warn!(
                                            path = %host_stale.display(),
                                            error = %err,
                                            "failed to remove stale host agy SQLite sidecar after checkpointed update"
                                        );
                                    }
                                }
                            }
                            Ok(_) => {
                                warn!(
                                    path = %host_stale.display(),
                                    "refusing to remove symlink or non-regular host agy SQLite sidecar"
                                );
                            }
                            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                            Err(e) => {
                                warn!(
                                    path = %host_stale.display(),
                                    error = %e,
                                    "failed to stat host agy SQLite sidecar for stale cleanup"
                                );
                            }
                        }
                    }
                }
            }
        }

        Ok(stats)
    }

    fn commit_codex(
        &self,
        target_id: &str,
        is_resume: bool,
    ) -> Result<SessionCommitStats, HarnessError> {
        let valid_id = validate_codex_session_id(target_id)?;
        let mut stats = SessionCommitStats::default();
        let mut matches: Vec<(PathBuf, PathBuf)> = Vec::new();
        collect_codex_rollout_files(
            &self.session_dir,
            &PathBuf::new(),
            0,
            valid_id,
            &mut matches,
            &mut stats.skipped_entries,
        );
        if matches.is_empty() {
            return Ok(stats);
        }

        let host_sessions_dir =
            ensure_non_symlink_dir_chain(&self.host_home, &[".codex", "sessions"])?;

        // Fail fast before writing anything if any brand-new (or unseeded companion) file would
        // collide with an existing host rollout.
        for (rel_path, _) in &matches {
            let allow_overwrite = is_resume && self.seeded_codex_rel_paths.contains(rel_path);
            if !allow_overwrite {
                let candidate = host_sessions_dir.join(rel_path);
                if fs::symlink_metadata(&candidate).is_ok() {
                    return Err(HarnessError::InvalidInput(format!(
                        "refusing to overwrite existing host Codex rollout '{}'",
                        rel_path.display()
                    )));
                }
            }
        }

        let mut remaining_files = MAX_SESSION_COPY_FILES;
        let mut remaining_bytes = MAX_SESSION_COPY_BYTES;

        for (rel_path, src_path) in matches {
            if remaining_files == 0 {
                return Err(HarnessError::InvalidInput(format!(
                    "session copy-back exceeded {MAX_SESSION_COPY_FILES} file limit"
                )));
            }
            let parent_components: Vec<&str> = rel_path
                .parent()
                .map(|p| {
                    p.components()
                        .filter_map(|c| match c {
                            Component::Normal(s) => s.to_str(),
                            _ => None,
                        })
                        .collect()
                })
                .unwrap_or_default();
            let host_parent = ensure_non_symlink_dir_chain(&host_sessions_dir, &parent_components)?;
            let Some(file_name) = rel_path.file_name() else {
                stats.skipped_entries += 1;
                continue;
            };
            let host_file = host_parent.join(file_name);

            let allow_overwrite = is_resume && self.seeded_codex_rel_paths.contains(&rel_path);
            let copied = if allow_overwrite {
                copy_file_bounded_atomic_overwrite(&src_path, &host_file, &mut remaining_bytes)?
            } else {
                copy_file_bounded_create_new(&src_path, &host_file, &mut remaining_bytes)?
            };
            remaining_files -= 1;
            stats.files_copied += 1;
            stats.bytes_copied += copied;
        }

        Ok(stats)
    }
}

impl Drop for SessionStaging {
    fn drop(&mut self) {
        remove_staging_dir_safely(&self.staging_root);
    }
}

/// Caches [`SessionStaging::accept_observed_conversation_id`] results per observed ID across
/// stdout lines so harness adapters avoid re-scanning the host session store on every line.
#[derive(Debug, Default)]
pub(crate) struct ObservedIdCache {
    decisions: HashMap<String, bool>,
}

impl ObservedIdCache {
    pub(crate) fn sanitize_progress(
        &mut self,
        staging: &SessionStaging,
        progress: &mut HarnessProgress,
        job_id: &str,
    ) {
        if let Some(ref id) = progress.conversation_id {
            let accepted = if let Some(&cached) = self.decisions.get(id.as_str()) {
                cached
            } else {
                let ok = staging.accept_observed_conversation_id(id);
                if !ok {
                    warn!(
                        job_id = %job_id,
                        harness = staging.harness.as_str(),
                        conversation_id = %id,
                        "stripping forged or invalid conversation_id from harness progress"
                    );
                }
                self.decisions.insert(id.clone(), ok);
                ok
            };
            if !accepted {
                progress.conversation_id = None;
            }
        }
    }
}

/// Sweeps any stale per-job session staging directories left behind after a prior `SIGKILL` or
/// crash. Called once during `orcad` daemon startup strictly AFTER `IpcServer::bind` succeeds.
pub fn cleanup_stale_session_staging() {
    let mut bases: Vec<PathBuf> = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !bases.contains(&p) {
            bases.push(p);
        }
    };

    if let Some(xdg_state) = std::env::var_os("XDG_STATE_HOME") {
        let p = PathBuf::from(xdg_state);
        if p.is_absolute() && p != Path::new("/") {
            push_unique(p.join("orca").join("session-staging"));
        }
    }
    if let Ok(home) = resolve_effective_home(None) {
        push_unique(
            home.join(".local")
                .join("state")
                .join("orca")
                .join("session-staging"),
        );
    }
    #[cfg(unix)]
    push_unique(std::env::temp_dir().join(format!("orca-session-staging-{}", current_euid())));
    #[cfg(not(unix))]
    push_unique(std::env::temp_dir().join("orca-session-staging"));

    for base in bases {
        cleanup_stale_session_staging_in(&base);
    }
}

pub(super) fn cleanup_stale_session_staging_in(base: &Path) -> usize {
    if !base.is_absolute() {
        warn!(
            path = %base.display(),
            "skipping stale session staging cleanup on non-absolute path"
        );
        return 0;
    }
    let mut comps: Vec<&str> = Vec::new();
    for comp in base.components() {
        match comp {
            Component::RootDir => {}
            Component::Normal(s) => {
                let Some(s_str) = s.to_str() else {
                    return 0;
                };
                comps.push(s_str);
            }
            _ => {
                warn!(
                    path = %base.display(),
                    "skipping stale session staging cleanup on path with unsafe component"
                );
                return 0;
            }
        }
    }
    let Some(verified_base) = existing_non_symlink_dir_chain(Path::new("/"), &comps) else {
        return 0;
    };
    let Ok(meta) = fs::symlink_metadata(&verified_base) else {
        return 0;
    };
    if meta.file_type().is_symlink() || !meta.is_dir() {
        warn!(
            path = %verified_base.display(),
            "skipping stale session staging cleanup on symlink or non-directory"
        );
        return 0;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.uid() != current_euid() {
            warn!(
                path = %verified_base.display(),
                "skipping stale session staging cleanup on directory not owned by current user"
            );
            return 0;
        }
    }

    let Ok(entries) = fs::read_dir(&verified_base) else {
        return 0;
    };
    let mut swept = 0usize;
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let path = entry.path();
        let Ok(emeta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if emeta.file_type().is_symlink() || !emeta.is_dir() {
            if fs::remove_file(&path).is_ok() {
                swept += 1;
            }
        } else {
            remove_staging_dir_safely(&path);
            if fs::symlink_metadata(&path).is_err() {
                swept += 1;
            }
        }
    }
    if swept > 0 {
        info!(
            dir = %verified_base.display(),
            swept,
            "swept stale session staging directories on startup"
        );
    }
    swept
}

fn sanitize_job_id_for_staging(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(48)
        .collect();
    let trimmed = cleaned.trim_start_matches(['.', '-']);
    if trimmed.is_empty() {
        "job".to_string()
    } else {
        trimmed.to_string()
    }
}

fn create_private_staging_root(
    host_home: &Path,
    use_xdg_state_env: bool,
    dir_name: &str,
) -> Result<PathBuf, HarnessError> {
    let mut candidate_bases: Vec<(PathBuf, Vec<&str>)> = Vec::new();
    if use_xdg_state_env {
        if let Some(xdg_state) = std::env::var_os("XDG_STATE_HOME") {
            let p = PathBuf::from(xdg_state);
            if p.is_absolute() && p != Path::new("/") {
                candidate_bases.push((p, vec!["orca", "session-staging"]));
            }
        }
    }
    candidate_bases.push((
        host_home.to_path_buf(),
        vec![".local", "state", "orca", "session-staging"],
    ));
    let tmp_base = std::env::temp_dir();
    #[cfg(unix)]
    let uid_tmp_name = format!("orca-session-staging-{}", current_euid());
    #[cfg(unix)]
    candidate_bases.push((tmp_base, vec![uid_tmp_name.as_str()]));
    #[cfg(not(unix))]
    candidate_bases.push((tmp_base, vec!["orca-session-staging"]));

    let mut last_err: Option<HarnessError> = None;
    for (anchor, rel_parts) in candidate_bases {
        if fs::metadata(&anchor).is_err() {
            if let Err(e) = fs::create_dir_all(&anchor) {
                last_err = Some(HarnessError::Io(e));
                continue;
            }
        }
        let base_dir = match ensure_non_symlink_dir_chain(&anchor, &rel_parts) {
            Ok(d) => d,
            Err(e) => {
                last_err = Some(e);
                continue;
            }
        };
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if let Ok(m) = fs::symlink_metadata(&base_dir) {
                if m.uid() != current_euid() {
                    last_err = Some(HarnessError::InvalidInput(format!(
                        "session staging base '{}' is not owned by current user",
                        base_dir.display()
                    )));
                    continue;
                }
            }
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&base_dir, fs::Permissions::from_mode(0o700));
        }

        let root = base_dir.join(dir_name);
        match create_private_dir(&root) {
            Ok(()) => return Ok(root),
            Err(e) => {
                last_err = Some(HarnessError::Io(e));
            }
        }
    }

    Err(last_err.unwrap_or_else(|| {
        HarnessError::Io(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "unable to create private session staging directory",
        ))
    }))
}

pub(super) fn open_regular_file_nofollow(path: &Path) -> io::Result<fs::File> {
    let sym_meta = fs::symlink_metadata(path)?;
    let sym_ft = sym_meta.file_type();
    if sym_ft.is_symlink() || !sym_ft.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "refusing to read symlink or non-regular file '{}'",
                path.display()
            ),
        ));
    }
    fs_safe::open_file_nofollow(path)
}

fn open_create_new_file_private(path: &Path) -> io::Result<fs::File> {
    fs_safe::create_new_file_0600_nofollow(path)
}

pub(super) fn create_private_dir(path: &Path) -> io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path)
}

fn copy_file_stream_bounded(
    src_file: &mut fs::File,
    dst_file: &mut fs::File,
    max_bytes: u64,
) -> io::Result<u64> {
    let mut limited = src_file.take(max_bytes.saturating_add(1));
    let mut buf = [0u8; 8192];
    let mut total: u64 = 0;
    loop {
        let n = limited.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > max_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("file exceeded remaining {max_bytes} byte staging limit"),
            ));
        }
        dst_file.write_all(&buf[..n])?;
    }
    dst_file.flush()?;
    Ok(total)
}

fn copy_file_bounded_create_new(
    src: &Path,
    dst: &Path,
    remaining_bytes: &mut u64,
) -> Result<u64, HarnessError> {
    let mut src_file = open_regular_file_nofollow(src)?;
    let fd_meta = src_file.metadata()?;
    if fd_meta.len() > *remaining_bytes {
        return Err(HarnessError::InvalidInput(format!(
            "session file '{}' ({} bytes) exceeds remaining {} byte copy limit",
            src.display(),
            fd_meta.len(),
            *remaining_bytes
        )));
    }
    let mut dst_file = open_create_new_file_private(dst).map_err(|e| {
        if e.kind() == io::ErrorKind::AlreadyExists {
            HarnessError::InvalidInput(format!(
                "refusing to overwrite existing host session file '{}'",
                dst.display()
            ))
        } else {
            HarnessError::Io(e)
        }
    })?;
    let max_bytes = *remaining_bytes;
    let res = copy_file_stream_bounded(&mut src_file, &mut dst_file, max_bytes);
    drop(dst_file);
    match res {
        Ok(written) => {
            *remaining_bytes -= written;
            Ok(written)
        }
        Err(err) => {
            let _ = fs::remove_file(dst);
            Err(HarnessError::InvalidInput(format!(
                "failed copying session file '{}': {err}",
                src.display()
            )))
        }
    }
}

fn copy_file_bounded_atomic_overwrite(
    src: &Path,
    dst: &Path,
    remaining_bytes: &mut u64,
) -> Result<u64, HarnessError> {
    let mut src_file = open_regular_file_nofollow(src)?;
    let fd_meta = src_file.metadata()?;
    if fd_meta.len() > *remaining_bytes {
        return Err(HarnessError::InvalidInput(format!(
            "session file '{}' ({} bytes) exceeds remaining {} byte copy limit",
            src.display(),
            fd_meta.len(),
            *remaining_bytes
        )));
    }

    match fs::symlink_metadata(dst) {
        Ok(m) => {
            if m.file_type().is_symlink() || !m.file_type().is_file() {
                return Err(HarnessError::InvalidInput(format!(
                    "refusing to overwrite host symlink or non-regular file '{}'",
                    dst.display()
                )));
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(HarnessError::Io(e)),
    }

    let Some(parent) = dst.parent() else {
        return Err(HarnessError::InvalidInput(format!(
            "destination session file '{}' has no parent directory",
            dst.display()
        )));
    };
    let tmp_path = parent.join(format!(".orca-stage-{}.tmp", uuid::Uuid::new_v4()));
    let mut tmp_file = open_create_new_file_private(&tmp_path)?;
    let max_bytes = *remaining_bytes;
    let res = copy_file_stream_bounded(&mut src_file, &mut tmp_file, max_bytes);
    drop(tmp_file);
    let written = match res {
        Ok(n) => n,
        Err(err) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(HarnessError::InvalidInput(format!(
                "failed copying session file '{}': {err}",
                src.display()
            )));
        }
    };

    // Re-check destination is not a symlink right before atomic rename.
    match fs::symlink_metadata(dst) {
        Ok(m) if m.file_type().is_symlink() || !m.file_type().is_file() => {
            let _ = fs::remove_file(&tmp_path);
            return Err(HarnessError::InvalidInput(format!(
                "refusing to overwrite host symlink or non-regular file '{}'",
                dst.display()
            )));
        }
        Err(e) if e.kind() != io::ErrorKind::NotFound => {
            let _ = fs::remove_file(&tmp_path);
            return Err(HarnessError::Io(e));
        }
        _ => {}
    }

    if let Err(err) = fs::rename(&tmp_path, dst) {
        let _ = fs::remove_file(&tmp_path);
        return Err(HarnessError::Io(err));
    }

    *remaining_bytes -= written;
    Ok(written)
}

struct CopyTreeBudget<'a> {
    max_depth: usize,
    remaining_files: &'a mut usize,
    remaining_bytes: &'a mut u64,
    allow_overwrite: bool,
    stats: &'a mut SessionCommitStats,
}

fn copy_tree_bounded(
    src_dir: &Path,
    dst_dir: &Path,
    depth: usize,
    budget: &mut CopyTreeBudget<'_>,
) -> Result<(), HarnessError> {
    let entries = fs::read_dir(src_dir)?;
    for entry_res in entries {
        let entry = entry_res?;
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            budget.stats.skipped_entries += 1;
            continue;
        };
        if !is_safe_subtree_entry_name(name) {
            budget.stats.skipped_entries += 1;
            continue;
        }
        let src_path = entry.path();
        let meta = match fs::symlink_metadata(&src_path) {
            Ok(m) => m,
            Err(_) => {
                budget.stats.skipped_entries += 1;
                continue;
            }
        };
        let ft = meta.file_type();
        if ft.is_symlink() {
            warn!(
                path = %src_path.display(),
                "skipping symlink inside session staging tree"
            );
            budget.stats.skipped_entries += 1;
            continue;
        }
        if ft.is_dir() {
            if depth >= budget.max_depth {
                return Err(HarnessError::InvalidInput(format!(
                    "session directory tree exceeded max depth {}",
                    budget.max_depth
                )));
            }
            let next_dst = dst_dir.join(name);
            if budget.allow_overwrite {
                ensure_existing_or_create_non_symlink_dir(&next_dst)?;
            } else {
                create_private_dir(&next_dst).map_err(|e| {
                    if e.kind() == io::ErrorKind::AlreadyExists {
                        HarnessError::InvalidInput(format!(
                            "refusing to overwrite existing host session directory '{}'",
                            next_dst.display()
                        ))
                    } else {
                        HarnessError::Io(e)
                    }
                })?;
            }
            copy_tree_bounded(&src_path, &next_dst, depth + 1, budget)?;
        } else if ft.is_file() {
            if *budget.remaining_files == 0 {
                return Err(HarnessError::InvalidInput(format!(
                    "session copy exceeded {MAX_SESSION_COPY_FILES} file limit"
                )));
            }
            let dst_file = dst_dir.join(name);
            let n = if budget.allow_overwrite {
                copy_file_bounded_atomic_overwrite(&src_path, &dst_file, budget.remaining_bytes)?
            } else {
                copy_file_bounded_create_new(&src_path, &dst_file, budget.remaining_bytes)?
            };
            *budget.remaining_files -= 1;
            budget.stats.files_copied += 1;
            budget.stats.bytes_copied += n;
        } else {
            warn!(
                path = %src_path.display(),
                "skipping non-regular entry (FIFO/socket/device) inside session staging tree"
            );
            budget.stats.skipped_entries += 1;
        }
    }
    Ok(())
}

fn prevalidate_tree_bounded(
    src_dir: &Path,
    depth: usize,
    max_depth: usize,
    remaining_files: &mut usize,
    remaining_bytes: &mut u64,
) -> Result<(), HarnessError> {
    let entries = fs::read_dir(src_dir)?;
    for entry_res in entries {
        let entry = entry_res?;
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        if !is_safe_subtree_entry_name(name) {
            continue;
        }
        let src_path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&src_path) else {
            continue;
        };
        let ft = meta.file_type();
        if ft.is_symlink() {
            continue;
        }
        if ft.is_dir() {
            if depth >= max_depth {
                return Err(HarnessError::InvalidInput(format!(
                    "session directory tree exceeded max depth {max_depth}"
                )));
            }
            prevalidate_tree_bounded(
                &src_path,
                depth + 1,
                max_depth,
                remaining_files,
                remaining_bytes,
            )?;
        } else if ft.is_file() {
            if *remaining_files == 0 {
                return Err(HarnessError::InvalidInput(format!(
                    "session copy exceeded {MAX_SESSION_COPY_FILES} file limit"
                )));
            }
            let src_file = open_regular_file_nofollow(&src_path)?;
            let len = src_file.metadata()?.len();
            if len > *remaining_bytes {
                return Err(HarnessError::InvalidInput(format!(
                    "session file '{}' ({len} bytes) exceeds remaining {} byte copy limit",
                    src_path.display(),
                    *remaining_bytes
                )));
            }
            *remaining_files -= 1;
            *remaining_bytes -= len;
        }
    }
    Ok(())
}

fn existing_non_symlink_dir_chain(root: &Path, components: &[&str]) -> Option<PathBuf> {
    let mut cur = root.to_path_buf();
    for comp in components {
        cur.push(comp);
        let meta = fs::symlink_metadata(&cur).ok()?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            warn!(
                path = %cur.display(),
                "refusing to traverse host symlink or non-directory"
            );
            return None;
        }
    }
    Some(cur)
}

/// Walks `components` under `root` via `symlink_metadata`, returning:
/// - `Ok(Some(path))` if every component exists as a real non-symlink directory,
/// - `Ok(None)` if any component is `NotFound` (all preceding components verified non-symlink),
/// - `Err(...)` if any existing component is a symlink, non-directory, or fails `symlink_metadata`.
fn checked_existing_non_symlink_dir_chain(
    root: &Path,
    components: &[&str],
) -> Result<Option<PathBuf>, HarnessError> {
    let mut cur = root.to_path_buf();
    for comp in components {
        cur.push(comp);
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    return Err(HarnessError::InvalidInput(format!(
                        "refusing to traverse symlink or non-directory '{}'",
                        cur.display()
                    )));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(HarnessError::Io(e)),
        }
    }
    Ok(Some(cur))
}

/// Validates that `root` is a directory and every already-existing component in `components` is a
/// real non-symlink directory, without creating any missing directories on host.
fn verify_existing_host_dir_chain_non_symlink(
    root: &Path,
    components: &[&str],
) -> Result<PathBuf, HarnessError> {
    let root_meta = fs::metadata(root).map_err(|e| {
        HarnessError::InvalidInput(format!(
            "session directory root '{}' is unavailable: {e}",
            root.display()
        ))
    })?;
    if !root_meta.is_dir() {
        return Err(HarnessError::InvalidInput(format!(
            "session directory root '{}' is not a directory",
            root.display()
        )));
    }
    let mut cur = root.to_path_buf();
    let mut missing = false;
    for comp in components {
        if comp.is_empty()
            || *comp == "."
            || *comp == ".."
            || comp.contains('/')
            || comp.contains('\\')
        {
            return Err(HarnessError::InvalidInput(format!(
                "unsafe directory component '{comp}' in session path"
            )));
        }
        cur.push(comp);
        if !missing {
            match fs::symlink_metadata(&cur) {
                Ok(m) => {
                    if m.file_type().is_symlink() || !m.is_dir() {
                        return Err(HarnessError::InvalidInput(format!(
                            "refusing to traverse symlink or non-directory '{}'",
                            cur.display()
                        )));
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    missing = true;
                }
                Err(e) => return Err(HarnessError::Io(e)),
            }
        }
    }
    Ok(cur)
}

fn ensure_existing_or_create_non_symlink_dir(path: &Path) -> Result<(), HarnessError> {
    match fs::symlink_metadata(path) {
        Ok(m) => {
            if m.file_type().is_symlink() || !m.is_dir() {
                return Err(HarnessError::InvalidInput(format!(
                    "refusing to traverse host symlink or non-directory '{}'",
                    path.display()
                )));
            }
            Ok(())
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            create_private_dir(path)?;
            Ok(())
        }
        Err(e) => Err(HarnessError::Io(e)),
    }
}

fn ensure_non_symlink_dir_chain(root: &Path, components: &[&str]) -> Result<PathBuf, HarnessError> {
    let root_meta = fs::metadata(root).map_err(|e| {
        HarnessError::InvalidInput(format!(
            "session directory root '{}' is unavailable: {e}",
            root.display()
        ))
    })?;
    if !root_meta.is_dir() {
        return Err(HarnessError::InvalidInput(format!(
            "session directory root '{}' is not a directory",
            root.display()
        )));
    }
    let mut cur = root.to_path_buf();
    for comp in components {
        if comp.is_empty()
            || *comp == "."
            || *comp == ".."
            || comp.contains('/')
            || comp.contains('\\')
        {
            return Err(HarnessError::InvalidInput(format!(
                "unsafe directory component '{comp}' in session path"
            )));
        }
        cur.push(comp);
        match fs::symlink_metadata(&cur) {
            Ok(m) => {
                if m.file_type().is_symlink() || !m.is_dir() {
                    return Err(HarnessError::InvalidInput(format!(
                        "refusing to traverse symlink or non-directory '{}'",
                        cur.display()
                    )));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                if let Err(create_err) = create_private_dir(&cur) {
                    if create_err.kind() == io::ErrorKind::AlreadyExists {
                        let m = fs::symlink_metadata(&cur)?;
                        if m.file_type().is_symlink() || !m.is_dir() {
                            return Err(HarnessError::InvalidInput(format!(
                                "refusing to traverse symlink or non-directory '{}'",
                                cur.display()
                            )));
                        }
                    } else {
                        return Err(HarnessError::Io(create_err));
                    }
                }
            }
            Err(e) => return Err(HarnessError::Io(e)),
        }
    }
    Ok(cur)
}

fn ensure_staging_rel_dir_chain(root: &Path, rel: &Path) -> Result<PathBuf, HarnessError> {
    let mut comps: Vec<&str> = Vec::new();
    for c in rel.components() {
        match c {
            Component::Normal(s) => {
                let s_str = s.to_str().ok_or_else(|| {
                    HarnessError::InvalidInput("non-UTF-8 session relative component".to_string())
                })?;
                comps.push(s_str);
            }
            _ => {
                return Err(HarnessError::InvalidInput(format!(
                    "unsafe relative session path '{}'",
                    rel.display()
                )));
            }
        }
    }
    ensure_non_symlink_dir_chain(root, &comps)
}

fn is_safe_claude_slug(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 255
        && !name.starts_with('.')
        && !name.eq_ignore_ascii_case("memory")
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains("..")
        && !name.bytes().any(|b| b < 0x20 || b == 0x7f)
}

fn is_safe_subtree_entry_name(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && name.len() <= 255
        && !name.contains('/')
        && !name.contains('\\')
        && !name.bytes().any(|b| b < 0x20 || b == 0x7f)
        && !(name.starts_with(".orca-stage-") && name.ends_with(".tmp"))
}

fn is_safe_codex_date_dir(name: &str) -> bool {
    (1..=4).contains(&name.len()) && name.bytes().all(|b| b.is_ascii_digit())
}

fn is_standard_uuid(s: &str) -> bool {
    if s.len() != 36 {
        return false;
    }
    let bytes = s.as_bytes();
    for &dash in &[8usize, 13, 18, 23] {
        if bytes[dash] != b'-' {
            return false;
        }
    }
    bytes
        .iter()
        .enumerate()
        .all(|(i, &b)| matches!(i, 8 | 13 | 18 | 23) || b.is_ascii_hexdigit())
}

/// Strictly validates a Codex session/thread ID for rollout filename matching, seeding, and
/// commit copy-back:
/// - Must pass [`validate_conversation_id`].
/// - Must be at least 12 characters long (accepts real 36-char UUIDs and test thread IDs while
///   rejecting short generic tokens).
/// - Must NOT be `"rollout"` (case-insensitive).
/// - Must NOT be a pure date/timestamp prefix (digits + `-`/`_`/`T` only, such as `"2026-12-02"`
///   or `"2026-12-02T12-00-00"`): requires standard hyphenated UUID shape OR at least one ASCII
///   alphabetic character other than `T`/`t`.
pub(crate) fn validate_codex_session_id(raw: &str) -> Result<&str, HarnessError> {
    let id = validate_conversation_id(raw)?;
    if id.len() < 12 {
        return Err(HarnessError::InvalidInput(format!(
            "invalid Codex conversation_id length (expected >= 12 chars, got {})",
            id.len()
        )));
    }
    if id.eq_ignore_ascii_case("rollout") {
        return Err(HarnessError::InvalidInput(
            "refusing reserved Codex prefix 'rollout' as conversation_id".to_string(),
        ));
    }
    let has_non_t_alpha = id
        .bytes()
        .any(|b| b.is_ascii_alphabetic() && !matches!(b, b'T' | b't'));
    if !has_non_t_alpha && !is_standard_uuid(id) {
        return Err(HarnessError::InvalidInput(format!(
            "refusing date/timestamp-only Codex conversation_id '{id}'"
        )));
    }
    Ok(id)
}

pub(super) fn codex_filename_matches_id(file_name: &str, conv_id: &str) -> bool {
    if validate_codex_session_id(conv_id).is_err() {
        return false;
    }
    if file_name.is_empty()
        || file_name.len() > 255
        || file_name.starts_with('.')
        || file_name.contains('/')
        || file_name.contains('\\')
        || file_name.contains("..")
        || file_name.bytes().any(|b| b < 0x20 || b == 0x7f)
    {
        return false;
    }
    let Some(stem) = file_name.strip_suffix(".jsonl") else {
        return false;
    };
    stem == conv_id || stem.ends_with(&format!("-{conv_id}"))
}

fn codex_tree_contains_matching_rollout(dir: &Path, depth: usize, conv_id: &str) -> bool {
    if depth >= MAX_CODEX_WALK_DEPTH {
        return false;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        let ft = meta.file_type();
        if ft.is_symlink() {
            continue;
        }
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        if ft.is_dir() {
            if depth + 1 < MAX_CODEX_WALK_DEPTH
                && codex_tree_contains_matching_rollout(&path, depth + 1, conv_id)
            {
                return true;
            }
        } else if ft.is_file() && codex_filename_matches_id(name, conv_id) {
            return true;
        }
    }
    false
}

fn collect_codex_rollout_files(
    dir: &Path,
    rel_prefix: &Path,
    depth: usize,
    conv_id: &str,
    out: &mut Vec<(PathBuf, PathBuf)>,
    skipped: &mut usize,
) {
    if depth >= MAX_CODEX_WALK_DEPTH {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        let ft = meta.file_type();
        if ft.is_symlink() {
            *skipped += 1;
            continue;
        }
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            *skipped += 1;
            continue;
        };
        if ft.is_dir() {
            if depth + 1 >= MAX_CODEX_WALK_DEPTH || !is_safe_codex_date_dir(name) {
                *skipped += 1;
                continue;
            }
            collect_codex_rollout_files(
                &path,
                &rel_prefix.join(name),
                depth + 1,
                conv_id,
                out,
                skipped,
            );
        } else if ft.is_file() {
            if codex_filename_matches_id(name, conv_id) {
                out.push((rel_prefix.join(name), path));
            }
        } else {
            *skipped += 1;
        }
    }
}

fn make_real_dirs_removable(root: &Path) {
    let mut stack: Vec<PathBuf> = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(meta) = fs::symlink_metadata(&dir) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_dir() {
            continue;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if meta.permissions().mode() & 0o700 != 0o700 {
                let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o700));
            }
        }
        if let Ok(entries) = fs::read_dir(&dir) {
            for entry_res in entries.flatten() {
                let p = entry_res.path();
                if fs::symlink_metadata(&p).is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir())
                {
                    stack.push(p);
                }
            }
        }
    }
}

fn remove_staging_dir_safely(root: &Path) {
    if let Err(err) = fs::remove_dir_all(root) {
        if err.kind() == io::ErrorKind::NotFound {
            return;
        }
        if err.kind() == io::ErrorKind::PermissionDenied {
            make_real_dirs_removable(root);
            if let Err(retry_err) = fs::remove_dir_all(root) {
                if retry_err.kind() != io::ErrorKind::NotFound {
                    warn!(
                        path = %root.display(),
                        error = %retry_err,
                        "failed to remove session staging directory"
                    );
                }
            }
        } else {
            warn!(
                path = %root.display(),
                error = %err,
                "failed to remove session staging directory"
            );
        }
    }
}
