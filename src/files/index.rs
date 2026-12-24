//! SQLite `file_index.db` schema, allowlist-first classification, `.orcaignore` / `CACHEDIR.TAG` /
//! repo-boundary directory walker, startup reconciliation, and `bwrap`-sandboxed `pdftotext`
//! snippet extraction.

use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::{ErrorKind, Read};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command as StdCommand, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use rusqlite::{params, Connection, OptionalExtension};

use crate::fs_safe::{self, find_in_path, is_executable_file, probe_bwrap_available};

use super::{
    canonical_home_dir, format_display_path, kill_process_group, normalize_ext, now_unix_secs,
    path_ext_lowercase, sanitize_text_output, tokenize_stem, truncate_chars, AggregateSnapshot,
    FileError, FileIndex, FileIndexStats, FileIndexStatus, FileKind, ScanStateGuard,
    DEFAULT_MAX_PDF_BYTES,
};

/// Maximum rows written inside a single SQLite scan transaction.
const SCAN_TX_CHUNK_SIZE: usize = 500;

/// Fan-out threshold of non-artifact entries triggering SDK/repo boundary stop.
const NON_ARTIFACT_FANOUT_BOUNDARY: usize = 500;

/// Maximum bytes read from plaintext documents for FTS snippet indexing (`16 KiB`).
const MAX_PLAINTEXT_SNIPPET_BYTES: usize = 16 * 1024;

/// Maximum raw stdout bytes captured from sandboxed `pdftotext` (`32 KiB`).
const MAX_PDF_STDOUT_BYTES: usize = 32 * 1024;

/// Maximum Unicode scalar characters persisted in `file_snippets.snippet`.
const MAX_STORED_SNIPPET_CHARS: usize = 8000;

/// Hard wall-clock timeout for sandboxed `pdftotext`.
const PDFTOTEXT_TIMEOUT: Duration = Duration::from_secs(2);

/// `512 MiB` virtual memory cap (`RLIMIT_AS`) for sandboxed `pdftotext`.
#[cfg(target_os = "linux")]
const PDFTOTEXT_RLIMIT_AS_BYTES: u64 = 512 * 1024 * 1024;

/// Linux `statfs` filesystem magic numbers to skip cleanly.
#[cfg(target_os = "linux")]
const FUSE_SUPER_MAGIC: u32 = 0x6573_5546;
#[cfg(target_os = "linux")]
const NFS_SUPER_MAGIC: u32 = 0x6969;
#[cfg(target_os = "linux")]
const CIFS_MAGIC_NUMBER: u32 = 0xFF53_4D42;
#[cfg(target_os = "linux")]
const SMB2_MAGIC_NUMBER: u32 = 0xFE53_4D42;
#[cfg(target_os = "linux")]
const SMB_SUPER_MAGIC: u32 = 0x517B;
#[cfg(target_os = "linux")]
const V9FS_MAGIC: u32 = 0x0102_1997;

/// Extensions allowed for each indexed [`FileKind`].
const DOCUMENT_EXTS: &[&str] = &[
    "pdf", "docx", "doc", "odt", "rtf", "xlsx", "xls", "ods", "csv", "pptx", "ppt", "odp", "epub",
    "md", "markdown", "txt",
];
const VIDEO_EXTS: &[&str] = &["mp4", "mkv", "mov", "webm", "avi", "m4v"];
const AUDIO_EXTS: &[&str] = &["mp3", "flac", "wav", "ogg", "m4a", "opus"];
const IMAGE_EXTS: &[&str] = &["png", "jpg", "jpeg", "webp", "heic", "gif", "svg"];
const ARCHIVE_EXTS: &[&str] = &["zip", "gz", "tgz", "zst", "xz", "7z", "iso"];

/// Temporary in-progress download/editor suffixes ignored by indexing and `inotify`.
const TEMP_FILE_SUFFIXES: &[&str] = &[".crdownload", ".part", ".tmp", ".swp", ".swx", "~"];

/// Forbidden top-level system directories that can never be indexed or opened.
const FORBIDDEN_SYSTEM_PREFIXES: &[&str] = &[
    "/etc", "/proc", "/sys", "/dev", "/usr", "/bin", "/sbin", "/lib", "/lib64", "/boot", "/root",
    "/var", "/run", "/opt", "/srv",
];

// ============================================================================
// Classification, Boundary Detection, Denylist & Mount Guard
// ============================================================================

/// Classifies a regular file's extension using the strict human-artifact allowlist.
pub fn classify_extension(ext: &str) -> Option<FileKind> {
    let lower = normalize_ext(ext);
    if lower.is_empty() {
        return None;
    }
    let s = lower.as_str();
    if DOCUMENT_EXTS.contains(&s) {
        Some(FileKind::Document)
    } else if VIDEO_EXTS.contains(&s) {
        Some(FileKind::Video)
    } else if AUDIO_EXTS.contains(&s) {
        Some(FileKind::Audio)
    } else if IMAGE_EXTS.contains(&s) {
        Some(FileKind::Image)
    } else if ARCHIVE_EXTS.contains(&s) {
        Some(FileKind::Archive)
    } else {
        None
    }
}

/// Returns `true` for hidden dotfiles/dotdirs or filenames matching the hard sensitive denylist.
pub fn is_hidden_or_sensitive_name(name: &str) -> bool {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed.starts_with('.') {
        return true;
    }
    is_sensitive_filename(trimmed)
}

/// Hard case-insensitive denylist for credential/secret/key filenames.
pub fn is_sensitive_filename(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return true;
    }
    if lower.starts_with(".env")
        || lower == "env"
        || lower.ends_with(".env")
        || lower.contains(".env.")
        || lower.contains("secret")
        || lower.contains("token")
        || lower.contains("credential")
        || lower.contains("password")
        || lower.contains("api_key")
        || lower.contains("api key")
        || lower.contains("api-key")
        || lower.contains("apikey")
        || lower.contains("private_key")
        || lower.contains("privkey")
        || lower.contains("kubeconfig")
        || lower == "netrc"
        || lower == ".netrc"
        || lower.ends_with(".netrc")
        || lower == "pgpass"
        || lower == ".pgpass"
        || lower.ends_with(".pgpass")
        || lower.starts_with("id_rsa")
        || lower.starts_with("id_ed25519")
        || lower.starts_with("id_ecdsa")
        || lower.starts_with("id_dsa")
        || lower.starts_with("id_xmss")
        || lower == "shadow"
        || lower == "passwd"
    {
        return true;
    }
    const SENSITIVE_EXTS: &[&str] = &[
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".kdbx",
        ".ppk",
        ".jks",
        ".keystore",
        ".ovpn",
    ];
    SENSITIVE_EXTS.iter().any(|ext| lower.ends_with(ext))
}

/// Returns `true` for transient download or editor swap filenames.
pub fn is_temp_artifact_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    TEMP_FILE_SUFFIXES.iter().any(|sfx| lower.ends_with(sfx))
}

/// Checks via Linux `statfs(2)` whether `path` resides on a FUSE/NFS/CIFS/SMB filesystem.
#[cfg(target_os = "linux")]
pub fn is_network_or_fuse_mount(path: &Path) -> bool {
    let Some(magic) = fs_safe::statfs_filesystem_type(path) else {
        return false;
    };
    matches!(
        magic,
        FUSE_SUPER_MAGIC
            | NFS_SUPER_MAGIC
            | CIFS_MAGIC_NUMBER
            | SMB2_MAGIC_NUMBER
            | SMB_SUPER_MAGIC
            | V9FS_MAGIC
    )
}

#[cfg(not(target_os = "linux"))]
pub fn is_network_or_fuse_mount(_path: &Path) -> bool {
    false
}

fn is_forbidden_system_root_with_home(canon: &Path, canon_home: Option<&Path>) -> bool {
    if canon == Path::new("/") {
        return true;
    }
    // Check `$HOME` containment BEFORE rejecting `/var` so immutable Linux systems with
    // `/home -> /var/home` (e.g. Fedora Silverblue / Atomic) allow subdirectories inside `$HOME`
    // while still rejecting `$HOME` itself, `/var/...` outside `$HOME`, and other system roots.
    if let Some(home) = canon_home {
        if canon == home {
            return true;
        }
        if canon.starts_with(home)
            && home != Path::new("/")
            && home != Path::new("/var")
            && home != Path::new("/var/home")
        {
            let home_in_other_forbidden = FORBIDDEN_SYSTEM_PREFIXES
                .iter()
                .filter(|&&p| p != "/var")
                .any(|&p| {
                    let pp = Path::new(p);
                    home == pp || home.starts_with(pp)
                });
            if !home_in_other_forbidden {
                return false;
            }
        }
    }
    for prefix in FORBIDDEN_SYSTEM_PREFIXES {
        let p = Path::new(prefix);
        if canon == p || canon.starts_with(p) {
            return true;
        }
    }
    let tmp = fs::canonicalize(std::env::temp_dir()).unwrap_or_else(|_| std::env::temp_dir());
    canon == tmp
}

/// Checks whether a configured root path contains `..` traversal or any symlink component
/// (including intermediate ancestors inside `$HOME` or `/tmp`, or any ancestor when outside).
pub(super) fn root_has_symlink_or_parent_traversal(expanded_root: &Path) -> bool {
    if expanded_root
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return true;
    }
    let Ok(lmeta) = fs::symlink_metadata(expanded_root) else {
        return true;
    };
    if lmeta.file_type().is_symlink() || !lmeta.is_dir() {
        return true;
    }

    // Check every ancestor from `$HOME` (or `temp_dir`) downward so host-level OS symlinks like
    // `/home -> /var/home` don't break legitimate `$HOME` subdirs while ANY symlink inside `$HOME`
    // or inside `temp_dir` is unconditionally rejected.
    let mut base_prefix: Option<PathBuf> = None;
    if let Some(raw_home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        let raw_home_pb = PathBuf::from(raw_home);
        if expanded_root.starts_with(&raw_home_pb) {
            base_prefix = Some(raw_home_pb);
        } else if let Some(canon_home) = canonical_home_dir() {
            if expanded_root.starts_with(&canon_home) {
                base_prefix = Some(canon_home);
            }
        }
    }
    if base_prefix.is_none() {
        let raw_tmp = std::env::temp_dir();
        if expanded_root.starts_with(&raw_tmp) {
            base_prefix = Some(raw_tmp);
        } else if let Ok(canon_tmp) = fs::canonicalize(&raw_tmp) {
            if expanded_root.starts_with(&canon_tmp) {
                base_prefix = Some(canon_tmp);
            }
        }
    }

    if let Some(prefix) = base_prefix {
        if let Ok(rel) = expanded_root.strip_prefix(&prefix) {
            let mut cur = prefix;
            for comp in rel.components() {
                if let Component::Normal(seg) = comp {
                    cur.push(seg);
                    match fs::symlink_metadata(&cur) {
                        Ok(m) if !m.file_type().is_symlink() => {}
                        _ => return true,
                    }
                }
            }
            return false;
        }
    }

    let mut cur = PathBuf::new();
    for comp in expanded_root.components() {
        cur.push(comp.as_os_str());
        if let Ok(m) = fs::symlink_metadata(&cur) {
            if m.file_type().is_symlink() {
                return true;
            }
        }
    }
    false
}

/// Returns `true` when `canon_root` is strictly confined to a non-hidden, non-sensitive
/// subdirectory under `$HOME` (rejecting `$HOME` itself, `~/.ssh`, `~/.config/...`, and all
/// system directories). Subdirectories of `std::env::temp_dir()` are ONLY accepted in
/// `#[cfg(test)]` or explicit `open_for_tests` calls.
pub(super) fn is_root_confined_inner(canon_root: &Path, allow_temp_roots: bool) -> bool {
    let home = canonical_home_dir();
    is_root_confined_with_home(canon_root, home.as_deref(), allow_temp_roots)
}

pub(super) fn is_root_confined_with_home(
    canon_root: &Path,
    canon_home: Option<&Path>,
    allow_temp_roots: bool,
) -> bool {
    if is_forbidden_system_root_with_home(canon_root, canon_home) {
        return false;
    }
    if let Some(home) = canon_home {
        if canon_root == home {
            return false;
        }
        if canon_root.starts_with(home) {
            return !has_hidden_or_sensitive_relative(canon_root, home);
        }
    }
    if allow_temp_roots {
        let tmp = fs::canonicalize(std::env::temp_dir()).unwrap_or_else(|_| std::env::temp_dir());
        if canon_root.starts_with(&tmp) && canon_root != tmp {
            return !has_hidden_or_sensitive_relative(canon_root, &tmp);
        }
    }
    false
}

/// Checks if a root directory is a `Work` project container root (where direct children are
/// treated as project landmarks without descending into repo internals).
pub(super) fn is_work_root(root: &Path) -> bool {
    root.file_name()
        .and_then(OsStr::to_str)
        .is_some_and(|n| n == "Work")
}

/// Checks whether document text snippet extraction is allowed for files under `root`.
///
/// For roots under `$HOME`, ONLY `~/Documents` and `~/Downloads` are eligible.
/// For test roots outside `$HOME`, any root named `Documents`/`Downloads` is eligible, as is an
/// explicit standalone test root not named `Desktop`/`Videos`/`Music`/`Pictures`/`Work`.
fn root_allows_text_extraction(root: &Path, all_roots: &[PathBuf]) -> bool {
    if let Some(home) = canonical_home_dir() {
        if root.starts_with(&home) {
            let docs = home.join("Documents");
            let downs = home.join("Downloads");
            return root.starts_with(&docs) || root.starts_with(&downs);
        }
    }
    let name = root.file_name().and_then(OsStr::to_str).unwrap_or("");
    if name == "Documents" || name == "Downloads" {
        return true;
    }
    let has_named_doc_root = all_roots.iter().any(|r| {
        matches!(
            r.file_name().and_then(OsStr::to_str),
            Some("Documents" | "Downloads")
        )
    });
    if has_named_doc_root {
        return false;
    }
    !matches!(name, "Desktop" | "Videos" | "Music" | "Pictures" | "Work")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DirInspection {
    /// Directory contains `.orcaignore` or `CACHEDIR.TAG` — skip directory and all descendants.
    IgnoreCompletely,
    /// Directory is an SDK/repo/bundle boundary — record 1 `Folder` landmark + at most direct
    /// `README.md` / `.pdf`, stop descending, attach zero watches inside.
    LandmarkBoundary,
    /// Regular browsable user directory — descend and watch.
    Traverse,
}

pub(super) struct DirChild {
    pub(super) path: PathBuf,
    pub(super) name: String,
    pub(super) is_dir: bool,
    pub(super) is_file: bool,
}

/// Inspects a directory's immediate entries without following symlinks and decides whether it is
/// ignored (`.orcaignore`/`CACHEDIR.TAG`), a repo/SDK boundary, or a normal browsable folder.
pub(super) fn inspect_directory(
    dir: &Path,
    depth_in_root: usize,
    work_root: bool,
    non_utf8_counter: &AtomicU64,
) -> (DirInspection, Vec<DirChild>) {
    let Ok(read_dir) = fs::read_dir(dir) else {
        return (DirInspection::IgnoreCompletely, Vec::new());
    };

    let mut has_bin_dir = false;
    let mut has_lib_share_platform_dir = false;
    let mut has_repo_marker = false;
    let mut non_artifact_count: usize = 0;
    let mut children: Vec<DirChild> = Vec::new();

    for entry_res in read_dir {
        let Ok(entry) = entry_res else {
            continue;
        };
        let os_name = entry.file_name();
        let Some(name_str) = os_name.to_str() else {
            non_utf8_counter.fetch_add(1, Ordering::Relaxed);
            continue;
        };

        if name_str == ".orcaignore" || name_str == "CACHEDIR.TAG" {
            return (DirInspection::IgnoreCompletely, Vec::new());
        }

        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let is_dir = ft.is_dir();
        let is_file = ft.is_file();

        if depth_in_root > 0 {
            if name_str == ".git"
                || name_str == "node_modules"
                || name_str == "pyvenv.cfg"
                || name_str == "Cargo.toml"
                || name_str == "package.json"
                || name_str == "pyproject.toml"
                || name_str == "go.mod"
                || name_str == "CMakeLists.txt"
            {
                has_repo_marker = true;
            }
            if is_dir {
                if name_str == "bin" {
                    has_bin_dir = true;
                } else if matches!(name_str, "lib" | "share" | "platform") {
                    has_lib_share_platform_dir = true;
                }
            }
        }

        if name_str.starts_with('.') {
            continue;
        }

        if is_file {
            let ext = path_ext_lowercase(&entry.path());
            if classify_extension(&ext).is_none() {
                non_artifact_count += 1;
            }
        }

        if is_sensitive_filename(name_str) {
            continue;
        }

        children.push(DirChild {
            path: entry.path(),
            name: name_str.to_string(),
            is_dir,
            is_file,
        });
    }

    if depth_in_root > 0
        && ((work_root && depth_in_root == 1)
            || has_repo_marker
            || (has_bin_dir && has_lib_share_platform_dir)
            || non_artifact_count > NON_ARTIFACT_FANOUT_BOUNDARY)
    {
        return (DirInspection::LandmarkBoundary, children);
    }

    (DirInspection::Traverse, children)
}

fn is_landmark_top_doc(name: &str) -> bool {
    if is_hidden_or_sensitive_name(name) || is_temp_artifact_name(name) {
        return false;
    }
    name.eq_ignore_ascii_case("README.md") || name.to_ascii_lowercase().ends_with(".pdf")
}

// ============================================================================
// SQLite Schema, Storage, Indexing & Reconciliation
// ============================================================================

pub(super) const FILE_INDEX_SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    dir TEXT NOT NULL,
    name TEXT NOT NULL,
    stem_tokens TEXT NOT NULL,
    ext TEXT NOT NULL,
    kind TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    dev INTEGER NOT NULL,
    ino INTEGER NOT NULL,
    is_dir INTEGER NOT NULL,
    indexed_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_files_dev_ino ON files(dev, ino);
CREATE INDEX IF NOT EXISTS idx_files_dir ON files(dir);
CREATE INDEX IF NOT EXISTS idx_files_kind ON files(kind);

CREATE VIRTUAL TABLE IF NOT EXISTS files_fts USING fts5(
    path UNINDEXED,
    name,
    stem_tokens,
    dir,
    kind,
    tokenize = 'unicode61'
);

CREATE TABLE IF NOT EXISTS file_snippets (
    path TEXT PRIMARY KEY REFERENCES files(path) ON DELETE CASCADE,
    mtime_ns INTEGER NOT NULL,
    size_bytes INTEGER NOT NULL,
    snippet TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS file_snippets_fts USING fts5(
    path UNINDEXED,
    snippet,
    tokenize = 'unicode61'
);

CREATE TRIGGER IF NOT EXISTS trg_files_after_delete
AFTER DELETE ON files
BEGIN
    DELETE FROM files_fts WHERE rowid = OLD.rowid;
END;

CREATE TRIGGER IF NOT EXISTS trg_file_snippets_after_delete
AFTER DELETE ON file_snippets
BEGIN
    DELETE FROM file_snippets_fts WHERE rowid = OLD.rowid;
END;

CREATE TABLE IF NOT EXISTS file_embeddings (
    path         TEXT PRIMARY KEY REFERENCES files(path) ON DELETE CASCADE,
    model_ver    TEXT NOT NULL,
    dims         INTEGER NOT NULL,
    vec_f16      BLOB NOT NULL,
    content_hash TEXT NOT NULL,
    updated_at   INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_file_embeddings_model_ver ON file_embeddings(model_ver);

CREATE TABLE IF NOT EXISTS directories (
    path TEXT PRIMARY KEY,
    mtime_ns INTEGER NOT NULL,
    degraded INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS index_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"#;

pub(super) const FILE_INDEX_SCHEMA_VERSION: i64 = 2;

pub(super) fn configure_sqlite_connection(conn: &Connection) -> Result<(), FileError> {
    conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;
         PRAGMA foreign_keys = ON;
         PRAGMA secure_delete = ON;
         PRAGMA busy_timeout = 2000;
         PRAGMA wal_autocheckpoint = 1000;",
    )?;
    Ok(())
}

/// Idempotently upgrades existing `file_index.db` schemas (`user_version < 2`) so both
/// `files_fts` and `file_snippets_fts` are keyed by parent table `rowid` (`O(log N)` deletes
/// instead of `O(N)` full-table scans on `path UNINDEXED`), enables FTS5 internal `secure-delete`,
/// and stamps `PRAGMA user_version = 2`.
pub(super) fn migrate_file_index_schema(conn: &mut Connection) -> Result<(), FileError> {
    let ver: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
    if ver < FILE_INDEX_SCHEMA_VERSION {
        let tx = conn.transaction()?;
        tx.execute_batch(
            "DROP TRIGGER IF EXISTS trg_files_after_delete;
             DROP TRIGGER IF EXISTS trg_file_snippets_after_delete;
             CREATE TRIGGER trg_files_after_delete
             AFTER DELETE ON files
             BEGIN
                 DELETE FROM files_fts WHERE rowid = OLD.rowid;
             END;
             CREATE TRIGGER trg_file_snippets_after_delete
             AFTER DELETE ON file_snippets
             BEGIN
                 DELETE FROM file_snippets_fts WHERE rowid = OLD.rowid;
             END;
             DELETE FROM files_fts;
             INSERT INTO files_fts(rowid, path, name, stem_tokens, dir, kind)
             SELECT rowid, path, name, stem_tokens, dir, kind FROM files;
             DELETE FROM file_snippets_fts;
             INSERT INTO file_snippets_fts(rowid, path, snippet)
             SELECT rowid, path, snippet FROM file_snippets;",
        )?;
        tx.commit()?;
        conn.execute_batch(&format!(
            "INSERT INTO files_fts(files_fts, rank) VALUES('secure-delete', 1);
             INSERT INTO file_snippets_fts(file_snippets_fts, rank) VALUES('secure-delete', 1);
             PRAGMA user_version = {FILE_INDEX_SCHEMA_VERSION};"
        ))?;
    }
    Ok(())
}

pub(super) fn set_db_permissions_0600(db_path: &Path) {
    let _ = fs::set_permissions(db_path, fs::Permissions::from_mode(0o600));
    for suffix in ["-wal", "-shm"] {
        let sidecar = PathBuf::from(format!("{}{suffix}", db_path.display()));
        if sidecar.exists() {
            let _ = fs::set_permissions(&sidecar, fs::Permissions::from_mode(0o600));
        }
    }
}

pub(super) fn metadata_mtime_ns(meta: &fs::Metadata) -> i64 {
    meta.mtime()
        .saturating_mul(1_000_000_000)
        .saturating_add(meta.mtime_nsec())
}

struct SubtreeWalkAcc<'a> {
    visited_real_dirs: &'a mut HashSet<PathBuf>,
    pruned_prefixes: &'a mut Vec<PathBuf>,
    rows: &'a mut Vec<IndexRow>,
    dirs: &'a mut Vec<DirRecord>,
}

struct ScanBatch<'a> {
    rows: &'a [IndexRow],
    snippets: &'a HashMap<String, String>,
    dirs: &'a [DirRecord],
    seen_paths: &'a HashSet<String>,
    seen_dirs: &'a HashSet<String>,
    indexed_at: i64,
}

#[derive(Debug, Clone)]
struct IndexRow {
    path: String,
    dir: String,
    name: String,
    stem_tokens: String,
    ext: String,
    kind: FileKind,
    size_bytes: u64,
    mtime_ns: i64,
    dev: u64,
    ino: u64,
    is_dir: bool,
    extract_text: bool,
}

#[derive(Debug, Clone)]
struct DirRecord {
    path: String,
    mtime_ns: i64,
}

pub(super) fn query_aggregate_snapshot(
    conn: &Connection,
    db_path: &Path,
    allowed_roots: &[PathBuf],
) -> Result<AggregateSnapshot, FileError> {
    let total_files: i64 =
        conn.query_row("SELECT COUNT(*) FROM files WHERE is_dir = 0", [], |r| {
            r.get(0)
        })?;
    let total_folders: i64 =
        conn.query_row("SELECT COUNT(*) FROM files WHERE is_dir = 1", [], |r| {
            r.get(0)
        })?;
    let total_snippets: i64 =
        conn.query_row("SELECT COUNT(*) FROM file_snippets", [], |r| r.get(0))?;
    let embedded_files: i64 =
        conn.query_row("SELECT COUNT(*) FROM file_embeddings", [], |r| r.get(0))?;
    let degraded_dirs: i64 = conn.query_row(
        "SELECT COUNT(*) FROM directories WHERE degraded != 0",
        [],
        |r| r.get(0),
    )?;
    let last_scan_unix: Option<i64> = conn
        .query_row(
            "SELECT value FROM index_meta WHERE key = 'last_scan_unix'",
            [],
            |r| r.get::<_, String>(0),
        )
        .optional()?
        .and_then(|v| v.parse::<i64>().ok());

    let db_size_bytes = fs::metadata(db_path).map(|m| m.len()).unwrap_or(0);

    let mut per_root_counts: Vec<(String, usize)> = Vec::with_capacity(allowed_roots.len());
    let mut root_stmt =
        conn.prepare("SELECT COUNT(*) FROM files WHERE path >= ?1 AND path < ?2")?;
    for root in allowed_roots {
        let root_str = root.to_string_lossy();
        let base = root_str.trim_end_matches('/');
        // ASCII '/' (0x2F) + 1 == '0' (0x30), so this B-tree range scan matches strictly
        // paths inside `base/` with zero SQL LIKE escaping hazards and zero filenames exposed.
        let lo = format!("{base}/");
        let hi = format!("{base}0");
        let count: i64 = root_stmt.query_row(params![lo, hi], |r| r.get(0))?;
        per_root_counts.push((format_display_path(root), count.max(0) as usize));
    }
    per_root_counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    Ok(AggregateSnapshot {
        total_files: total_files.max(0) as usize,
        total_folders: total_folders.max(0) as usize,
        total_snippets: total_snippets.max(0) as usize,
        embedded_files: embedded_files.max(0) as usize,
        degraded_dirs: degraded_dirs.max(0) as usize,
        db_size_bytes,
        last_scan_unix,
        per_root_counts,
    })
}

impl FileIndex {
    /// Performs a full scan across all configured roots using chunked transactions (`<= 500` rows/tx).
    pub fn reindex(&self) -> Result<FileIndexStats, FileError> {
        self.reindex_with_progress(|_| {})
    }

    /// Performs a full scan across all configured roots, invoking `on_progress` at scan start,
    /// after each root completes, and on completion with refreshed aggregate & per-root counts.
    pub fn reindex_with_progress<F>(&self, mut on_progress: F) -> Result<FileIndexStats, FileError>
    where
        F: FnMut(FileIndexStatus),
    {
        let never_cancel = AtomicBool::new(false);
        let _scan_guard = self.scan_lock.lock().map_err(|_| FileError::LockPoisoned)?;
        self.reindex_locked(&never_cancel, &mut on_progress)
    }

    fn purge_all_snippets_if_disabled(&self) -> Result<(), FileError> {
        if self.config.index_document_text {
            return Ok(());
        }
        let mut conn = self.writer.lock().map_err(|_| FileError::LockPoisoned)?;
        let tx = conn.transaction()?;
        let deleted = tx.execute("DELETE FROM file_snippets", [])?;
        tx.execute("DELETE FROM file_snippets_fts", [])?;
        tx.commit()?;
        if deleted > 0 {
            self.db_generation.fetch_add(1, Ordering::Release);
            self.files_dirty_gen.fetch_add(1, Ordering::Release);
        }
        Ok(())
    }

    fn reindex_locked<F>(
        &self,
        cancel: &AtomicBool,
        on_progress: &mut F,
    ) -> Result<FileIndexStats, FileError>
    where
        F: FnMut(FileIndexStatus),
    {
        if cancel.load(Ordering::Relaxed) {
            return Err(FileError::Cancelled);
        }
        self.purge_all_snippets_if_disabled()?;

        let state_guard = ScanStateGuard::begin(&self.progress, self.allowed_roots.len());
        on_progress(self.snapshot_progress_status());

        let scan_started_at = now_unix_secs();
        let mut collected_rows: Vec<IndexRow> = Vec::new();
        let mut collected_dirs: Vec<DirRecord> = Vec::new();
        let mut visited_real_dirs: HashSet<PathBuf> = HashSet::new();
        let mut pruned_prefixes: Vec<PathBuf> = Vec::new();
        let mut snippets: HashMap<String, String> = HashMap::new();
        let existing_snippets = if self.config.index_document_text {
            self.load_existing_snippet_meta()?
        } else {
            HashMap::new()
        };

        for root in &self.allowed_roots {
            if cancel.load(Ordering::Relaxed) {
                return Err(FileError::Cancelled);
            }
            let row_start = collected_rows.len();
            self.walk_root_subtree(
                root,
                root,
                0,
                cancel,
                &mut SubtreeWalkAcc {
                    visited_real_dirs: &mut visited_real_dirs,
                    pruned_prefixes: &mut pruned_prefixes,
                    rows: &mut collected_rows,
                    dirs: &mut collected_dirs,
                },
            );
            if cancel.load(Ordering::Relaxed) {
                return Err(FileError::Cancelled);
            }
            // Extract snippets per root outside write lock so progress reflects real extraction work.
            self.extract_snippets_into(
                &collected_rows[row_start..],
                &existing_snippets,
                cancel,
                &mut snippets,
            );
            if cancel.load(Ordering::Relaxed) {
                return Err(FileError::Cancelled);
            }
            on_progress(self.bump_root_done_snapshot());
        }

        if cancel.load(Ordering::Relaxed) {
            return Err(FileError::Cancelled);
        }

        let seen_paths: HashSet<String> = collected_rows.iter().map(|r| r.path.clone()).collect();
        let seen_dirs: HashSet<String> = collected_dirs.iter().map(|d| d.path.clone()).collect();

        let indexed_at = now_unix_secs();
        self.apply_full_scan(
            &ScanBatch {
                rows: &collected_rows,
                snippets: &snippets,
                dirs: &collected_dirs,
                seen_paths: &seen_paths,
                seen_dirs: &seen_dirs,
                indexed_at,
            },
            scan_started_at,
        )?;
        self.finish_scan_and_notify(state_guard, on_progress)
    }

    /// Fast startup reconciliation using tracked directory `mtime_ns`.
    ///
    /// Falls back to [`Self::reindex`] when no directories have been indexed yet.
    pub fn reconcile_startup(&self) -> Result<FileIndexStats, FileError> {
        let never_cancel = AtomicBool::new(false);
        self.reconcile_startup_cancellable(&never_cancel)
    }

    /// Cancellable variant of [`Self::reconcile_startup`] that checks `cancel` during directory
    /// walks and snippet extraction, returning [`FileError::Cancelled`] cleanly on shutdown.
    pub fn reconcile_startup_cancellable(
        &self,
        cancel: &AtomicBool,
    ) -> Result<FileIndexStats, FileError> {
        self.reconcile_startup_with_progress_cancellable(cancel, |_| {})
    }

    /// Fast startup reconciliation with live per-root progress callbacks (`"scanning"` -> `"ready"`).
    ///
    /// Falls back to [`Self::reindex_with_progress`] when no directories have been indexed yet.
    pub fn reconcile_startup_with_progress<F>(
        &self,
        on_progress: F,
    ) -> Result<FileIndexStats, FileError>
    where
        F: FnMut(FileIndexStatus),
    {
        let never_cancel = AtomicBool::new(false);
        self.reconcile_startup_with_progress_cancellable(&never_cancel, on_progress)
    }

    /// Cancellable variant of [`Self::reconcile_startup_with_progress`] for graceful daemon
    /// shutdown during cold or warm startup reconciliation.
    pub fn reconcile_startup_with_progress_cancellable<F>(
        &self,
        cancel: &AtomicBool,
        mut on_progress: F,
    ) -> Result<FileIndexStats, FileError>
    where
        F: FnMut(FileIndexStatus),
    {
        if cancel.load(Ordering::Relaxed) {
            return Err(FileError::Cancelled);
        }
        let _scan_guard = self.scan_lock.lock().map_err(|_| FileError::LockPoisoned)?;
        if cancel.load(Ordering::Relaxed) {
            return Err(FileError::Cancelled);
        }
        self.purge_all_snippets_if_disabled()?;

        let tracked: HashMap<String, (i64, bool)> = {
            let conn = self.reader.lock().map_err(|_| FileError::LockPoisoned)?;
            let mut stmt = conn.prepare("SELECT path, mtime_ns, degraded FROM directories")?;
            let mut map = HashMap::new();
            let rows = stmt.query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, i64>(2)? != 0,
                ))
            })?;
            for r in rows {
                let (p, mt, deg) = r?;
                map.insert(p, (mt, deg));
            }
            map
        };

        if tracked.is_empty() {
            return self.reindex_locked(cancel, &mut on_progress);
        }

        let state_guard = ScanStateGuard::begin(&self.progress, self.allowed_roots.len());
        on_progress(self.snapshot_progress_status());

        // Partition tracked directories by deepest matching owner root (orphaned dirs outside
        // roots -> missing_dirs).
        let mut tracked_by_root: Vec<Vec<(String, i64, bool)>> =
            vec![Vec::new(); self.allowed_roots.len()];
        let mut missing_dirs: Vec<String> = Vec::new();

        for (dir_str, (old_mtime, degraded)) in &tracked {
            let dir_path = PathBuf::from(dir_str);
            match self
                .allowed_roots
                .iter()
                .enumerate()
                .filter(|(_, root)| dir_path.starts_with(root))
                .max_by_key(|(_, root)| root.as_os_str().len())
                .map(|(idx, _)| idx)
            {
                Some(idx) => tracked_by_root[idx].push((dir_str.clone(), *old_mtime, *degraded)),
                None => missing_dirs.push(dir_str.clone()),
            }
        }

        let mut visited: HashSet<PathBuf> = HashSet::new();
        let mut pruned_prefixes: Vec<PathBuf> = Vec::new();
        let mut rows: Vec<IndexRow> = Vec::new();
        let mut dirs: Vec<DirRecord> = Vec::new();
        let mut scopes: Vec<String> = Vec::new();
        let mut snippets: HashMap<String, String> = HashMap::new();
        let mut existing_snippets: Option<HashMap<String, (i64, u64)>> = None;

        for (root, root_tracked) in self.allowed_roots.iter().zip(tracked_by_root) {
            if cancel.load(Ordering::Relaxed) {
                return Err(FileError::Cancelled);
            }
            let mut root_changed: Vec<(PathBuf, usize)> = Vec::new();

            for (dir_str, old_mtime, degraded) in root_tracked {
                if cancel.load(Ordering::Relaxed) {
                    return Err(FileError::Cancelled);
                }
                let dir_path = PathBuf::from(&dir_str);
                let Ok(meta) = fs::symlink_metadata(&dir_path) else {
                    missing_dirs.push(dir_str);
                    continue;
                };
                if meta.file_type().is_symlink()
                    || !meta.is_dir()
                    || is_network_or_fuse_mount(&dir_path)
                {
                    missing_dirs.push(dir_str);
                    continue;
                }
                // Honor `.orcaignore` / `CACHEDIR.TAG` even if directory mtime was preserved.
                let opt_out_present = fs::symlink_metadata(dir_path.join(".orcaignore")).is_ok()
                    || fs::symlink_metadata(dir_path.join("CACHEDIR.TAG")).is_ok();
                let cur_mtime = metadata_mtime_ns(&meta);
                if degraded || opt_out_present || cur_mtime != old_mtime {
                    let depth = dir_path
                        .strip_prefix(root)
                        .map(|r| r.components().count())
                        .unwrap_or(0);
                    root_changed.push((dir_path, depth));
                }
            }

            let root_key = root.to_string_lossy();
            if !tracked.contains_key(root_key.as_ref()) {
                root_changed.push((root.clone(), 0));
            }

            root_changed.sort_by_key(|(_, depth)| *depth);
            let row_start = rows.len();
            for (dir_path, depth) in root_changed {
                if cancel.load(Ordering::Relaxed) {
                    return Err(FileError::Cancelled);
                }
                if pruned_prefixes
                    .iter()
                    .any(|p| dir_path == *p || dir_path.starts_with(p))
                {
                    continue;
                }
                // Check strict ancestors up to `root` so a subdirectory beneath a newly ignored
                // or landmark-boundary ancestor can never bypass opt-out/boundary pruning.
                if let Some((anc_path, anc_insp)) = self.find_blocking_ancestor(&dir_path, root) {
                    if !pruned_prefixes
                        .iter()
                        .any(|p| anc_path == *p || anc_path.starts_with(p))
                    {
                        pruned_prefixes.push(anc_path.clone());
                        scopes.push(anc_path.to_string_lossy().to_string());
                        if anc_insp == DirInspection::LandmarkBoundary
                            && !visited.contains(&anc_path)
                        {
                            let anc_depth = anc_path
                                .strip_prefix(root)
                                .map(|r| r.components().count())
                                .unwrap_or(0);
                            self.walk_root_subtree(
                                root,
                                &anc_path,
                                anc_depth,
                                cancel,
                                &mut SubtreeWalkAcc {
                                    visited_real_dirs: &mut visited,
                                    pruned_prefixes: &mut pruned_prefixes,
                                    rows: &mut rows,
                                    dirs: &mut dirs,
                                },
                            );
                        }
                    }
                    continue;
                }
                if !visited.contains(&dir_path) {
                    scopes.push(dir_path.to_string_lossy().to_string());
                    self.walk_root_subtree(
                        root,
                        &dir_path,
                        depth,
                        cancel,
                        &mut SubtreeWalkAcc {
                            visited_real_dirs: &mut visited,
                            pruned_prefixes: &mut pruned_prefixes,
                            rows: &mut rows,
                            dirs: &mut dirs,
                        },
                    );
                }
            }

            if cancel.load(Ordering::Relaxed) {
                return Err(FileError::Cancelled);
            }

            let new_slice = &rows[row_start..];
            if self.config.index_document_text
                && new_slice.iter().any(|r| r.extract_text && !r.is_dir)
            {
                let existing = match existing_snippets.as_ref() {
                    Some(map) => map,
                    None => existing_snippets.insert(self.load_existing_snippet_meta()?),
                };
                self.extract_snippets_into(new_slice, existing, cancel, &mut snippets);
            }

            if cancel.load(Ordering::Relaxed) {
                return Err(FileError::Cancelled);
            }

            on_progress(self.bump_root_done_snapshot());
        }

        if cancel.load(Ordering::Relaxed) {
            return Err(FileError::Cancelled);
        }

        if !missing_dirs.is_empty() {
            let mut conn = self.writer.lock().map_err(|_| FileError::LockPoisoned)?;
            let tx = conn.transaction()?;
            for d in &missing_dirs {
                let d_path = Path::new(d);
                let has_descendant_root = self
                    .allowed_roots
                    .iter()
                    .any(|r| r != d_path && r.starts_with(d_path));
                let prefix = format!("{d}/");
                if !has_descendant_root {
                    tx.execute(
                        "DELETE FROM files WHERE path = ?1 OR dir = ?1 OR substr(path, 1, length(?2)) = ?2",
                        params![d, prefix],
                    )?;
                    tx.execute(
                        "DELETE FROM directories WHERE path = ?1 OR substr(path, 1, length(?2)) = ?2",
                        params![d, prefix],
                    )?;
                } else {
                    // Never delete rows belonging to a still-configured descendant root!
                    let to_delete_files: Vec<String> = {
                        let mut stmt = tx.prepare(
                            "SELECT path FROM files WHERE path = ?1 OR dir = ?1 OR substr(path, 1, length(?2)) = ?2",
                        )?;
                        let iter = stmt.query_map(params![d, prefix], |r| r.get::<_, String>(0))?;
                        let mut out = Vec::new();
                        for p in iter {
                            let p = p?;
                            if self.owner_root_for(Path::new(&p)).is_none() {
                                out.push(p);
                            }
                        }
                        out
                    };
                    for p in to_delete_files {
                        tx.execute("DELETE FROM files WHERE path = ?1", params![p])?;
                    }
                    let to_delete_dirs: Vec<String> = {
                        let mut stmt = tx.prepare(
                            "SELECT path FROM directories WHERE path = ?1 OR substr(path, 1, length(?2)) = ?2",
                        )?;
                        let iter = stmt.query_map(params![d, prefix], |r| r.get::<_, String>(0))?;
                        let mut out = Vec::new();
                        for p in iter {
                            let p = p?;
                            if self.owner_root_for(Path::new(&p)).is_none() {
                                out.push(p);
                            }
                        }
                        out
                    };
                    for p in to_delete_dirs {
                        tx.execute("DELETE FROM directories WHERE path = ?1", params![p])?;
                    }
                }
            }
            tx.commit()?;
            self.db_generation.fetch_add(1, Ordering::Release);
            self.files_dirty_gen.fetch_add(1, Ordering::Release);
        }

        if !scopes.is_empty() {
            let indexed_at = now_unix_secs();
            let seen_paths: HashSet<String> = rows.iter().map(|r| r.path.clone()).collect();
            let seen_dirs: HashSet<String> = dirs.iter().map(|d| d.path.clone()).collect();
            self.apply_scoped_update(
                &scopes,
                &ScanBatch {
                    rows: &rows,
                    snippets: &snippets,
                    dirs: &dirs,
                    seen_paths: &seen_paths,
                    seen_dirs: &seen_dirs,
                    indexed_at,
                },
            )?;
        }

        {
            let conn = self.writer.lock().map_err(|_| FileError::LockPoisoned)?;
            conn.execute(
                "INSERT INTO index_meta(key, value) VALUES('last_scan_unix', ?1)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![now_unix_secs().to_string()],
            )?;
            self.db_generation.fetch_add(1, Ordering::Release);
        }

        self.finish_scan_and_notify(state_guard, &mut on_progress)
    }

    fn finish_scan_and_notify<F>(
        &self,
        state_guard: ScanStateGuard<'_>,
        on_progress: &mut F,
    ) -> Result<FileIndexStats, FileError>
    where
        F: FnMut(FileIndexStatus),
    {
        // Signal any running watcher loop to re-seed watches for newly indexed subdirectories.
        self.watch_reseed_gen.fetch_add(1, Ordering::Release);
        let (snap, generation) = {
            let conn = self.reader.lock().map_err(|_| FileError::LockPoisoned)?;
            let g = self.db_generation.load(Ordering::Acquire);
            let s = query_aggregate_snapshot(&conn, &self.config.db_path, &self.allowed_roots)?;
            (s, g)
        };
        let watched_dirs = self.watched_dirs.load(Ordering::Relaxed);
        let final_status = state_guard.finish_ready(snap, generation, watched_dirs);
        let stats = FileIndexStats {
            total_files: final_status.total_files,
            total_folders: final_status.total_folders,
            total_snippets: final_status.total_snippets,
            watched_dirs: final_status.watched_dirs,
            degraded_dirs: final_status.degraded_dirs,
            db_size_bytes: final_status.db_size_bytes,
            last_scan_unix: final_status.last_scan_unix,
        };
        on_progress(final_status);
        Ok(stats)
    }

    /// Returns current index counts, watched/degraded directory counts, DB size, and last scan time.
    pub fn stats(&self) -> Result<FileIndexStats, FileError> {
        let conn = self.reader.lock().map_err(|_| FileError::LockPoisoned)?;
        let total_files: i64 =
            conn.query_row("SELECT COUNT(*) FROM files WHERE is_dir = 0", [], |r| {
                r.get(0)
            })?;
        let total_folders: i64 =
            conn.query_row("SELECT COUNT(*) FROM files WHERE is_dir = 1", [], |r| {
                r.get(0)
            })?;
        let total_snippets: i64 =
            conn.query_row("SELECT COUNT(*) FROM file_snippets", [], |r| r.get(0))?;
        let degraded_dirs: i64 = conn.query_row(
            "SELECT COUNT(*) FROM directories WHERE degraded != 0",
            [],
            |r| r.get(0),
        )?;
        let last_scan_unix: Option<i64> = conn
            .query_row(
                "SELECT value FROM index_meta WHERE key = 'last_scan_unix'",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()?
            .and_then(|v| v.parse::<i64>().ok());

        let db_size_bytes = fs::metadata(&self.config.db_path)
            .map(|m| m.len())
            .unwrap_or(0);

        Ok(FileIndexStats {
            total_files: total_files.max(0) as usize,
            total_folders: total_folders.max(0) as usize,
            total_snippets: total_snippets.max(0) as usize,
            watched_dirs: self.watched_dirs.load(Ordering::Relaxed),
            degraded_dirs: degraded_dirs.max(0) as usize,
            db_size_bytes,
            last_scan_unix,
        })
    }

    pub(super) fn owner_root_for<'a>(&'a self, path: &Path) -> Option<&'a PathBuf> {
        self.allowed_roots
            .iter()
            .filter(|root| path.starts_with(root))
            .max_by_key(|root| root.as_os_str().len())
    }

    /// Walks strict ancestors of `canon_dir` from `root` (inclusive) down to `canon_dir.parent()`.
    /// Returns the shallowest ancestor that is NOT [`DirInspection::Traverse`]
    /// (`IgnoreCompletely` or `LandmarkBoundary`), if any.
    fn find_blocking_ancestor(
        &self,
        canon_dir: &Path,
        root: &Path,
    ) -> Option<(PathBuf, DirInspection)> {
        let rel = canon_dir.strip_prefix(root).ok()?;
        let mut segments: Vec<&OsStr> = Vec::new();
        for comp in rel.components() {
            match comp {
                Component::Normal(seg) => segments.push(seg),
                _ => return Some((canon_dir.to_path_buf(), DirInspection::IgnoreCompletely)),
            }
        }
        if segments.is_empty() {
            return None;
        }
        let work_root = is_work_root(root);
        let (root_insp, _) = inspect_directory(root, 0, work_root, &self.non_utf8_skipped);
        if root_insp != DirInspection::Traverse {
            return Some((root.to_path_buf(), root_insp));
        }
        let mut cur = root.to_path_buf();
        for (idx, seg) in segments[..segments.len() - 1].iter().enumerate() {
            cur.push(seg);
            let depth = idx + 1;
            let (insp, _) = inspect_directory(&cur, depth, work_root, &self.non_utf8_skipped);
            if insp != DirInspection::Traverse {
                return Some((cur, insp));
            }
        }
        None
    }

    /// Evaluates the effective indexing/watching policy for `canon_dir` under `root`, walking
    /// every ancestor from `root` down to `canon_dir` so `.orcaignore`, `CACHEDIR.TAG`, and
    /// `LandmarkBoundary` markers on any ancestor can never be bypassed for subdirectories.
    fn evaluate_dir_policy(&self, canon_dir: &Path, root: &Path) -> DirInspection {
        let Ok(rel) = canon_dir.strip_prefix(root) else {
            return DirInspection::IgnoreCompletely;
        };
        if self.find_blocking_ancestor(canon_dir, root).is_some() {
            return DirInspection::IgnoreCompletely;
        }
        let depth = rel.components().count();
        inspect_directory(canon_dir, depth, is_work_root(root), &self.non_utf8_skipped).0
    }

    /// Returns `true` iff `dir` is a non-symlink local directory under an allowed root with no
    /// hidden/sensitive segments and no `.orcaignore`/`CACHEDIR.TAG`/`LandmarkBoundary` on itself
    /// or any ancestor up to its owner root.
    pub(super) fn is_dir_watchable(&self, dir: &Path) -> bool {
        let Some(root) = self.owner_root_for(dir) else {
            return false;
        };
        let Ok(meta) = fs::symlink_metadata(dir) else {
            return false;
        };
        if meta.file_type().is_symlink() || !meta.is_dir() || is_network_or_fuse_mount(dir) {
            return false;
        }
        let Ok(canon) = fs::canonicalize(dir) else {
            return false;
        };
        if !canon.starts_with(root) {
            return false;
        }
        if canon != *root && has_hidden_or_sensitive_relative(&canon, root) {
            return false;
        }
        self.evaluate_dir_policy(&canon, root) == DirInspection::Traverse
    }

    /// Checks whether a currently indexed path on disk is still live and eligible for indexing
    /// (used to preserve concurrent watcher additions during `apply_full_scan`).
    fn is_live_indexed_path_eligible(&self, path: &Path) -> bool {
        let Some(root) = self.owner_root_for(path) else {
            return false;
        };
        let Ok(meta) = fs::symlink_metadata(path) else {
            return false;
        };
        if meta.file_type().is_symlink() {
            return false;
        }
        let Ok(canon) = fs::canonicalize(path) else {
            return false;
        };
        if canon != path
            || !canon.starts_with(root)
            || is_network_or_fuse_mount(&canon)
            || has_hidden_or_sensitive_relative(&canon, root)
        {
            return false;
        }
        if meta.is_dir() {
            return self.evaluate_dir_policy(&canon, root) == DirInspection::LandmarkBoundary;
        }
        if !meta.is_file() {
            return false;
        }
        let Some(name) = canon.file_name().and_then(OsStr::to_str) else {
            return false;
        };
        if is_hidden_or_sensitive_name(name) || is_temp_artifact_name(name) {
            return false;
        }
        if classify_extension(&path_ext_lowercase(&canon)).is_none() {
            return false;
        }
        let Some(parent) = canon.parent() else {
            return false;
        };
        match self.evaluate_dir_policy(parent, root) {
            DirInspection::Traverse => true,
            DirInspection::LandmarkBoundary => is_landmark_top_doc(name),
            DirInspection::IgnoreCompletely => false,
        }
    }

    fn walk_root_subtree(
        &self,
        root: &Path,
        start_dir: &Path,
        start_depth: usize,
        cancel: &AtomicBool,
        acc: &mut SubtreeWalkAcc<'_>,
    ) {
        let visited_real_dirs = &mut *acc.visited_real_dirs;
        let pruned_prefixes = &mut *acc.pruned_prefixes;
        let rows = &mut *acc.rows;
        let dirs = &mut *acc.dirs;
        let work_root = is_work_root(root);
        let text_allowed = self.config.index_document_text
            && root_allows_text_extraction(root, &self.allowed_roots);
        let mut stack: Vec<(PathBuf, usize)> = vec![(start_dir.to_path_buf(), start_depth)];

        while let Some((dir, depth)) = stack.pop() {
            if cancel.load(Ordering::Relaxed) {
                return;
            }
            let Ok(meta) = fs::symlink_metadata(&dir) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.is_dir() {
                continue;
            }
            let Ok(canon_dir) = fs::canonicalize(&dir) else {
                continue;
            };
            if !canon_dir.starts_with(root) || is_network_or_fuse_mount(&canon_dir) {
                continue;
            }
            if !visited_real_dirs.insert(canon_dir.clone()) {
                continue;
            }

            let (inspection, children) =
                inspect_directory(&canon_dir, depth, work_root, &self.non_utf8_skipped);
            match inspection {
                DirInspection::IgnoreCompletely => {
                    pruned_prefixes.push(canon_dir);
                    continue;
                }
                DirInspection::LandmarkBoundary => {
                    pruned_prefixes.push(canon_dir.clone());
                    if let Some(row) = build_folder_row(&canon_dir, &meta) {
                        rows.push(row);
                    }
                    // Record at most direct top-level README.md or .pdf (depth + 1), never descend!
                    for child in children {
                        if !child.is_file || !is_landmark_top_doc(&child.name) {
                            continue;
                        }
                        if let Some(row) =
                            build_file_row(&child.path, &child.name, root, text_allowed)
                        {
                            rows.push(row);
                        }
                    }
                    continue;
                }
                DirInspection::Traverse => {
                    dirs.push(DirRecord {
                        path: canon_dir.to_string_lossy().to_string(),
                        mtime_ns: metadata_mtime_ns(&meta),
                    });
                    for child in children {
                        if child.is_dir {
                            stack.push((child.path, depth + 1));
                        } else if child.is_file {
                            if is_temp_artifact_name(&child.name) {
                                continue;
                            }
                            if let Some(row) =
                                build_file_row(&child.path, &child.name, root, text_allowed)
                            {
                                rows.push(row);
                            }
                        }
                    }
                }
            }
        }
    }

    fn load_existing_snippet_meta(&self) -> Result<HashMap<String, (i64, u64)>, FileError> {
        let conn = self.reader.lock().map_err(|_| FileError::LockPoisoned)?;
        let mut stmt = conn.prepare("SELECT path, mtime_ns, size_bytes FROM file_snippets")?;
        let mut map = HashMap::new();
        let iter = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, i64>(2)?.max(0) as u64,
            ))
        })?;
        for item in iter {
            let (p, mt, sz) = item?;
            map.insert(p, (mt, sz));
        }
        Ok(map)
    }

    fn extract_snippets_into(
        &self,
        rows: &[IndexRow],
        existing: &HashMap<String, (i64, u64)>,
        cancel: &AtomicBool,
        out: &mut HashMap<String, String>,
    ) {
        if !self.config.index_document_text {
            return;
        }
        for row in rows {
            if cancel.load(Ordering::Relaxed) {
                return;
            }
            if !row.extract_text || row.is_dir {
                continue;
            }
            if existing
                .get(&row.path)
                .is_some_and(|&(mt, sz)| mt == row.mtime_ns && sz == row.size_bytes)
            {
                continue;
            }
            if let Some(snippet) =
                self.extract_snippet_for_file(Path::new(&row.path), &row.ext, row.size_bytes)
            {
                if !snippet.trim().is_empty() {
                    out.insert(row.path.clone(), snippet);
                }
            }
        }
    }

    fn extract_needed_snippets(
        &self,
        rows: &[IndexRow],
    ) -> Result<HashMap<String, String>, FileError> {
        let mut extracted = HashMap::new();
        if !self.config.index_document_text || !rows.iter().any(|r| r.extract_text && !r.is_dir) {
            return Ok(extracted);
        }
        let existing = self.load_existing_snippet_meta()?;
        let never_cancel = AtomicBool::new(false);
        self.extract_snippets_into(rows, &existing, &never_cancel, &mut extracted);
        Ok(extracted)
    }

    fn extract_snippet_for_file(&self, path: &Path, ext: &str, size_bytes: u64) -> Option<String> {
        match ext {
            "txt" | "md" | "markdown" | "csv" => extract_plaintext_snippet(path),
            "pdf" => {
                if size_bytes > self.config.max_pdf_bytes {
                    return None;
                }
                extract_pdf_snippet_bwrap_capped(path, self.config.max_pdf_bytes)
            }
            _ => None,
        }
    }

    fn apply_full_scan(
        &self,
        batch: &ScanBatch<'_>,
        scan_started_at: i64,
    ) -> Result<(), FileError> {
        let ScanBatch {
            rows,
            snippets,
            dirs,
            seen_paths,
            seen_dirs,
            indexed_at,
        } = *batch;
        let mut conn = self.writer.lock().map_err(|_| FileError::LockPoisoned)?;

        // Load existing (mtime_ns, size_bytes, dev, ino, is_dir) to skip unchanged FTS rewrites.
        let existing_files: HashMap<String, (i64, u64, u64, u64, bool)> = {
            let mut stmt =
                conn.prepare("SELECT path, mtime_ns, size_bytes, dev, ino, is_dir FROM files")?;
            let iter = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    (
                        r.get::<_, i64>(1)?,
                        r.get::<_, i64>(2)?.max(0) as u64,
                        r.get::<_, i64>(3)?.max(0) as u64,
                        r.get::<_, i64>(4)?.max(0) as u64,
                        r.get::<_, i64>(5)? != 0,
                    ),
                ))
            })?;
            let mut map = HashMap::new();
            for item in iter {
                let (p, meta) = item?;
                map.insert(p, meta);
            }
            map
        };

        // Upsert files in chunked transactions (<= 500 rows/tx).
        for chunk in rows.chunks(SCAN_TX_CHUNK_SIZE) {
            let tx = conn.transaction()?;
            for row in chunk {
                let unchanged =
                    existing_files
                        .get(&row.path)
                        .is_some_and(|&(mt, sz, d, i, dir)| {
                            mt == row.mtime_ns
                                && sz == row.size_bytes
                                && d == row.dev
                                && i == row.ino
                                && dir == row.is_dir
                        });
                let carried = if self.config.index_document_text
                    && row.extract_text
                    && !snippets.contains_key(&row.path)
                    && !unchanged
                {
                    find_rename_carried_snippet(&tx, row)?
                } else {
                    None
                };
                if !unchanged {
                    upsert_file_row(&tx, row, indexed_at)?;
                }
                if self.config.index_document_text && row.extract_text {
                    if let Some(text) = snippets.get(&row.path) {
                        upsert_snippet_row(&tx, &row.path, row.mtime_ns, row.size_bytes, text)?;
                    } else if let Some(text) = carried {
                        upsert_snippet_row(&tx, &row.path, row.mtime_ns, row.size_bytes, &text)?;
                    } else {
                        // Purge any stale snippet whose (mtime_ns, size_bytes) no longer match
                        // (e.g. emptied file, password-protected PDF, size cap, or timeout).
                        tx.execute(
                            "DELETE FROM file_snippets WHERE path = ?1 AND (mtime_ns != ?2 OR size_bytes != ?3)",
                            params![row.path, row.mtime_ns, row.size_bytes as i64],
                        )?;
                    }
                } else {
                    tx.execute(
                        "DELETE FROM file_snippets WHERE path = ?1",
                        params![row.path],
                    )?;
                }
            }
            tx.commit()?;
        }

        // Remove stale files (never wiping files added concurrently by the watcher mid-scan!)
        // and update tracked directories in chunked transactions.
        let stale_paths: Vec<String> = {
            let mut stmt = conn.prepare("SELECT path, indexed_at FROM files")?;
            let iter = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?;
            let mut stale = Vec::new();
            for item in iter {
                let (p, row_indexed_at) = item?;
                if !seen_paths.contains(&p) {
                    if row_indexed_at >= scan_started_at
                        && self.is_live_indexed_path_eligible(Path::new(&p))
                    {
                        continue;
                    }
                    stale.push(p);
                }
            }
            stale
        };
        for chunk in stale_paths.chunks(SCAN_TX_CHUNK_SIZE) {
            let tx = conn.transaction()?;
            for p in chunk {
                tx.execute("DELETE FROM files WHERE path = ?1", params![p])?;
            }
            tx.commit()?;
        }

        let stale_dirs: Vec<String> = {
            let mut stmt = conn.prepare("SELECT path FROM directories")?;
            let iter = stmt.query_map([], |r| r.get::<_, String>(0))?;
            let mut stale = Vec::new();
            for item in iter {
                let d = item?;
                if !seen_dirs.contains(&d) {
                    if self.is_dir_watchable(Path::new(&d)) {
                        continue;
                    }
                    stale.push(d);
                }
            }
            stale
        };

        let tx = conn.transaction()?;
        for d in &stale_dirs {
            tx.execute("DELETE FROM directories WHERE path = ?1", params![d])?;
        }
        for d in dirs {
            tx.execute(
                "INSERT INTO directories(path, mtime_ns, degraded) VALUES(?1, ?2, 0)
                 ON CONFLICT(path) DO UPDATE SET mtime_ns = excluded.mtime_ns, degraded = 0",
                params![d.path, d.mtime_ns],
            )?;
        }
        tx.execute(
            "INSERT INTO index_meta(key, value) VALUES('last_scan_unix', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![indexed_at.to_string()],
        )?;
        tx.commit()?;
        self.db_generation.fetch_add(1, Ordering::Release);
        self.files_dirty_gen.fetch_add(1, Ordering::Release);
        set_db_permissions_0600(&self.config.db_path);

        Ok(())
    }

    fn apply_scoped_update(
        &self,
        scopes: &[String],
        batch: &ScanBatch<'_>,
    ) -> Result<(), FileError> {
        let ScanBatch {
            rows,
            snippets,
            dirs,
            seen_paths,
            seen_dirs,
            indexed_at,
        } = *batch;
        let mut conn = self.writer.lock().map_err(|_| FileError::LockPoisoned)?;

        for chunk in rows.chunks(SCAN_TX_CHUNK_SIZE) {
            let tx = conn.transaction()?;
            for row in chunk {
                let existing_unchanged: bool = tx
                    .query_row(
                        "SELECT mtime_ns, size_bytes, dev, ino, is_dir FROM files WHERE path = ?1",
                        params![row.path],
                        |r| {
                            Ok((
                                r.get::<_, i64>(0)?,
                                r.get::<_, i64>(1)?.max(0) as u64,
                                r.get::<_, i64>(2)?.max(0) as u64,
                                r.get::<_, i64>(3)?.max(0) as u64,
                                r.get::<_, i64>(4)? != 0,
                            ))
                        },
                    )
                    .optional()?
                    .is_some_and(|(mt, sz, d, i, dir)| {
                        mt == row.mtime_ns
                            && sz == row.size_bytes
                            && d == row.dev
                            && i == row.ino
                            && dir == row.is_dir
                    });
                let carried = if self.config.index_document_text
                    && row.extract_text
                    && !snippets.contains_key(&row.path)
                    && !existing_unchanged
                {
                    find_rename_carried_snippet(&tx, row)?
                } else {
                    None
                };
                if !existing_unchanged {
                    upsert_file_row(&tx, row, indexed_at)?;
                }
                if self.config.index_document_text && row.extract_text {
                    if let Some(text) = snippets.get(&row.path) {
                        upsert_snippet_row(&tx, &row.path, row.mtime_ns, row.size_bytes, text)?;
                    } else if let Some(text) = carried {
                        upsert_snippet_row(&tx, &row.path, row.mtime_ns, row.size_bytes, &text)?;
                    } else {
                        tx.execute(
                            "DELETE FROM file_snippets WHERE path = ?1 AND (mtime_ns != ?2 OR size_bytes != ?3)",
                            params![row.path, row.mtime_ns, row.size_bytes as i64],
                        )?;
                    }
                } else {
                    tx.execute(
                        "DELETE FROM file_snippets WHERE path = ?1",
                        params![row.path],
                    )?;
                }
            }
            tx.commit()?;
        }

        // Prune stale rows within rescanned scopes only (including `path = ?1` so a directory
        // that transitions from a Folder landmark to `.orcaignore` is cleanly purged too).
        let mut stale_paths_set = HashSet::new();
        let mut stale_dirs_set = HashSet::new();
        for scope in scopes {
            let prefix = format!("{scope}/");
            {
                let mut stmt = conn.prepare(
                    "SELECT path FROM files WHERE path = ?1 OR dir = ?1 OR substr(path, 1, length(?2)) = ?2",
                )?;
                let iter = stmt.query_map(params![scope, prefix], |r| r.get::<_, String>(0))?;
                for p in iter {
                    let p = p?;
                    if !seen_paths.contains(&p) {
                        stale_paths_set.insert(p);
                    }
                }
            }
            {
                let mut stmt = conn.prepare(
                    "SELECT path FROM directories WHERE path = ?1 OR substr(path, 1, length(?2)) = ?2",
                )?;
                let iter = stmt.query_map(params![scope, prefix], |r| r.get::<_, String>(0))?;
                for d in iter {
                    let d = d?;
                    if !seen_dirs.contains(&d) {
                        stale_dirs_set.insert(d);
                    }
                }
            }
        }
        let stale_paths: Vec<String> = stale_paths_set.into_iter().collect();
        let stale_dirs: Vec<String> = stale_dirs_set.into_iter().collect();

        for chunk in stale_paths.chunks(SCAN_TX_CHUNK_SIZE) {
            let tx = conn.transaction()?;
            for p in chunk {
                tx.execute("DELETE FROM files WHERE path = ?1", params![p])?;
            }
            tx.commit()?;
        }

        let tx = conn.transaction()?;
        for d in &stale_dirs {
            tx.execute("DELETE FROM directories WHERE path = ?1", params![d])?;
        }
        for d in dirs {
            tx.execute(
                "INSERT INTO directories(path, mtime_ns, degraded) VALUES(?1, ?2, 0)
                 ON CONFLICT(path) DO UPDATE SET mtime_ns = excluded.mtime_ns, degraded = 0",
                params![d.path, d.mtime_ns],
            )?;
        }
        tx.commit()?;
        self.db_generation.fetch_add(1, Ordering::Release);
        self.files_dirty_gen.fetch_add(1, Ordering::Release);
        set_db_permissions_0600(&self.config.db_path);
        Ok(())
    }

    /// Indexes or updates a single file or directory path (used by `inotify` events).
    pub(crate) fn upsert_single_path(&self, path: &Path) -> Result<(), FileError> {
        let Some(root) = self.owner_root_for(path) else {
            return Ok(());
        };
        let Ok(meta) = fs::symlink_metadata(path) else {
            self.delete_path(path)?;
            return Ok(());
        };
        if meta.file_type().is_symlink() {
            return Ok(());
        }
        let Ok(canon) = fs::canonicalize(path) else {
            return Ok(());
        };
        if !canon.starts_with(root) || is_network_or_fuse_mount(&canon) {
            return Ok(());
        }
        if canon != *root && has_hidden_or_sensitive_relative(&canon, root) {
            return Ok(());
        }

        if meta.is_dir() {
            // Walk ancestors up to `root` — REFUSE if any strict ancestor is opted out or a
            // landmark boundary, and purge if `canon` itself is opted out!
            match self.evaluate_dir_policy(&canon, root) {
                DirInspection::IgnoreCompletely => {
                    self.delete_path(&canon)?;
                    return Ok(());
                }
                DirInspection::LandmarkBoundary | DirInspection::Traverse => {}
            }
            let depth = canon
                .strip_prefix(root)
                .map(|r| r.components().count())
                .unwrap_or(0);
            let never_cancel = AtomicBool::new(false);
            let mut visited = HashSet::new();
            let mut pruned_prefixes = Vec::new();
            let mut rows = Vec::new();
            let mut dirs = Vec::new();
            self.walk_root_subtree(
                root,
                &canon,
                depth,
                &never_cancel,
                &mut SubtreeWalkAcc {
                    visited_real_dirs: &mut visited,
                    pruned_prefixes: &mut pruned_prefixes,
                    rows: &mut rows,
                    dirs: &mut dirs,
                },
            );
            let snippets = self.extract_needed_snippets(&rows)?;
            let indexed_at = now_unix_secs();
            let seen_paths: HashSet<String> = rows.iter().map(|r| r.path.clone()).collect();
            let seen_dirs: HashSet<String> = dirs.iter().map(|d| d.path.clone()).collect();
            let scope = vec![canon.to_string_lossy().to_string()];
            return self.apply_scoped_update(
                &scope,
                &ScanBatch {
                    rows: &rows,
                    snippets: &snippets,
                    dirs: &dirs,
                    seen_paths: &seen_paths,
                    seen_dirs: &seen_dirs,
                    indexed_at,
                },
            );
        }

        if !meta.is_file() {
            return Ok(());
        }
        let Some(name) = canon.file_name().and_then(OsStr::to_str) else {
            self.non_utf8_skipped.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        };
        if is_hidden_or_sensitive_name(name) || is_temp_artifact_name(name) {
            return Ok(());
        }
        // Walk ancestors of the file's parent up to `root` to enforce `.orcaignore`,
        // `CACHEDIR.TAG`, and `LandmarkBoundary`!
        let Some(parent_dir) = canon.parent() else {
            return Ok(());
        };
        match self.evaluate_dir_policy(parent_dir, root) {
            DirInspection::IgnoreCompletely => {
                self.delete_path(&canon)?;
                return Ok(());
            }
            DirInspection::LandmarkBoundary if !is_landmark_top_doc(name) => {
                self.delete_path(&canon)?;
                return Ok(());
            }
            DirInspection::LandmarkBoundary | DirInspection::Traverse => {}
        }

        let text_allowed = self.config.index_document_text
            && root_allows_text_extraction(root, &self.allowed_roots);
        let Some(row) = build_file_row(&canon, name, root, text_allowed) else {
            return Ok(());
        };

        let existing_match = if self.config.index_document_text && row.extract_text {
            let conn = self.reader.lock().map_err(|_| FileError::LockPoisoned)?;
            conn.query_row(
                "SELECT mtime_ns, size_bytes FROM file_snippets WHERE path = ?1",
                params![row.path],
                |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?.max(0) as u64)),
            )
            .optional()?
            .is_some_and(|(mt, sz)| mt == row.mtime_ns && sz == row.size_bytes)
        } else {
            false
        };

        let snippet = if self.config.index_document_text && row.extract_text && !existing_match {
            self.extract_snippet_for_file(Path::new(&row.path), &row.ext, row.size_bytes)
        } else {
            None
        };

        let mut conn = self.writer.lock().map_err(|_| FileError::LockPoisoned)?;
        let tx = conn.transaction()?;
        let carried = if self.config.index_document_text
            && row.extract_text
            && snippet.is_none()
            && !existing_match
        {
            find_rename_carried_snippet(&tx, &row)?
        } else {
            None
        };
        upsert_file_row(&tx, &row, now_unix_secs())?;
        if self.config.index_document_text && row.extract_text {
            if let Some(text) = snippet.or(carried).filter(|t| !t.trim().is_empty()) {
                upsert_snippet_row(&tx, &row.path, row.mtime_ns, row.size_bytes, &text)?;
            } else if !existing_match {
                // Explicitly remove any stale snippet when extraction returns None/empty!
                tx.execute(
                    "DELETE FROM file_snippets WHERE path = ?1",
                    params![row.path],
                )?;
            }
        } else {
            tx.execute(
                "DELETE FROM file_snippets WHERE path = ?1",
                params![row.path],
            )?;
        }
        tx.commit()?;
        self.db_generation.fetch_add(1, Ordering::Release);
        self.files_dirty_gen.fetch_add(1, Ordering::Release);
        set_db_permissions_0600(&self.config.db_path);
        Ok(())
    }

    /// Renames an indexed file or directory row, preserving any cached snippet without re-parsing.
    pub(crate) fn rename_entry(&self, old_path: &Path, new_path: &Path) -> Result<(), FileError> {
        let Some(root) = self.owner_root_for(new_path) else {
            return self.delete_path(old_path);
        };
        let Ok(meta) = fs::symlink_metadata(new_path) else {
            return self.delete_path(old_path);
        };
        if meta.file_type().is_symlink() {
            return self.delete_path(old_path);
        }
        let Ok(canon_new) = fs::canonicalize(new_path) else {
            return self.delete_path(old_path);
        };
        if !canon_new.starts_with(root)
            || is_network_or_fuse_mount(&canon_new)
            || (canon_new != *root && has_hidden_or_sensitive_relative(&canon_new, root))
        {
            return self.delete_path(old_path);
        }

        if meta.is_dir() {
            let old_str = old_path.to_string_lossy().to_string();
            let new_str = canon_new.to_string_lossy().to_string();
            match self.evaluate_dir_policy(&canon_new, root) {
                DirInspection::IgnoreCompletely => {
                    return self.delete_path(old_path);
                }
                DirInspection::LandmarkBoundary => {
                    if old_str != new_str {
                        self.delete_path(old_path)?;
                    }
                    return self.upsert_single_path(&canon_new);
                }
                DirInspection::Traverse => {
                    // Check whether `old_path` was previously tracked as a traversed directory
                    // under a compatible text-extraction policy. When moving a directory from a
                    // landmark root (e.g. `~/Work`) into a full-index root (e.g. `~/Documents`),
                    // `old_path` was NOT in `directories` — walk & index its full contents!
                    let old_is_tracked_dir = {
                        let conn = self.reader.lock().map_err(|_| FileError::LockPoisoned)?;
                        conn.query_row(
                            "SELECT 1 FROM directories WHERE path = ?1",
                            params![old_str],
                            |_| Ok(()),
                        )
                        .optional()?
                        .is_some()
                    };
                    let old_text_allowed = self.owner_root_for(old_path).is_some_and(|r| {
                        self.config.index_document_text
                            && root_allows_text_extraction(r, &self.allowed_roots)
                    });
                    let new_text_allowed = self.config.index_document_text
                        && root_allows_text_extraction(root, &self.allowed_roots);
                    if !old_is_tracked_dir || (!old_text_allowed && new_text_allowed) {
                        // Index new location FIRST so any existing snippets can carry over by (dev, ino),
                        // then delete old rows cleanly.
                        self.upsert_single_path(&canon_new)?;
                        if old_str != new_str {
                            self.delete_path(old_path)?;
                        }
                        return Ok(());
                    }
                    self.rename_directory_prefix(&old_str, &new_str, new_text_allowed)?;
                    return Ok(());
                }
            }
        }

        let Some(new_name) = canon_new.file_name().and_then(OsStr::to_str) else {
            return self.delete_path(old_path);
        };
        if is_hidden_or_sensitive_name(new_name) || is_temp_artifact_name(new_name) {
            return self.delete_path(old_path);
        }
        let Some(parent_dir) = canon_new.parent() else {
            return self.delete_path(old_path);
        };
        match self.evaluate_dir_policy(parent_dir, root) {
            DirInspection::IgnoreCompletely => return self.delete_path(old_path),
            DirInspection::LandmarkBoundary if !is_landmark_top_doc(new_name) => {
                return self.delete_path(old_path);
            }
            DirInspection::LandmarkBoundary | DirInspection::Traverse => {}
        }

        let text_allowed = self.config.index_document_text
            && root_allows_text_extraction(root, &self.allowed_roots);
        let Some(row) = build_file_row(&canon_new, new_name, root, text_allowed) else {
            return self.delete_path(old_path);
        };

        let old_str = old_path.to_string_lossy().to_string();
        let mut conn = self.writer.lock().map_err(|_| FileError::LockPoisoned)?;
        let tx = conn.transaction()?;

        let preserved_snippet: Option<(i64, u64, String)> =
            if self.config.index_document_text && row.extract_text {
                tx.query_row(
                    "SELECT mtime_ns, size_bytes, snippet FROM file_snippets WHERE path = ?1",
                    params![old_str],
                    |r| {
                        Ok((
                            r.get::<_, i64>(0)?,
                            r.get::<_, i64>(1)?.max(0) as u64,
                            r.get::<_, String>(2)?,
                        ))
                    },
                )
                .optional()?
            } else {
                None
            };

        let preserved_valid = preserved_snippet.and_then(|(mt, sz, text)| {
            (mt == row.mtime_ns && sz == row.size_bytes && !text.trim().is_empty()).then_some(text)
        });

        if old_str != row.path {
            tx.execute("DELETE FROM files WHERE path = ?1", params![old_str])?;
        }
        upsert_file_row(&tx, &row, now_unix_secs())?;

        if let Some(text) = preserved_valid {
            upsert_snippet_row(&tx, &row.path, row.mtime_ns, row.size_bytes, &text)?;
            tx.commit()?;
            self.db_generation.fetch_add(1, Ordering::Release);
            self.files_dirty_gen.fetch_add(1, Ordering::Release);
            return Ok(());
        }
        tx.execute(
            "DELETE FROM file_snippets WHERE path = ?1",
            params![row.path],
        )?;
        tx.commit()?;
        self.db_generation.fetch_add(1, Ordering::Release);
        self.files_dirty_gen.fetch_add(1, Ordering::Release);
        drop(conn);

        // Defense-in-depth: if the old row was already purged (e.g. concurrent read-time stat())
        // or didn't yet have a snippet, extract it outside the DB lock.
        if self.config.index_document_text && row.extract_text {
            if let Some(text) =
                self.extract_snippet_for_file(Path::new(&row.path), &row.ext, row.size_bytes)
            {
                if !text.trim().is_empty() {
                    let mut conn = self.writer.lock().map_err(|_| FileError::LockPoisoned)?;
                    let tx = conn.transaction()?;
                    upsert_snippet_row(&tx, &row.path, row.mtime_ns, row.size_bytes, &text)?;
                    tx.commit()?;
                    self.db_generation.fetch_add(1, Ordering::Release);
                    self.files_dirty_gen.fetch_add(1, Ordering::Release);
                }
            }
        }
        Ok(())
    }

    fn rename_directory_prefix(
        &self,
        old_dir: &str,
        new_dir: &str,
        keep_snippets: bool,
    ) -> Result<(), FileError> {
        struct RenamedRow {
            old_path: String,
            ext: String,
            kind: String,
            size_bytes: u64,
            mtime_ns: i64,
            dev: u64,
            ino: u64,
            is_dir: bool,
            snippet: Option<(i64, u64, String)>,
        }

        let old_prefix = format!("{old_dir}/");
        let mut conn = self.writer.lock().map_err(|_| FileError::LockPoisoned)?;
        let tx = conn.transaction()?;

        let affected: Vec<RenamedRow> = {
            let mut stmt = tx.prepare(
                "SELECT f.path, f.ext, f.kind, f.size_bytes, f.mtime_ns, f.dev, f.ino, f.is_dir,
                        s.mtime_ns, s.size_bytes, s.snippet
                 FROM files f
                 LEFT JOIN file_snippets s
                   ON s.path = f.path AND s.mtime_ns = f.mtime_ns AND s.size_bytes = f.size_bytes
                 WHERE f.path = ?1 OR substr(f.path, 1, length(?2)) = ?2",
            )?;
            let iter = stmt.query_map(params![old_dir, old_prefix], |r| {
                let snip: Option<String> = r.get(10)?;
                let snippet = match snip {
                    Some(text) if keep_snippets => {
                        Some((r.get::<_, i64>(8)?, r.get::<_, i64>(9)?.max(0) as u64, text))
                    }
                    _ => None,
                };
                Ok(RenamedRow {
                    old_path: r.get::<_, String>(0)?,
                    ext: r.get::<_, String>(1)?,
                    kind: r.get::<_, String>(2)?,
                    size_bytes: r.get::<_, i64>(3)?.max(0) as u64,
                    mtime_ns: r.get::<_, i64>(4)?,
                    dev: r.get::<_, i64>(5)?.max(0) as u64,
                    ino: r.get::<_, i64>(6)?.max(0) as u64,
                    is_dir: r.get::<_, i64>(7)? != 0,
                    snippet,
                })
            })?;
            iter.collect::<Result<Vec<_>, _>>()?
        };

        let affected_dirs: Vec<(String, i64, i64)> = {
            let mut stmt = tx.prepare(
                "SELECT path, mtime_ns, degraded FROM directories
                 WHERE path = ?1 OR substr(path, 1, length(?2)) = ?2",
            )?;
            let iter = stmt.query_map(params![old_dir, old_prefix], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, i64>(2)?,
                ))
            })?;
            iter.collect::<Result<Vec<_>, _>>()?
        };

        tx.execute(
            "DELETE FROM files WHERE path = ?1 OR substr(path, 1, length(?2)) = ?2",
            params![old_dir, old_prefix],
        )?;
        tx.execute(
            "DELETE FROM directories WHERE path = ?1 OR substr(path, 1, length(?2)) = ?2",
            params![old_dir, old_prefix],
        )?;

        if affected_dirs.is_empty() {
            let cur_mtime = fs::symlink_metadata(new_dir)
                .map(|m| metadata_mtime_ns(&m))
                .unwrap_or(0);
            tx.execute(
                "INSERT INTO directories(path, mtime_ns, degraded) VALUES(?1, ?2, 0)
                 ON CONFLICT(path) DO UPDATE SET mtime_ns = excluded.mtime_ns",
                params![new_dir, cur_mtime],
            )?;
        } else {
            for (old_d, mtime_ns, degraded) in affected_dirs {
                let new_d = if old_d == old_dir {
                    new_dir.to_string()
                } else if let Some(rest) = old_d.strip_prefix(&old_prefix) {
                    format!("{new_dir}/{rest}")
                } else {
                    continue;
                };
                tx.execute(
                    "INSERT INTO directories(path, mtime_ns, degraded) VALUES(?1, ?2, ?3)
                     ON CONFLICT(path) DO UPDATE SET mtime_ns = excluded.mtime_ns, degraded = excluded.degraded",
                    params![new_d, mtime_ns, degraded],
                )?;
            }
        }

        let now = now_unix_secs();
        for item in affected {
            let Some(kind) = FileKind::parse_str(&item.kind) else {
                continue;
            };
            let new_p = if item.old_path == old_dir {
                new_dir.to_string()
            } else if let Some(rest) = item.old_path.strip_prefix(&old_prefix) {
                format!("{new_dir}/{rest}")
            } else {
                continue;
            };
            let pb = PathBuf::from(&new_p);
            let name = pb
                .file_name()
                .and_then(OsStr::to_str)
                .unwrap_or("")
                .to_string();
            let dir = pb
                .parent()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default();
            let row = IndexRow {
                path: new_p.clone(),
                dir,
                stem_tokens: tokenize_stem(&name),
                name,
                ext: item.ext,
                kind,
                size_bytes: item.size_bytes,
                mtime_ns: item.mtime_ns,
                dev: item.dev,
                ino: item.ino,
                is_dir: item.is_dir,
                extract_text: false,
            };
            upsert_file_row(&tx, &row, now)?;
            if let Some((mt, sz, text)) = item.snippet {
                upsert_snippet_row(&tx, &new_p, mt, sz, &text)?;
            }
        }
        tx.commit()?;
        self.db_generation.fetch_add(1, Ordering::Release);
        self.files_dirty_gen.fetch_add(1, Ordering::Release);
        set_db_permissions_0600(&self.config.db_path);
        Ok(())
    }

    /// Removes a file or directory subtree from SQLite (triggers + cascade clean FTS & snippets).
    pub(crate) fn delete_path(&self, path: &Path) -> Result<(), FileError> {
        let p = path.to_string_lossy().to_string();
        let prefix = format!("{p}/");
        let mut conn = self.writer.lock().map_err(|_| FileError::LockPoisoned)?;
        let tx = conn.transaction()?;
        tx.execute(
            "DELETE FROM files WHERE path = ?1 OR dir = ?1 OR substr(path, 1, length(?2)) = ?2",
            params![p, prefix],
        )?;
        tx.execute(
            "DELETE FROM directories WHERE path = ?1 OR substr(path, 1, length(?2)) = ?2",
            params![p, prefix],
        )?;
        tx.commit()?;
        self.db_generation.fetch_add(1, Ordering::Release);
        self.files_dirty_gen.fetch_add(1, Ordering::Release);
        set_db_permissions_0600(&self.config.db_path);
        Ok(())
    }

    pub(crate) fn mark_dir_degraded(&self, dir: &Path) -> Result<(), FileError> {
        let p = dir.to_string_lossy().to_string();
        let mtime_ns = fs::symlink_metadata(dir)
            .map(|m| metadata_mtime_ns(&m))
            .unwrap_or(0);
        let conn = self.writer.lock().map_err(|_| FileError::LockPoisoned)?;
        conn.execute(
            "INSERT INTO directories(path, mtime_ns, degraded) VALUES(?1, ?2, 1)
             ON CONFLICT(path) DO UPDATE SET degraded = 1",
            params![p, mtime_ns],
        )?;
        self.db_generation.fetch_add(1, Ordering::Release);
        Ok(())
    }
}

pub(super) fn has_hidden_or_sensitive_relative(canon: &Path, root: &Path) -> bool {
    if crate::proc::is_provider_file(canon) {
        return true;
    }
    let Ok(rel) = canon.strip_prefix(root) else {
        return true;
    };
    for comp in rel.components() {
        let Component::Normal(os) = comp else {
            return true;
        };
        let Some(s) = os.to_str() else {
            return true;
        };
        if is_hidden_or_sensitive_name(s) {
            return true;
        }
    }
    false
}

fn build_folder_row(canon_dir: &Path, meta: &fs::Metadata) -> Option<IndexRow> {
    let name = canon_dir.file_name()?.to_str()?.to_string();
    if is_hidden_or_sensitive_name(&name) {
        return None;
    }
    let dir = canon_dir
        .parent()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();
    Some(IndexRow {
        path: canon_dir.to_string_lossy().to_string(),
        dir,
        stem_tokens: tokenize_stem(&name),
        name,
        ext: String::new(),
        kind: FileKind::Folder,
        size_bytes: 0,
        mtime_ns: metadata_mtime_ns(meta),
        dev: meta.dev(),
        ino: meta.ino(),
        is_dir: true,
        extract_text: false,
    })
}

fn build_file_row(path: &Path, name: &str, root: &Path, text_allowed: bool) -> Option<IndexRow> {
    let meta = fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }
    let canon = fs::canonicalize(path).ok()?;
    if !canon.starts_with(root) || crate::proc::is_provider_file(&canon) {
        return None;
    }
    let ext = path_ext_lowercase(&canon);
    let kind = classify_extension(&ext)?;
    let dir = canon
        .parent()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();
    let extract_text =
        text_allowed && matches!(ext.as_str(), "txt" | "md" | "markdown" | "csv" | "pdf");
    Some(IndexRow {
        path: canon.to_string_lossy().to_string(),
        dir,
        stem_tokens: tokenize_stem(name),
        name: name.to_string(),
        ext,
        kind,
        size_bytes: meta.len(),
        mtime_ns: metadata_mtime_ns(&meta),
        dev: meta.dev(),
        ino: meta.ino(),
        is_dir: false,
        extract_text,
    })
}

/// Btrfs-safe rename snippet carryover: only reuses a snippet from another `(dev, ino)` path
/// when the old path no longer exists (`ENOENT`) AND `(size_bytes, mtime_ns)` match exactly.
/// Hardlinks whose original path still exists on disk are never treated as renames.
fn find_rename_carried_snippet(
    tx: &rusqlite::Transaction<'_>,
    row: &IndexRow,
) -> Result<Option<String>, FileError> {
    if row.is_dir {
        return Ok(None);
    }
    let mut stmt = tx.prepare(
        "SELECT f.path, s.snippet
         FROM files f
         JOIN file_snippets s ON s.path = f.path
         WHERE f.dev = ?1 AND f.ino = ?2 AND f.path != ?3
           AND f.size_bytes = ?4 AND f.mtime_ns = ?5
           AND s.size_bytes = ?4 AND s.mtime_ns = ?5",
    )?;
    let candidates: Vec<(String, String)> = stmt
        .query_map(
            params![
                row.dev as i64,
                row.ino as i64,
                row.path,
                row.size_bytes as i64,
                row.mtime_ns
            ],
            |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
        )?
        .collect::<Result<Vec<_>, _>>()?;

    for (old_path, snippet) in candidates {
        match fs::symlink_metadata(&old_path) {
            Err(e) if e.kind() == ErrorKind::NotFound => {
                // Old path is genuinely gone -> safe rename carryover!
                return Ok(Some(snippet));
            }
            _ => {
                // Still exists on disk -> hardlink, do NOT carry over or steal!
            }
        }
    }
    Ok(None)
}

fn upsert_file_row(
    tx: &rusqlite::Transaction<'_>,
    row: &IndexRow,
    indexed_at: i64,
) -> Result<(), FileError> {
    let rowid: i64 = tx.query_row(
        "INSERT INTO files(path, dir, name, stem_tokens, ext, kind, size_bytes, mtime_ns, dev, ino, is_dir, indexed_at)
         VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
         ON CONFLICT(path) DO UPDATE SET
            dir = excluded.dir,
            name = excluded.name,
            stem_tokens = excluded.stem_tokens,
            ext = excluded.ext,
            kind = excluded.kind,
            size_bytes = excluded.size_bytes,
            mtime_ns = excluded.mtime_ns,
            dev = excluded.dev,
            ino = excluded.ino,
            is_dir = excluded.is_dir,
            indexed_at = excluded.indexed_at
         RETURNING rowid",
        params![
            row.path,
            row.dir,
            row.name,
            row.stem_tokens,
            row.ext,
            row.kind.as_str(),
            row.size_bytes as i64,
            row.mtime_ns,
            row.dev as i64,
            row.ino as i64,
            i64::from(row.is_dir),
            indexed_at,
        ],
        |r| r.get(0),
    )?;
    tx.execute("DELETE FROM files_fts WHERE rowid = ?1", params![rowid])?;
    tx.execute(
        "INSERT INTO files_fts(rowid, path, name, stem_tokens, dir, kind) VALUES(?1, ?2, ?3, ?4, ?5, ?6)",
        params![
            rowid,
            row.path,
            row.name,
            row.stem_tokens,
            row.dir,
            row.kind.as_str()
        ],
    )?;
    Ok(())
}

pub(super) fn upsert_snippet_row(
    tx: &rusqlite::Transaction<'_>,
    path: &str,
    mtime_ns: i64,
    size_bytes: u64,
    snippet: &str,
) -> Result<(), FileError> {
    let cleaned = truncate_chars(&sanitize_text_output(snippet), MAX_STORED_SNIPPET_CHARS);
    let rowid: i64 = tx.query_row(
        "INSERT INTO file_snippets(path, mtime_ns, size_bytes, snippet)
         VALUES(?1, ?2, ?3, ?4)
         ON CONFLICT(path) DO UPDATE SET
            mtime_ns = excluded.mtime_ns,
            size_bytes = excluded.size_bytes,
            snippet = excluded.snippet
         RETURNING rowid",
        params![path, mtime_ns, size_bytes as i64, cleaned],
        |r| r.get(0),
    )?;
    tx.execute(
        "DELETE FROM file_snippets_fts WHERE rowid = ?1",
        params![rowid],
    )?;
    tx.execute(
        "INSERT INTO file_snippets_fts(rowid, path, snippet) VALUES(?1, ?2, ?3)",
        params![rowid, path, cleaned],
    )?;
    Ok(())
}

// ============================================================================
// Bounded Document Snippet Extraction (O_NOFOLLOW | O_NONBLOCK + Hardened `bwrap` pdftotext)
// ============================================================================

/// Opens a regular file without following symlinks and without blocking on FIFOs/named pipes.
pub(super) fn open_file_nofollow(path: &Path) -> Result<File, FileError> {
    fs_safe::open_file_nofollow(path).map_err(|e| {
        if fs_safe::is_eloop(&e) {
            FileError::PathRejected(format!("refusing to follow symlink '{}'", path.display()))
        } else if e.kind() == ErrorKind::InvalidData {
            FileError::PathRejected(format!("refusing non-regular file '{}'", path.display()))
        } else {
            FileError::Io(e)
        }
    })
}

pub(super) fn extract_plaintext_snippet(path: &Path) -> Option<String> {
    let mut file = open_file_nofollow(path).ok()?;
    let mut buf = vec![0u8; MAX_PLAINTEXT_SNIPPET_BYTES];
    let n = read_bounded(&mut file, &mut buf).ok()?;
    let slice = &buf[..n];
    let sniff_len = n.min(512);
    if slice[..sniff_len].contains(&0) {
        return None;
    }
    let raw = String::from_utf8_lossy(slice);
    let cleaned = sanitize_text_output(&raw).trim().to_string();
    if cleaned.is_empty() {
        None
    } else {
        Some(truncate_chars(&cleaned, MAX_STORED_SNIPPET_CHARS))
    }
}

pub(super) fn read_bounded<R: Read>(reader: &mut R, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut total = 0;
    while total < buf.len() {
        match reader.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

pub(super) fn resolve_pdftotext_bin() -> Option<PathBuf> {
    static PDFTOTEXT_BIN: OnceLock<Option<PathBuf>> = OnceLock::new();
    PDFTOTEXT_BIN
        .get_or_init(|| {
            for candidate in ["/usr/bin/pdftotext", "/bin/pdftotext"] {
                let p = PathBuf::from(candidate);
                if is_executable_file(&p) {
                    return Some(p);
                }
            }
            find_in_path("pdftotext")
        })
        .clone()
}

pub(super) fn build_bwrap_pdftotext_args(pdftotext_bin: &Path) -> Vec<std::ffi::OsString> {
    let mut args: Vec<std::ffi::OsString> = [
        "--unshare-net",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--cap-drop",
        "ALL",
        "--die-with-parent",
        "--new-session",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--ro-bind",
        "/usr",
        "/usr",
    ]
    .into_iter()
    .map(std::ffi::OsString::from)
    .collect();

    for sys_item in ["/lib", "/lib64", "/bin", "/etc/ld.so.cache", "/etc/fonts"] {
        if Path::new(sys_item).exists() {
            args.push(std::ffi::OsString::from("--ro-bind"));
            args.push(std::ffi::OsString::from(sys_item));
            args.push(std::ffi::OsString::from(sys_item));
        }
    }

    args.push(std::ffi::OsString::from("--"));
    args.push(pdftotext_bin.as_os_str().to_os_string());
    for a in ["-f", "1", "-l", "10", "-nopgbrk", "-", "-"] {
        args.push(std::ffi::OsString::from(a));
    }
    args
}

/// Extracts up to `32 KiB` of text from pages 1..=10 of a PDF STRICTLY inside unprivileged `bwrap`.
///
/// Opens `pdf_path` with `O_NOFOLLOW | O_NONBLOCK`, validates regular-file status & size cap,
/// passes the opened file descriptor directly on `stdin` (eliminating path symlink TOCTOU), mounts
/// only minimal `/usr` + conditional `/lib`/`/lib64`/`/bin`/`/etc/ld.so.cache`/`/etc/fonts` (never
/// whole `/etc`), isolates net/pid/ipc/uts + `--cap-drop ALL`, enforces `512 MiB` `RLIMIT_AS` in
/// `pre_exec`, and enforces a hard `2s` process-group timeout. Never runs unsandboxed `pdftotext`.
pub fn extract_pdf_snippet_bwrap(pdf_path: &Path) -> Option<String> {
    extract_pdf_snippet_bwrap_capped(pdf_path, DEFAULT_MAX_PDF_BYTES)
}

fn extract_pdf_snippet_bwrap_capped(pdf_path: &Path, max_pdf_bytes: u64) -> Option<String> {
    let bwrap_bin = probe_bwrap_available()?;
    let pdftotext_bin = resolve_pdftotext_bin()?;

    let pdf_file = open_file_nofollow(pdf_path).ok()?;
    let meta = pdf_file.metadata().ok()?;
    if !meta.is_file() || meta.len() > max_pdf_bytes {
        return None;
    }

    let bwrap_args = build_bwrap_pdftotext_args(&pdftotext_bin);

    let mut cmd = StdCommand::new(&bwrap_bin);
    cmd.env_clear()
        .env("PATH", "/usr/bin:/bin")
        .stdin(Stdio::from(pdf_file))
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .process_group(0)
        .args(&bwrap_args);

    #[cfg(target_os = "linux")]
    {
        // SAFETY: `pre_exec` invokes only async-signal-safe `setrlimit(2)` before `execve` to cap
        // virtual memory against PDF decompression bombs.
        unsafe {
            cmd.pre_exec(|| fs_safe::set_rlimit_as(PDFTOTEXT_RLIMIT_AS_BYTES));
        }
    }

    let mut child = cmd.spawn().ok()?;
    let pid = child.id() as i32;
    let mut stdout = child.stdout.take()?;

    let reader_handle = std::thread::spawn(move || {
        let mut buf = vec![0u8; MAX_PDF_STDOUT_BYTES];
        let mut total = 0usize;
        let mut drain = [0u8; 4096];
        loop {
            if total < buf.len() {
                match stdout.read(&mut buf[total..]) {
                    Ok(0) => break,
                    Ok(n) => total += n,
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            } else {
                // Drain remaining bytes without storing past 32 KiB cap.
                match stdout.read(&mut drain) {
                    Ok(0) => break,
                    Ok(_) => {}
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        }
        buf.truncate(total);
        buf
    });

    let deadline = Instant::now() + PDFTOTEXT_TIMEOUT;
    let mut timed_out = false;
    loop {
        match child.try_wait() {
            Ok(Some(_status)) => break,
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    kill_process_group(pid);
                    let _ = child.wait();
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(_) => {
                kill_process_group(pid);
                let _ = child.wait();
                timed_out = true;
                break;
            }
        }
    }

    let raw_bytes = reader_handle.join().ok()?;
    if timed_out || raw_bytes.is_empty() {
        return None;
    }
    let text = String::from_utf8_lossy(&raw_bytes);
    let cleaned = sanitize_text_output(&text).trim().to_string();
    if cleaned.is_empty() {
        None
    } else {
        Some(truncate_chars(&cleaned, MAX_STORED_SNIPPET_CHARS))
    }
}
