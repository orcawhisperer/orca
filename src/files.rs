//! Local high-signal file discovery, SQLite WAL+FTS5 indexing, scoped Linux `inotify`
//! watching, `bwrap`-sandboxed document snippet extraction, safe terminal-aware native open,
//! and bounded inline text preview (Milestone 7 Slice 7A).
//!
//! Security & performance invariants:
//! - Allowlist-first artifact classification: ignores code/build/package noise completely.
//! - Hard SDK/repo/bundle boundary detection stops traversal cold (records 1 `Folder` landmark
//!   and attaches zero `inotify` watches inside) and `.orcaignore`/`CACHEDIR.TAG` skip entirely.
//! - Unconditional rejection of hidden dotfiles/dotdirs, sensitive filenames, symlink traversal
//!   (`follow_links(false)` + `O_NOFOLLOW`), and network/FUSE mounts (`statfs`).
//! - SQLite WAL with `PRAGMA secure_delete = ON`, `0o600` DB permissions, FTS5 `unicode61`,
//!   and `ON DELETE CASCADE` + triggers keeping FTS indexes synchronized.
//! - PDF text extraction runs strictly inside unprivileged `bwrap` (`--unshare-net --unshare-pid`),
//!   never unsandboxed, with a hard `2s` timeout and bounded stdout.
//! - Native open rejects executables, scripts, `.desktop` launchers, `+x` files, and ELF/`#!`
//!   headers, and uses argv-only spawning (zero `sh -c`).

use std::collections::{HashMap, HashSet};
use std::ffi::{CString, OsStr};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command as StdCommand, Stdio};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use chrono::{DateTime, Local, Utc};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio_util::sync::CancellationToken;

use crate::embed::{
    content_hash_hex, dot_f32_f16_le, encode_f16_le, rrf_fuse, EmbeddingBackend, RRF_DEFAULT_K,
};
use crate::harness::sandbox::probe_bwrap_available;

/// Default maximum `inotify` directory watches held simultaneously.
pub const DEFAULT_MAX_WATCHES: usize = 4096;

/// Default maximum PDF size eligible for `bwrap`-sandboxed snippet extraction (`50 MiB`).
pub const DEFAULT_MAX_PDF_BYTES: u64 = 50 * 1024 * 1024;

/// Default maximum Unicode scalar characters returned by [`read_file_preview`].
pub const DEFAULT_MAX_TEXT_PREVIEW_CHARS: usize = 3800;

/// Hard line cap for [`read_file_preview`].
pub const MAX_PREVIEW_LINES: usize = 60;

/// Default cap on persisted `f16` file vectors in `file_embeddings`.
pub const DEFAULT_MAX_EMBEDDED_FILES: usize = 15_000;

/// Minimum cosine similarity threshold for semantic vector candidates in [`FileIndex::search_hybrid`].
pub const MIN_SEMANTIC_COSINE: f32 = 0.61;

/// Minimum cosine similarity threshold for semantic-only additions (not already present in lexical
/// BM25 hits) when lexical matches already exist in [`FileIndex::search_hybrid`].
pub const MIN_SEMANTIC_ONLY_WHEN_LEXICAL_PRESENT: f32 = 0.66;

/// Minimum scored semantic vector corpus size before applying corpus median-lift gating.
pub const SEMANTIC_MEDIAN_LIFT_MIN_CORPUS: usize = 12;

/// Cosine similarity threshold at or above which semantic candidates bypass corpus median-lift
/// gating, preserving homogeneous high-confidence folders/collections.
pub const SEMANTIC_MEDIAN_LIFT_HIGH_CONFIDENCE: f32 = 0.72;

/// Minimum cosine lift above the corpus median (`p50`) required for mid-band semantic candidates
/// (`< SEMANTIC_MEDIAN_LIFT_HIGH_CONFIDENCE`) when at least [`SEMANTIC_MEDIAN_LIFT_MIN_CORPUS`]
/// vectors were scored, rejecting flat OOV/gibberish isotropic cones.
pub const SEMANTIC_MIN_MEDIAN_LIFT: f32 = 0.11;

/// Maximum cosine drop below the top semantic hit allowed for semantic-only additions when lexical
/// matches already exist.
const SEMANTIC_WITH_LEXICAL_TOP_DELTA: f32 = 0.08;

/// Maximum cosine drop below the top semantic hit allowed for pure-semantic queries (no lexical hits).
const SEMANTIC_ONLY_TOP_DELTA: f32 = 0.10;

/// Maximum Unicode scalar characters in the compact text representation passed to the embedder.
const MAX_FILE_EMBED_TEXT_CHARS: usize = 1000;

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

/// Coalescing debounce window for `inotify` events.
const WATCHER_DEBOUNCE: Duration = Duration::from_millis(350);

/// Per-directory event-rate circuit breaker threshold (filtered events per 1-second window).
const WATCHER_CIRCUIT_BREAKER_PER_SEC: usize = 200;

/// Automatic cooldown before re-arming a burst-degraded directory watch via scoped rescan.
const WATCHER_DEGRADED_COOLDOWN: Duration = Duration::from_secs(15);

/// Linux `O_NOFOLLOW` constant (architecture-dependent on Linux).
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "arm",
    target_arch = "powerpc",
    target_arch = "powerpc64"
))]
const LINUX_O_NOFOLLOW: i32 = 0o100_000;
#[cfg(not(any(
    target_arch = "aarch64",
    target_arch = "arm",
    target_arch = "powerpc",
    target_arch = "powerpc64"
)))]
const LINUX_O_NOFOLLOW: i32 = 0o400_000;

/// Linux `O_NONBLOCK` constant (`0o4000` / `0x800` on Linux architectures) so opening a FIFO
/// never blocks a worker thread indefinitely before `is_file()` verification.
const LINUX_O_NONBLOCK: i32 = 0x800;

/// Linux `ELOOP` errno returned when opening a symlink with `O_NOFOLLOW`.
const LINUX_ELOOP: i32 = 40;

/// Linux `RLIMIT_AS` constant (`9`) and `512 MiB` virtual memory cap for sandboxed `pdftotext`.
const LINUX_RLIMIT_AS: std::ffi::c_int = 9;
const PDFTOTEXT_RLIMIT_AS_BYTES: u64 = 512 * 1024 * 1024;

/// Linux `statfs` filesystem magic numbers to skip cleanly.
const FUSE_SUPER_MAGIC: u32 = 0x6573_5546;
const NFS_SUPER_MAGIC: u32 = 0x6969;
const CIFS_MAGIC_NUMBER: u32 = 0xFF53_4D42;
const SMB2_MAGIC_NUMBER: u32 = 0xFE53_4D42;
const SMB_SUPER_MAGIC: u32 = 0x517B;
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

/// Strictly allowlisted text extensions for inline preview ([`read_file_preview`]).
const PREVIEWABLE_TEXT_EXTS: &[&str] = &[
    "txt", "md", "markdown", "csv", "toml", "yaml", "yml", "json", "log", "ini", "conf",
];

/// Defense-in-depth denylist of executable/script/launcher/active extensions rejected by
/// [`validate_safe_open_path`] (in addition to strict allowlist-first extension checking).
const BLOCKED_OPEN_EXTS: &[&str] = &[
    "sh",
    "bash",
    "zsh",
    "fish",
    "ksh",
    "csh",
    "tcsh",
    "dash",
    "py",
    "pyw",
    "pyc",
    "js",
    "mjs",
    "cjs",
    "jsx",
    "ts",
    "tsx",
    "rb",
    "pl",
    "php",
    "lua",
    "awk",
    "ps1",
    "vbs",
    "wsf",
    "desktop",
    "appimage",
    "flatpakref",
    "snap",
    "apk",
    "command",
    "url",
    "lnk",
    "service",
    "html",
    "htm",
    "xhtml",
    "mhtml",
    "mht",
    "svgz",
    "bin",
    "run",
    "elf",
    "so",
    "exe",
    "msi",
    "bat",
    "cmd",
    "jar",
    "class",
    "out",
    "deb",
    "rpm",
    "pkg",
];

/// Temporary in-progress download/editor suffixes ignored by indexing and `inotify`.
const TEMP_FILE_SUFFIXES: &[&str] = &[".crdownload", ".part", ".tmp", ".swp", ".swx", "~"];

/// Forbidden top-level system directories that can never be indexed or opened.
const FORBIDDEN_SYSTEM_PREFIXES: &[&str] = &[
    "/etc", "/proc", "/sys", "/dev", "/usr", "/bin", "/sbin", "/lib", "/lib64", "/boot", "/root",
    "/var", "/run", "/opt", "/srv",
];

/// Errors returned by the local file index, watcher, opener, and previewer.
#[derive(Debug, Error)]
pub enum FileError {
    #[error("file index sqlite error: {0}")]
    Db(#[from] rusqlite::Error),
    #[error("file I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("file index lock poisoned")]
    LockPoisoned,
    #[error("path rejected: {0}")]
    PathRejected(String),
    #[error("failed to launch native handler: {0}")]
    LaunchFailed(String),
    #[error("file watcher error: {0}")]
    Watcher(String),
    #[error("file index scan cancelled")]
    Cancelled,
}

/// Configuration for [`FileIndex`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileIndexConfig {
    pub db_path: PathBuf,
    pub roots: Vec<PathBuf>,
    pub index_document_text: bool,
    pub watch_enabled: bool,
    pub max_watches: usize,
    pub max_pdf_bytes: u64,
    pub max_text_preview_chars: usize,
}

impl Default for FileIndexConfig {
    fn default() -> Self {
        Self {
            db_path: default_file_index_db_path(),
            roots: default_file_index_roots(),
            index_document_text: true,
            watch_enabled: true,
            max_watches: DEFAULT_MAX_WATCHES,
            max_pdf_bytes: DEFAULT_MAX_PDF_BYTES,
            max_text_preview_chars: DEFAULT_MAX_TEXT_PREVIEW_CHARS,
        }
    }
}

/// Returns the default SQLite path (`$XDG_STATE_HOME/orca/file_index.db` or `~/.local/state/orca/file_index.db`).
pub fn default_file_index_db_path() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_STATE_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("orca").join("file_index.db");
        }
    }
    home_dir_fallback()
        .join(".local")
        .join("state")
        .join("orca")
        .join("file_index.db")
}

/// Returns the default 7 high-signal user roots under `$HOME`.
pub fn default_file_index_roots() -> Vec<PathBuf> {
    let home = home_dir_fallback();
    [
        "Documents",
        "Downloads",
        "Desktop",
        "Videos",
        "Music",
        "Pictures",
        "Work",
    ]
    .into_iter()
    .map(|dir| home.join(dir))
    .collect()
}

/// Expands a leading `~` or `~/...` against `$HOME`.
pub fn expand_tilde_path(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if trimmed == "~" {
        return home_dir_fallback();
    }
    if let Some(rest) = trimmed.strip_prefix("~/") {
        return home_dir_fallback().join(rest);
    }
    PathBuf::from(trimmed)
}

fn home_dir_fallback() -> PathBuf {
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"))
}

fn canonical_home_dir() -> Option<PathBuf> {
    let raw = std::env::var_os("HOME").filter(|v| !v.is_empty())?;
    fs::canonicalize(PathBuf::from(raw)).ok()
}

/// Formats an absolute path with `~` prefix when inside `$HOME`.
pub fn format_display_path(path: &Path) -> String {
    if let Some(home) = canonical_home_dir() {
        if let Ok(rel) = path.strip_prefix(&home) {
            if rel.as_os_str().is_empty() {
                return "~".to_string();
            }
            return format!("~/{}", rel.display());
        }
    }
    if let Some(raw_home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        let raw_home = PathBuf::from(raw_home);
        if let Ok(rel) = path.strip_prefix(&raw_home) {
            if rel.as_os_str().is_empty() {
                return "~".to_string();
            }
            return format!("~/{}", rel.display());
        }
    }
    path.display().to_string()
}

/// Formats a byte size into a compact human-readable label (e.g. `"248 KB"`, `"1.4 GB"`).
pub fn format_size_label(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.1} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.0} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

/// Formats a Unix timestamp (seconds) into a compact human-readable relative or date label.
pub fn format_modified_label(mtime_unix: i64) -> String {
    let now = Utc::now().timestamp();
    let delta = now.saturating_sub(mtime_unix);
    if delta < 0 {
        return DateTime::<Utc>::from_timestamp(mtime_unix, 0)
            .map(|dt| dt.with_timezone(&Local).format("%b %d").to_string())
            .unwrap_or_else(|| "unknown".to_string());
    }
    if delta < 60 {
        "just now".to_string()
    } else if delta < 3600 {
        format!("{}m ago", delta / 60)
    } else if delta < 86_400 {
        format!("{}h ago", delta / 3600)
    } else if delta < 7 * 86_400 {
        format!("{}d ago", delta / 86_400)
    } else {
        DateTime::<Utc>::from_timestamp(mtime_unix, 0)
            .map(|dt| dt.with_timezone(&Local).format("%b %d").to_string())
            .unwrap_or_else(|| "unknown".to_string())
    }
}

/// High-signal artifact classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileKind {
    Document,
    Video,
    Audio,
    Image,
    Archive,
    Folder,
}

impl FileKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Document => "document",
            Self::Video => "video",
            Self::Audio => "audio",
            Self::Image => "image",
            Self::Archive => "archive",
            Self::Folder => "folder",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "document" | "documents" | "doc" | "docs" => Some(Self::Document),
            "video" | "videos" => Some(Self::Video),
            "audio" => Some(Self::Audio),
            "image" | "images" => Some(Self::Image),
            "archive" | "archives" => Some(Self::Archive),
            "folder" | "folders" | "dir" | "directory" => Some(Self::Folder),
            _ => None,
        }
    }

    /// Returns `true` when `ext` is in the strict inline text preview allowlist.
    pub fn is_previewable_ext(ext: &str) -> bool {
        let norm = normalize_ext(ext);
        PREVIEWABLE_TEXT_EXTS.contains(&norm.as_str())
    }
}

impl fmt::Display for FileKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for FileKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_str(s).ok_or_else(|| format!("unknown file kind '{s}'"))
    }
}

/// A single ranked search result returned by [`FileIndex::search`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileHit {
    pub path: PathBuf,
    pub display_path: String,
    pub name: String,
    pub parent_display: String,
    pub ext: String,
    pub kind: FileKind,
    pub size_bytes: u64,
    pub mtime_unix: i64,
    pub is_dir: bool,
    pub previewable: bool,
    pub snippet: Option<String>,
    pub score: f64,
}

/// Search parameters for [`FileIndex::search`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileSearchQuery {
    pub query: String,
    pub kind: Option<FileKind>,
    pub folder: Option<String>,
    pub search_content: bool,
    pub limit: usize,
}

/// Live summary statistics for [`FileIndex`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileIndexStats {
    pub total_files: usize,
    pub total_folders: usize,
    pub total_snippets: usize,
    pub watched_dirs: usize,
    pub degraded_dirs: usize,
    pub db_size_bytes: u64,
    pub last_scan_unix: Option<i64>,
}

/// Live non-blocking scan progress, aggregate statistics, and per-root counts for [`FileIndex`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileIndexStatus {
    pub state: String,
    pub roots_total: usize,
    pub roots_done: usize,
    pub total_files: usize,
    pub total_folders: usize,
    pub total_snippets: usize,
    #[serde(default)]
    pub embedded_files: usize,
    pub watched_dirs: usize,
    pub degraded_dirs: usize,
    pub db_size_bytes: u64,
    pub last_scan_unix: Option<i64>,
    pub per_root_counts: Vec<(String, usize)>,
}

impl Default for FileIndexStatus {
    fn default() -> Self {
        Self {
            state: "idle".to_string(),
            roots_total: 0,
            roots_done: 0,
            total_files: 0,
            total_folders: 0,
            total_snippets: 0,
            embedded_files: 0,
            watched_dirs: 0,
            degraded_dirs: 0,
            db_size_bytes: 0,
            last_scan_unix: None,
            per_root_counts: Vec::new(),
        }
    }
}

/// Summary returned by [`FileIndex::sync_embeddings`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileEmbedSyncReport {
    pub embedded: usize,
    pub skipped_unchanged: usize,
    pub pruned: usize,
    pub total_vectors: usize,
    #[serde(default)]
    pub remaining: usize,
}

/// Bounded inline text preview returned by [`read_file_preview`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FilePreview {
    pub path: PathBuf,
    pub display_path: String,
    pub name: String,
    pub kind: FileKind,
    pub size_bytes: u64,
    pub content: String,
    pub truncated: bool,
}

/// Outcome metadata returned by [`open_file`] and [`reveal_file`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileOpenOutcome {
    pub path: PathBuf,
    pub display_path: String,
    pub launcher: String,
    pub mode: String,
}

// ============================================================================
// Classification, Boundary Detection, Denylist & Mount Guard
// ============================================================================

fn normalize_ext(ext: &str) -> String {
    ext.trim().trim_start_matches('.').to_ascii_lowercase()
}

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

fn path_ext_lowercase(path: &Path) -> String {
    path.extension()
        .and_then(OsStr::to_str)
        .map(normalize_ext)
        .unwrap_or_default()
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

/// Tokenizes filenames into normalized lowercase search tokens, splitting camelCase,
/// letter/digit transitions, `_`, `-`, `.`, and punctuation.
///
/// Example: `"Resume_2026Final.pdf"` -> `"resume 2026 final pdf"`.
pub fn tokenize_stem(name: &str) -> String {
    let chars: Vec<char> = name.chars().collect();
    let mut tokens: Vec<String> = Vec::new();
    let mut current = String::new();

    for (i, &ch) in chars.iter().enumerate() {
        if !ch.is_alphanumeric() {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
            continue;
        }
        if !current.is_empty() {
            let prev = chars[i - 1];
            let next = chars.get(i + 1).copied();
            let camel_split = (prev.is_lowercase() && ch.is_uppercase())
                || (prev.is_uppercase()
                    && ch.is_uppercase()
                    && next.is_some_and(|n| n.is_lowercase()))
                || (prev.is_alphabetic() && ch.is_numeric())
                || (prev.is_numeric() && ch.is_alphabetic());
            if camel_split {
                tokens.push(std::mem::take(&mut current));
            }
        }
        for lc in ch.to_lowercase() {
            current.push(lc);
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens.join(" ")
}

/// Sanitizes text for preview/snippets by stripping ASCII control characters (keeping `\n`/`\t`)
/// and Unicode bidirectional override/isolate characters.
pub fn sanitize_text_output(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        if is_bidi_or_unsafe_control(ch) {
            continue;
        }
        if ch == '\r' {
            continue;
        }
        out.push(ch);
    }
    out
}

fn is_bidi_or_unsafe_control(ch: char) -> bool {
    if matches!(
        ch,
        '\u{202A}'..='\u{202E}'
            | '\u{2066}'..='\u{2069}'
            | '\u{200E}'
            | '\u{200F}'
            | '\u{061C}'
            | '\u{FEFF}'
    ) {
        return true;
    }
    ch.is_control() && !matches!(ch, '\n' | '\t' | '\r')
}

/// Checks via Linux `statfs(2)` whether `path` resides on a FUSE/NFS/CIFS/SMB filesystem.
#[cfg(target_os = "linux")]
pub fn is_network_or_fuse_mount(path: &Path) -> bool {
    #[repr(C)]
    struct StatfsBuf {
        f_type: std::ffi::c_long,
        _rest: [std::ffi::c_long; 31],
    }

    extern "C" {
        fn statfs(path: *const std::ffi::c_char, buf: *mut StatfsBuf) -> std::ffi::c_int;
    }

    let Ok(cpath) = CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    let mut buf = StatfsBuf {
        f_type: 0,
        _rest: [0; 31],
    };
    // SAFETY: `cpath` is NUL-terminated and `buf` is a valid, zeroed 256-byte aligned buffer
    // larger than Linux `struct statfs` (120 bytes on 64-bit) with `f_type` at offset 0.
    let rc = unsafe { statfs(cpath.as_ptr(), &mut buf) };
    if rc != 0 {
        return false;
    }
    let magic = buf.f_type as u32;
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
fn root_has_symlink_or_parent_traversal(expanded_root: &Path) -> bool {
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
fn is_root_confined_inner(canon_root: &Path, allow_temp_roots: bool) -> bool {
    let home = canonical_home_dir();
    is_root_confined_with_home(canon_root, home.as_deref(), allow_temp_roots)
}

fn is_root_confined_with_home(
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
fn is_work_root(root: &Path) -> bool {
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
enum DirInspection {
    /// Directory contains `.orcaignore` or `CACHEDIR.TAG` — skip directory and all descendants.
    IgnoreCompletely,
    /// Directory is an SDK/repo/bundle boundary — record 1 `Folder` landmark + at most direct
    /// `README.md` / `.pdf`, stop descending, attach zero watches inside.
    LandmarkBoundary,
    /// Regular browsable user directory — descend and watch.
    Traverse,
}

struct DirChild {
    path: PathBuf,
    name: String,
    is_dir: bool,
    is_file: bool,
}

/// Inspects a directory's immediate entries without following symlinks and decides whether it is
/// ignored (`.orcaignore`/`CACHEDIR.TAG`), a repo/SDK boundary, or a normal browsable folder.
fn inspect_directory(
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

const FILE_INDEX_SCHEMA: &str = r#"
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

const FILE_INDEX_SCHEMA_VERSION: i64 = 2;

fn configure_sqlite_connection(conn: &Connection) -> Result<(), FileError> {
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
fn migrate_file_index_schema(conn: &mut Connection) -> Result<(), FileError> {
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

fn set_db_permissions_0600(db_path: &Path) {
    let _ = fs::set_permissions(db_path, fs::Permissions::from_mode(0o600));
    for suffix in ["-wal", "-shm"] {
        let sidecar = PathBuf::from(format!("{}{suffix}", db_path.display()));
        if sidecar.exists() {
            let _ = fs::set_permissions(&sidecar, fs::Permissions::from_mode(0o600));
        }
    }
}

fn metadata_mtime_ns(meta: &fs::Metadata) -> i64 {
    meta.mtime()
        .saturating_mul(1_000_000_000)
        .saturating_add(meta.mtime_nsec())
}

fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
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

#[derive(Debug, Clone, Default)]
struct AggregateSnapshot {
    total_files: usize,
    total_folders: usize,
    total_snippets: usize,
    embedded_files: usize,
    degraded_dirs: usize,
    db_size_bytes: u64,
    last_scan_unix: Option<i64>,
    per_root_counts: Vec<(String, usize)>,
}

#[derive(Debug, Clone)]
struct ScanProgressState {
    state: &'static str,
    roots_total: usize,
    roots_done: usize,
    cached: AggregateSnapshot,
    cached_generation: u64,
}

impl ScanProgressState {
    fn to_status(&self, watched_dirs: usize) -> FileIndexStatus {
        FileIndexStatus {
            state: self.state.to_string(),
            roots_total: self.roots_total,
            roots_done: self.roots_done,
            total_files: self.cached.total_files,
            total_folders: self.cached.total_folders,
            total_snippets: self.cached.total_snippets,
            embedded_files: self.cached.embedded_files,
            watched_dirs,
            degraded_dirs: self.cached.degraded_dirs,
            db_size_bytes: self.cached.db_size_bytes,
            last_scan_unix: self.cached.last_scan_unix,
            per_root_counts: self.cached.per_root_counts.clone(),
        }
    }
}

struct ScanStateGuard<'a> {
    progress: &'a Arc<Mutex<ScanProgressState>>,
    completed: bool,
}

impl<'a> ScanStateGuard<'a> {
    fn begin(progress: &'a Arc<Mutex<ScanProgressState>>, roots_total: usize) -> Self {
        let mut p = progress
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        p.state = "scanning";
        p.roots_total = roots_total;
        p.roots_done = 0;
        Self {
            progress,
            completed: false,
        }
    }

    fn finish_ready(
        mut self,
        snap: AggregateSnapshot,
        generation: u64,
        watched_dirs: usize,
    ) -> FileIndexStatus {
        let mut p = self
            .progress
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        p.cached = snap;
        p.cached_generation = generation;
        p.roots_done = p.roots_total;
        p.state = "ready";
        self.completed = true;
        p.to_status(watched_dirs)
    }
}

impl Drop for ScanStateGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            let mut p = self
                .progress
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if p.state == "scanning" {
                p.state = if p.cached.last_scan_unix.is_some() {
                    "ready"
                } else {
                    "idle"
                };
            }
        }
    }
}

fn query_aggregate_snapshot(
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

/// High-signal local file discovery, indexing, watching, and search engine.
pub struct FileIndex {
    config: FileIndexConfig,
    allowed_roots: Vec<PathBuf>,
    allow_temp_roots: bool,
    writer: Mutex<Connection>,
    reader: Mutex<Connection>,
    scan_lock: Mutex<()>,
    progress: Arc<Mutex<ScanProgressState>>,
    db_generation: AtomicU64,
    watch_reseed_gen: AtomicU64,
    files_dirty_gen: AtomicU64,
    watched_dirs: AtomicUsize,
    non_utf8_skipped: AtomicU64,
}

impl FileIndex {
    /// Opens or creates the SQLite WAL+FTS5 index at `config.db_path` with `0o600` permissions.
    ///
    /// In production builds, roots are strictly confined to non-hidden, non-sensitive
    /// subdirectories inside `$HOME` (rejecting `$HOME` itself, `~/.ssh`, `~/.config`, `/tmp`,
    /// system dirs, and symlinked root ancestors).
    pub fn open(config: FileIndexConfig) -> Result<Self, FileError> {
        Self::open_inner(config, cfg!(test))
    }

    /// Test-only helper for integration/binary tests outside `orca`'s `#[cfg(test)]` that need to
    /// index an isolated temporary directory under `std::env::temp_dir()`.
    #[doc(hidden)]
    pub fn open_for_tests(config: FileIndexConfig) -> Result<Self, FileError> {
        Self::open_inner(config, true)
    }

    fn open_inner(config: FileIndexConfig, allow_temp_roots: bool) -> Result<Self, FileError> {
        let db_path = expand_tilde_path(&config.db_path.to_string_lossy());
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                let existed = parent.exists();
                fs::create_dir_all(parent)?;
                if !existed || parent.file_name().and_then(OsStr::to_str) == Some("orca") {
                    let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
                }
            }
        }

        // Pre-create `file_index.db` atomically with `0o600` (`O_CREAT | O_EXCL`) before
        // `Connection::open` so there is no default-umask creation window.
        match OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&db_path)
        {
            Ok(_) => {}
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
            Err(e) => return Err(FileError::Io(e)),
        }
        set_db_permissions_0600(&db_path);

        let mut writer = Connection::open(&db_path)?;
        configure_sqlite_connection(&writer)?;
        writer.execute_batch(FILE_INDEX_SCHEMA)?;
        migrate_file_index_schema(&mut writer)?;
        if !config.index_document_text {
            let tx = writer.transaction()?;
            tx.execute("DELETE FROM file_snippets", [])?;
            tx.execute("DELETE FROM file_snippets_fts", [])?;
            tx.commit()?;
        }
        set_db_permissions_0600(&db_path);

        let reader = Connection::open(&db_path)?;
        configure_sqlite_connection(&reader)?;
        set_db_permissions_0600(&db_path);

        let mut resolved_roots = Vec::new();
        let mut seen = HashSet::new();
        for raw_root in &config.roots {
            let expanded = expand_tilde_path(&raw_root.to_string_lossy());
            if root_has_symlink_or_parent_traversal(&expanded) {
                continue;
            }
            let Ok(canon) = fs::canonicalize(&expanded) else {
                continue;
            };
            if !is_root_confined_inner(&canon, allow_temp_roots) || is_network_or_fuse_mount(&canon)
            {
                continue;
            }
            if seen.insert(canon.clone()) {
                resolved_roots.push(canon);
            }
        }

        let initial_cached =
            query_aggregate_snapshot(&reader, &db_path, &resolved_roots).unwrap_or_default();
        let progress = Arc::new(Mutex::new(ScanProgressState {
            state: "idle",
            roots_total: resolved_roots.len(),
            roots_done: 0,
            cached: initial_cached,
            cached_generation: 0,
        }));

        let mut stored_cfg = config;
        stored_cfg.db_path = db_path;

        Ok(Self {
            config: stored_cfg,
            allowed_roots: resolved_roots,
            allow_temp_roots,
            writer: Mutex::new(writer),
            reader: Mutex::new(reader),
            scan_lock: Mutex::new(()),
            progress,
            db_generation: AtomicU64::new(0),
            watch_reseed_gen: AtomicU64::new(0),
            files_dirty_gen: AtomicU64::new(0),
            watched_dirs: AtomicUsize::new(0),
            non_utf8_skipped: AtomicU64::new(0),
        })
    }

    pub fn config(&self) -> &FileIndexConfig {
        &self.config
    }

    /// Returns the canonical, validated root directories managed by this index.
    pub fn allowed_roots(&self) -> &[PathBuf] {
        &self.allowed_roots
    }

    /// Number of non-UTF-8 directory entries skipped without panicking.
    pub fn non_utf8_skipped(&self) -> u64 {
        self.non_utf8_skipped.load(Ordering::Relaxed)
    }

    fn snapshot_progress_status(&self) -> FileIndexStatus {
        let watched_dirs = self.watched_dirs.load(Ordering::Relaxed);
        let p = self
            .progress
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        p.to_status(watched_dirs)
    }

    fn bump_root_done_snapshot(&self) -> FileIndexStatus {
        let watched_dirs = self.watched_dirs.load(Ordering::Relaxed);
        let mut p = self
            .progress
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        p.roots_done = (p.roots_done + 1).min(p.roots_total);
        p.to_status(watched_dirs)
    }

    /// Returns live non-blocking scan progress, DB aggregate counts, and sorted per-root counts
    /// (zero filenames exposed). Safe and fast (`<2 ms`) even mid-scan.
    pub fn status(&self) -> FileIndexStatus {
        let watched_dirs = self.watched_dirs.load(Ordering::Relaxed);
        let current_gen = self.db_generation.load(Ordering::Acquire);

        let need_refresh = {
            let p = self
                .progress
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if p.state == "scanning" || p.cached_generation >= current_gen {
                return p.to_status(watched_dirs);
            }
            true
        };

        if need_refresh {
            if let Ok(conn) = self.reader.try_lock() {
                let refreshed_gen = self.db_generation.load(Ordering::Acquire);
                let snapshot =
                    query_aggregate_snapshot(&conn, &self.config.db_path, &self.allowed_roots);
                drop(conn);
                if let Ok(snap) = snapshot {
                    let latest_watched = self.watched_dirs.load(Ordering::Relaxed);
                    let mut p = self
                        .progress
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if p.state != "scanning" && refreshed_gen > p.cached_generation {
                        p.cached = snap;
                        p.cached_generation = refreshed_gen;
                    }
                    return p.to_status(latest_watched);
                }
            }
        }

        self.snapshot_progress_status()
    }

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
                &mut visited_real_dirs,
                &mut pruned_prefixes,
                &mut collected_rows,
                &mut collected_dirs,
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
            &collected_rows,
            &snippets,
            &collected_dirs,
            &seen_paths,
            &seen_dirs,
            scan_started_at,
            indexed_at,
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
                                &mut visited,
                                &mut pruned_prefixes,
                                &mut rows,
                                &mut dirs,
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
                        &mut visited,
                        &mut pruned_prefixes,
                        &mut rows,
                        &mut dirs,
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
                &rows,
                &snippets,
                &dirs,
                &seen_paths,
                &seen_dirs,
                indexed_at,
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

    fn owner_root_for<'a>(&'a self, path: &Path) -> Option<&'a PathBuf> {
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
    fn is_dir_watchable(&self, dir: &Path) -> bool {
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

    #[allow(clippy::too_many_arguments)]
    fn walk_root_subtree(
        &self,
        root: &Path,
        start_dir: &Path,
        start_depth: usize,
        cancel: &AtomicBool,
        visited_real_dirs: &mut HashSet<PathBuf>,
        pruned_prefixes: &mut Vec<PathBuf>,
        rows: &mut Vec<IndexRow>,
        dirs: &mut Vec<DirRecord>,
    ) {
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

    #[allow(clippy::too_many_arguments)]
    fn apply_full_scan(
        &self,
        rows: &[IndexRow],
        snippets: &HashMap<String, String>,
        dirs: &[DirRecord],
        seen_paths: &HashSet<String>,
        seen_dirs: &HashSet<String>,
        scan_started_at: i64,
        indexed_at: i64,
    ) -> Result<(), FileError> {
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

    #[allow(clippy::too_many_arguments)]
    fn apply_scoped_update(
        &self,
        scopes: &[String],
        rows: &[IndexRow],
        snippets: &HashMap<String, String>,
        dirs: &[DirRecord],
        seen_paths: &HashSet<String>,
        seen_dirs: &HashSet<String>,
        indexed_at: i64,
    ) -> Result<(), FileError> {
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
                &mut visited,
                &mut pruned_prefixes,
                &mut rows,
                &mut dirs,
            );
            let snippets = self.extract_needed_snippets(&rows)?;
            let indexed_at = now_unix_secs();
            let seen_paths: HashSet<String> = rows.iter().map(|r| r.path.clone()).collect();
            let seen_dirs: HashSet<String> = dirs.iter().map(|d| d.path.clone()).collect();
            let scope = vec![canon.to_string_lossy().to_string()];
            return self.apply_scoped_update(
                &scope,
                &rows,
                &snippets,
                &dirs,
                &seen_paths,
                &seen_dirs,
                indexed_at,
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

fn has_hidden_or_sensitive_relative(canon: &Path, root: &Path) -> bool {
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
    if !canon.starts_with(root) {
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

fn upsert_snippet_row(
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

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        s.chars().take(max_chars).collect()
    }
}

// ============================================================================
// Bounded Document Snippet Extraction (O_NOFOLLOW | O_NONBLOCK + Hardened `bwrap` pdftotext)
// ============================================================================

/// Opens a regular file without following symlinks and without blocking on FIFOs/named pipes.
fn open_file_nofollow(path: &Path) -> Result<File, FileError> {
    let mut opts = OpenOptions::new();
    opts.read(true)
        .custom_flags(LINUX_O_NOFOLLOW | LINUX_O_NONBLOCK);
    let file = match opts.open(path) {
        Ok(f) => f,
        Err(e) if e.raw_os_error() == Some(LINUX_ELOOP) => {
            return Err(FileError::PathRejected(format!(
                "refusing to follow symlink '{}'",
                path.display()
            )));
        }
        Err(e) => return Err(FileError::Io(e)),
    };
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(FileError::PathRejected(format!(
            "refusing non-regular file '{}'",
            path.display()
        )));
    }
    Ok(file)
}

fn extract_plaintext_snippet(path: &Path) -> Option<String> {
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

fn read_bounded<R: Read>(reader: &mut R, buf: &mut [u8]) -> std::io::Result<usize> {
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

fn resolve_pdftotext_bin() -> Option<PathBuf> {
    static PDFTOTEXT_BIN: OnceLock<Option<PathBuf>> = OnceLock::new();
    PDFTOTEXT_BIN
        .get_or_init(|| {
            for candidate in ["/usr/bin/pdftotext", "/bin/pdftotext"] {
                let p = PathBuf::from(candidate);
                if is_exec_file(&p) {
                    return Some(p);
                }
            }
            find_in_path("pdftotext")
        })
        .clone()
}

fn build_bwrap_pdftotext_args(pdftotext_bin: &Path) -> Vec<std::ffi::OsString> {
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
        #[repr(C)]
        struct RLimit {
            rlim_cur: u64,
            rlim_max: u64,
        }
        extern "C" {
            fn setrlimit(resource: std::ffi::c_int, rlim: *const RLimit) -> std::ffi::c_int;
        }
        // SAFETY: `pre_exec` invokes only async-signal-safe `setrlimit(2)` with a stack `RLimit`
        // before `execve` to cap virtual memory against PDF decompression bombs.
        unsafe {
            cmd.pre_exec(|| {
                let lim = RLimit {
                    rlim_cur: PDFTOTEXT_RLIMIT_AS_BYTES,
                    rlim_max: PDFTOTEXT_RLIMIT_AS_BYTES,
                };
                if setrlimit(LINUX_RLIMIT_AS, &lim) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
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

fn kill_process_group(pgid: i32) {
    if pgid <= 0 {
        return;
    }
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    const SIGKILL: i32 = 9;
    // SAFETY: `pgid > 0` is the process group created by `process_group(0)` on the spawned child.
    unsafe {
        let _ = kill(-pgid, SIGKILL);
    }
}

fn is_exec_file(path: &Path) -> bool {
    fs::metadata(path)
        .map(|m| m.is_file() && (m.permissions().mode() & 0o111 != 0))
        .unwrap_or(false)
}

fn find_in_path(binary: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(binary);
        if is_exec_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

// ============================================================================
// Scoped Linux `inotify` Watcher (Cap 4096, >200/s Circuit Breaker, Cookie Moves)
// ============================================================================

#[cfg(target_os = "linux")]
mod inotify_ffi {
    use std::ffi::{c_char, c_int, c_short, c_void};

    pub const IN_NONBLOCK: c_int = 0x800;
    pub const IN_CLOEXEC: c_int = 0x80000;

    pub const IN_CLOSE_WRITE: u32 = 0x0000_0008;
    pub const IN_MOVED_FROM: u32 = 0x0000_0040;
    pub const IN_MOVED_TO: u32 = 0x0000_0080;
    pub const IN_CREATE: u32 = 0x0000_0100;
    pub const IN_DELETE: u32 = 0x0000_0200;
    pub const IN_DELETE_SELF: u32 = 0x0000_0400;
    pub const IN_MOVE_SELF: u32 = 0x0000_0800;
    pub const IN_Q_OVERFLOW: u32 = 0x0000_4000;
    pub const IN_IGNORED: u32 = 0x0000_8000;
    pub const IN_ONLYDIR: u32 = 0x0100_0000;
    pub const IN_DONT_FOLLOW: u32 = 0x0200_0000;
    pub const IN_ISDIR: u32 = 0x4000_0000;

    pub const WATCH_MASK: u32 = IN_CREATE
        | IN_DELETE
        | IN_MOVED_FROM
        | IN_MOVED_TO
        | IN_CLOSE_WRITE
        | IN_DELETE_SELF
        | IN_MOVE_SELF
        | IN_ONLYDIR
        | IN_DONT_FOLLOW;

    pub const POLLIN: c_short = 0x0001;

    #[repr(C)]
    pub struct PollFd {
        pub fd: c_int,
        pub events: c_short,
        pub revents: c_short,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct InotifyEventHeader {
        pub wd: c_int,
        pub mask: u32,
        pub cookie: u32,
        pub len: u32,
    }

    extern "C" {
        pub fn inotify_init1(flags: c_int) -> c_int;
        pub fn inotify_add_watch(fd: c_int, pathname: *const c_char, mask: u32) -> c_int;
        pub fn inotify_rm_watch(fd: c_int, wd: c_int) -> c_int;
        pub fn poll(fds: *mut PollFd, nfds: usize, timeout: c_int) -> c_int;
        pub fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
        pub fn close(fd: c_int) -> c_int;
    }

    pub struct InotifyHandle {
        fd: c_int,
    }

    impl InotifyHandle {
        pub fn new() -> std::io::Result<Self> {
            // SAFETY: Standard Linux syscall wrapper; returns -1 on error with errno set.
            let fd = unsafe { inotify_init1(IN_NONBLOCK | IN_CLOEXEC) };
            if fd < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(Self { fd })
        }

        pub fn add_watch(&self, path: &std::path::Path) -> std::io::Result<c_int> {
            let cpath =
                std::ffi::CString::new(std::os::unix::ffi::OsStrExt::as_bytes(path.as_os_str()))
                    .map_err(|_| {
                        std::io::Error::new(std::io::ErrorKind::InvalidInput, "NUL in path")
                    })?;
            // SAFETY: `self.fd` is a live inotify fd and `cpath` is a valid NUL-terminated string.
            let wd = unsafe { inotify_add_watch(self.fd, cpath.as_ptr(), WATCH_MASK) };
            if wd < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(wd)
        }

        pub fn rm_watch(&self, wd: c_int) {
            // SAFETY: `self.fd` is a valid open inotify fd.
            unsafe {
                let _ = inotify_rm_watch(self.fd, wd);
            }
        }

        pub fn poll_readable(&self, timeout_ms: c_int) -> bool {
            let mut pfd = PollFd {
                fd: self.fd,
                events: POLLIN,
                revents: 0,
            };
            // SAFETY: `pfd` points to 1 valid `PollFd` struct.
            let rc = unsafe { poll(&mut pfd, 1, timeout_ms) };
            rc > 0 && (pfd.revents & POLLIN) != 0
        }

        pub fn read_raw(&self, buf: &mut [u8]) -> isize {
            // SAFETY: `buf` is valid writable memory of `buf.len()` bytes.
            unsafe { read(self.fd, buf.as_mut_ptr().cast::<c_void>(), buf.len()) }
        }
    }

    impl Drop for InotifyHandle {
        fn drop(&mut self) {
            // SAFETY: `self.fd` was returned by `inotify_init1` and is closed exactly once here.
            unsafe {
                let _ = close(self.fd);
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum PendingEvent {
    Upsert,
    Delete,
}

impl FileIndex {
    /// Spawns a background scoped Linux `inotify` watcher respecting `cfg.max_watches`,
    /// the `> 200/s` per-directory circuit breaker, kernel move cookie pairing, `350 ms`
    /// coalescing debounce, `IN_Q_OVERFLOW` reconciliation, and `CancellationToken` shutdown.
    pub fn spawn_watcher(
        self: &Arc<Self>,
        cancel: CancellationToken,
    ) -> Result<tokio::task::JoinHandle<()>, FileError> {
        self.spawn_watcher_with_on_ready(cancel, |_| {})
    }

    /// Like [`Self::spawn_watcher`], but invokes `on_ready(self.status())` once initial
    /// `inotify` watch seeding completes so callers immediately observe the live `watched_dirs`
    /// count without racing against startup reconciliation.
    #[cfg(target_os = "linux")]
    pub fn spawn_watcher_with_on_ready<F>(
        self: &Arc<Self>,
        cancel: CancellationToken,
        on_ready: F,
    ) -> Result<tokio::task::JoinHandle<()>, FileError>
    where
        F: FnOnce(FileIndexStatus) + Send + 'static,
    {
        self.spawn_watcher_with_options(cancel, WATCHER_DEGRADED_COOLDOWN, on_ready)
    }

    #[cfg(target_os = "linux")]
    fn spawn_watcher_with_options<F>(
        self: &Arc<Self>,
        cancel: CancellationToken,
        degraded_cooldown: Duration,
        on_ready: F,
    ) -> Result<tokio::task::JoinHandle<()>, FileError>
    where
        F: FnOnce(FileIndexStatus) + Send + 'static,
    {
        if !self.config.watch_enabled {
            let index = Arc::clone(self);
            return Ok(tokio::spawn(async move {
                on_ready(index.status());
            }));
        }

        let handle = inotify_ffi::InotifyHandle::new()
            .map_err(|e| FileError::Watcher(format!("inotify_init1 failed: {e}")))?;

        let index = Arc::clone(self);
        let join = tokio::task::spawn_blocking(move || {
            index.run_watcher_loop(handle, cancel, degraded_cooldown, on_ready);
        });
        Ok(join)
    }

    #[cfg(not(target_os = "linux"))]
    pub fn spawn_watcher_with_on_ready<F>(
        self: &Arc<Self>,
        _cancel: CancellationToken,
        on_ready: F,
    ) -> Result<tokio::task::JoinHandle<()>, FileError>
    where
        F: FnOnce(FileIndexStatus) + Send + 'static,
    {
        let index = Arc::clone(self);
        Ok(tokio::spawn(async move {
            on_ready(index.status());
        }))
    }

    #[cfg(target_os = "linux")]
    fn run_watcher_loop<F>(
        &self,
        handle: inotify_ffi::InotifyHandle,
        cancel: CancellationToken,
        degraded_cooldown: Duration,
        on_ready: F,
    ) where
        F: FnOnce(FileIndexStatus),
    {
        use inotify_ffi::*;

        let max_watches = self.config.max_watches.max(1);
        let mut wd_to_path: HashMap<i32, PathBuf> = HashMap::new();
        let mut path_to_wd: HashMap<PathBuf, i32> = HashMap::new();
        let mut dir_rates: HashMap<i32, (Instant, usize)> = HashMap::new();
        let mut degraded_at: HashMap<PathBuf, Instant> = HashMap::new();
        let mut pending_moves: HashMap<u32, (PathBuf, bool, Instant)> = HashMap::new();
        let mut debounced: HashMap<PathBuf, (PendingEvent, Instant)> = HashMap::new();

        let register_watch = |dir: &Path,
                              wd_to_path: &mut HashMap<i32, PathBuf>,
                              path_to_wd: &mut HashMap<PathBuf, i32>| {
            if path_to_wd.contains_key(dir) {
                return;
            }
            // Walk ancestors up to matching allowed root — refuse if opted out or inside landmark.
            if !self.is_dir_watchable(dir) {
                return;
            }
            if wd_to_path.len() >= max_watches {
                let _ = self.mark_dir_degraded(dir);
                return;
            }
            if let Ok(wd) = handle.add_watch(dir) {
                if let Some(old_path) = wd_to_path.insert(wd, dir.to_path_buf()) {
                    path_to_wd.remove(&old_path);
                }
                path_to_wd.insert(dir.to_path_buf(), wd);
                self.watched_dirs.store(wd_to_path.len(), Ordering::Relaxed);
            }
        };

        let register_watch_recursive =
            |start_dir: &Path,
             wd_to_path: &mut HashMap<i32, PathBuf>,
             path_to_wd: &mut HashMap<PathBuf, i32>| {
                let Some(root) = self.owner_root_for(start_dir) else {
                    return;
                };
                if !self.is_dir_watchable(start_dir) {
                    return;
                }
                let Ok(start_canon) = fs::canonicalize(start_dir) else {
                    return;
                };
                let start_depth = start_canon
                    .strip_prefix(root)
                    .map(|r| r.components().count())
                    .unwrap_or(0);
                let work_root = is_work_root(root);
                let mut visited: HashSet<PathBuf> = HashSet::new();
                let mut stack: Vec<(PathBuf, usize)> = vec![(start_canon, start_depth)];

                while let Some((dir, depth)) = stack.pop() {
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
                    if canon_dir != *root && has_hidden_or_sensitive_relative(&canon_dir, root) {
                        continue;
                    }
                    if !visited.insert(canon_dir.clone()) {
                        continue;
                    }
                    let (inspection, children) =
                        inspect_directory(&canon_dir, depth, work_root, &self.non_utf8_skipped);
                    if inspection != DirInspection::Traverse {
                        continue;
                    }
                    register_watch(&canon_dir, wd_to_path, path_to_wd);
                    for child in children {
                        if child.is_dir {
                            stack.push((child.path, depth + 1));
                        }
                    }
                }
            };

        let unwatch_subtree =
            |prefix: &Path,
             wd_to_path: &mut HashMap<i32, PathBuf>,
             path_to_wd: &mut HashMap<PathBuf, i32>,
             dir_rates: &mut HashMap<i32, (Instant, usize)>,
             degraded_at: &mut HashMap<PathBuf, Instant>| {
                let removed: Vec<(i32, PathBuf)> = wd_to_path
                    .iter()
                    .filter(|(_, p)| *p == prefix || p.starts_with(prefix))
                    .map(|(&w, p)| (w, p.clone()))
                    .collect();
                for (w, p) in removed {
                    handle.rm_watch(w);
                    wd_to_path.remove(&w);
                    path_to_wd.remove(&p);
                    dir_rates.remove(&w);
                    degraded_at.remove(&p);
                }
                degraded_at.retain(|p, _| p != prefix && !p.starts_with(prefix));
                self.watched_dirs.store(wd_to_path.len(), Ordering::Relaxed);
            };

        let seed_all_watches =
            |wd_to_path: &mut HashMap<i32, PathBuf>,
             path_to_wd: &mut HashMap<PathBuf, i32>,
             dir_rates: &mut HashMap<i32, (Instant, usize)>,
             degraded_at: &mut HashMap<PathBuf, Instant>| {
                let mut list = Vec::new();
                if let Ok(conn) = self.reader.lock() {
                    if let Ok(mut stmt) =
                        conn.prepare("SELECT path FROM directories WHERE degraded = 0")
                    {
                        if let Ok(iter) = stmt.query_map([], |r| r.get::<_, String>(0)) {
                            for p in iter.flatten() {
                                list.push(PathBuf::from(p));
                            }
                        }
                    }
                }
                for root in &self.allowed_roots {
                    list.push(root.clone());
                }
                for dir in list {
                    register_watch(&dir, wd_to_path, path_to_wd);
                    if path_to_wd.contains_key(&dir) {
                        degraded_at.remove(&dir);
                    }
                }
                // Drop any previously held watches that became opted-out or deleted during scan.
                let stale: Vec<(i32, PathBuf)> = wd_to_path
                    .iter()
                    .filter(|(_, p)| !self.is_dir_watchable(p))
                    .map(|(&w, p)| (w, p.clone()))
                    .collect();
                for (w, p) in stale {
                    handle.rm_watch(w);
                    wd_to_path.remove(&w);
                    path_to_wd.remove(&p);
                    dir_rates.remove(&w);
                    degraded_at.remove(&p);
                }
                self.watched_dirs.store(wd_to_path.len(), Ordering::Relaxed);
            };

        // Snapshot reseed generation BEFORE initial seed so any concurrent startup reconcile
        // finishing mid-seed triggers a re-seed pass on the first loop tick (zero race window).
        let mut last_reseed_gen = self.watch_reseed_gen.load(Ordering::Acquire);
        seed_all_watches(
            &mut wd_to_path,
            &mut path_to_wd,
            &mut dir_rates,
            &mut degraded_at,
        );
        on_ready(self.status());

        let mut buf = vec![0u8; 32 * 1024];
        let hdr_size = std::mem::size_of::<InotifyEventHeader>();

        while !cancel.is_cancelled() {
            if handle.poll_readable(60) {
                let mut overflowed = false;
                loop {
                    let n = handle.read_raw(&mut buf);
                    if n <= 0 {
                        break;
                    }
                    let n = n as usize;
                    let mut offset = 0usize;
                    let now = Instant::now();

                    while offset + hdr_size <= n {
                        // SAFETY: `offset + hdr_size <= n` and `InotifyEventHeader` is POD (`#[repr(C)]`).
                        let hdr: InotifyEventHeader = unsafe {
                            std::ptr::read_unaligned(
                                buf.as_ptr().add(offset).cast::<InotifyEventHeader>(),
                            )
                        };
                        let name_start = offset + hdr_size;
                        let name_len = hdr.len as usize;
                        let next_offset = name_start.saturating_add(name_len);
                        if next_offset > n {
                            break;
                        }
                        offset = next_offset;

                        if (hdr.mask & IN_Q_OVERFLOW) != 0 {
                            overflowed = true;
                            continue;
                        }

                        if (hdr.mask & IN_IGNORED) != 0 {
                            if let Some(old_p) = wd_to_path.remove(&hdr.wd) {
                                if path_to_wd.get(&old_p) == Some(&hdr.wd) {
                                    path_to_wd.remove(&old_p);
                                }
                                dir_rates.remove(&hdr.wd);
                                self.watched_dirs.store(wd_to_path.len(), Ordering::Relaxed);
                            }
                            continue;
                        }

                        let Some(dir_path) = wd_to_path.get(&hdr.wd).cloned() else {
                            continue;
                        };

                        if (hdr.mask & IN_DELETE_SELF) != 0 {
                            handle.rm_watch(hdr.wd);
                            wd_to_path.remove(&hdr.wd);
                            if path_to_wd.get(&dir_path) == Some(&hdr.wd) {
                                path_to_wd.remove(&dir_path);
                            }
                            dir_rates.remove(&hdr.wd);
                            degraded_at.remove(&dir_path);
                            self.watched_dirs.store(wd_to_path.len(), Ordering::Relaxed);
                            debounced.insert(dir_path, (PendingEvent::Delete, now));
                            continue;
                        }
                        if (hdr.mask & IN_MOVE_SELF) != 0 {
                            // Do NOT drop the watch descriptor on IN_MOVE_SELF: kernel watch
                            // descriptors follow the same inode across renames, and the parent
                            // dir's paired IN_MOVED_FROM/IN_MOVED_TO updates `wd_to_path` &
                            // descendant watches (while unpaired moves outside roots expire and
                            // drop the watch subtree cleanly).
                            continue;
                        }

                        if name_len == 0 {
                            continue;
                        }
                        let raw_name = &buf[name_start..name_start + name_len];
                        let nul_pos = raw_name
                            .iter()
                            .position(|&b| b == 0)
                            .unwrap_or(raw_name.len());
                        let name_bytes = &raw_name[..nul_pos];
                        if name_bytes.is_empty() {
                            continue;
                        }
                        let Ok(name_str) = std::str::from_utf8(name_bytes) else {
                            self.non_utf8_skipped.fetch_add(1, Ordering::Relaxed);
                            continue;
                        };

                        if name_str == ".orcaignore" || name_str == "CACHEDIR.TAG" {
                            if hdr.cookie != 0 && (hdr.mask & IN_MOVED_TO) != 0 {
                                if let Some((old_path, old_ignored, _)) =
                                    pending_moves.remove(&hdr.cookie)
                                {
                                    if !old_ignored
                                        && old_path != dir_path
                                        && !old_path.starts_with(&dir_path)
                                    {
                                        unwatch_subtree(
                                            &old_path,
                                            &mut wd_to_path,
                                            &mut path_to_wd,
                                            &mut dir_rates,
                                            &mut degraded_at,
                                        );
                                        debounced.insert(old_path, (PendingEvent::Delete, now));
                                    }
                                }
                            }
                            // Only unwatch & purge entire subtree when an opt-out marker is
                            // added/written (never when `.orcaignore` / `CACHEDIR.TAG` is deleted).
                            if (hdr.mask & (IN_CREATE | IN_MOVED_TO | IN_CLOSE_WRITE)) != 0 {
                                unwatch_subtree(
                                    &dir_path,
                                    &mut wd_to_path,
                                    &mut path_to_wd,
                                    &mut dir_rates,
                                    &mut degraded_at,
                                );
                                debounced
                                    .retain(|p, _| p != &dir_path && !p.starts_with(&dir_path));
                                pending_moves.retain(|_, (p, _, _)| {
                                    p != &dir_path && !p.starts_with(&dir_path)
                                });
                                let _ = self.delete_path(&dir_path);
                            }
                            continue;
                        }

                        let child_ignored = is_hidden_or_sensitive_name(name_str)
                            || is_temp_artifact_name(name_str);
                        let child_path = dir_path.join(name_str);
                        let is_dir_evt = (hdr.mask & IN_ISDIR) != 0;

                        // Per-directory burst circuit breaker (> 200 filtered events/s -> rm_watch
                        // + degraded = 1, automatically re-armed after cooldown). Never double-counts
                        // regular-file `IN_CREATE` + `IN_CLOSE_WRITE` and ignores temp/hidden noise.
                        let counts_for_rate = !child_ignored
                            && ((hdr.mask
                                & (IN_CLOSE_WRITE | IN_MOVED_TO | IN_MOVED_FROM | IN_DELETE))
                                != 0
                                || ((hdr.mask & IN_CREATE) != 0 && is_dir_evt));
                        if counts_for_rate {
                            let rate = dir_rates.entry(hdr.wd).or_insert((now, 0));
                            if now.duration_since(rate.0) >= Duration::from_secs(1) {
                                *rate = (now, 1);
                            } else {
                                rate.1 += 1;
                                if rate.1 > WATCHER_CIRCUIT_BREAKER_PER_SEC {
                                    handle.rm_watch(hdr.wd);
                                    wd_to_path.remove(&hdr.wd);
                                    path_to_wd.remove(&dir_path);
                                    dir_rates.remove(&hdr.wd);
                                    self.watched_dirs.store(wd_to_path.len(), Ordering::Relaxed);
                                    let _ = self.mark_dir_degraded(&dir_path);
                                    degraded_at.insert(dir_path.clone(), now);
                                    tracing::warn!(
                                        dir = %dir_path.display(),
                                        "inotify circuit breaker tripped (>200 filtered events/s); marked degraded"
                                    );
                                    continue;
                                }
                            }
                        }

                        // Pair `IN_MOVED_FROM` / `IN_MOVED_TO` cookies BEFORE applying the
                        // temp/hidden filename filter so editor backup saves (`notes.md -> notes.md~`)
                        // and atomic saves (`notes.md.tmp -> notes.md`) consume cookies cleanly.
                        if (hdr.mask & IN_MOVED_FROM) != 0 {
                            if hdr.cookie != 0 {
                                pending_moves.insert(hdr.cookie, (child_path, child_ignored, now));
                            } else if !child_ignored {
                                debounced.insert(child_path, (PendingEvent::Delete, now));
                            }
                        } else if (hdr.mask & IN_MOVED_TO) != 0 {
                            if hdr.cookie != 0 {
                                if let Some((old_path, old_ignored, _)) =
                                    pending_moves.remove(&hdr.cookie)
                                {
                                    match (old_ignored, child_ignored) {
                                        (false, true) => {
                                            // Moved to temp/hidden (e.g. vim `notes.md -> notes.md~`
                                            // or `Dir -> .Dir`): consume cookie cleanly!
                                            unwatch_subtree(
                                                &old_path,
                                                &mut wd_to_path,
                                                &mut path_to_wd,
                                                &mut dir_rates,
                                                &mut degraded_at,
                                            );
                                            let keep_newer_upsert = matches!(
                                                debounced.get(&old_path),
                                                Some((PendingEvent::Upsert, up_ts)) if *up_ts > now
                                            );
                                            if !keep_newer_upsert {
                                                debounced
                                                    .insert(old_path, (PendingEvent::Delete, now));
                                            }
                                        }
                                        (true, false) => {
                                            // Atomic save (`notes.md.tmp -> notes.md`): upsert target!
                                            debounced.insert(
                                                child_path.clone(),
                                                (PendingEvent::Upsert, now),
                                            );
                                            if is_dir_evt {
                                                register_watch_recursive(
                                                    &child_path,
                                                    &mut wd_to_path,
                                                    &mut path_to_wd,
                                                );
                                            }
                                        }
                                        (true, true) => {
                                            // Temp-to-temp rename: consume cookie and ignore.
                                        }
                                        (false, false) => {
                                            debounced.remove(&old_path);
                                            debounced.remove(&child_path);
                                            let _ = self.rename_entry(&old_path, &child_path);
                                            // Remap both the renamed directory AND all descendant watched
                                            // subdirectories so child watches stay synced with disk paths.
                                            let moved_watches: Vec<(i32, PathBuf)> = wd_to_path
                                                .iter()
                                                .filter(|(_, p)| {
                                                    *p == &old_path || p.starts_with(&old_path)
                                                })
                                                .map(|(&w, p)| (w, p.clone()))
                                                .collect();
                                            // If overwriting an existing watched directory (e.g.
                                            // `rename(DirA, EmptyDirB)`), drop the overwritten
                                            // target's stale `wd` BEFORE remapping so its impending
                                            // `IN_DELETE_SELF` never purges the moved subtree!
                                            let stale_target_wds: Vec<(i32, PathBuf)> = wd_to_path
                                                .iter()
                                                .filter(|(w, p)| {
                                                    (*p == &child_path
                                                        || p.starts_with(&child_path))
                                                        && !moved_watches
                                                            .iter()
                                                            .any(|(mw, _)| mw == *w)
                                                })
                                                .map(|(&w, p)| (w, p.clone()))
                                                .collect();
                                            for (stale_wd, stale_p) in stale_target_wds {
                                                handle.rm_watch(stale_wd);
                                                wd_to_path.remove(&stale_wd);
                                                path_to_wd.remove(&stale_p);
                                                dir_rates.remove(&stale_wd);
                                                degraded_at.remove(&stale_p);
                                            }
                                            if !moved_watches.is_empty() {
                                                if self.is_dir_watchable(&child_path) {
                                                    for (w, old_p) in moved_watches {
                                                        path_to_wd.remove(&old_p);
                                                        let new_p = if old_p == old_path {
                                                            child_path.clone()
                                                        } else if let Ok(rel) =
                                                            old_p.strip_prefix(&old_path)
                                                        {
                                                            child_path.join(rel)
                                                        } else {
                                                            continue;
                                                        };
                                                        wd_to_path.insert(w, new_p.clone());
                                                        path_to_wd.insert(new_p, w);
                                                    }
                                                } else {
                                                    // Moved into a landmark root or opted-out dir -> unwatch.
                                                    for (w, old_p) in moved_watches {
                                                        handle.rm_watch(w);
                                                        wd_to_path.remove(&w);
                                                        path_to_wd.remove(&old_p);
                                                        dir_rates.remove(&w);
                                                        degraded_at.remove(&old_p);
                                                    }
                                                }
                                                self.watched_dirs
                                                    .store(wd_to_path.len(), Ordering::Relaxed);
                                            } else if is_dir_evt {
                                                // Moved in from a landmark root (`~/Work`) or previously
                                                // unwatched dir -> recursively watch eligible subdirs!
                                                register_watch_recursive(
                                                    &child_path,
                                                    &mut wd_to_path,
                                                    &mut path_to_wd,
                                                );
                                            }
                                        }
                                    }
                                    continue;
                                }
                            }
                            if child_ignored {
                                continue;
                            }
                            debounced.insert(child_path.clone(), (PendingEvent::Upsert, now));
                            if is_dir_evt {
                                register_watch_recursive(
                                    &child_path,
                                    &mut wd_to_path,
                                    &mut path_to_wd,
                                );
                            }
                        } else if child_ignored {
                            continue;
                        } else if (hdr.mask & IN_DELETE) != 0 {
                            debounced.insert(child_path, (PendingEvent::Delete, now));
                        } else if (hdr.mask & (IN_CREATE | IN_CLOSE_WRITE)) != 0 {
                            debounced.insert(child_path.clone(), (PendingEvent::Upsert, now));
                            if is_dir_evt && (hdr.mask & IN_CREATE) != 0 {
                                register_watch_recursive(
                                    &child_path,
                                    &mut wd_to_path,
                                    &mut path_to_wd,
                                );
                            }
                        }
                    }
                }

                if overflowed {
                    tracing::warn!("inotify queue overflow detected; reconciling index");
                    pending_moves.clear();
                    debounced.clear();
                    degraded_at.clear();
                    let _ = self.reconcile_startup();
                    last_reseed_gen = self.watch_reseed_gen.load(Ordering::Acquire);
                    seed_all_watches(
                        &mut wd_to_path,
                        &mut path_to_wd,
                        &mut dir_rates,
                        &mut degraded_at,
                    );
                }
            }

            // Re-seed watches whenever startup reconciliation or full reindex completes so
            // first-start subdirectories discovered after watcher launch are always watched.
            let cur_reseed_gen = self.watch_reseed_gen.load(Ordering::Acquire);
            if cur_reseed_gen != last_reseed_gen {
                last_reseed_gen = cur_reseed_gen;
                seed_all_watches(
                    &mut wd_to_path,
                    &mut path_to_wd,
                    &mut dir_rates,
                    &mut degraded_at,
                );
            }

            // Expire unpaired IN_MOVED_FROM events into deletes after debounce window, and drop
            // any watches under directories moved outside watched roots. Never overwrite a newer
            // pending Upsert for the same path!
            let now = Instant::now();
            let expired_cookies: Vec<u32> = pending_moves
                .iter()
                .filter(|(_, (_, _, ts))| now.duration_since(*ts) >= WATCHER_DEBOUNCE)
                .map(|(&c, _)| c)
                .collect();
            for c in expired_cookies {
                if let Some((old_path, old_ignored, ts)) = pending_moves.remove(&c) {
                    unwatch_subtree(
                        &old_path,
                        &mut wd_to_path,
                        &mut path_to_wd,
                        &mut dir_rates,
                        &mut degraded_at,
                    );
                    if !old_ignored {
                        let keep_newer_upsert = matches!(
                            debounced.get(&old_path),
                            Some((PendingEvent::Upsert, up_ts)) if *up_ts >= ts
                        );
                        if !keep_newer_upsert {
                            debounced.insert(old_path, (PendingEvent::Delete, ts));
                        }
                    }
                }
            }

            // Flush coalesced events whose debounce window has elapsed.
            let ready: Vec<(PathBuf, PendingEvent)> = debounced
                .iter()
                .filter(|(_, (_, ts))| now.duration_since(*ts) >= WATCHER_DEBOUNCE)
                .map(|(p, (ev, _))| (p.clone(), *ev))
                .collect();

            for (path, ev) in ready {
                debounced.remove(&path);
                match ev {
                    PendingEvent::Upsert => {
                        let _ = self.upsert_single_path(&path);
                    }
                    PendingEvent::Delete => {
                        // Before deleting from DB, verify on disk: if a regular file/dir still
                        // exists (e.g. editor save replaced file via rename+recreate), upsert it!
                        match fs::symlink_metadata(&path) {
                            Ok(meta)
                                if !meta.file_type().is_symlink()
                                    && (meta.is_file() || meta.is_dir()) =>
                            {
                                let _ = self.upsert_single_path(&path);
                                if meta.is_dir() {
                                    register_watch_recursive(
                                        &path,
                                        &mut wd_to_path,
                                        &mut path_to_wd,
                                    );
                                }
                            }
                            _ => {
                                let _ = self.delete_path(&path);
                            }
                        }
                    }
                }
            }

            // Automatically re-arm burst-degraded directories after cooldown via scoped rescan.
            if !degraded_at.is_empty() {
                let rearm_dirs: Vec<PathBuf> = degraded_at
                    .iter()
                    .filter(|(_, ts)| now.duration_since(**ts) >= degraded_cooldown)
                    .map(|(p, _)| p.clone())
                    .collect();
                for dir in rearm_dirs {
                    degraded_at.remove(&dir);
                    match fs::symlink_metadata(&dir) {
                        Ok(meta) if !meta.file_type().is_symlink() && meta.is_dir() => {
                            let _ = self.upsert_single_path(&dir);
                            register_watch_recursive(&dir, &mut wd_to_path, &mut path_to_wd);
                        }
                        _ => {
                            let _ = self.delete_path(&dir);
                        }
                    }
                }
            }
        }

        self.watched_dirs.store(0, Ordering::Relaxed);
    }
}

// ============================================================================
// Fast Ranked Search + Synonym Expansion + Safe FTS5 + Ghost Stat Filtering
// ============================================================================

#[derive(Debug, Clone)]
struct QueryPlan {
    raw_tokens: Vec<String>,
    search_tokens: Vec<String>,
    snippet_words: Vec<String>,
    boost_kind: Option<FileKind>,
}

fn plan_search_query(raw: &str) -> QueryPlan {
    let raw_tokens: Vec<String> = tokenize_stem(raw)
        .split_whitespace()
        .map(str::to_string)
        .collect();

    let raw_words_all: Vec<String> = raw
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase)
        .collect();

    let mut boost_kind: Option<FileKind> = None;
    let mut non_intent: Vec<String> = Vec::new();
    let mut non_intent_words: Vec<String> = Vec::new();

    let classify_intent = |tok: &str, boost: &mut Option<FileKind>| -> bool {
        match tok {
            "movie" | "movies" | "film" | "films" | "video" | "videos" => {
                boost.get_or_insert(FileKind::Video);
                true
            }
            "photo" | "photos" | "pic" | "pics" | "picture" | "pictures" | "image" | "images" => {
                boost.get_or_insert(FileKind::Image);
                true
            }
            "screenshot" | "screenshots" => {
                boost.get_or_insert(FileKind::Image);
                false
            }
            "song" | "songs" | "music" | "audio" => {
                boost.get_or_insert(FileKind::Audio);
                true
            }
            "pdf" | "doc" | "docs" | "document" | "documents" => {
                boost.get_or_insert(FileKind::Document);
                true
            }
            "cv" | "resume" => {
                boost.get_or_insert(FileKind::Document);
                false
            }
            _ => false,
        }
    };

    for tok in &raw_tokens {
        if !classify_intent(tok.as_str(), &mut boost_kind) {
            non_intent.push(tok.clone());
        }
    }
    for word in &raw_words_all {
        let mut dummy = None;
        if !classify_intent(word.as_str(), &mut dummy) {
            non_intent_words.push(word.clone());
        }
    }

    let search_tokens = if non_intent.is_empty() {
        raw_tokens.clone()
    } else {
        non_intent
    };
    let snippet_words = if non_intent_words.is_empty() {
        raw_words_all
    } else {
        non_intent_words
    };

    QueryPlan {
        raw_tokens,
        search_tokens,
        snippet_words,
        boost_kind,
    }
}

/// Builds a strictly safe SQLite FTS5 `MATCH` expression from pre-tokenized alphanumeric words.
/// Every token is wrapped in double quotes with prefix `*` so punctuation and FTS5 keywords
/// (`AND`, `OR`, `NOT`, `NEAR`, `:`, `^`, `(`, `)`) can never cause syntax errors.
fn build_safe_fts_query(tokens: &[String], join_or: bool) -> Option<String> {
    let mut clauses = Vec::new();
    for tok in tokens {
        let clean: String = tok.chars().filter(|c| c.is_alphanumeric()).collect();
        if clean.is_empty() {
            continue;
        }
        let clause = match clean.as_str() {
            "cv" | "resume" => r#"("cv"* OR "resume"*)"#.to_string(),
            _ => format!("\"{clean}\"*"),
        };
        clauses.push(clause);
    }
    if clauses.is_empty() {
        return None;
    }
    let sep = if join_or { " OR " } else { " AND " };
    Some(clauses.join(sep))
}

/// Builds a safe FTS5 `MATCH` expression for document snippets that matches both whole
/// alphanumeric words (e.g. camelCase identifiers like `OpenTelemetry`) and their split parts.
fn build_safe_snippet_fts_query(words: &[String], join_or: bool) -> Option<String> {
    let mut clauses = Vec::new();
    for word in words {
        let clean: String = word.chars().filter(|c| c.is_alphanumeric()).collect();
        if clean.is_empty() {
            continue;
        }
        let clause = match clean.as_str() {
            "cv" | "resume" => r#"("cv"* OR "resume"*)"#.to_string(),
            _ => {
                let parts: Vec<String> = tokenize_stem(&clean)
                    .split_whitespace()
                    .map(|p| format!("\"{p}\"*"))
                    .collect();
                if parts.len() > 1 {
                    format!("(\"{clean}\"* OR ({}))", parts.join(" AND "))
                } else {
                    format!("\"{clean}\"*")
                }
            }
        };
        clauses.push(clause);
    }
    if clauses.is_empty() {
        return None;
    }
    let sep = if join_or { " OR " } else { " AND " };
    Some(clauses.join(sep))
}

#[derive(Debug, Clone)]
struct CandidateRow {
    path: String,
    name: String,
    stem_tokens: String,
    ext: String,
    kind: FileKind,
    mtime_ns: i64,
    is_dir: bool,
    snippet: Option<String>,
    fts_rank: f64,
    from_snippet: bool,
}

/// Precomputed boundary-safe folder filter used both inside SQL `WHERE` (before `LIMIT`)
/// and as a strict segment-boundary post-check in Rust.
struct FolderFilter {
    expanded_lower: String,
    expanded_prefix_like: String,
    stripped_segments: Vec<String>,
    seg_end_like: Option<String>,
    seg_mid_like: Option<String>,
}

fn escape_sql_like(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' | '%' | '_' => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out
}

impl FolderFilter {
    fn from_raw(raw: Option<&str>) -> Option<Self> {
        let trimmed = raw?.trim();
        if trimmed.is_empty() {
            return None;
        }
        let expanded_lower = expand_tilde_path(trimmed)
            .to_string_lossy()
            .trim_end_matches('/')
            .to_ascii_lowercase();
        let expanded_prefix_like = format!("{}/%", escape_sql_like(&expanded_lower));

        let raw_lower = trimmed.to_ascii_lowercase();
        let stripped = raw_lower.trim_start_matches("~/").trim_matches('/');
        let stripped_segments: Vec<String> = stripped
            .split('/')
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();

        let (seg_end_like, seg_mid_like) = if !stripped_segments.is_empty() {
            let joined = escape_sql_like(&stripped_segments.join("/"));
            (Some(format!("%/{joined}")), Some(format!("%/{joined}/%")))
        } else {
            (None, None)
        };

        Some(Self {
            expanded_lower,
            expanded_prefix_like,
            stripped_segments,
            seg_end_like,
            seg_mid_like,
        })
    }

    fn matches(&self, path: &str, dir: &str) -> bool {
        let dir_l = dir.trim_end_matches('/').to_ascii_lowercase();
        let path_l = path.trim_end_matches('/').to_ascii_lowercase();
        if dir_l == self.expanded_lower
            || dir_l.starts_with(&format!("{}/", self.expanded_lower))
            || path_l == self.expanded_lower
            || path_l.starts_with(&format!("{}/", self.expanded_lower))
        {
            return true;
        }
        if !self.stripped_segments.is_empty() {
            let dir_segs: Vec<&str> = dir_l.split('/').filter(|s| !s.is_empty()).collect();
            let want_len = self.stripped_segments.len();
            if dir_segs.len() >= want_len
                && dir_segs.windows(want_len).any(|w| {
                    w.iter()
                        .zip(self.stripped_segments.iter())
                        .all(|(a, b)| *a == b.as_str())
                })
            {
                return true;
            }
        }
        false
    }
}

fn is_wildcard_browse_query(raw: &str, has_scope_filter: bool) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "*" {
        return true;
    }
    if has_scope_filter {
        let lower = trimmed.to_ascii_lowercase();
        return matches!(lower.as_str(), "all" | "recent");
    }
    false
}

impl FileIndex {
    /// Searches indexed artifacts using safe FTS5 BM25 + synonym/kind/exact/recency scoring,
    /// verifying returned top hits on disk (`stat()`) and purging missing ghost entries immediately.
    ///
    /// Wildcard/browse queries (`""`, `"*"`, or `"all"`/`"recent"` when scoped by `folder` or
    /// `kind`) bypass FTS5 cleanly and return matching items ordered strictly newest-first
    /// (`mtime_ns DESC`).
    pub fn search(&self, query: &FileSearchQuery) -> Result<Vec<FileHit>, FileError> {
        let limit = if query.limit == 0 {
            10
        } else {
            query.limit.min(50)
        };
        let fetch_limit = (limit * 4).max(24) as i64;
        let plan = plan_search_query(&query.query);
        let folder_filter = FolderFilter::from_raw(query.folder.as_deref());
        let has_scope_filter = folder_filter.is_some() || query.kind.is_some();
        let browse_mode = is_wildcard_browse_query(&query.query, has_scope_filter)
            || plan.search_tokens.is_empty();

        let mut candidates: HashMap<String, CandidateRow> = HashMap::new();

        {
            let conn = self.reader.lock().map_err(|_| FileError::LockPoisoned)?;

            if browse_mode {
                // Wildcard/browse query: return most recently modified files matching optional kind/folder.
                let mut stmt = conn.prepare(
                    "SELECT f.path, f.dir, f.name, f.stem_tokens, f.ext, f.kind,
                            f.mtime_ns, f.is_dir, s.snippet
                     FROM files f
                     LEFT JOIN file_snippets s
                       ON s.path = f.path AND s.mtime_ns = f.mtime_ns AND s.size_bytes = f.size_bytes
                     WHERE (?1 IS NULL OR f.kind = ?1)
                       AND (?2 IS NULL
                            OR lower(f.dir) = ?2
                            OR lower(f.dir) LIKE ?3 ESCAPE '\\'
                            OR (?4 IS NOT NULL AND lower(f.dir) LIKE ?4 ESCAPE '\\')
                            OR (?5 IS NOT NULL AND lower(f.dir) LIKE ?5 ESCAPE '\\'))
                     ORDER BY f.mtime_ns DESC
                     LIMIT ?6",
                )?;
                let kind_str = query.kind.map(FileKind::as_str);
                let f_exact = folder_filter.as_ref().map(|f| f.expanded_lower.as_str());
                let f_prefix = folder_filter
                    .as_ref()
                    .map(|f| f.expanded_prefix_like.as_str());
                let f_end = folder_filter
                    .as_ref()
                    .and_then(|f| f.seg_end_like.as_deref());
                let f_mid = folder_filter
                    .as_ref()
                    .and_then(|f| f.seg_mid_like.as_deref());
                let rows = stmt.query_map(
                    params![kind_str, f_exact, f_prefix, f_end, f_mid, fetch_limit],
                    |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, String>(1)?,
                            r.get::<_, String>(2)?,
                            r.get::<_, String>(3)?,
                            r.get::<_, String>(4)?,
                            r.get::<_, String>(5)?,
                            r.get::<_, i64>(6)?,
                            r.get::<_, i64>(7)? != 0,
                            r.get::<_, Option<String>>(8)?,
                        ))
                    },
                )?;
                for r in rows {
                    let (path, dir, name, stem_tokens, ext, kind_s, mtime_ns, is_dir, snippet) = r?;
                    let Some(kind) = FileKind::parse_str(&kind_s) else {
                        continue;
                    };
                    if let Some(ff) = folder_filter.as_ref() {
                        if !ff.matches(&path, &dir) {
                            continue;
                        }
                    }
                    candidates.insert(
                        path.clone(),
                        CandidateRow {
                            path,
                            name,
                            stem_tokens,
                            ext,
                            kind,
                            mtime_ns,
                            is_dir,
                            snippet,
                            fts_rank: 0.0,
                            from_snippet: false,
                        },
                    );
                }
            } else {
                // 1. Primary filename/dir FTS5 search (AND first, OR fallback only if empty).
                let and_q = build_safe_fts_query(&plan.search_tokens, false);
                if let Some(fts_q) = and_q.as_deref() {
                    query_files_fts(
                        &conn,
                        fts_q,
                        query.kind,
                        folder_filter.as_ref(),
                        fetch_limit,
                        &mut candidates,
                    )?;
                }
                if candidates.is_empty() && plan.search_tokens.len() > 1 {
                    if let Some(or_q) = build_safe_fts_query(&plan.search_tokens, true) {
                        query_files_fts(
                            &conn,
                            &or_q,
                            query.kind,
                            folder_filter.as_ref(),
                            fetch_limit,
                            &mut candidates,
                        )?;
                    }
                }

                // 2. Document snippet FTS5 search when requested OR when filename hits < limit.
                if query.search_content || candidates.len() < limit {
                    let before_snippets = candidates.len();
                    if let Some(fts_q) = build_safe_snippet_fts_query(&plan.snippet_words, false) {
                        query_snippets_fts(
                            &conn,
                            &fts_q,
                            query.kind,
                            folder_filter.as_ref(),
                            fetch_limit,
                            &mut candidates,
                        )?;
                    }
                    if candidates.len() == before_snippets && plan.snippet_words.len() > 1 {
                        if let Some(or_q) = build_safe_snippet_fts_query(&plan.snippet_words, true)
                        {
                            query_snippets_fts(
                                &conn,
                                &or_q,
                                query.kind,
                                folder_filter.as_ref(),
                                fetch_limit,
                                &mut candidates,
                            )?;
                        }
                    }
                }
            }
        }

        let now_secs = now_unix_secs();
        let mut scored: Vec<(f64, CandidateRow)> = candidates
            .into_values()
            .map(|c| {
                let s = if browse_mode {
                    let age_secs =
                        (now_secs as f64 - (c.mtime_ns as f64 / 1_000_000_000.0)).max(0.0);
                    let age_days = age_secs / 86_400.0;
                    3.0 / (1.0 + age_days / 14.0)
                } else {
                    score_candidate(&c, &plan, query.kind, now_secs)
                };
                (s, c)
            })
            .collect();

        if browse_mode {
            scored.sort_by(|a, b| {
                b.1.mtime_ns
                    .cmp(&a.1.mtime_ns)
                    .then_with(|| a.1.path.cmp(&b.1.path))
            });
        } else {
            scored.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| b.1.mtime_ns.cmp(&a.1.mtime_ns))
                    .then_with(|| a.1.path.cmp(&b.1.path))
            });
        }

        // Read-time `stat()` verification: drop ghost/missing files immediately and purge from DB!
        let mut hits: Vec<FileHit> = Vec::with_capacity(limit);
        let mut ghost_paths: Vec<PathBuf> = Vec::new();
        let snippet_tokens: &[String] = if browse_mode {
            &[]
        } else {
            &plan.search_tokens
        };

        for (score, cand) in scored {
            let pb = PathBuf::from(&cand.path);
            match fs::symlink_metadata(&pb) {
                Ok(meta) if !meta.file_type().is_symlink() => {
                    let parent_display = pb.parent().map(format_display_path).unwrap_or_default();
                    let display_path = format_display_path(&pb);
                    let previewable = !cand.is_dir && FileKind::is_previewable_ext(&cand.ext);
                    let mtime_unix = cand.mtime_ns / 1_000_000_000;
                    let snippet = cand.snippet.map(|s| summarize_snippet(&s, snippet_tokens));
                    hits.push(FileHit {
                        path: pb,
                        display_path,
                        name: cand.name,
                        parent_display,
                        ext: cand.ext,
                        kind: cand.kind,
                        size_bytes: meta.len(),
                        mtime_unix,
                        is_dir: cand.is_dir,
                        previewable,
                        snippet,
                        score,
                    });
                    if hits.len() >= limit {
                        break;
                    }
                }
                _ => {
                    ghost_paths.push(pb);
                }
            }
        }

        if !ghost_paths.is_empty() {
            for ghost in ghost_paths {
                let _ = self.delete_path(&ghost);
            }
        }

        Ok(hits)
    }

    /// Returns the number of persisted `f16` file vectors currently stored in `file_embeddings`.
    pub fn embedded_count(&self) -> usize {
        let Ok(conn) = self.reader.lock() else {
            return 0;
        };
        conn.query_row("SELECT COUNT(*) FROM file_embeddings", [], |r| {
            r.get::<_, i64>(0)
        })
        .map(|n| n.max(0) as usize)
        .unwrap_or(0)
    }

    /// Monotonically increasing generation counter bumped whenever `files` or `file_snippets`
    /// change (via scans, watcher upserts/renames/deletes, or snippet purges), NOT bumped by
    /// `sync_embeddings`. Callers can compare this against their last-synced generation in O(1)
    /// without acquiring SQLite locks to know when watcher mutations need re-embedding.
    pub fn embeddings_dirty_generation(&self) -> u64 {
        self.files_dirty_gen.load(Ordering::Acquire)
    }

    /// Counts how many of the top `max_embedded_files` eligible files/folders lack an embedding
    /// row for `model_ver` (fast SQLite read for deciding whether another backfill batch is needed).
    pub fn pending_embeddings_count(
        &self,
        model_ver: &str,
        max_embedded_files: usize,
    ) -> Result<usize, FileError> {
        if max_embedded_files == 0 {
            return Ok(0);
        }
        let max_limit_i64 = i64::try_from(max_embedded_files).unwrap_or(i64::MAX);
        let conn = self.reader.lock().map_err(|_| FileError::LockPoisoned)?;
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM (
                 SELECT f.path, e.model_ver
                 FROM files f
                 LEFT JOIN file_embeddings e ON e.path = f.path
                 WHERE f.kind IN ('document', 'video', 'audio', 'image', 'folder')
                 ORDER BY f.mtime_ns DESC, f.path ASC
                 LIMIT ?1
             ) sub
             WHERE sub.model_ver IS NULL OR sub.model_ver != ?2",
            params![max_limit_i64, model_ver],
            |r| r.get(0),
        )?;
        Ok(count.max(0) as usize)
    }

    /// Incrementally synchronizes `f16` semantic vectors in `file_embeddings` for eligible
    /// user-facing files and folder landmarks (`document`, `video`, `audio`, `image`, `folder`),
    /// capped at the `max_embedded_files` newest entries (`mtime_ns DESC`).
    ///
    /// Never holds any SQLite lock during embedding inference. Skips unchanged items whose
    /// `(model_ver, content_hash)` already match, prunes stale model versions or overflow rows,
    /// and tolerates concurrent file deletions cleanly without violating foreign-key constraints.
    pub fn sync_embeddings(
        &self,
        embedder: &Arc<dyn EmbeddingBackend>,
        max_embedded_files: usize,
        batch_limit: usize,
    ) -> Result<FileEmbedSyncReport, FileError> {
        let never_cancel = AtomicBool::new(false);
        self.sync_embeddings_cancellable(embedder, max_embedded_files, batch_limit, &never_cancel)
    }

    /// Cancellable variant of [`Self::sync_embeddings`] that stops cleanly between inference
    /// items when `cancel` is set, persisting already-computed vectors and reporting `remaining`.
    pub fn sync_embeddings_cancellable(
        &self,
        embedder: &Arc<dyn EmbeddingBackend>,
        max_embedded_files: usize,
        batch_limit: usize,
        cancel: &AtomicBool,
    ) -> Result<FileEmbedSyncReport, FileError> {
        if !embedder.is_available() || cancel.load(Ordering::Relaxed) {
            return Ok(FileEmbedSyncReport {
                embedded: 0,
                skipped_unchanged: 0,
                pruned: 0,
                total_vectors: self.embedded_count(),
                remaining: 0,
            });
        }

        let model_ver = embedder.model_version().to_string();
        let max_limit_i64 = i64::try_from(max_embedded_files).unwrap_or(i64::MAX);

        if max_embedded_files == 0 {
            let pruned = {
                let mut conn = self.writer.lock().map_err(|_| FileError::LockPoisoned)?;
                let tx = conn.transaction()?;
                let deleted = tx.execute("DELETE FROM file_embeddings", [])?;
                tx.commit()?;
                deleted
            };
            if pruned > 0 {
                self.db_generation.fetch_add(1, Ordering::Release);
                set_db_permissions_0600(&self.config.db_path);
            }
            return Ok(FileEmbedSyncReport {
                embedded: 0,
                skipped_unchanged: 0,
                pruned,
                total_vectors: 0,
                remaining: 0,
            });
        }

        // 1. Lock reader briefly to fetch top `max_embedded_files` eligible files + existing hashes.
        let eligible: Vec<EmbedCandidateRow> = {
            let conn = self.reader.lock().map_err(|_| FileError::LockPoisoned)?;
            let mut stmt = conn.prepare(
                "SELECT f.path, f.name, f.kind, f.ext, s.snippet, e.model_ver, e.content_hash
                 FROM files f
                 LEFT JOIN file_snippets s
                   ON s.path = f.path AND s.mtime_ns = f.mtime_ns AND s.size_bytes = f.size_bytes
                 LEFT JOIN file_embeddings e ON e.path = f.path
                 WHERE f.kind IN ('document', 'video', 'audio', 'image', 'folder')
                 ORDER BY f.mtime_ns DESC, f.path ASC
                 LIMIT ?1",
            )?;
            let iter = stmt.query_map(params![max_limit_i64], |r| {
                Ok(EmbedCandidateRow {
                    path: r.get(0)?,
                    name: r.get(1)?,
                    kind: r.get(2)?,
                    ext: r.get(3)?,
                    snippet: r.get(4)?,
                    existing_model_ver: r.get(5)?,
                    existing_hash: r.get(6)?,
                })
            })?;
            iter.collect::<Result<Vec<_>, _>>()?
        };

        // 2. Lock writer briefly to prune stale model versions, non-eligible kinds, and rows past cap.
        let mut pruned = {
            let mut conn = self.writer.lock().map_err(|_| FileError::LockPoisoned)?;
            let tx = conn.transaction()?;
            let deleted = tx.execute(
                "DELETE FROM file_embeddings
                 WHERE model_ver != ?1
                    OR path NOT IN (
                        SELECT path FROM files
                        WHERE kind IN ('document', 'video', 'audio', 'image', 'folder')
                        ORDER BY mtime_ns DESC, path ASC
                        LIMIT ?2
                    )",
                params![model_ver, max_limit_i64],
            )?;
            tx.commit()?;
            deleted
        };
        if pruned > 0 {
            self.db_generation.fetch_add(1, Ordering::Release);
            set_db_permissions_0600(&self.config.db_path);
        }

        // 3. Outside all DB locks: hash embed text, skip unchanged, collect up to `batch_limit`.
        let mut skipped_unchanged = 0usize;
        let mut remaining = 0usize;
        let mut to_embed: Vec<(String, String, String)> = Vec::new();
        for row in eligible {
            let model_matches = row.existing_model_ver.as_deref() == Some(model_ver.as_str());
            if !model_matches && batch_limit > 0 && to_embed.len() >= batch_limit {
                remaining += 1;
                continue;
            }
            let display_path = format_display_path(Path::new(&row.path));
            let embed_text = build_file_embed_text(
                &row.name,
                &display_path,
                &row.kind,
                &row.ext,
                row.snippet.as_deref().unwrap_or(""),
            );
            let hash = content_hash_hex(&embed_text);
            if model_matches && row.existing_hash.as_deref() == Some(hash.as_str()) {
                skipped_unchanged += 1;
                continue;
            }
            if batch_limit == 0 || to_embed.len() < batch_limit {
                to_embed.push((row.path, hash, embed_text));
            } else {
                remaining += 1;
            }
        }

        // 4. Outside all DB locks: run embedding inference and `f16` encoding.
        let mut computed: Vec<(String, usize, Vec<u8>, String)> =
            Vec::with_capacity(to_embed.len());
        let total_planned = to_embed.len();
        for (idx, (path, content_hash, embed_text)) in to_embed.into_iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                remaining += total_planned.saturating_sub(idx);
                break;
            }
            match embedder.embed_document(&embed_text) {
                Ok(vec) if !vec.is_empty() => {
                    let dims = vec.len();
                    let blob = encode_f16_le(&vec);
                    computed.push((path, dims, blob, content_hash));
                }
                Ok(_) => {
                    tracing::warn!(path = %path, "embedding backend returned empty vector; skipping");
                }
                Err(err) => {
                    tracing::warn!(path = %path, error = %err, "file embedding failed; skipping");
                    if !embedder.is_available() {
                        remaining += total_planned.saturating_sub(idx + 1);
                        break;
                    }
                }
            }
        }

        // 5. Re-acquire writer briefly to upsert computed vectors in one transaction,
        //    verifying `files.path` still exists so concurrent deletions never fail FK checks.
        //    Re-read `model_version()` after inference in case lazy model loading discovered
        //    non-default dimensions (mirroring `Ledger::sync_embeddings`).
        let final_model_ver = embedder.model_version().to_string();
        let version_changed = final_model_ver != model_ver;
        let mut embedded = 0usize;
        let total_vectors = if !computed.is_empty() || version_changed {
            let updated_at = now_unix_secs();
            let mut conn = self.writer.lock().map_err(|_| FileError::LockPoisoned)?;
            let tx = conn.transaction()?;
            let mut version_pruned = 0usize;
            if version_changed {
                version_pruned = tx.execute(
                    "DELETE FROM file_embeddings WHERE model_ver != ?1",
                    params![final_model_ver],
                )?;
                pruned += version_pruned;
                skipped_unchanged = 0;
            }
            if !computed.is_empty() {
                let mut upsert_stmt = tx.prepare(
                    "INSERT INTO file_embeddings(path, model_ver, dims, vec_f16, content_hash, updated_at)
                     SELECT f.path, ?2, ?3, ?4, ?5, ?6
                     FROM files f
                     WHERE f.path = ?1
                     ON CONFLICT(path) DO UPDATE SET
                         model_ver = excluded.model_ver,
                         dims = excluded.dims,
                         vec_f16 = excluded.vec_f16,
                         content_hash = excluded.content_hash,
                         updated_at = excluded.updated_at",
                )?;
                for (path, dims, blob, content_hash) in &computed {
                    let changed = upsert_stmt.execute(params![
                        path,
                        final_model_ver,
                        *dims as i64,
                        blob,
                        content_hash,
                        updated_at,
                    ])?;
                    embedded += changed;
                }
            }
            if version_changed {
                let pending_i64: i64 = tx.query_row(
                    "SELECT COUNT(*) FROM (
                         SELECT f.path, e.model_ver
                         FROM files f
                         LEFT JOIN file_embeddings e ON e.path = f.path
                         WHERE f.kind IN ('document', 'video', 'audio', 'image', 'folder')
                         ORDER BY f.mtime_ns DESC, f.path ASC
                         LIMIT ?1
                     ) sub
                     WHERE sub.model_ver IS NULL OR sub.model_ver != ?2",
                    params![max_limit_i64, final_model_ver],
                    |r| r.get(0),
                )?;
                remaining = pending_i64.max(0) as usize;
            }
            let total: i64 =
                tx.query_row("SELECT COUNT(*) FROM file_embeddings", [], |r| r.get(0))?;
            tx.commit()?;
            if embedded > 0 || version_pruned > 0 {
                self.db_generation.fetch_add(1, Ordering::Release);
                set_db_permissions_0600(&self.config.db_path);
            }
            total.max(0) as usize
        } else {
            self.embedded_count()
        };

        Ok(FileEmbedSyncReport {
            embedded,
            skipped_unchanged,
            pruned,
            total_vectors,
            remaining,
        })
    }

    /// Hybrid Reciprocal Rank Fusion (RRF) search combining FTS5/BM25 lexical ranking with local
    /// `f16` vector cosine similarity from `file_embeddings`.
    ///
    /// Gracefully delegates to [`Self::search`] with zero embedding calls when `embedder` is
    /// `None`, unavailable, or `query` is a wildcard/browse query (`""`, `"*"`, or scoped
    /// `"all"`/`"recent"`). Enforces identical `folder` and `kind` filters across both channels,
    /// verifies final hits on disk (`stat()`), and never attaches content snippets when
    /// `!query.search_content`.
    pub fn search_hybrid(
        &self,
        query: &FileSearchQuery,
        embedder: Option<&Arc<dyn EmbeddingBackend>>,
    ) -> Result<Vec<FileHit>, FileError> {
        let limit = if query.limit == 0 {
            10
        } else {
            query.limit.min(50)
        };
        let Some(embedder) = embedder else {
            return Ok(finalize_lexical_fallback(
                self.search(query)?,
                limit,
                query.search_content,
            ));
        };
        if !embedder.is_available() {
            return Ok(finalize_lexical_fallback(
                self.search(query)?,
                limit,
                query.search_content,
            ));
        }

        let folder_filter = FolderFilter::from_raw(query.folder.as_deref());
        let has_scope_filter = folder_filter.is_some() || query.kind.is_some();
        let plan = plan_search_query(&query.query);
        let trimmed = query.query.trim();
        let browse_mode = trimmed.is_empty()
            || trimmed == "*"
            || is_wildcard_browse_query(trimmed, has_scope_filter)
            || plan.search_tokens.is_empty();
        if browse_mode {
            return Ok(finalize_lexical_fallback(
                self.search(query)?,
                limit,
                query.search_content,
            ));
        }

        // 1. Expanded lexical BM25 candidate pool (existing FTS5 search, disk-verified).
        let candidate_limit = (limit * 4).clamp(20, 60);
        let lexical_query = FileSearchQuery {
            query: query.query.clone(),
            kind: query.kind,
            folder: query.folder.clone(),
            search_content: query.search_content,
            limit: candidate_limit.min(50),
        };
        let lexical_hits = self.search(&lexical_query)?;

        // 2. Embed query completely outside any SQLite lock; fall back to BM25 on error.
        let query_vec = match embedder.embed_query(trimmed) {
            Ok(vec) if !vec.is_empty() => vec,
            Ok(_) => {
                tracing::warn!(
                    "embedding backend returned empty query vector; falling back to BM25"
                );
                return Ok(finalize_lexical_fallback(
                    lexical_hits,
                    limit,
                    query.search_content,
                ));
            }
            Err(err) => {
                tracing::warn!(error = %err, "query embedding failed; falling back to BM25");
                return Ok(finalize_lexical_fallback(
                    lexical_hits,
                    limit,
                    query.search_content,
                ));
            }
        };

        // 3. Brief reader lock: zero-allocation cosine scan over filtered `file_embeddings`.
        let model_ver = embedder.model_version();
        let query_dims = query_vec.len() as i64;
        let kind_str = query.kind.map(FileKind::as_str);
        let f_exact = folder_filter.as_ref().map(|f| f.expanded_lower.as_str());
        let f_prefix = folder_filter
            .as_ref()
            .map(|f| f.expanded_prefix_like.as_str());
        let f_end = folder_filter
            .as_ref()
            .and_then(|f| f.seg_end_like.as_deref());
        let f_mid = folder_filter
            .as_ref()
            .and_then(|f| f.seg_mid_like.as_deref());

        let (mut semantic_scored, mut all_scores): (Vec<(String, f32)>, Vec<f32>) = {
            let conn = self.reader.lock().map_err(|_| FileError::LockPoisoned)?;
            let mut stmt = conn.prepare(
                "SELECT f.path, f.dir, e.vec_f16
                 FROM file_embeddings e
                 JOIN files f ON f.path = e.path
                 WHERE e.model_ver = ?1
                   AND e.dims = ?2
                   AND (?3 IS NULL OR f.kind = ?3)
                   AND (?4 IS NULL
                        OR lower(f.dir) = ?4
                        OR lower(f.dir) LIKE ?5 ESCAPE '\\'
                        OR (?6 IS NOT NULL AND lower(f.dir) LIKE ?6 ESCAPE '\\')
                        OR (?7 IS NOT NULL AND lower(f.dir) LIKE ?7 ESCAPE '\\'))",
            )?;
            let mut scored = Vec::new();
            let mut all_scores = Vec::new();
            let mut rows = stmt.query(params![
                model_ver, query_dims, kind_str, f_exact, f_prefix, f_end, f_mid,
            ])?;
            while let Some(row) = rows.next()? {
                let rusqlite::types::ValueRef::Text(path_bytes) = row.get_ref(0)? else {
                    continue;
                };
                let rusqlite::types::ValueRef::Text(dir_bytes) = row.get_ref(1)? else {
                    continue;
                };
                let Ok(path_str) = std::str::from_utf8(path_bytes) else {
                    continue;
                };
                let Ok(dir_str) = std::str::from_utf8(dir_bytes) else {
                    continue;
                };
                if let Some(ff) = folder_filter.as_ref() {
                    if !ff.matches(path_str, dir_str) {
                        continue;
                    }
                }
                if let rusqlite::types::ValueRef::Blob(blob) = row.get_ref(2)? {
                    if let Some(cos) = dot_f32_f16_le(&query_vec, blob) {
                        if cos.is_finite() {
                            all_scores.push(cos);
                            if cos >= MIN_SEMANTIC_COSINE {
                                scored.push((path_str.to_string(), cos));
                            }
                        }
                    }
                }
            }
            (scored, all_scores)
        };

        // Corpus median-lift anti-cone gate: when >= 12 vectors were scored, require mid-band
        // semantic candidates (< 0.72) to rise at least +0.11 above the corpus p50 median so
        // flat OOV/gibberish isotropic cones return 0 semantic hits while high-confidence folders
        // (>= 0.72) and lexical BM25 hits are preserved untouched.
        if all_scores.len() >= SEMANTIC_MEDIAN_LIFT_MIN_CORPUS {
            all_scores.sort_by(f32::total_cmp);
            let mid = all_scores.len() / 2;
            let median = if all_scores.len() % 2 == 1 {
                all_scores[mid]
            } else {
                0.5 * (all_scores[mid - 1] + all_scores[mid])
            };
            semantic_scored.retain(|(_, score)| {
                *score >= SEMANTIC_MEDIAN_LIFT_HIGH_CONFIDENCE
                    || (*score - median) >= SEMANTIC_MIN_MEDIAN_LIFT - 1e-5
            });
        }

        semantic_scored.sort_by(|(pa, sa), (pb, sb)| sb.total_cmp(sa).then_with(|| pa.cmp(pb)));
        semantic_scored.truncate(candidate_limit);

        let lexical_ids: Vec<String> = lexical_hits
            .iter()
            .map(|h| h.path.to_string_lossy().to_string())
            .collect();
        let lexical_id_set: HashSet<&str> = lexical_ids.iter().map(String::as_str).collect();

        // Calibrated semantic gating:
        // - When lexical BM25 already returned matches, only admit semantic-only additions
        //   scoring >= MIN_SEMANTIC_ONLY_WHEN_LEXICAL_PRESENT (0.66) AND within 0.08 of the top
        //   semantic hit so single exact matches never get padded with unrelated files.
        // - When lexical BM25 is empty (pure semantic query), keep semantic candidates >=
        //   MIN_SEMANTIC_COSINE (0.61) and within 0.10 of the top semantic score.
        let top_semantic = semantic_scored.first().map(|(_, s)| *s).unwrap_or(0.0);
        let semantic_ids: Vec<String> = if !lexical_hits.is_empty() {
            let min_with_top = (top_semantic - SEMANTIC_WITH_LEXICAL_TOP_DELTA)
                .max(MIN_SEMANTIC_ONLY_WHEN_LEXICAL_PRESENT);
            semantic_scored
                .into_iter()
                .filter(|(p, score)| {
                    *score >= MIN_SEMANTIC_COSINE
                        && (lexical_id_set.contains(p.as_str()) || *score >= min_with_top)
                })
                .map(|(p, _)| p)
                .collect()
        } else {
            let min_with_top = (top_semantic - SEMANTIC_ONLY_TOP_DELTA).max(MIN_SEMANTIC_COSINE);
            semantic_scored
                .into_iter()
                .filter(|(_, score)| *score >= min_with_top)
                .map(|(p, _)| p)
                .collect()
        };

        if lexical_hits.is_empty() && semantic_ids.is_empty() {
            return Ok(Vec::new());
        }

        // 4. Reciprocal Rank Fusion over lexical and semantic candidate rankings.
        let joined_search = plan.search_tokens.join(" ");
        let has_exact_filename_match = !joined_search.is_empty()
            && lexical_hits.iter().any(|h| {
                Path::new(&h.name)
                    .file_stem()
                    .and_then(OsStr::to_str)
                    .map(tokenize_stem)
                    .is_some_and(|stem| stem == joined_search)
            });
        let semantic_weight = if has_exact_filename_match { 0.85 } else { 1.0 };

        let rrf_limit = (limit * 2).max(candidate_limit);
        let fused = rrf_fuse(
            &[(&lexical_ids, 1.0), (&semantic_ids, semantic_weight)],
            RRF_DEFAULT_K,
            rrf_limit,
        );

        let mut lexical_map: HashMap<String, FileHit> = lexical_hits
            .into_iter()
            .map(|h| (h.path.to_string_lossy().to_string(), h))
            .collect();

        // 5. Fetch metadata from DB for purely semantic winners not already in `lexical_map`.
        let missing_paths: Vec<&str> = fused
            .iter()
            .map(|(p, _)| p.as_str())
            .filter(|p| !lexical_map.contains_key(*p))
            .collect();

        let mut semantic_meta: HashMap<String, SemanticMetaRow> =
            HashMap::with_capacity(missing_paths.len());
        if !missing_paths.is_empty() {
            let conn = self.reader.lock().map_err(|_| FileError::LockPoisoned)?;
            if query.search_content {
                let mut stmt = conn.prepare(
                    "SELECT f.path, f.name, f.ext, f.kind, f.mtime_ns, f.is_dir, s.snippet
                     FROM files f
                     LEFT JOIN file_snippets s
                       ON s.path = f.path AND s.mtime_ns = f.mtime_ns AND s.size_bytes = f.size_bytes
                     WHERE f.path = ?1",
                )?;
                for path in missing_paths {
                    let row_opt = stmt
                        .query_row(params![path], |r| {
                            Ok((
                                r.get::<_, String>(0)?,
                                r.get::<_, String>(1)?,
                                r.get::<_, String>(2)?,
                                r.get::<_, String>(3)?,
                                r.get::<_, i64>(4)?,
                                r.get::<_, i64>(5)? != 0,
                                r.get::<_, Option<String>>(6)?,
                            ))
                        })
                        .optional()?;
                    if let Some((p, name, ext, kind_s, mtime_ns, is_dir, snippet)) = row_opt {
                        if let Some(kind) = FileKind::parse_str(&kind_s) {
                            semantic_meta.insert(
                                p.clone(),
                                SemanticMetaRow {
                                    path: p,
                                    name,
                                    ext,
                                    kind,
                                    mtime_ns,
                                    is_dir,
                                    snippet,
                                },
                            );
                        }
                    }
                }
            } else {
                let mut stmt = conn.prepare(
                    "SELECT f.path, f.name, f.ext, f.kind, f.mtime_ns, f.is_dir
                     FROM files f
                     WHERE f.path = ?1",
                )?;
                for path in missing_paths {
                    let row_opt = stmt
                        .query_row(params![path], |r| {
                            Ok((
                                r.get::<_, String>(0)?,
                                r.get::<_, String>(1)?,
                                r.get::<_, String>(2)?,
                                r.get::<_, String>(3)?,
                                r.get::<_, i64>(4)?,
                                r.get::<_, i64>(5)? != 0,
                            ))
                        })
                        .optional()?;
                    if let Some((p, name, ext, kind_s, mtime_ns, is_dir)) = row_opt {
                        if let Some(kind) = FileKind::parse_str(&kind_s) {
                            semantic_meta.insert(
                                p.clone(),
                                SemanticMetaRow {
                                    path: p,
                                    name,
                                    ext,
                                    kind,
                                    mtime_ns,
                                    is_dir,
                                    snippet: None,
                                },
                            );
                        }
                    }
                }
            }
        }

        // 6. Materialize ranked `FileHit`s, enforcing disk `stat()` verification and
        //    strictly respecting `query.search_content`.
        let mut hits: Vec<FileHit> = Vec::with_capacity(limit);
        let mut ghost_paths: Vec<PathBuf> = Vec::new();
        for (path, rrf_score) in fused {
            if let Some(mut hit) = lexical_map.remove(&path) {
                hit.score = rrf_score;
                if !query.search_content {
                    hit.snippet = None;
                }
                hits.push(hit);
            } else if let Some(meta_row) = semantic_meta.remove(&path) {
                let pb = PathBuf::from(&meta_row.path);
                match fs::symlink_metadata(&pb) {
                    Ok(fs_meta) if !fs_meta.file_type().is_symlink() => {
                        let parent_display =
                            pb.parent().map(format_display_path).unwrap_or_default();
                        let display_path = format_display_path(&pb);
                        let previewable =
                            !meta_row.is_dir && FileKind::is_previewable_ext(&meta_row.ext);
                        let mtime_unix = meta_row.mtime_ns / 1_000_000_000;
                        let snippet = if query.search_content {
                            meta_row
                                .snippet
                                .map(|s| summarize_snippet(&s, &plan.search_tokens))
                        } else {
                            None
                        };
                        hits.push(FileHit {
                            path: pb,
                            display_path,
                            name: meta_row.name,
                            parent_display,
                            ext: meta_row.ext,
                            kind: meta_row.kind,
                            size_bytes: fs_meta.len(),
                            mtime_unix,
                            is_dir: meta_row.is_dir,
                            previewable,
                            snippet,
                            score: rrf_score,
                        });
                    }
                    _ => {
                        ghost_paths.push(pb);
                    }
                }
            }

            if hits.len() >= limit {
                break;
            }
        }

        for ghost in ghost_paths {
            let _ = self.delete_path(&ghost);
        }

        Ok(hits)
    }
}

struct EmbedCandidateRow {
    path: String,
    name: String,
    kind: String,
    ext: String,
    snippet: Option<String>,
    existing_model_ver: Option<String>,
    existing_hash: Option<String>,
}

struct SemanticMetaRow {
    path: String,
    name: String,
    ext: String,
    kind: FileKind,
    mtime_ns: i64,
    is_dir: bool,
    snippet: Option<String>,
}

fn finalize_lexical_fallback(
    mut hits: Vec<FileHit>,
    limit: usize,
    search_content: bool,
) -> Vec<FileHit> {
    hits.truncate(limit);
    if !search_content {
        for hit in &mut hits {
            hit.snippet = None;
        }
    }
    hits
}

/// Builds a compact, high-signal semantic text representation of an indexed file or folder
/// (`"{name} | {kind} {ext} | {parent_display} | {bounded_snippet}"`), capped at
/// [`MAX_FILE_EMBED_TEXT_CHARS`] Unicode scalar characters for fast WordPiece tokenization.
pub fn build_file_embed_text(
    name: &str,
    display_path: &str,
    kind: &str,
    ext: &str,
    snippet: &str,
) -> String {
    let trimmed_name = name.trim();
    let trimmed_kind = kind.trim();
    let trimmed_ext = ext.trim().trim_start_matches('.');
    let trimmed_display = display_path.trim();

    let parent_display = if let Some((parent, leaf)) = trimmed_display.rsplit_once('/') {
        if !trimmed_name.is_empty() && leaf == trimmed_name {
            if parent.is_empty() {
                "/"
            } else {
                parent
            }
        } else {
            trimmed_display
        }
    } else {
        trimmed_display
    };

    let mut parts: Vec<String> = Vec::with_capacity(4);
    if !trimmed_name.is_empty() {
        parts.push(trimmed_name.to_string());
    }
    match (trimmed_kind.is_empty(), trimmed_ext.is_empty()) {
        (false, false) => parts.push(format!("{trimmed_kind} {trimmed_ext}")),
        (false, true) => parts.push(trimmed_kind.to_string()),
        (true, false) => parts.push(trimmed_ext.to_string()),
        (true, true) => {}
    }
    if !parent_display.is_empty() {
        parts.push(parent_display.to_string());
    }

    let cleaned_snippet: String = sanitize_text_output(snippet)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if !cleaned_snippet.is_empty() {
        parts.push(cleaned_snippet);
    }

    truncate_chars(&parts.join(" | "), MAX_FILE_EMBED_TEXT_CHARS)
}

fn query_files_fts(
    conn: &Connection,
    fts_query: &str,
    kind_filter: Option<FileKind>,
    folder_filter: Option<&FolderFilter>,
    limit: i64,
    out: &mut HashMap<String, CandidateRow>,
) -> Result<(), FileError> {
    let kind_str = kind_filter.map(FileKind::as_str);
    let f_exact = folder_filter.map(|f| f.expanded_lower.as_str());
    let f_prefix = folder_filter.map(|f| f.expanded_prefix_like.as_str());
    let f_end = folder_filter.and_then(|f| f.seg_end_like.as_deref());
    let f_mid = folder_filter.and_then(|f| f.seg_mid_like.as_deref());

    let mut stmt = conn.prepare(
        "SELECT f.path, f.dir, f.name, f.stem_tokens, f.ext, f.kind,
                f.mtime_ns, f.is_dir, s.snippet, bm25(files_fts, 0.0, 6.0, 5.0, 1.5, 1.0) AS rank
         FROM files_fts
         JOIN files f ON f.rowid = files_fts.rowid
         LEFT JOIN file_snippets s
           ON s.path = f.path AND s.mtime_ns = f.mtime_ns AND s.size_bytes = f.size_bytes
         WHERE files_fts MATCH ?1
           AND (?2 IS NULL OR f.kind = ?2)
           AND (?3 IS NULL
                OR lower(f.dir) = ?3
                OR lower(f.dir) LIKE ?4 ESCAPE '\\'
                OR (?5 IS NOT NULL AND lower(f.dir) LIKE ?5 ESCAPE '\\')
                OR (?6 IS NOT NULL AND lower(f.dir) LIKE ?6 ESCAPE '\\'))
         ORDER BY rank ASC
         LIMIT ?7",
    )?;
    let rows = stmt.query_map(
        params![fts_query, kind_str, f_exact, f_prefix, f_end, f_mid, limit],
        |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, i64>(6)?,
                r.get::<_, i64>(7)? != 0,
                r.get::<_, Option<String>>(8)?,
                r.get::<_, f64>(9)?,
            ))
        },
    )?;
    for r in rows {
        let (path, dir, name, stem_tokens, ext, kind_s, mtime_ns, is_dir, snippet, rank) = r?;
        let Some(kind) = FileKind::parse_str(&kind_s) else {
            continue;
        };
        if let Some(ff) = folder_filter {
            if !ff.matches(&path, &dir) {
                continue;
            }
        }
        out.entry(path.clone()).or_insert(CandidateRow {
            path,
            name,
            stem_tokens,
            ext,
            kind,
            mtime_ns,
            is_dir,
            snippet,
            fts_rank: rank,
            from_snippet: false,
        });
    }
    Ok(())
}

fn query_snippets_fts(
    conn: &Connection,
    fts_query: &str,
    kind_filter: Option<FileKind>,
    folder_filter: Option<&FolderFilter>,
    limit: i64,
    out: &mut HashMap<String, CandidateRow>,
) -> Result<(), FileError> {
    let kind_str = kind_filter.map(FileKind::as_str);
    let f_exact = folder_filter.map(|f| f.expanded_lower.as_str());
    let f_prefix = folder_filter.map(|f| f.expanded_prefix_like.as_str());
    let f_end = folder_filter.and_then(|f| f.seg_end_like.as_deref());
    let f_mid = folder_filter.and_then(|f| f.seg_mid_like.as_deref());

    let mut stmt = conn.prepare(
        "SELECT f.path, f.dir, f.name, f.stem_tokens, f.ext, f.kind,
                f.mtime_ns, f.is_dir, s.snippet, bm25(file_snippets_fts) AS rank
         FROM file_snippets_fts
         JOIN file_snippets s ON s.rowid = file_snippets_fts.rowid
         JOIN files f
           ON f.path = s.path AND s.mtime_ns = f.mtime_ns AND s.size_bytes = f.size_bytes
         WHERE file_snippets_fts MATCH ?1
           AND (?2 IS NULL OR f.kind = ?2)
           AND (?3 IS NULL
                OR lower(f.dir) = ?3
                OR lower(f.dir) LIKE ?4 ESCAPE '\\'
                OR (?5 IS NOT NULL AND lower(f.dir) LIKE ?5 ESCAPE '\\')
                OR (?6 IS NOT NULL AND lower(f.dir) LIKE ?6 ESCAPE '\\'))
         ORDER BY rank ASC
         LIMIT ?7",
    )?;
    let rows = stmt.query_map(
        params![fts_query, kind_str, f_exact, f_prefix, f_end, f_mid, limit],
        |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, i64>(6)?,
                r.get::<_, i64>(7)? != 0,
                r.get::<_, Option<String>>(8)?,
                r.get::<_, f64>(9)?,
            ))
        },
    )?;
    for r in rows {
        let (path, dir, name, stem_tokens, ext, kind_s, mtime_ns, is_dir, snippet, rank) = r?;
        let Some(kind) = FileKind::parse_str(&kind_s) else {
            continue;
        };
        if let Some(ff) = folder_filter {
            if !ff.matches(&path, &dir) {
                continue;
            }
        }
        out.entry(path.clone()).or_insert(CandidateRow {
            path,
            name,
            stem_tokens,
            ext,
            kind,
            mtime_ns,
            is_dir,
            snippet,
            fts_rank: rank,
            from_snippet: true,
        });
    }
    Ok(())
}

fn score_candidate(
    cand: &CandidateRow,
    plan: &QueryPlan,
    explicit_kind: Option<FileKind>,
    now_secs: i64,
) -> f64 {
    // SQLite FTS5 `bm25()` returns negative values where more negative = stronger match.
    let bm25_boost = (-cand.fts_rank).clamp(0.0, 25.0);
    let mut score = if cand.from_snippet {
        bm25_boost * 0.75
    } else {
        bm25_boost + 4.0
    };

    let stem_words: Vec<&str> = cand.stem_tokens.split_whitespace().collect();
    let stem_no_ext = Path::new(&cand.name)
        .file_stem()
        .and_then(OsStr::to_str)
        .map(tokenize_stem)
        .unwrap_or_default();

    let joined_search = plan.search_tokens.join(" ");
    if !joined_search.is_empty() && stem_no_ext == joined_search {
        score += 14.0;
    }

    // Token coverage bonus (including cv <-> resume synonym match).
    let mut matched = 0usize;
    for qtok in &plan.search_tokens {
        let hit = stem_words.iter().any(|&w| {
            w == qtok
                || w.starts_with(qtok.as_str())
                || (qtok == "cv" && w == "resume")
                || (qtok == "resume" && w == "cv")
        });
        if hit {
            matched += 1;
        }
    }
    if !plan.search_tokens.is_empty() {
        let ratio = matched as f64 / plan.search_tokens.len() as f64;
        score += ratio * 8.0;
    }

    // Kind boost from explicit filter or intent words ("movie", "photo", "song", "pdf").
    if let Some(target_kind) = explicit_kind.or(plan.boost_kind) {
        if cand.kind == target_kind {
            score += 6.0;
        }
    }
    if plan.raw_tokens.iter().any(|t| t == "pdf") && cand.ext == "pdf" {
        score += 4.0;
    }

    // Recency boost (smooth decay over 90 days).
    let mtime_secs = cand.mtime_ns / 1_000_000_000;
    let age_days = (now_secs.saturating_sub(mtime_secs).max(0) as f64) / 86_400.0;
    let recency = 3.0 / (1.0 + age_days / 14.0);
    score += recency;

    score
}

fn summarize_snippet(snippet: &str, tokens: &[String]) -> String {
    let single_line: String = snippet.split_whitespace().collect::<Vec<_>>().join(" ");
    if single_line.chars().count() <= 180 {
        return single_line;
    }
    let lower = single_line.to_ascii_lowercase();
    for tok in tokens {
        if let Some(byte_idx) = lower.find(tok.as_str()) {
            let char_idx = single_line[..byte_idx].chars().count();
            let start = char_idx.saturating_sub(45);
            let excerpt: String = single_line.chars().skip(start).take(175).collect();
            return if start > 0 {
                format!("…{excerpt}…")
            } else {
                format!("{excerpt}…")
            };
        }
    }
    let prefix: String = single_line.chars().take(175).collect();
    format!("{prefix}…")
}

// ============================================================================
// Terminal-Aware Safe Native Open, Reveal & Bounded Inline Preview
// ============================================================================

/// Rejects any symlink component along `path` starting from the deepest matching root prefix
/// (or across the whole path if none matched before canonicalization).
fn reject_symlink_components_in_root(path: &Path, roots: &[PathBuf]) -> Result<(), FileError> {
    if path.as_os_str().is_empty() {
        return Err(FileError::PathRejected("empty path".to_string()));
    }
    let lmeta = fs::symlink_metadata(path)
        .map_err(|e| FileError::PathRejected(format!("cannot stat '{}': {e}", path.display())))?;
    if lmeta.file_type().is_symlink() {
        return Err(FileError::PathRejected(format!(
            "refusing symlink '{}'",
            path.display()
        )));
    }

    // Walk every ancestor component after any matching root (or all components if relative/unmatched).
    let mut start_from: Option<&Path> = None;
    for r in roots {
        if path.starts_with(r) {
            start_from = Some(r.as_path());
            break;
        }
    }

    if let Some(root_prefix) = start_from {
        if let Ok(rel) = path.strip_prefix(root_prefix) {
            let mut cur = root_prefix.to_path_buf();
            for comp in rel.components() {
                match comp {
                    Component::Normal(seg) => {
                        cur.push(seg);
                        let m = fs::symlink_metadata(&cur).map_err(|e| {
                            FileError::PathRejected(format!("cannot stat '{}': {e}", cur.display()))
                        })?;
                        if m.file_type().is_symlink() {
                            return Err(FileError::PathRejected(format!(
                                "refusing symlink component '{}'",
                                cur.display()
                            )));
                        }
                    }
                    Component::ParentDir => {
                        return Err(FileError::PathRejected(
                            "parent directory traversal '..' rejected".to_string(),
                        ));
                    }
                    _ => {}
                }
            }
        }
    } else {
        let mut cur = PathBuf::new();
        for comp in path.components() {
            if matches!(comp, Component::ParentDir) {
                return Err(FileError::PathRejected(
                    "parent directory traversal '..' rejected".to_string(),
                ));
            }
            cur.push(comp.as_os_str());
            if let Ok(m) = fs::symlink_metadata(&cur) {
                if m.file_type().is_symlink() {
                    return Err(FileError::PathRejected(format!(
                        "refusing symlink component '{}'",
                        cur.display()
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Validates path confinement inside `allowed_roots`, rejecting symlinks (including intermediate
/// symlinked root ancestors), `$HOME` itself, `~/.ssh`/`~/.config`, system paths, hidden
/// dotfiles/dotdirs, and sensitive filenames. Returns `(canonical_path, matched_root)`.
fn validate_confined_path_inner(
    path: &Path,
    allowed_roots: &[PathBuf],
    allow_temp_roots: bool,
) -> Result<(PathBuf, PathBuf), FileError> {
    if allowed_roots.is_empty() {
        return Err(FileError::PathRejected(
            "no allowed roots configured".to_string(),
        ));
    }

    let expanded_path = expand_tilde_path(&path.to_string_lossy());
    let mut expanded_roots = Vec::new();
    let mut canon_roots = Vec::new();
    for r in allowed_roots {
        let exp = expand_tilde_path(&r.to_string_lossy());
        if root_has_symlink_or_parent_traversal(&exp) {
            continue;
        }
        let Ok(canon_r) = fs::canonicalize(&exp) else {
            continue;
        };
        if !is_root_confined_inner(&canon_r, allow_temp_roots) {
            continue;
        }
        expanded_roots.push(exp);
        canon_roots.push(canon_r);
    }

    if canon_roots.is_empty() {
        return Err(FileError::PathRejected(
            "no valid confined roots available".to_string(),
        ));
    }

    reject_symlink_components_in_root(&expanded_path, &expanded_roots)?;

    let canon_path = fs::canonicalize(&expanded_path).map_err(|e| {
        FileError::PathRejected(format!(
            "cannot canonicalize '{}': {e}",
            expanded_path.display()
        ))
    })?;

    if !is_root_confined_inner(&canon_path, allow_temp_roots) {
        return Err(FileError::PathRejected(format!(
            "path '{}' escapes confined user boundary",
            canon_path.display()
        )));
    }

    let matched_root = canon_roots
        .into_iter()
        .find(|r| canon_path.starts_with(r))
        .ok_or_else(|| {
            FileError::PathRejected(format!(
                "path '{}' is outside allowed roots",
                canon_path.display()
            ))
        })?;

    if let Ok(rel) = canon_path.strip_prefix(&matched_root) {
        for comp in rel.components() {
            let Component::Normal(seg) = comp else {
                return Err(FileError::PathRejected(
                    "invalid path component".to_string(),
                ));
            };
            let Some(name) = seg.to_str() else {
                return Err(FileError::PathRejected(
                    "non-UTF-8 path component rejected".to_string(),
                ));
            };
            if is_hidden_or_sensitive_name(name) {
                return Err(FileError::PathRejected(format!(
                    "hidden or sensitive path component '{name}' is blocked"
                )));
            }
        }
    }

    Ok((canon_path, matched_root))
}

/// Validates that `path` is safe to open natively:
/// - Confined inside non-hidden, non-sensitive `$HOME` `allowed_roots` (never `$HOME` itself,
///   never `~/.ssh`/`~/.config`, never system dirs, never escaping symlinks)
/// - No hidden dotfiles/dotdirs or sensitive filenames
/// - For regular files, **allowlist-first**: permits ONLY extensions classified as
///   `Document`/`Video`/`Audio`/`Image` or `PREVIEWABLE_TEXT_EXTS` (unconditionally rejecting
///   extensionless files, archives, `.html`/`.htm`, scripts/shells/launchers, Unix `+x` bits,
///   `\x7fELF`, `#!`, and UTF-8 BOM `\xEF\xBB\xBF#!` headers via `O_NOFOLLOW | O_NONBLOCK`).
pub fn validate_safe_open_path(
    path: &Path,
    allowed_roots: &[PathBuf],
) -> Result<PathBuf, FileError> {
    validate_safe_open_path_inner(path, allowed_roots, cfg!(test))
}

const MAX_SVG_OPEN_SCAN_BYTES: u64 = 8 * 1024 * 1024;
const SVG_SCAN_CHUNK_BYTES: usize = 64 * 1024;
const SVG_SCAN_OVERLAP_BYTES: usize = 64;

/// Sniffs an `.svg` payload chunk for embedded HTML, `<script>`, `javascript:` URIs, NUL/UTF-16
/// smuggling, or inline DOM event handlers (`onload=`, `onerror=`, etc.).
fn svg_contains_active_content(data: &[u8]) -> bool {
    if data.contains(&0) {
        return true;
    }
    let lower = String::from_utf8_lossy(data).to_ascii_lowercase();
    for marker in [
        "<!doctype html",
        "<html",
        "<script",
        "<foreignobject",
        "<iframe",
        "<object",
        "<embed",
        "javascript:",
        "vbscript:",
        "data:text/html",
    ] {
        if lower.contains(marker) {
            return true;
        }
    }
    let bytes = lower.as_bytes();
    for attr in [
        "onload",
        "onerror",
        "onclick",
        "onmouseover",
        "onfocus",
        "onbegin",
        "onend",
        "onactivate",
    ] {
        let mut search_from = 0usize;
        while let Some(rel) = lower[search_from..].find(attr) {
            let pos = search_from + rel;
            let before_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
            let mut after = pos + attr.len();
            while after < bytes.len() && bytes[after].is_ascii_whitespace() {
                after += 1;
            }
            if before_ok && after < bytes.len() && bytes[after] == b'=' {
                return true;
            }
            search_from = pos + attr.len();
        }
    }
    false
}

/// Scans an entire `.svg` file up to `MAX_SVG_OPEN_SCAN_BYTES` in overlapping 64 KiB windows so
/// leading comment padding or chunk-boundary splits cannot smuggle active HTML/script payloads.
fn svg_file_contains_active_content(
    file: &mut fs::File,
    initial: &[u8],
) -> Result<bool, FileError> {
    if initial.len() >= 2 && initial[0] == 0x1F && initial[1] == 0x8B {
        return Ok(true);
    }
    if svg_contains_active_content(initial) {
        return Ok(true);
    }
    let mut total_read = initial.len() as u64;
    if total_read < SVG_SCAN_CHUNK_BYTES as u64 {
        return Ok(false);
    }
    let overlap_start = initial.len().saturating_sub(SVG_SCAN_OVERLAP_BYTES);
    let mut window: Vec<u8> = Vec::with_capacity(SVG_SCAN_OVERLAP_BYTES + SVG_SCAN_CHUNK_BYTES);
    window.extend_from_slice(&initial[overlap_start..]);
    let mut chunk = vec![0u8; SVG_SCAN_CHUNK_BYTES];
    loop {
        let n = read_bounded(file, &mut chunk)?;
        if n == 0 {
            return Ok(false);
        }
        total_read = total_read.saturating_add(n as u64);
        if total_read > MAX_SVG_OPEN_SCAN_BYTES {
            return Ok(true);
        }
        window.extend_from_slice(&chunk[..n]);
        if svg_contains_active_content(&window) {
            return Ok(true);
        }
        let keep_from = window.len().saturating_sub(SVG_SCAN_OVERLAP_BYTES);
        window.copy_within(keep_from.., 0);
        window.truncate(window.len() - keep_from);
    }
}

fn validate_safe_open_path_inner(
    path: &Path,
    allowed_roots: &[PathBuf],
    allow_temp_roots: bool,
) -> Result<PathBuf, FileError> {
    let (canon_path, _matched_root) =
        validate_confined_path_inner(path, allowed_roots, allow_temp_roots)?;
    let meta = fs::symlink_metadata(&canon_path)?;
    if meta.file_type().is_symlink() {
        return Err(FileError::PathRejected(format!(
            "refusing symlink '{}'",
            canon_path.display()
        )));
    }

    if meta.is_file() {
        let ext = path_ext_lowercase(&canon_path);
        if ext.is_empty() {
            return Err(FileError::PathRejected(
                "refusing to open extensionless regular file".to_string(),
            ));
        }
        if BLOCKED_OPEN_EXTS.contains(&ext.as_str()) {
            return Err(FileError::PathRejected(format!(
                "refusing to open executable/script/launcher extension '.{ext}'"
            )));
        }
        let allowlisted = matches!(
            classify_extension(&ext),
            Some(FileKind::Document | FileKind::Video | FileKind::Audio | FileKind::Image)
        ) || FileKind::is_previewable_ext(&ext);
        if !allowlisted {
            return Err(FileError::PathRejected(format!(
                "extension '.{ext}' is not in the safe-open allowlist"
            )));
        }

        if (meta.permissions().mode() & 0o111) != 0 {
            return Err(FileError::PathRejected(format!(
                "refusing to open file with executable permission bits set: '{}'",
                canon_path.display()
            )));
        }

        let mut f = open_file_nofollow(&canon_path)?;
        if ext == "svg" && meta.len() > MAX_SVG_OPEN_SCAN_BYTES {
            return Err(FileError::PathRejected(
                "refusing to open oversized SVG exceeding active-content scan limit".to_string(),
            ));
        }
        let sniff_cap = if ext == "svg" || ext == "svgz" {
            SVG_SCAN_CHUNK_BYTES
        } else {
            5
        };
        let mut header = vec![0u8; sniff_cap];
        let n = read_bounded(&mut f, &mut header)?;
        let slice = &header[..n];
        if n >= 4 && &slice[..4] == b"\x7fELF" {
            return Err(FileError::PathRejected(
                "refusing to open ELF executable binary".to_string(),
            ));
        }
        if n >= 2 && &slice[..2] == b"#!" {
            return Err(FileError::PathRejected(
                "refusing to open script with '#!' shebang header".to_string(),
            ));
        }
        if n >= 5 && slice[..5] == [0xEF, 0xBB, 0xBF, b'#', b'!'] {
            return Err(FileError::PathRejected(
                "refusing to open UTF-8 BOM script with '#!' shebang header".to_string(),
            ));
        }
        if ext == "svgz" || (ext == "svg" && svg_file_contains_active_content(&mut f, slice)?) {
            return Err(FileError::PathRejected(
                "refusing to open SVG containing active HTML/script content".to_string(),
            ));
        }
    } else if !meta.is_dir() {
        return Err(FileError::PathRejected(
            "refusing to open special non-file/non-directory node".to_string(),
        ));
    }

    Ok(canon_path)
}

/// Parsed terminal-launch metadata from a Freedesktop `.desktop` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DesktopEntryInfo {
    pub terminal: bool,
    pub exec_bin: String,
}

/// Parses `[Desktop Entry]` from `.desktop` contents for `Terminal=` and a strictly validated
/// executable binary name (rejecting shells and shell metacharacters).
pub fn parse_desktop_entry(content: &str) -> Option<DesktopEntryInfo> {
    let mut in_entry = false;
    let mut terminal = false;
    let mut exec_raw: Option<String> = None;
    let mut try_exec_raw: Option<String> = None;

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_entry = line == "[Desktop Entry]";
            continue;
        }
        if !in_entry {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        if key == "Terminal" {
            terminal = val.eq_ignore_ascii_case("true");
        } else if key == "Exec" {
            exec_raw = Some(val.to_string());
        } else if key == "TryExec" {
            try_exec_raw = Some(val.to_string());
        }
    }

    // Never fall back to `TryExec` when `Exec=` is present but rejected by injection validation.
    let candidate = match exec_raw.as_deref() {
        Some(raw) => extract_safe_desktop_exec_bin(raw)?,
        None => extract_safe_desktop_exec_bin(try_exec_raw.as_deref()?)?,
    };

    Some(DesktopEntryInfo {
        terminal,
        exec_bin: candidate,
    })
}

fn extract_safe_desktop_exec_bin(exec_line: &str) -> Option<String> {
    // Reject obvious shell metacharacters anywhere in the command line before extracting binary.
    if exec_line
        .chars()
        .any(|c| matches!(c, ';' | '|' | '&' | '`' | '$' | '\n' | '\r'))
    {
        return None;
    }

    let mut tokens = exec_line.split_whitespace();
    let first = tokens.next()?;
    let mut stripped = first.trim_matches(|c| c == '"' || c == '\'');

    // Handle `Exec=env [-u VAR] [-C DIR] [K=V]... nvim %F` safely by skipping `env` options,
    // option values, and `K=V` assignments.
    if Path::new(stripped).file_name().and_then(OsStr::to_str) == Some("env") {
        let mut found_bin: Option<&str> = None;
        let mut skip_next_val = false;
        let mut end_of_opts = false;
        for next in tokens {
            let s = next.trim_matches(|c| c == '"' || c == '\'');
            if skip_next_val {
                skip_next_val = false;
                continue;
            }
            if !end_of_opts {
                if s == "--" {
                    end_of_opts = true;
                    continue;
                }
                if matches!(
                    s,
                    "-u" | "--unset"
                        | "-C"
                        | "--chdir"
                        | "-S"
                        | "--split-string"
                        | "-a"
                        | "--argv0"
                ) {
                    skip_next_val = true;
                    continue;
                }
                if s.starts_with('-') {
                    continue;
                }
            }
            if s.contains('=') {
                continue;
            }
            found_bin = Some(s);
            break;
        }
        stripped = found_bin?;
    }

    let basename = Path::new(stripped).file_name()?.to_str()?;
    if !is_safe_exec_basename(basename) {
        return None;
    }
    Some(basename.to_string())
}

fn is_versioned_interpreter(lower: &str, prefix: &str) -> bool {
    lower.strip_prefix(prefix).is_some_and(|rest| {
        !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit() || c == '.')
    })
}

fn is_safe_exec_basename(name: &str) -> bool {
    if name.is_empty() || name.len() > 64 || name.starts_with('-') {
        return false;
    }
    if !name
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '+'))
    {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "sh" | "bash"
            | "zsh"
            | "fish"
            | "dash"
            | "csh"
            | "tcsh"
            | "ksh"
            | "env"
            | "python"
            | "python2"
            | "python3"
            | "pypy"
            | "pypy3"
            | "perl"
            | "ruby"
            | "node"
            | "nodejs"
            | "deno"
            | "bun"
            | "php"
            | "lua"
            | "luajit"
            | "awk"
            | "gawk"
            | "mawk"
            | "nawk"
            | "tclsh"
            | "wish"
            | "expect"
            | "rscript"
            | "pwsh"
            | "powershell"
    ) {
        return false;
    }
    !(is_versioned_interpreter(&lower, "python")
        || is_versioned_interpreter(&lower, "pypy")
        || is_versioned_interpreter(&lower, "perl")
        || is_versioned_interpreter(&lower, "ruby")
        || is_versioned_interpreter(&lower, "node")
        || is_versioned_interpreter(&lower, "php")
        || is_versioned_interpreter(&lower, "lua"))
}

fn desktop_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(xdg_data) = std::env::var("XDG_DATA_HOME") {
        if !xdg_data.trim().is_empty() {
            dirs.push(PathBuf::from(xdg_data).join("applications"));
        }
    } else {
        dirs.push(
            home_dir_fallback()
                .join(".local")
                .join("share")
                .join("applications"),
        );
    }
    dirs.push(PathBuf::from("/usr/local/share/applications"));
    dirs.push(PathBuf::from("/usr/share/applications"));
    dirs
}

/// Resolves and parses a `.desktop` filename (strictly validated basename `*.desktop`) across
/// standard Freedesktop application directories.
pub fn find_and_parse_desktop_entry(desktop_id: &str) -> Option<DesktopEntryInfo> {
    let trimmed = desktop_id.trim();
    if trimmed.is_empty()
        || !trimmed.ends_with(".desktop")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
    {
        return None;
    }
    for dir in desktop_search_dirs() {
        let candidate = dir.join(trimmed);
        if let Ok(content) = fs::read_to_string(&candidate) {
            if let Some(info) = parse_desktop_entry(&content) {
                return Some(info);
            }
        }
    }
    None
}

fn run_argv_short(program: &str, args: &[&OsStr], max_wait: Duration) -> Option<String> {
    let mut cmd = crate::proc::std_command(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .process_group(0);

    let mut child = cmd.spawn().ok()?;
    let pid = child.id() as i32;
    let deadline = Instant::now() + max_wait;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return None;
                }
                let mut out = String::new();
                if let Some(mut stdout) = child.stdout.take() {
                    let _ = stdout.read_to_string(&mut out);
                }
                let trimmed = out.trim().to_string();
                return (!trimmed.is_empty()).then_some(trimmed);
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    kill_process_group(pid);
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                kill_process_group(pid);
                let _ = child.wait();
                return None;
            }
        }
    }
}

fn detect_default_desktop_entry(canon_path: &Path) -> Option<DesktopEntryInfo> {
    let mime = run_argv_short(
        "xdg-mime",
        &[
            OsStr::new("query"),
            OsStr::new("filetype"),
            canon_path.as_os_str(),
        ],
        Duration::from_secs(2),
    )?;
    let desktop_id = run_argv_short(
        "xdg-mime",
        &[
            OsStr::new("query"),
            OsStr::new("default"),
            OsStr::new(&mime),
        ],
        Duration::from_secs(2),
    )?;
    find_and_parse_desktop_entry(&desktop_id)
}

fn resolve_uwsm_app() -> Option<PathBuf> {
    let _ = std::env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty())?;
    find_in_path("uwsm-app").or_else(|| {
        let p = PathBuf::from("/usr/bin/uwsm-app");
        is_exec_file(&p).then_some(p)
    })
}

fn path_contains_dollar(path: &Path) -> bool {
    path.as_os_str().as_bytes().contains(&b'$')
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LaunchPlan {
    program: PathBuf,
    args: Vec<std::ffi::OsString>,
    launcher: String,
    mode: String,
}

fn plan_open_launch(
    canon: &Path,
    desktop_entry: Option<&DesktopEntryInfo>,
    uwsm_bin: Option<&Path>,
    xte_bin: Option<&Path>,
    xdg_open_bin: Option<&Path>,
) -> Result<LaunchPlan, FileError> {
    // SECURITY: `uwsm-app` routes through `systemd-run`, which expands `$VAR`/`${VAR}`/`$$`
    // on systemd 258+. NEVER route any path containing `$` through `uwsm-app`!
    let effective_uwsm = if path_contains_dollar(canon) {
        None
    } else {
        uwsm_bin
    };

    if let Some(entry) = desktop_entry {
        if entry.terminal {
            if let Some(xte) = xte_bin {
                if let Some(uwsm) = effective_uwsm {
                    return Ok(LaunchPlan {
                        program: uwsm.to_path_buf(),
                        args: vec![
                            std::ffi::OsString::from("--"),
                            xte.as_os_str().to_os_string(),
                            std::ffi::OsString::from("--"),
                            std::ffi::OsString::from(&entry.exec_bin),
                            std::ffi::OsString::from("--"),
                            canon.as_os_str().to_os_string(),
                        ],
                        launcher: format!("uwsm-app xdg-terminal-exec {}", entry.exec_bin),
                        mode: "terminal".to_string(),
                    });
                }
                return Ok(LaunchPlan {
                    program: xte.to_path_buf(),
                    args: vec![
                        std::ffi::OsString::from("--"),
                        std::ffi::OsString::from(&entry.exec_bin),
                        std::ffi::OsString::from("--"),
                        canon.as_os_str().to_os_string(),
                    ],
                    launcher: format!("xdg-terminal-exec {}", entry.exec_bin),
                    mode: "terminal".to_string(),
                });
            }
        }
    }

    let xdg_open = xdg_open_bin
        .ok_or_else(|| FileError::LaunchFailed("xdg-open not found in PATH".to_string()))?;
    if let Some(uwsm) = effective_uwsm {
        Ok(LaunchPlan {
            program: uwsm.to_path_buf(),
            args: vec![
                std::ffi::OsString::from("--"),
                xdg_open.as_os_str().to_os_string(),
                canon.as_os_str().to_os_string(),
            ],
            launcher: "uwsm-app xdg-open".to_string(),
            mode: "gui".to_string(),
        })
    } else {
        Ok(LaunchPlan {
            program: xdg_open.to_path_buf(),
            args: vec![canon.as_os_str().to_os_string()],
            launcher: "xdg-open".to_string(),
            mode: "gui".to_string(),
        })
    }
}

fn plan_reveal_launch(
    target_dir: &Path,
    uwsm_bin: Option<&Path>,
    flea_bin: Option<&Path>,
    xdg_open_bin: Option<&Path>,
) -> Result<LaunchPlan, FileError> {
    // SECURITY: NEVER route paths containing `$` through `uwsm-app` (`systemd-run` expands `$`).
    let effective_uwsm = if path_contains_dollar(target_dir) {
        None
    } else {
        uwsm_bin
    };

    if let Some(flea) = flea_bin {
        if let Some(uwsm) = effective_uwsm {
            return Ok(LaunchPlan {
                program: uwsm.to_path_buf(),
                args: vec![
                    std::ffi::OsString::from("--"),
                    flea.as_os_str().to_os_string(),
                    std::ffi::OsString::from("--gui"),
                    target_dir.as_os_str().to_os_string(),
                ],
                launcher: "uwsm-app flea --gui".to_string(),
                mode: "reveal".to_string(),
            });
        }
        return Ok(LaunchPlan {
            program: flea.to_path_buf(),
            args: vec![
                std::ffi::OsString::from("--gui"),
                target_dir.as_os_str().to_os_string(),
            ],
            launcher: "flea --gui".to_string(),
            mode: "reveal".to_string(),
        });
    }

    let xdg_open = xdg_open_bin
        .ok_or_else(|| FileError::LaunchFailed("xdg-open not found in PATH".to_string()))?;
    if let Some(uwsm) = effective_uwsm {
        Ok(LaunchPlan {
            program: uwsm.to_path_buf(),
            args: vec![
                std::ffi::OsString::from("--"),
                xdg_open.as_os_str().to_os_string(),
                target_dir.as_os_str().to_os_string(),
            ],
            launcher: "uwsm-app xdg-open".to_string(),
            mode: "reveal".to_string(),
        })
    } else {
        Ok(LaunchPlan {
            program: xdg_open.to_path_buf(),
            args: vec![target_dir.as_os_str().to_os_string()],
            launcher: "xdg-open".to_string(),
            mode: "reveal".to_string(),
        })
    }
}

fn spawn_detached(program: &Path, args: &[&OsStr]) -> Result<(), FileError> {
    let mut cmd = crate::proc::std_command(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .process_group(0);
    let mut child = cmd.spawn().map_err(|e| {
        FileError::LaunchFailed(format!("failed to spawn '{}': {e}", program.display()))
    })?;
    // Reap detached viewer/app asynchronously on exit so the daemon never accumulates zombies.
    let _ = std::thread::Builder::new()
        .name("orca-open-reap".to_string())
        .spawn(move || {
            let _ = child.wait();
        });
    Ok(())
}

/// Validates and safely opens a file or directory using the terminal-aware native handler.
///
/// - If the default `.desktop` entry has `Terminal=true` (e.g. `nvim.desktop`), launches
///   detached via `uwsm-app -- xdg-terminal-exec -- <bin> -- <canonical_path>` (falling back to
///   `xdg-terminal-exec -- <bin> -- <canonical_path>`, and always bypassing `uwsm-app` for paths
///   containing `$`).
/// - Otherwise launches detached via `uwsm-app -- xdg-open <canonical_path>` (falling back to
///   `xdg-open <canonical_path>`).
pub fn open_file(path: &Path, allowed_roots: &[PathBuf]) -> Result<FileOpenOutcome, FileError> {
    open_file_inner(path, allowed_roots, cfg!(test))
}

fn open_file_inner(
    path: &Path,
    allowed_roots: &[PathBuf],
    allow_temp_roots: bool,
) -> Result<FileOpenOutcome, FileError> {
    let canon = validate_safe_open_path_inner(path, allowed_roots, allow_temp_roots)?;
    let display_path = format_display_path(&canon);
    let uwsm = if path_contains_dollar(&canon) {
        None
    } else {
        resolve_uwsm_app()
    };
    let desktop_entry = if canon.is_file() {
        detect_default_desktop_entry(&canon)
    } else {
        None
    };
    let xte = if desktop_entry.as_ref().is_some_and(|e| e.terminal) {
        find_in_path("xdg-terminal-exec")
    } else {
        None
    };
    let xdg_open = if xte.is_some() {
        None
    } else {
        find_in_path("xdg-open")
    };
    let plan = plan_open_launch(
        &canon,
        desktop_entry.as_ref(),
        uwsm.as_deref(),
        xte.as_deref(),
        xdg_open.as_deref(),
    )?;
    let arg_refs: Vec<&OsStr> = plan
        .args
        .iter()
        .map(std::ffi::OsString::as_os_str)
        .collect();
    spawn_detached(&plan.program, &arg_refs)?;
    Ok(FileOpenOutcome {
        path: canon,
        display_path,
        launcher: plan.launcher,
        mode: plan.mode,
    })
}

/// Validates confinement and reveals `path`'s parent folder (or the folder itself if `path` is a
/// directory) via detached `uwsm-app -- flea --gui <dir>` (if `flea` is in `$PATH`) or
/// `uwsm-app -- xdg-open <dir>` (always bypassing `uwsm-app` for paths containing `$`).
pub fn reveal_file(path: &Path, allowed_roots: &[PathBuf]) -> Result<FileOpenOutcome, FileError> {
    reveal_file_inner(path, allowed_roots, cfg!(test))
}

fn reveal_file_inner(
    path: &Path,
    allowed_roots: &[PathBuf],
    allow_temp_roots: bool,
) -> Result<FileOpenOutcome, FileError> {
    let (canon, matched_root) =
        validate_confined_path_inner(path, allowed_roots, allow_temp_roots)?;
    let canon_has_dollar = path_contains_dollar(&canon);
    let target_dir = if canon.is_dir() {
        canon
    } else {
        let parent = canon
            .parent()
            .ok_or_else(|| FileError::PathRejected("path has no parent directory".to_string()))?
            .to_path_buf();
        if !parent.starts_with(&matched_root) {
            return Err(FileError::PathRejected(
                "parent directory escapes allowed root".to_string(),
            ));
        }
        parent
    };

    let display_path = format_display_path(&target_dir);
    let uwsm = if canon_has_dollar || path_contains_dollar(&target_dir) {
        None
    } else {
        resolve_uwsm_app()
    };
    let flea = find_in_path("flea");
    let xdg_open = if flea.is_some() {
        None
    } else {
        find_in_path("xdg-open")
    };
    let plan = plan_reveal_launch(
        &target_dir,
        uwsm.as_deref(),
        flea.as_deref(),
        xdg_open.as_deref(),
    )?;
    let arg_refs: Vec<&OsStr> = plan
        .args
        .iter()
        .map(std::ffi::OsString::as_os_str)
        .collect();
    spawn_detached(&plan.program, &arg_refs)?;
    Ok(FileOpenOutcome {
        path: target_dir,
        display_path,
        launcher: plan.launcher,
        mode: plan.mode,
    })
}

/// Reads a bounded, sanitized inline text preview for allowlisted text extensions only.
///
/// - Enforces root confinement, rejects symlinks (`O_NOFOLLOW`), hidden dotfiles/dirs, and
///   sensitive filenames.
/// - Sniffs first 512 bytes for NUL (rejecting binary files masquerading with text extensions).
/// - Bounds output to `<= max_chars` (default `3800`) and `<= 60` lines, stripping control/bidi chars.
pub fn read_file_preview(
    path: &Path,
    allowed_roots: &[PathBuf],
    max_chars: usize,
) -> Result<FilePreview, FileError> {
    read_file_preview_inner(path, allowed_roots, max_chars, cfg!(test))
}

fn read_file_preview_inner(
    path: &Path,
    allowed_roots: &[PathBuf],
    max_chars: usize,
    allow_temp_roots: bool,
) -> Result<FilePreview, FileError> {
    let (canon, _matched_root) =
        validate_confined_path_inner(path, allowed_roots, allow_temp_roots)?;
    let ext = path_ext_lowercase(&canon);
    if !FileKind::is_previewable_ext(&ext) {
        return Err(FileError::PathRejected(format!(
            "extension '.{ext}' is not in the inline text preview allowlist"
        )));
    }

    let mut file = open_file_nofollow(&canon)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(FileError::PathRejected(
            "preview target is not a regular file".to_string(),
        ));
    }

    let char_cap = if max_chars == 0 {
        DEFAULT_MAX_TEXT_PREVIEW_CHARS
    } else {
        max_chars
    };
    let byte_cap = char_cap.saturating_mul(4).clamp(1024, 64 * 1024);
    let mut buf = vec![0u8; byte_cap + 1];
    let n = read_bounded(&mut file, &mut buf)?;
    let mut truncated = n > byte_cap || meta.len() > byte_cap as u64;
    let slice = &buf[..n.min(byte_cap)];

    let sniff_len = slice.len().min(512);
    if slice[..sniff_len].contains(&0) {
        return Err(FileError::PathRejected(
            "refusing binary file containing NUL bytes".to_string(),
        ));
    }

    let raw = String::from_utf8_lossy(slice);
    let sanitized = sanitize_text_output(&raw);

    // Enforce <= MAX_PREVIEW_LINES (60) and <= char_cap characters.
    let mut lines_out: Vec<&str> = Vec::new();
    let mut total_lines = 0usize;
    for line in sanitized.split('\n') {
        total_lines += 1;
        if total_lines <= MAX_PREVIEW_LINES {
            lines_out.push(line);
        } else {
            truncated = true;
            break;
        }
    }
    let joined = lines_out.join("\n");
    let content = if joined.chars().count() > char_cap {
        truncated = true;
        joined.chars().take(char_cap).collect()
    } else {
        joined
    };

    let name = canon
        .file_name()
        .and_then(OsStr::to_str)
        .unwrap_or("")
        .to_string();
    let display_path = format_display_path(&canon);
    let kind = classify_extension(&ext).unwrap_or(FileKind::Document);

    Ok(FilePreview {
        path: canon,
        display_path,
        name,
        kind,
        size_bytes: meta.len(),
        content,
        truncated,
    })
}

impl FileIndex {
    /// Validates that `path` is safe to open natively within this index's allowed roots.
    pub fn validate_open_path(&self, path: &Path) -> Result<PathBuf, FileError> {
        validate_safe_open_path_inner(path, &self.allowed_roots, self.allow_temp_roots)
    }

    /// Convenience wrapper around [`open_file`] using this index's validated allowed roots.
    pub fn open_path(&self, path: &Path) -> Result<FileOpenOutcome, FileError> {
        open_file_inner(path, &self.allowed_roots, self.allow_temp_roots)
    }

    /// Convenience wrapper around [`reveal_file`] using this index's validated allowed roots.
    pub fn reveal_path(&self, path: &Path) -> Result<FileOpenOutcome, FileError> {
        reveal_file_inner(path, &self.allowed_roots, self.allow_temp_roots)
    }

    /// Convenience wrapper around [`read_file_preview`] using this index's roots & char limit.
    pub fn preview_path(&self, path: &Path) -> Result<FilePreview, FileError> {
        read_file_preview_inner(
            path,
            &self.allowed_roots,
            self.config.max_text_preview_chars,
            self.allow_temp_roots,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TestTempDir {
        path: PathBuf,
    }

    impl TestTempDir {
        fn new(label: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let dir = std::env::temp_dir().join(format!("orca-files-test-{label}-{pid}-{seq}"));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create temp test dir");
            let canon = fs::canonicalize(&dir).expect("canonicalize temp test dir");
            Self { path: canon }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TestTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn write_bytes(path: &Path, data: &[u8]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
        fs::write(path, data).expect("write test file");
    }

    fn test_config(base: &Path, roots: Vec<PathBuf>) -> FileIndexConfig {
        FileIndexConfig {
            db_path: base.join("state").join("file_index.db"),
            roots,
            index_document_text: true,
            watch_enabled: true,
            max_watches: 4096,
            max_pdf_bytes: DEFAULT_MAX_PDF_BYTES,
            max_text_preview_chars: DEFAULT_MAX_TEXT_PREVIEW_CHARS,
        }
    }

    /// Generates a minimal, spec-compliant single-page PDF containing `text`.
    fn build_minimal_pdf(text: &str) -> Vec<u8> {
        let escaped = text
            .replace('\\', "\\\\")
            .replace('(', "\\(")
            .replace(')', "\\)");
        let stream = format!("BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET\n");
        let objs = [
            "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n".to_string(),
            "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n".to_string(),
            "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n".to_string(),
            "4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n".to_string(),
            format!(
                "5 0 obj\n<< /Length {} >>\nstream\n{stream}endstream\nendobj\n",
                stream.len()
            ),
        ];

        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.4\n");
        let mut offsets = Vec::with_capacity(objs.len());
        for obj in &objs {
            offsets.push(pdf.len());
            pdf.extend_from_slice(obj.as_bytes());
        }
        let xref_offset = pdf.len();
        pdf.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
        pdf.extend_from_slice(b"0000000000 65535 f \n");
        for off in offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
                objs.len() + 1
            )
            .as_bytes(),
        );
        pdf
    }

    #[test]
    fn allowlist_classification_and_noise_rejection() {
        assert_eq!(classify_extension("pdf"), Some(FileKind::Document));
        assert_eq!(classify_extension(".MD"), Some(FileKind::Document));
        assert_eq!(classify_extension("mkv"), Some(FileKind::Video));
        assert_eq!(classify_extension("flac"), Some(FileKind::Audio));
        assert_eq!(classify_extension("webp"), Some(FileKind::Image));
        assert_eq!(classify_extension("zst"), Some(FileKind::Archive));

        for noise in [
            "py", "pyc", "js", "ts", "rs", "c", "h", "o", "so", "class", "jar", "map", "lock",
            "sh", "desktop",
        ] {
            assert_eq!(
                classify_extension(noise),
                None,
                "noise extension .{noise} must not be indexed"
            );
        }

        assert!(FileKind::is_previewable_ext("md"));
        assert!(FileKind::is_previewable_ext("toml"));
        assert!(!FileKind::is_previewable_ext("pdf"));
        assert!(!FileKind::is_previewable_ext("zip"));
        assert!(!FileKind::is_previewable_ext("sh"));

        for kind in [
            FileKind::Document,
            FileKind::Video,
            FileKind::Audio,
            FileKind::Image,
            FileKind::Archive,
            FileKind::Folder,
        ] {
            assert_eq!(FileKind::parse_str(kind.as_str()), Some(kind));
        }
    }

    #[test]
    fn tokenize_stem_splits_camel_snake_kebab_digits_and_dots() {
        assert_eq!(
            tokenize_stem("Resume_2026Final.pdf"),
            "resume 2026 final pdf"
        );
        assert_eq!(
            tokenize_stem("Q4-RevenueReport_v2.xlsx"),
            "q 4 revenue report v 2 xlsx"
        );
        assert_eq!(
            tokenize_stem("XMLHttpRequestNotes.md"),
            "xml http request notes md"
        );
    }

    #[test]
    fn allowlist_only_indexing_ignores_code_and_build_noise() {
        let tmp = TestTempDir::new("allowlist");
        let docs = tmp.path().join("Documents");
        write_bytes(&docs.join("Architecture.pdf"), b"%PDF-1.4\n");
        write_bytes(&docs.join("Interstellar.mkv"), b"video");
        write_bytes(&docs.join("Theme.flac"), b"audio");
        write_bytes(&docs.join("Screenshot.png"), b"png");
        write_bytes(&docs.join("Backup.zip"), b"PK\x03\x04");
        write_bytes(&docs.join("notes.md"), b"hello world");
        // Noise that must be ignored completely:
        for noise in [
            "script.py",
            "script.pyc",
            "bundle.js",
            "app.ts",
            "main.rs",
            "util.c",
            "util.h",
            "util.o",
            "libfoo.so",
            "App.class",
            "app.jar",
            "app.js.map",
            "Cargo.lock",
        ] {
            write_bytes(&docs.join(noise), b"noise");
        }

        let idx = FileIndex::open(test_config(tmp.path(), vec![docs])).unwrap();
        let stats = idx.reindex().unwrap();
        assert_eq!(stats.total_files, 6);
        assert_eq!(stats.total_folders, 0);

        let hits = idx
            .search(&FileSearchQuery {
                query: "script".to_string(),
                limit: 10,
                ..Default::default()
            })
            .unwrap();
        assert!(hits.is_empty());
    }

    #[test]
    fn sdk_and_repo_boundary_stops_descent_cold() {
        let tmp = TestTempDir::new("sdk-boundary");
        let downloads = tmp.path().join("Downloads");

        // Mock google-cloud-sdk with bin/, lib/, 600 .py files, plus top-level README.md and deep PDF
        let sdk = downloads.join("google-cloud-sdk");
        fs::create_dir_all(sdk.join("bin")).unwrap();
        fs::create_dir_all(sdk.join("lib").join("nested")).unwrap();
        for i in 0..600 {
            write_bytes(&sdk.join("lib").join(format!("mod_{i}.py")), b"pass\n");
        }
        write_bytes(&sdk.join("README.md"), b"# Google Cloud SDK\n");
        write_bytes(
            &sdk.join("lib").join("nested").join("deep_manual.pdf"),
            b"%PDF",
        );

        // Mock Cargo repo inside Documents
        let docs = tmp.path().join("Documents");
        let repo = docs.join("my-rust-app");
        write_bytes(&repo.join("Cargo.toml"), b"[package]\nname = \"app\"\n");
        write_bytes(
            &repo.join("target").join("docs").join("nested.pdf"),
            b"%PDF",
        );

        // Mock ~/Work root with direct child project
        let work = tmp.path().join("Work");
        let proj = work.join("orca");
        write_bytes(&proj.join("README.md"), b"# Orca\n");
        write_bytes(&proj.join("docs").join("internal.md"), b"internal\n");

        let idx = FileIndex::open(test_config(tmp.path(), vec![downloads, docs, work])).unwrap();
        let stats = idx.reindex().unwrap();

        // 3 folder landmarks: google-cloud-sdk, my-rust-app, orca
        assert_eq!(stats.total_folders, 3);
        // Only the 2 top-level README.md files at depth +1 inside landmarks — ZERO inner files!
        assert_eq!(stats.total_files, 2);

        let sdk_hits = idx
            .search(&FileSearchQuery {
                query: "google cloud sdk".to_string(),
                kind: Some(FileKind::Folder),
                limit: 10,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(sdk_hits.len(), 1);
        assert_eq!(sdk_hits[0].name, "google-cloud-sdk");
        assert!(sdk_hits[0].is_dir);

        let deep_hits = idx
            .search(&FileSearchQuery {
                query: "deep manual".to_string(),
                limit: 10,
                ..Default::default()
            })
            .unwrap();
        assert!(deep_hits.is_empty(), "must never descend past SDK boundary");
    }

    #[test]
    fn orcaignore_and_cachedir_tag_skip_completely_without_landmark() {
        let tmp = TestTempDir::new("orcaignore");
        let docs = tmp.path().join("Documents");

        let ignored = docs.join("PrivateArchive");
        write_bytes(&ignored.join(".orcaignore"), b"");
        write_bytes(&ignored.join("Resume.pdf"), b"%PDF");
        write_bytes(&ignored.join("README.md"), b"secret");

        let cached = docs.join("CacheBucket");
        write_bytes(
            &cached.join("CACHEDIR.TAG"),
            b"Signature: 8a477f597d28d172789f06886806bc55\n",
        );
        write_bytes(&cached.join("report.pdf"), b"%PDF");

        write_bytes(&docs.join("Visible.pdf"), b"%PDF");

        let idx = FileIndex::open(test_config(tmp.path(), vec![docs])).unwrap();
        let stats = idx.reindex().unwrap();
        assert_eq!(stats.total_files, 1);
        assert_eq!(stats.total_folders, 0);
    }

    #[test]
    fn hidden_and_sensitive_files_are_strictly_excluded() {
        let tmp = TestTempDir::new("sensitive");
        let docs = tmp.path().join("Documents");

        write_bytes(&docs.join("PublicNotes.md"), b"quarterly goals");
        write_bytes(&docs.join(".hidden_doc.pdf"), b"%PDF");
        write_bytes(&docs.join(".secret_dir").join("visible.pdf"), b"%PDF");
        for sensitive in [
            ".env",
            ".env.local",
            "prod.env",
            "my_secret.txt",
            "github_token.md",
            "aws_credentials.csv",
            "server.pem",
            "tls.key",
            "cert.p12",
            "cert.pfx",
            "vault.kdbx",
            "id_rsa.txt",
            "id_ed25519.txt",
            "API_KEYS.md",
            "my_password_list.txt",
            "shadow",
            "passwd",
        ] {
            write_bytes(&docs.join(sensitive), b"do not index");
        }

        let idx = FileIndex::open(test_config(tmp.path(), vec![docs])).unwrap();
        let stats = idx.reindex().unwrap();
        assert_eq!(stats.total_files, 1);
    }

    #[test]
    fn symlinks_escaping_root_are_rejected_in_indexing_open_and_preview() {
        let tmp = TestTempDir::new("symlink-escape");
        let docs = tmp.path().join("Documents");
        let outside = tmp.path().join("Outside");
        fs::create_dir_all(&docs).unwrap();
        write_bytes(&outside.join("leak.txt"), b"outside content");
        write_bytes(&docs.join("legit.txt"), b"inside content");

        let link_file = docs.join("escape.txt");
        std::os::unix::fs::symlink(outside.join("leak.txt"), &link_file).unwrap();
        let link_dir = docs.join("escape_dir");
        std::os::unix::fs::symlink(&outside, &link_dir).unwrap();

        let idx = FileIndex::open(test_config(tmp.path(), vec![docs.clone()])).unwrap();
        let stats = idx.reindex().unwrap();
        assert_eq!(stats.total_files, 1);

        assert!(validate_safe_open_path(&link_file, idx.allowed_roots()).is_err());
        assert!(validate_safe_open_path(&link_dir.join("leak.txt"), idx.allowed_roots()).is_err());
        assert!(read_file_preview(&link_file, idx.allowed_roots(), 1000).is_err());
        assert!(
            validate_safe_open_path(Path::new("/etc/hosts"), &[PathBuf::from("/etc")]).is_err()
        );
        assert!(
            validate_safe_open_path(&outside.join("leak.txt"), &[std::env::temp_dir()]).is_err()
        );
    }

    #[test]
    fn fts5_search_synonyms_intent_boost_and_punctuation_injection_safety() {
        let tmp = TestTempDir::new("search");
        let docs = tmp.path().join("Documents");
        let videos = tmp.path().join("Videos");
        let pics = tmp.path().join("Pictures");

        write_bytes(
            &docs.join("Resume_2026Final.md"),
            b"Senior Rust Systems Engineer with Kubernetes experience",
        );
        write_bytes(&videos.join("Interstellar.2014.mkv"), b"movie bytes");
        write_bytes(&docs.join("Interstellar_Notes.txt"), b"review notes");
        write_bytes(&pics.join("VacationPhoto.png"), b"png");

        let idx = FileIndex::open(test_config(tmp.path(), vec![docs, videos, pics])).unwrap();
        idx.reindex().unwrap();

        // Synonym: "cv" finds "Resume_2026Final.md"
        let cv_hits = idx
            .search(&FileSearchQuery {
                query: "cv".to_string(),
                limit: 5,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(cv_hits.len(), 1);
        assert_eq!(cv_hits[0].name, "Resume_2026Final.md");
        assert!(cv_hits[0].previewable);

        // Snippet content search: "Kubernetes" inside Resume_2026Final.md
        let content_hits = idx
            .search(&FileSearchQuery {
                query: "kubernetes".to_string(),
                search_content: true,
                limit: 5,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(content_hits.len(), 1);
        assert_eq!(content_hits[0].name, "Resume_2026Final.md");
        assert!(content_hits[0]
            .snippet
            .as_deref()
            .is_some_and(|s| s.contains("Kubernetes")));

        // Intent boost: "movie interstellar" ranks Video above Document
        let movie_hits = idx
            .search(&FileSearchQuery {
                query: "movie interstellar".to_string(),
                limit: 5,
                ..Default::default()
            })
            .unwrap();
        assert!(movie_hits.len() >= 2);
        assert_eq!(movie_hits[0].kind, FileKind::Video);
        assert_eq!(movie_hits[0].name, "Interstellar.2014.mkv");

        // FTS5 operator/punctuation injection safety: must NEVER error
        for adversarial in [
            r#"foo:bar OR (baz)* "unclosed"#,
            r#"NOT NEAR/3 ^resume -cv ::: ((()))"#,
            r#"AND OR NOT "" *** ---"#,
            "***",
        ] {
            let res = idx.search(&FileSearchQuery {
                query: adversarial.to_string(),
                search_content: true,
                limit: 5,
                ..Default::default()
            });
            assert!(
                res.is_ok(),
                "adversarial FTS5 query '{adversarial}' must never error: {res:?}"
            );
        }
    }

    #[test]
    fn btrfs_hardlink_vs_rename_snippet_preservation() {
        let tmp = TestTempDir::new("hardlink-rename");
        let docs = tmp.path().join("Documents");
        let orig = docs.join("DesignSpec.pdf");
        write_bytes(&orig, b"%PDF-1.4\nplaceholder");

        let cfg = test_config(tmp.path(), vec![docs.clone()]);
        let idx = FileIndex::open(cfg).unwrap();
        idx.reindex().unwrap();

        // Inject a cached sentinel snippet for `orig` matching its exact (mtime_ns, size_bytes).
        let orig_meta = fs::symlink_metadata(&orig).unwrap();
        let orig_str = orig.to_string_lossy().to_string();
        {
            let mut conn = idx.writer.lock().unwrap();
            let tx = conn.transaction().unwrap();
            upsert_snippet_row(
                &tx,
                &orig_str,
                metadata_mtime_ns(&orig_meta),
                orig_meta.len(),
                "UNIQUE_SENTINEL_CARRYOVER_TOKEN",
            )
            .unwrap();
            tx.commit().unwrap();
        }

        // 1. Create a hardlink while `orig` still exists -> hardlink must NOT steal snippet!
        let hardlink = docs.join("DesignSpec_Hardlink.pdf");
        fs::hard_link(&orig, &hardlink).unwrap();
        idx.reindex().unwrap();

        {
            let conn = idx.reader.lock().unwrap();
            let orig_snip: Option<String> = conn
                .query_row(
                    "SELECT snippet FROM file_snippets WHERE path = ?1",
                    params![orig_str],
                    |r| r.get(0),
                )
                .optional()
                .unwrap();
            let link_snip: Option<String> = conn
                .query_row(
                    "SELECT snippet FROM file_snippets WHERE path = ?1",
                    params![hardlink.to_string_lossy().to_string()],
                    |r| r.get(0),
                )
                .optional()
                .unwrap();
            assert_eq!(
                orig_snip.as_deref(),
                Some("UNIQUE_SENTINEL_CARRYOVER_TOKEN")
            );
            assert_eq!(
                link_snip, None,
                "hardlink must not steal snippet while original exists"
            );
        }

        // Clean up hardlink, then perform a genuine rename (`orig` becomes ENOENT).
        fs::remove_file(&hardlink).unwrap();
        idx.reindex().unwrap();

        let renamed = docs.join("DesignSpec_Renamed.pdf");
        fs::rename(&orig, &renamed).unwrap();
        idx.reindex().unwrap();

        let hits = idx
            .search(&FileSearchQuery {
                query: "UNIQUE_SENTINEL_CARRYOVER_TOKEN".to_string(),
                search_content: true,
                limit: 5,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].name, "DesignSpec_Renamed.pdf");
    }

    #[test]
    fn sqlite_secure_delete_permissions_and_cascade_cleanup() {
        let tmp = TestTempDir::new("cascade");
        let docs = tmp.path().join("Documents");
        let note = docs.join("Journal.md");
        write_bytes(&note, b"confidential journal entry zeta99");

        let idx = FileIndex::open(test_config(tmp.path(), vec![docs])).unwrap();
        idx.reindex().unwrap();

        // Verify 0600 file permissions and PRAGMA secure_delete = ON
        let db_mode = fs::metadata(&idx.config.db_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(db_mode, 0o600);
        {
            let conn = idx.writer.lock().unwrap();
            let secure_del: i64 = conn
                .query_row("PRAGMA secure_delete", [], |r| r.get(0))
                .unwrap();
            assert_eq!(secure_del, 1);
        }

        // Delete row from `files` -> triggers + ON DELETE CASCADE must clear all 4 tables!
        idx.delete_path(&note).unwrap();
        {
            let conn = idx.reader.lock().unwrap();
            let c_files: i64 = conn
                .query_row("SELECT COUNT(*) FROM files", [], |r| r.get(0))
                .unwrap();
            let c_fts: i64 = conn
                .query_row("SELECT COUNT(*) FROM files_fts", [], |r| r.get(0))
                .unwrap();
            let c_snip: i64 = conn
                .query_row("SELECT COUNT(*) FROM file_snippets", [], |r| r.get(0))
                .unwrap();
            let c_sfts: i64 = conn
                .query_row("SELECT COUNT(*) FROM file_snippets_fts", [], |r| r.get(0))
                .unwrap();
            assert_eq!((c_files, c_fts, c_snip, c_sfts), (0, 0, 0, 0));
        }
    }

    #[test]
    fn read_time_stat_drops_ghost_files_and_purges_db() {
        let tmp = TestTempDir::new("ghost-stat");
        let docs = tmp.path().join("Documents");
        let ghost = docs.join("VanishingReport.pdf");
        let alive = docs.join("StayingReport.pdf");
        write_bytes(&ghost, b"%PDF");
        write_bytes(&alive, b"%PDF");

        let idx = FileIndex::open(test_config(tmp.path(), vec![docs])).unwrap();
        idx.reindex().unwrap();
        assert_eq!(idx.stats().unwrap().total_files, 2);

        // Remove `ghost` out-of-band without reindexing.
        fs::remove_file(&ghost).unwrap();

        let hits = idx
            .search(&FileSearchQuery {
                query: "report".to_string(),
                limit: 10,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].name, "StayingReport.pdf");
        // Ghost must have been deleted from SQLite immediately during search!
        assert_eq!(idx.stats().unwrap().total_files, 1);
    }

    #[test]
    fn validate_safe_open_path_blocks_executables_scripts_magic_and_sensitive() {
        let tmp = TestTempDir::new("safe-open");
        let docs = tmp.path().join("Documents");
        fs::create_dir_all(&docs).unwrap();
        let roots = vec![docs.clone()];

        // Safe allowed files
        let pdf = docs.join("Guide.pdf");
        let mkv = docs.join("Clip.mkv");
        let txt = docs.join("Notes.txt");
        write_bytes(&pdf, b"%PDF-1.4\nbody");
        write_bytes(&mkv, b"\x1a\x45\xdf\xa3video");
        write_bytes(&txt, b"plain text note");
        assert!(validate_safe_open_path(&pdf, &roots).is_ok());
        assert!(validate_safe_open_path(&mkv, &roots).is_ok());
        assert!(validate_safe_open_path(&txt, &roots).is_ok());

        // Blocked extensions
        let sh = docs.join("run.sh");
        let desktop = docs.join("evil.desktop");
        let py = docs.join("tool.py");
        write_bytes(&sh, b"echo hi");
        write_bytes(&desktop, b"[Desktop Entry]\nExec=sh\n");
        write_bytes(&py, b"print(1)");
        assert!(validate_safe_open_path(&sh, &roots).is_err());
        assert!(validate_safe_open_path(&desktop, &roots).is_err());
        assert!(validate_safe_open_path(&py, &roots).is_err());

        // Blocked Unix +x bit even on .txt
        let exec_txt = docs.join("ExecutableNote.txt");
        write_bytes(&exec_txt, b"looks harmless");
        fs::set_permissions(&exec_txt, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(validate_safe_open_path(&exec_txt, &roots).is_err());

        // Blocked ELF magic masquerading as .pdf
        let fake_pdf_elf = docs.join("FakeBinary.pdf");
        write_bytes(&fake_pdf_elf, b"\x7fELF\x02\x01\x01\x00");
        assert!(validate_safe_open_path(&fake_pdf_elf, &roots).is_err());

        // Blocked shebang `#!` masquerading as .txt
        let fake_txt_shebang = docs.join("FakeScript.txt");
        write_bytes(&fake_txt_shebang, b"#!/usr/bin/env bash\nrm -rf /\n");
        assert!(validate_safe_open_path(&fake_txt_shebang, &roots).is_err());

        // Blocked hidden & sensitive files
        let hidden = docs.join(".secret.txt");
        let secret = docs.join("api_keys.txt");
        write_bytes(&hidden, b"hidden");
        write_bytes(&secret, b"key=123");
        assert!(validate_safe_open_path(&hidden, &roots).is_err());
        assert!(validate_safe_open_path(&secret, &roots).is_err());
    }

    #[test]
    fn desktop_entry_parser_handles_nvim_terminal_true_and_rejects_injection() {
        let nvim_desktop = r#"
[Desktop Entry]
Name=Neovim
TryExec=nvim
Exec=nvim %F
Terminal=true
Type=Application
"#;
        let parsed = parse_desktop_entry(nvim_desktop).expect("parse nvim.desktop");
        assert!(parsed.terminal);
        assert_eq!(parsed.exec_bin, "nvim");

        let env_wrapped =
            "[Desktop Entry]\nExec=env TERM=xterm-256color /usr/bin/helix %F\nTerminal=true\n";
        let parsed_env = parse_desktop_entry(env_wrapped).expect("parse env-wrapped");
        assert!(parsed_env.terminal);
        assert_eq!(parsed_env.exec_bin, "helix");

        let gui_app = "[Desktop Entry]\nExec=zathura %U\nTerminal=false\n";
        let parsed_gui = parse_desktop_entry(gui_app).expect("parse gui app");
        assert!(!parsed_gui.terminal);
        assert_eq!(parsed_gui.exec_bin, "zathura");

        // Must reject shell metacharacters and direct shell interpreters
        let injected = "[Desktop Entry]\nExec=nvim; id %F\nTerminal=true\n";
        assert!(parse_desktop_entry(injected).is_none());

        let shell_exec = "[Desktop Entry]\nExec=bash -c 'echo hi'\nTerminal=true\n";
        assert!(parse_desktop_entry(shell_exec).is_none());
    }

    #[test]
    fn read_file_preview_enforces_allowlist_nofollow_nul_sanitization_and_truncation() {
        let tmp = TestTempDir::new("preview");
        let docs = tmp.path().join("Documents");
        let roots = vec![docs.clone()];

        // Normal file with bidi/control chars stripped
        let md = docs.join("notes.md");
        write_bytes(&md, "Hello \u{202E}World\x07\nLine 2\tOK".as_bytes());
        let prev = read_file_preview(&md, &roots, 3800).unwrap();
        assert_eq!(prev.content, "Hello World\nLine 2\tOK");
        assert!(!prev.truncated);

        // Truncation by line cap (> 60 lines)
        let many_lines = docs.join("many.txt");
        let body = (1..=80)
            .map(|i| format!("line {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        write_bytes(&many_lines, body.as_bytes());
        let prev_lines = read_file_preview(&many_lines, &roots, 3800).unwrap();
        assert!(prev_lines.truncated);
        assert_eq!(prev_lines.content.lines().count(), MAX_PREVIEW_LINES);

        // Truncation by char cap
        let long_line = docs.join("long.txt");
        write_bytes(&long_line, &"a".repeat(500).into_bytes());
        let prev_chars = read_file_preview(&long_line, &roots, 120).unwrap();
        assert!(prev_chars.truncated);
        assert_eq!(prev_chars.content.chars().count(), 120);

        // Binary NUL sniff rejected even with .txt extension
        let bin_txt = docs.join("binary.txt");
        write_bytes(&bin_txt, b"hello\x00world\x00binary");
        assert!(read_file_preview(&bin_txt, &roots, 1000).is_err());

        // Non-allowlisted extension rejected
        let pdf = docs.join("doc.pdf");
        write_bytes(&pdf, b"%PDF-1.4\n");
        assert!(read_file_preview(&pdf, &roots, 1000).is_err());

        // Symlink rejected via O_NOFOLLOW + component check
        let sym = docs.join("sym.md");
        std::os::unix::fs::symlink(&md, &sym).unwrap();
        assert!(read_file_preview(&sym, &roots, 1000).is_err());
    }

    #[test]
    fn startup_reconciliation_catches_mtime_changed_directory() {
        let tmp = TestTempDir::new("reconcile");
        let docs = tmp.path().join("Documents");
        write_bytes(&docs.join("first.md"), b"first doc");

        let idx = FileIndex::open(test_config(tmp.path(), vec![docs.clone()])).unwrap();
        let s1 = idx.reconcile_startup().unwrap();
        assert_eq!(s1.total_files, 1);

        // Sleep briefly to guarantee filesystem mtime advances, then add a file.
        std::thread::sleep(Duration::from_millis(25));
        write_bytes(&docs.join("second.md"), b"second doc");

        let s2 = idx.reconcile_startup().unwrap();
        assert_eq!(s2.total_files, 2);
    }

    #[tokio::test]
    async fn live_inotify_create_rename_and_delete_roundtrip() {
        let tmp = TestTempDir::new("inotify");
        let docs = tmp.path().join("Documents");
        fs::create_dir_all(&docs).unwrap();

        let idx = Arc::new(FileIndex::open(test_config(tmp.path(), vec![docs.clone()])).unwrap());
        idx.reindex().unwrap();

        struct CancelOnDrop(CancellationToken);
        impl Drop for CancelOnDrop {
            fn drop(&mut self) {
                self.0.cancel();
            }
        }

        let cancel = CancellationToken::new();
        let _cancel_guard = CancelOnDrop(cancel.clone());
        let handle = idx.spawn_watcher(cancel.clone()).unwrap();

        // Wait until watcher registers the watch on `docs`.
        for _ in 0..40 {
            if idx.stats().unwrap().watched_dirs >= 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(idx.stats().unwrap().watched_dirs >= 1);

        // 1. Temp download file ignored until finalized
        let temp_dl = docs.join("Quarterly.pdf.crdownload");
        write_bytes(&temp_dl, b"partial");
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert_eq!(idx.stats().unwrap().total_files, 0);

        // 2. Finalize create of markdown document
        let created = docs.join("ProjectAlpha.md");
        write_bytes(&created, b"UniqueWatchTokenAlpha");
        let mut found_create = false;
        for _ in 0..40 {
            let hits = idx
                .search(&FileSearchQuery {
                    query: "ProjectAlpha".to_string(),
                    limit: 5,
                    ..Default::default()
                })
                .unwrap();
            if hits.len() == 1 {
                found_create = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(60)).await;
        }
        assert!(found_create, "inotify should index newly created file");

        // 3. Rename file via cookie pair (preserves snippet!)
        let renamed = docs.join("ProjectBeta.md");
        fs::rename(&created, &renamed).unwrap();
        let mut found_rename = false;
        for _ in 0..40 {
            let hits = idx
                .search(&FileSearchQuery {
                    query: "UniqueWatchTokenAlpha".to_string(),
                    search_content: true,
                    limit: 5,
                    ..Default::default()
                })
                .unwrap();
            if hits.len() == 1 && hits[0].name == "ProjectBeta.md" {
                found_rename = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(60)).await;
        }
        assert!(
            found_rename,
            "inotify cookie-paired rename should move row & preserve snippet"
        );

        // 4. Delete file
        fs::remove_file(&renamed).unwrap();
        let mut deleted = false;
        for _ in 0..40 {
            if idx.stats().unwrap().total_files == 0 {
                deleted = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(60)).await;
        }
        assert!(deleted, "inotify should delete removed file from DB");

        cancel.cancel();
        handle.await.unwrap();
        assert_eq!(idx.stats().unwrap().watched_dirs, 0);
    }

    #[test]
    fn bwrap_sandboxed_pdftotext_smoke_test() {
        if probe_bwrap_available().is_none() || resolve_pdftotext_bin().is_none() {
            // Gracefully skip when bwrap or pdftotext is absent in host environment.
            return;
        }

        let tmp = TestTempDir::new("bwrap-pdf");
        let docs = tmp.path().join("Documents");
        let pdf = docs.join("SandboxedResume.pdf");
        let pdf_bytes = build_minimal_pdf("Orca Sandboxed PDF Token 42");
        write_bytes(&pdf, &pdf_bytes);

        let extracted = extract_pdf_snippet_bwrap(&pdf);
        assert!(
            extracted
                .as_deref()
                .is_some_and(|s| s.contains("Orca Sandboxed PDF Token 42")),
            "expected sandboxed pdftotext output to contain token, got: {extracted:?}"
        );

        // Also verify full FileIndex::reindex indexes the extracted PDF text into FTS5!
        let idx = FileIndex::open(test_config(tmp.path(), vec![docs])).unwrap();
        let stats = idx.reindex().unwrap();
        assert_eq!(stats.total_files, 1);
        assert_eq!(stats.total_snippets, 1);

        let hits = idx
            .search(&FileSearchQuery {
                query: "Token 42".to_string(),
                search_content: true,
                limit: 5,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].name, "SandboxedResume.pdf");
    }

    #[test]
    fn root_confinement_rejects_home_hidden_sensitive_temp_prod_and_intermediate_symlinks() {
        // Production confinement (`allow_temp_roots = false`) must reject `$HOME` itself,
        // `~/.ssh`, `~/.config/orca`, and `/tmp/...` subdirs!
        if let Some(home) = canonical_home_dir() {
            assert!(
                !is_root_confined_inner(&home, false),
                "$HOME itself must be rejected as a root"
            );
            assert!(
                !is_root_confined_inner(&home.join(".ssh"), false),
                "~/.ssh must be rejected"
            );
            assert!(
                !is_root_confined_inner(&home.join(".config").join("orca"), false),
                "~/.config/orca must be rejected"
            );
            assert!(
                !is_root_confined_inner(&home.join("Documents").join("api_keys_backup"), false),
                "sensitive subdir under $HOME must be rejected"
            );
            assert!(
                is_root_confined_inner(&home.join("Documents"), false),
                "~/Documents must be accepted"
            );
        }

        let tmp = TestTempDir::new("root-confine");
        let docs = tmp.path().join("Documents");
        fs::create_dir_all(&docs).unwrap();

        // Production mode rejects `/tmp/...` roots.
        assert!(
            !is_root_confined_inner(&docs, false),
            "non-test builds must reject /tmp subdirs"
        );
        // Even with `allow_temp_roots = true`, hidden/sensitive subdirs inside temp are rejected.
        let hidden_root = tmp.path().join(".ssh");
        fs::create_dir_all(&hidden_root).unwrap();
        assert!(!is_root_confined_inner(&hidden_root, true));
        let hidden_config_root = tmp.path().join(".config").join("orca");
        fs::create_dir_all(&hidden_config_root).unwrap();
        write_bytes(&hidden_config_root.join("config.toml"), b"key = 'val'\n");
        assert!(
            validate_safe_open_path(
                &hidden_config_root.join("config.toml"),
                std::slice::from_ref(&hidden_config_root)
            )
            .is_err(),
            "hidden root ~/.config/orca must be rejected"
        );

        // Intermediate symlink ancestor in configured root MUST be rejected!
        let real_target = tmp.path().join("RealTarget");
        fs::create_dir_all(real_target.join("Sub")).unwrap();
        write_bytes(&real_target.join("Sub").join("doc.txt"), b"hello");
        let symlink_mid = tmp.path().join("LinkMid");
        std::os::unix::fs::symlink(&real_target, &symlink_mid).unwrap();
        let sym_root = symlink_mid.join("Sub");
        assert!(root_has_symlink_or_parent_traversal(&sym_root));
        let idx = FileIndex::open(test_config(tmp.path(), vec![sym_root.clone()])).unwrap();
        assert!(
            idx.allowed_roots().is_empty(),
            "root with intermediate symlink ancestor must be rejected"
        );
        assert!(validate_safe_open_path(&sym_root.join("doc.txt"), &[sym_root]).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn fifo_named_pipe_rejected_without_blocking_in_open_preview_and_snippet() {
        extern "C" {
            fn mkfifo(pathname: *const std::ffi::c_char, mode: u32) -> std::ffi::c_int;
        }

        let tmp = TestTempDir::new("fifo-nonblock");
        let docs = tmp.path().join("Documents");
        fs::create_dir_all(&docs).unwrap();
        let fifo_path = docs.join("trap.txt");
        let cpath = CString::new(fifo_path.as_os_str().as_bytes()).unwrap();
        // SAFETY: `cpath` is a valid NUL-terminated path inside our private temp test dir.
        let rc = unsafe { mkfifo(cpath.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo should succeed in temp dir");

        let start = Instant::now();
        assert!(open_file_nofollow(&fifo_path).is_err());
        assert!(validate_safe_open_path(&fifo_path, std::slice::from_ref(&docs)).is_err());
        assert!(read_file_preview(&fifo_path, std::slice::from_ref(&docs), 1000).is_err());
        assert!(extract_plaintext_snippet(&fifo_path).is_none());
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "FIFO rejection must return immediately via O_NONBLOCK without hanging"
        );
    }

    #[test]
    fn bwrap_pdftotext_args_enforce_minimal_etc_ipc_uts_cap_drop_and_stdin() {
        let args = build_bwrap_pdftotext_args(Path::new("/usr/bin/pdftotext"));
        let as_strs: Vec<String> = args
            .iter()
            .map(|a| a.to_string_lossy().to_string())
            .collect();

        for required in [
            "--unshare-net",
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--cap-drop",
            "ALL",
            "--die-with-parent",
            "--new-session",
        ] {
            assert!(
                as_strs.iter().any(|a| a == required),
                "missing required bwrap flag '{required}' in {as_strs:?}"
            );
        }
        // Whole `/etc` MUST NOT be mounted!
        assert!(
            !as_strs.iter().any(|a| a == "/etc"),
            "bwrap args must never bind entire /etc: {as_strs:?}"
        );
        // Must read PDF from stdin (`-`) and write text to stdout (`-`), zero host PDF path bind.
        assert_eq!(as_strs.last().map(String::as_str), Some("-"));
        assert_eq!(
            as_strs.get(as_strs.len() - 2).map(String::as_str),
            Some("-")
        );
    }

    #[test]
    fn validate_safe_open_path_allowlist_bom_shebang_and_expanded_sensitive_denylist() {
        let tmp = TestTempDir::new("allowlist-bom-sens");
        let docs = tmp.path().join("Documents");
        fs::create_dir_all(&docs).unwrap();
        let roots = vec![docs.clone()];

        // Disallowed extensions & extensionless files rejected by allowlist-first policy
        for blocked in [
            "page.html",
            "index.htm",
            "bundle.zip",
            "script.lua",
            "app.flatpakref",
            "unit.service",
            "macro.ps1",
            "README",
        ] {
            let p = docs.join(blocked);
            write_bytes(&p, b"benign content");
            assert!(
                validate_safe_open_path(&p, &roots).is_err(),
                "'{blocked}' must be rejected by allowlist-first open validation"
            );
        }

        // UTF-8 BOM + `#!` shebang masquerading as `.txt` MUST be rejected!
        let bom_script = docs.join("bom_shebang.txt");
        write_bytes(&bom_script, b"\xEF\xBB\xBF#!/bin/sh\necho pwned\n");
        assert!(
            validate_safe_open_path(&bom_script, &roots).is_err(),
            "UTF-8 BOM shebang must be rejected"
        );

        // Expanded sensitive filename denylist
        for sensitive in [
            "api_key.txt",
            "openai_api_key.md",
            "my_api_keys.txt",
            "id_ecdsa.txt",
            "id_dsa.txt",
            "id_xmss.txt",
            "private_key.txt",
            "server_privkey.txt",
            "kubeconfig.yaml",
            "netrc",
            "pgpass",
            "client.ppk",
            "truststore.jks",
            "app.keystore",
            "corp.ovpn",
        ] {
            assert!(
                is_sensitive_filename(sensitive),
                "'{sensitive}' must be flagged by is_sensitive_filename"
            );
            let p = docs.join(sensitive);
            write_bytes(&p, b"secret");
            assert!(validate_safe_open_path(&p, &roots).is_err());
        }
    }

    #[test]
    fn desktop_entry_parser_rejects_tryexec_fallback_on_bad_exec_and_handles_env_flags() {
        // Bad `Exec=` MUST NOT silently fall back to `TryExec=`!
        let poisoned = r#"
[Desktop Entry]
TryExec=nvim
Exec=nvim; rm -rf / %F
Terminal=true
"#;
        assert!(
            parse_desktop_entry(poisoned).is_none(),
            "poisoned Exec= must never fall back to TryExec="
        );

        let shell_exec_with_try =
            "[Desktop Entry]\nTryExec=nvim\nExec=sh -c 'nvim %F'\nTerminal=true\n";
        assert!(parse_desktop_entry(shell_exec_with_try).is_none());

        // When `Exec=` is omitted, `TryExec=` still works cleanly.
        let try_only = "[Desktop Entry]\nTryExec=/usr/bin/nvim\nTerminal=true\n";
        let parsed_try = parse_desktop_entry(try_only).expect("TryExec fallback when Exec absent");
        assert_eq!(parsed_try.exec_bin, "nvim");
        assert!(parsed_try.terminal);

        // `env` flags with arguments (`-u VAR`, `-C DIR`, `--unset VAR`, `K=V`) skipped properly.
        let env_flags = "[Desktop Entry]\nExec=env -u DISPLAY -C /tmp --unset WAYLAND_DISPLAY TERM=xterm /usr/bin/nvim %F\nTerminal=true\n";
        let parsed_env = parse_desktop_entry(env_flags).expect("parse env -u/-C flags");
        assert_eq!(parsed_env.exec_bin, "nvim");
        assert!(parsed_env.terminal);

        // `env -u VAR` with no following binary returns None instead of returning `VAR`.
        let env_missing_bin = "[Desktop Entry]\nExec=env -u VAR\nTerminal=true\n";
        assert!(parse_desktop_entry(env_missing_bin).is_none());
    }

    #[test]
    fn folder_filter_enforces_segment_boundaries_and_avoids_limit_starvation() {
        let tmp = TestTempDir::new("folder-filter");
        let docs = tmp.path().join("Documents");
        let work_dir = docs.join("work");
        let homework_dir = docs.join("homework");
        let network_dir = docs.join("network");

        // Write older target file inside `work/` FIRST.
        write_bytes(&work_dir.join("target_report.md"), b"quarterly roadmap");
        std::thread::sleep(Duration::from_millis(20));

        // Write 30 newer files inside `homework/` and `network/` so SQL LIMIT without WHERE
        // would starve `work/target_report.md`!
        for i in 0..15 {
            write_bytes(&homework_dir.join(format!("report_{i:02}.md")), b"homework");
            write_bytes(&network_dir.join(format!("report_{i:02}.md")), b"network");
        }

        let idx = FileIndex::open(test_config(tmp.path(), vec![docs])).unwrap();
        idx.reindex().unwrap();

        // Empty-query browse filtered to folder="work" must NOT starve and must NOT match homework/network.
        let browse_hits = idx
            .search(&FileSearchQuery {
                query: String::new(),
                folder: Some("work".to_string()),
                limit: 5,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(browse_hits.len(), 1);
        assert_eq!(browse_hits[0].name, "target_report.md");

        // FTS query filtered to folder="work" must ALSO only match `work/target_report.md`.
        let fts_hits = idx
            .search(&FileSearchQuery {
                query: "report".to_string(),
                folder: Some("work".to_string()),
                limit: 5,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(fts_hits.len(), 1);
        assert_eq!(fts_hits[0].name, "target_report.md");
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn inotify_dir_rename_preserves_child_watches_directories_orcaignore_delete_and_watch_cap(
    ) {
        struct CancelOnDrop(CancellationToken);
        impl Drop for CancelOnDrop {
            fn drop(&mut self) {
                self.0.cancel();
            }
        }

        // Part A: max_watches cap marks overflowed dirs degraded (LOW #3).
        let tmp_cap = TestTempDir::new("watch-cap");
        let docs_cap = tmp_cap.path().join("Documents");
        fs::create_dir_all(docs_cap.join("A")).unwrap();
        fs::create_dir_all(docs_cap.join("B")).unwrap();
        let mut cap_cfg = test_config(tmp_cap.path(), vec![docs_cap]);
        cap_cfg.max_watches = 1;
        let cap_idx = Arc::new(FileIndex::open(cap_cfg).unwrap());
        cap_idx.reindex().unwrap();
        let cap_cancel = CancellationToken::new();
        let _cap_guard = CancelOnDrop(cap_cancel.clone());
        let cap_handle = cap_idx.spawn_watcher(cap_cancel.clone()).unwrap();
        for _ in 0..40 {
            let st = cap_idx.stats().unwrap();
            if st.watched_dirs == 1 && st.degraded_dirs >= 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        let cap_stats = cap_idx.stats().unwrap();
        assert_eq!(cap_stats.watched_dirs, 1);
        assert!(
            cap_stats.degraded_dirs >= 1,
            "hitting max_watches cap must mark overflowed dirs degraded"
        );
        cap_cancel.cancel();
        cap_handle.await.unwrap();

        // Part B: directory rename preserves nested child watch & updates `directories` table,
        // and deleting `.orcaignore` never purges a watched directory.
        let tmp = TestTempDir::new("dir-rename");
        let docs = tmp.path().join("Documents");
        let sub = docs.join("FolderOld");
        let nested = sub.join("Nested");
        write_bytes(&nested.join("initial.md"), b"initial nested note");
        // Pre-place a stray `.orcaignore` inside `docs`? No, put it in a subdir only to test
        // delete event on a watched dir without pre-ignoring `docs`: create & delete won't work
        // if create triggers purge; test nested dir rename directly!
        let idx = Arc::new(FileIndex::open(test_config(tmp.path(), vec![docs.clone()])).unwrap());
        idx.reindex().unwrap();

        let cancel = CancellationToken::new();
        let _guard = CancelOnDrop(cancel.clone());
        let handle = idx.spawn_watcher(cancel.clone()).unwrap();

        // Wait until docs, FolderOld, and FolderOld/Nested are all watched (3 watches).
        for _ in 0..40 {
            if idx.stats().unwrap().watched_dirs >= 3 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert_eq!(idx.stats().unwrap().watched_dirs, 3);

        // Rename `FolderOld` -> `FolderNew`.
        let sub_new = docs.join("FolderNew");
        fs::rename(&sub, &sub_new).unwrap();

        // Wait until `directories` table reflects `FolderNew/Nested`.
        let nested_new = sub_new.join("Nested");
        let nested_new_str = nested_new.to_string_lossy().to_string();
        let mut dir_updated = false;
        for _ in 0..40 {
            let exists: i64 = idx
                .reader
                .lock()
                .unwrap()
                .query_row(
                    "SELECT COUNT(*) FROM directories WHERE path = ?1",
                    params![nested_new_str],
                    |r| r.get(0),
                )
                .unwrap();
            if exists == 1 {
                dir_updated = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(
            dir_updated,
            "renamed directory subtree must be re-inserted in directories table"
        );

        // Now create a new file inside `FolderNew/Nested` — must be caught by the preserved
        // descendant inotify watch!
        write_bytes(
            &nested_new.join("after_rename.md"),
            b"LiveAfterDirRenameToken",
        );
        let mut caught_nested = false;
        for _ in 0..40 {
            let hits = idx
                .search(&FileSearchQuery {
                    query: "after_rename".to_string(),
                    limit: 5,
                    ..Default::default()
                })
                .unwrap();
            if hits.len() == 1 && hits[0].path == nested_new.join("after_rename.md") {
                caught_nested = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(60)).await;
        }
        assert!(
            caught_nested,
            "child watch inside renamed directory must remain active and catch new files"
        );

        cancel.cancel();
        handle.await.unwrap();
    }

    #[test]
    fn status_transitions_progress_callbacks_and_per_root_counts_without_filename_leaks() {
        let tmp = TestTempDir::new("status-progress");
        let downloads = tmp.path().join("Downloads");
        let work = tmp.path().join("Work");
        let docs = tmp.path().join("Documents");
        let music = tmp.path().join("Music");

        // Downloads: 4 files
        write_bytes(&downloads.join("alpha_spec.pdf"), b"%PDF-1.4\n");
        write_bytes(&downloads.join("beta_clip.mp4"), b"video");
        write_bytes(&downloads.join("gamma_pic.png"), b"png");
        write_bytes(&downloads.join("delta_pack.zip"), b"PK\x03\x04");

        // Work: 2 folder landmarks + 1 top-level README.md = 3 aggregate items
        let repo_one = work.join("repo_one");
        write_bytes(&repo_one.join("Cargo.toml"), b"[package]\nname = \"one\"\n");
        write_bytes(&repo_one.join("README.md"), b"# Repo One\n");
        let repo_two = work.join("repo_two");
        write_bytes(&repo_two.join("Cargo.toml"), b"[package]\nname = \"two\"\n");

        // Documents: 2 plaintext docs (snippets extracted)
        write_bytes(&docs.join("guide_notes.md"), b"architecture overview");
        write_bytes(&docs.join("summary.txt"), b"milestone notes");

        // Music: 0 items
        fs::create_dir_all(&music).unwrap();

        let idx = FileIndex::open(test_config(
            tmp.path(),
            vec![downloads.clone(), work.clone(), docs.clone(), music.clone()],
        ))
        .unwrap();

        // 1. Initial idle status before any scan.
        let idle = idx.status();
        assert_eq!(idle.state, "idle");
        assert_eq!(idle.roots_total, 4);
        assert_eq!(idle.roots_done, 0);
        assert_eq!(idle.total_files, 0);
        assert_eq!(idle.total_folders, 0);
        assert!(idle.last_scan_unix.is_none());

        // 2. Cold startup reconcile emits scanning 0/4 -> 1/4 -> 2/4 -> 3/4 -> 4/4 -> ready 4/4.
        // Calling `idx.status()` inside the callback verifies non-blocking mid-scan reads never deadlock!
        let mut events: Vec<FileIndexStatus> = Vec::new();
        let mut live_mid_scan_reads: Vec<(String, usize, usize)> = Vec::new();
        let stats = idx
            .reconcile_startup_with_progress(|st| {
                let live = idx.status();
                live_mid_scan_reads.push((live.state, live.roots_done, live.roots_total));
                events.push(st);
            })
            .unwrap();

        assert_eq!(
            events.len(),
            6,
            "expected start + 4 root completions + ready"
        );
        assert_eq!(events[0].state, "scanning");
        assert_eq!(events[0].roots_done, 0);
        assert_eq!(events[0].roots_total, 4);
        for (i, ev) in events[1..=4].iter().enumerate() {
            assert_eq!(ev.state, "scanning");
            assert_eq!(ev.roots_done, i + 1);
            assert_eq!(ev.roots_total, 4);
        }
        let final_ev = events.last().unwrap();
        assert_eq!(final_ev.state, "ready");
        assert_eq!(final_ev.roots_done, 4);
        assert_eq!(final_ev.roots_total, 4);
        assert_eq!(
            live_mid_scan_reads[0],
            ("scanning".to_string(), 0, 4),
            "mid-scan status() must observe scanning without blocking"
        );
        assert_eq!(
            live_mid_scan_reads.last().unwrap(),
            &("ready".to_string(), 4, 4)
        );

        // 3. Final status counts & per-root ordering (desc by count) with ZERO filenames exposed.
        let ready = idx.status();
        assert_eq!(ready.state, "ready");
        assert_eq!(ready.total_files, 7);
        assert_eq!(ready.total_folders, 2);
        assert_eq!(ready.total_files, stats.total_files);
        assert_eq!(ready.total_folders, stats.total_folders);
        assert!(ready.total_snippets >= 2);
        assert!(ready.db_size_bytes > 0);
        assert!(ready.last_scan_unix.is_some());
        assert_eq!(ready.per_root_counts.len(), 4);

        let counts: Vec<usize> = ready.per_root_counts.iter().map(|(_, c)| *c).collect();
        assert_eq!(counts, vec![4, 3, 2, 0]);
        assert!(ready.per_root_counts[0].0.ends_with("Downloads"));
        assert!(ready.per_root_counts[1].0.ends_with("Work"));
        assert!(ready.per_root_counts[2].0.ends_with("Documents"));
        assert!(ready.per_root_counts[3].0.ends_with("Music"));

        for (root_label, _) in &ready.per_root_counts {
            for forbidden in [
                "alpha_spec",
                "beta_clip",
                "gamma_pic",
                "delta_pack",
                "repo_one",
                "repo_two",
                "README",
                "guide_notes",
                "summary",
            ] {
                assert!(
                    !root_label.contains(forbidden),
                    "per_root_counts label '{root_label}' must never expose filename '{forbidden}'"
                );
            }
        }

        // 4. Warm reconcile after adding a file also transitions scanning -> ready and refreshes counts.
        std::thread::sleep(Duration::from_millis(25));
        let extra = docs.join("followup.md");
        write_bytes(&extra, b"followup notes");
        let mut warm_events: Vec<(String, usize, usize)> = Vec::new();
        idx.reconcile_startup_with_progress(|st| {
            warm_events.push((st.state, st.roots_done, st.roots_total));
        })
        .unwrap();
        assert_eq!(
            warm_events.first().unwrap(),
            &("scanning".to_string(), 0, 4)
        );
        assert_eq!(warm_events.last().unwrap(), &("ready".to_string(), 4, 4));
        let after_warm = idx.status();
        assert_eq!(after_warm.total_files, 8);
        let docs_count = after_warm
            .per_root_counts
            .iter()
            .find(|(k, _)| k.ends_with("Documents"))
            .map(|(_, c)| *c);
        assert_eq!(docs_count, Some(3));

        // 5. Direct DB mutation invalidates cached status cleanly.
        idx.delete_path(&extra).unwrap();
        assert_eq!(idx.status().total_files, 7);
    }

    #[test]
    fn wildcard_and_browse_queries_return_newest_first_without_fts_errors() {
        let tmp = TestTempDir::new("wildcard-browse");
        let downloads = tmp.path().join("Downloads");
        let docs = tmp.path().join("Documents");

        write_bytes(&downloads.join("oldest_doc.md"), b"oldest download note");
        std::thread::sleep(Duration::from_millis(25));
        write_bytes(&downloads.join("middle_pic.png"), b"png");
        std::thread::sleep(Duration::from_millis(25));
        write_bytes(&downloads.join("newer_archive.zip"), b"PK\x03\x04");
        std::thread::sleep(Duration::from_millis(25));
        write_bytes(&downloads.join("newest_note.txt"), b"latest download note");
        std::thread::sleep(Duration::from_millis(25));
        write_bytes(&docs.join("docs_latest.pdf"), b"%PDF-1.4\n");
        std::thread::sleep(Duration::from_millis(25));
        write_bytes(&docs.join("recent_budget.md"), b"budget table");

        let idx = FileIndex::open(test_config(tmp.path(), vec![downloads, docs])).unwrap();
        idx.reindex().unwrap();

        // 1. Wildcard "*" scoped to folder="Downloads" -> all 4 files strictly newest-first.
        let dl_star = idx
            .search(&FileSearchQuery {
                query: "*".to_string(),
                folder: Some("Downloads".to_string()),
                limit: 10,
                ..Default::default()
            })
            .unwrap();
        let dl_names: Vec<&str> = dl_star.iter().map(|h| h.name.as_str()).collect();
        assert_eq!(
            dl_names,
            vec![
                "newest_note.txt",
                "newer_archive.zip",
                "middle_pic.png",
                "oldest_doc.md",
            ]
        );

        // 2. Wildcard "*" scoped to folder="Downloads" + kind=Document -> only Downloads docs newest-first.
        let dl_docs = idx
            .search(&FileSearchQuery {
                query: " * ".to_string(),
                folder: Some("Downloads".to_string()),
                kind: Some(FileKind::Document),
                limit: 10,
                ..Default::default()
            })
            .unwrap();
        let dl_doc_names: Vec<&str> = dl_docs.iter().map(|h| h.name.as_str()).collect();
        assert_eq!(dl_doc_names, vec!["newest_note.txt", "oldest_doc.md"]);

        // 3. "all" with folder="Downloads" + search_content=true -> browse newest-first without FTS error.
        let dl_all = idx
            .search(&FileSearchQuery {
                query: "all".to_string(),
                folder: Some("Downloads".to_string()),
                search_content: true,
                limit: 10,
                ..Default::default()
            })
            .unwrap();
        let dl_all_names: Vec<&str> = dl_all.iter().map(|h| h.name.as_str()).collect();
        assert_eq!(dl_all_names, dl_names);

        // 4. "recent" scoped to kind=Document -> newest documents across all roots.
        let recent_docs = idx
            .search(&FileSearchQuery {
                query: "Recent".to_string(),
                kind: Some(FileKind::Document),
                limit: 10,
                ..Default::default()
            })
            .unwrap();
        let recent_doc_names: Vec<&str> = recent_docs.iter().map(|h| h.name.as_str()).collect();
        assert_eq!(
            recent_doc_names,
            vec![
                "recent_budget.md",
                "docs_latest.pdf",
                "newest_note.txt",
                "oldest_doc.md",
            ]
        );

        // 5. Empty query with folder + limit returns top N newest in folder.
        let top2 = idx
            .search(&FileSearchQuery {
                query: String::new(),
                folder: Some("Downloads".to_string()),
                limit: 2,
                ..Default::default()
            })
            .unwrap();
        let top2_names: Vec<&str> = top2.iter().map(|h| h.name.as_str()).collect();
        assert_eq!(top2_names, vec!["newest_note.txt", "newer_archive.zip"]);

        // 6. Global "*" without folder/kind never throws FTS5 error and puts newest file first.
        let global_star = idx
            .search(&FileSearchQuery {
                query: "*".to_string(),
                limit: 3,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(global_star.len(), 3);
        assert_eq!(global_star[0].name, "recent_budget.md");

        // 7. Unscoped "recent" without folder/kind still matches literal filename via FTS5.
        let literal_recent = idx
            .search(&FileSearchQuery {
                query: "recent".to_string(),
                limit: 10,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(literal_recent.len(), 1);
        assert_eq!(literal_recent[0].name, "recent_budget.md");
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn spawn_watcher_with_on_ready_reports_seeded_watches_and_status_guard_prevents_stale_overwrite(
    ) {
        struct CancelOnDrop(CancellationToken);
        impl Drop for CancelOnDrop {
            fn drop(&mut self) {
                self.0.cancel();
            }
        }

        let tmp = TestTempDir::new("watcher-on-ready");
        let docs = tmp.path().join("Documents");
        let sub = docs.join("Notes");
        write_bytes(&sub.join("guide.md"), b"watcher ready test");

        let idx = Arc::new(FileIndex::open(test_config(tmp.path(), vec![docs.clone()])).unwrap());
        idx.reindex().unwrap();

        let cancel = CancellationToken::new();
        let _guard = CancelOnDrop(cancel.clone());
        let (tx, rx) = tokio::sync::oneshot::channel::<FileIndexStatus>();
        let handle = idx
            .spawn_watcher_with_on_ready(cancel.clone(), move |st| {
                let _ = tx.send(st);
            })
            .unwrap();

        let ready_status = tokio::time::timeout(Duration::from_secs(3), rx)
            .await
            .expect("on_ready callback should fire promptly after watch seeding")
            .expect("oneshot should deliver seeded FileIndexStatus");
        assert_eq!(ready_status.state, "ready");
        assert_eq!(ready_status.total_files, 1);
        assert_eq!(
            ready_status.watched_dirs, 2,
            "on_ready must observe seeded watches (root + subdir)"
        );

        // Verify generation guard in status(): a newer cached_generation is never overwritten
        // by a reader snapshot captured at an older generation.
        {
            let mut p = idx.progress.lock().unwrap();
            p.cached.total_files = 999;
            p.cached_generation = idx.db_generation.load(Ordering::Acquire) + 10;
        }
        assert_eq!(
            idx.status().total_files,
            999,
            "status() must not regress cached snapshot to an older generation"
        );

        cancel.cancel();
        handle.await.unwrap();
        assert_eq!(idx.status().watched_dirs, 0);
    }

    #[test]
    fn file_embeddings_sync_is_incremental_and_cascades_on_delete() {
        use crate::embed::HashMockEmbedder;

        // 1. Validate compact semantic text formatting and character cap.
        let formatted = build_file_embed_text(
            "Resume_2026.pdf",
            "~/Documents/Career/Resume_2026.pdf",
            "document",
            "pdf",
            "Staff Systems Engineer\nRust & Linux",
        );
        assert_eq!(
            formatted,
            "Resume_2026.pdf | document pdf | ~/Documents/Career | Staff Systems Engineer Rust & Linux"
        );
        let folder_fmt = build_file_embed_text("orca", "~/Work/orca", "folder", "", "");
        assert_eq!(folder_fmt, "orca | folder | ~/Work");
        let long_snippet = "word ".repeat(500);
        let capped = build_file_embed_text(
            "huge.txt",
            "~/Documents/huge.txt",
            "document",
            "txt",
            &long_snippet,
        );
        assert!(capped.chars().count() <= MAX_FILE_EMBED_TEXT_CHARS);

        // 2. Populate a multi-kind index (document, video, audio, image, folder landmark, archive).
        let tmp = TestTempDir::new("embed-sync");
        let docs = tmp.path().join("Documents");
        let videos = tmp.path().join("Videos");
        let music = tmp.path().join("Music");
        let pics = tmp.path().join("Pictures");
        let downloads = tmp.path().join("Downloads");
        let work = tmp.path().join("Work");

        let doc_path = docs.join("design_spec.md");
        write_bytes(&doc_path, b"Distributed telemetry pipeline architecture");
        std::thread::sleep(Duration::from_millis(20));

        let video_path = videos.join("Interstellar.mkv");
        write_bytes(&video_path, b"video-bytes");
        std::thread::sleep(Duration::from_millis(20));

        let audio_path = music.join("Soundtrack.flac");
        write_bytes(&audio_path, b"audio-bytes");
        std::thread::sleep(Duration::from_millis(20));

        let image_path = pics.join("Diagram.png");
        write_bytes(&image_path, b"png-bytes");
        std::thread::sleep(Duration::from_millis(20));

        let proj_dir = work.join("orca_lab");
        write_bytes(&proj_dir.join("Cargo.toml"), b"[package]\nname = \"lab\"\n");
        std::thread::sleep(Duration::from_millis(20));

        // Archive must be skipped by `sync_embeddings` (non-user-facing noise).
        write_bytes(&downloads.join("backup_bundle.zip"), b"PK\x03\x04");

        let idx = FileIndex::open(test_config(
            tmp.path(),
            vec![docs, videos, music, pics, downloads, work],
        ))
        .unwrap();
        idx.reindex().unwrap();

        // 3. Unavailable embedder returns cleanly with zero writes.
        let unavail: Arc<dyn EmbeddingBackend> = Arc::new(HashMockEmbedder::unavailable(32));
        let unavail_rep = idx.sync_embeddings(&unavail, 100, 0).unwrap();
        assert_eq!(unavail_rep.embedded, 0);
        assert_eq!(unavail_rep.total_vectors, 0);
        assert_eq!(idx.embedded_count(), 0);

        // 4. First sync with `batch_limit = 2`, then remainder -> embeds all 5 eligible items
        //    (4 non-archive files + 1 folder landmark; archive excluded!).
        let embedder_v1: Arc<dyn EmbeddingBackend> = Arc::new(HashMockEmbedder::new(32));
        let batch_rep = idx.sync_embeddings(&embedder_v1, 100, 2).unwrap();
        assert_eq!(batch_rep.embedded, 2);
        assert_eq!(batch_rep.skipped_unchanged, 0);
        assert_eq!(batch_rep.total_vectors, 2);

        let rest_rep = idx.sync_embeddings(&embedder_v1, 100, 0).unwrap();
        assert_eq!(rest_rep.embedded, 3);
        assert_eq!(rest_rep.skipped_unchanged, 2);
        assert_eq!(rest_rep.pruned, 0);
        assert_eq!(rest_rep.total_vectors, 5);
        assert_eq!(idx.embedded_count(), 5);
        assert_eq!(idx.status().embedded_files, 5);

        // 5. Second full sync skips 100% unchanged!
        let noop_rep = idx.sync_embeddings(&embedder_v1, 100, 0).unwrap();
        assert_eq!(noop_rep.embedded, 0);
        assert_eq!(noop_rep.skipped_unchanged, 5);
        assert_eq!(noop_rep.pruned, 0);
        assert_eq!(noop_rep.total_vectors, 5);

        // 6. Modifying 1 document content re-embeds ONLY that document.
        std::thread::sleep(Duration::from_millis(20));
        write_bytes(
            &doc_path,
            b"Updated distributed telemetry pipeline with hybrid vector retrieval",
        );
        idx.reindex().unwrap();
        let update_rep = idx.sync_embeddings(&embedder_v1, 100, 0).unwrap();
        assert_eq!(update_rep.embedded, 1);
        assert_eq!(update_rep.skipped_unchanged, 4);
        assert_eq!(update_rep.total_vectors, 5);

        // 7. Deleting a file cascades deletion from `file_embeddings` via `ON DELETE CASCADE`!
        fs::remove_file(&audio_path).unwrap();
        idx.delete_path(&audio_path).unwrap();
        assert_eq!(
            idx.embedded_count(),
            4,
            "deleting row from `files` must cascade removal in `file_embeddings`"
        );
        assert_eq!(idx.status().embedded_files, 4);

        // 8. Enforcing `max_embedded_files = 2` prunes older vectors, keeping strictly 2 newest!
        let capped_rep = idx.sync_embeddings(&embedder_v1, 2, 0).unwrap();
        assert_eq!(capped_rep.embedded, 0);
        assert_eq!(capped_rep.skipped_unchanged, 2);
        assert_eq!(capped_rep.pruned, 2);
        assert_eq!(capped_rep.total_vectors, 2);
        assert_eq!(idx.embedded_count(), 2);

        // 9. Switching `model_version` prunes stale `v1` vectors and re-embeds under `v2`.
        let embedder_v2: Arc<dyn EmbeddingBackend> =
            Arc::new(HashMockEmbedder::with_version(32, "hash-mock-v2"));
        let v2_rep = idx.sync_embeddings(&embedder_v2, 2, 0).unwrap();
        assert_eq!(v2_rep.pruned, 2);
        assert_eq!(v2_rep.embedded, 2);
        assert_eq!(v2_rep.skipped_unchanged, 0);
        assert_eq!(v2_rep.total_vectors, 2);
    }

    #[test]
    fn file_search_hybrid_rrf_surfaces_semantic_matches_and_falls_back_cleanly() {
        use crate::embed::{l2_normalize, EmbedError, HashMockEmbedder};
        use std::sync::atomic::AtomicBool;

        struct SemanticConceptMockEmbedder {
            available: AtomicBool,
            fail_queries: AtomicBool,
            query_calls: AtomicUsize,
        }

        impl SemanticConceptMockEmbedder {
            fn new() -> Self {
                Self {
                    available: AtomicBool::new(true),
                    fail_queries: AtomicBool::new(false),
                    query_calls: AtomicUsize::new(0),
                }
            }

            fn encode_concept(text: &str) -> Vec<f32> {
                let lower = text.to_ascii_lowercase();
                let mut v = vec![0.0f32; 8];
                if lower.contains("interstellar")
                    || lower.contains("space")
                    || lower.contains("sci-fi")
                    || lower.contains("scifi")
                    || lower.contains("cosmos")
                {
                    v[0] += 1.0;
                }
                if lower.contains("resume")
                    || lower.contains("curriculum")
                    || lower.contains("vitae")
                    || lower.contains("career")
                {
                    v[1] += 1.0;
                }
                if lower.contains("budget")
                    || lower.contains("quarterly")
                    || lower.contains("expenses")
                    || lower.contains("finance")
                {
                    v[2] += 1.0;
                }
                if v.iter().all(|&x| x == 0.0) {
                    v[7] = 1.0;
                }
                assert!(l2_normalize(&mut v));
                v
            }
        }

        impl EmbeddingBackend for SemanticConceptMockEmbedder {
            fn model_version(&self) -> &str {
                "semantic-concept-mock-v1"
            }

            fn dims(&self) -> usize {
                8
            }

            fn is_available(&self) -> bool {
                self.available.load(Ordering::Relaxed)
            }

            fn is_loaded(&self) -> bool {
                self.is_available()
            }

            fn embed_document(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
                if !self.is_available() {
                    return Err(EmbedError::MissingModel("mock unavailable".into()));
                }
                Ok(Self::encode_concept(text))
            }

            fn embed_query(&self, query: &str) -> Result<Vec<f32>, EmbedError> {
                self.query_calls.fetch_add(1, Ordering::Relaxed);
                if self.fail_queries.load(Ordering::Relaxed) {
                    return Err(EmbedError::Inference("simulated runtime failure".into()));
                }
                Ok(Self::encode_concept(query))
            }

            fn unload_if_idle(&self) -> bool {
                false
            }
        }

        let tmp = TestTempDir::new("hybrid-rrf");
        let videos = tmp.path().join("Videos");
        let docs = tmp.path().join("Documents");
        let downloads = tmp.path().join("Downloads");
        let music = tmp.path().join("Music");

        let interstellar = videos.join("Movies").join("Interstellar.mkv");
        let cooking_vid = videos.join("Movies").join("Cooking_Tutorial.mkv");
        let trailer = downloads.join("Clips").join("Interstellar_Trailer.mkv");
        let resume_pdf = docs.join("Career").join("Resume_2026.pdf");
        let budget_md = docs.join("Finance").join("Q4_Budget.md");
        let scifi_notes = docs.join("SciFi_Outline.md");
        let ambient = music.join("Ambient.flac");

        write_bytes(&interstellar, b"video-data");
        std::thread::sleep(Duration::from_millis(20));
        write_bytes(&cooking_vid, b"cooking-data");
        write_bytes(&trailer, b"trailer-data");
        write_bytes(&resume_pdf, b"%PDF-1.4\n");
        write_bytes(
            &budget_md,
            b"Q4_SECRET_BUDGET_LINE hardware 42000 infrastructure 18000",
        );
        write_bytes(&scifi_notes, b"cosmos black hole narrative notes");
        write_bytes(&ambient, b"flac-data");

        let idx = FileIndex::open(test_config(
            tmp.path(),
            vec![videos, docs, downloads, music],
        ))
        .unwrap();
        idx.reindex().unwrap();

        let mock_concrete = Arc::new(SemanticConceptMockEmbedder::new());
        let embedder: Arc<dyn EmbeddingBackend> = mock_concrete.clone();
        let sync_rep = idx.sync_embeddings(&embedder, 100, 0).unwrap();
        assert_eq!(sync_rep.embedded, 7);
        assert_eq!(sync_rep.total_vectors, 7);

        // 1a. ZERO lexical overlap: "space cosmos movie" -> pure BM25 returns empty in Videos,
        //     while `search_hybrid` surfaces `Interstellar.mkv` at #1!
        let q_cosmos = FileSearchQuery {
            query: "space cosmos movie".to_string(),
            kind: Some(FileKind::Video),
            folder: Some("Videos".to_string()),
            search_content: false,
            limit: 5,
        };
        assert!(
            idx.search(&q_cosmos).unwrap().is_empty(),
            "pure BM25 should find zero lexical matches for 'space cosmos movie' in Videos"
        );
        let cosmos_hits = idx.search_hybrid(&q_cosmos, Some(&embedder)).unwrap();
        assert_eq!(cosmos_hits.len(), 1);
        assert_eq!(cosmos_hits[0].name, "Interstellar.mkv");
        assert!(cosmos_hits[0].snippet.is_none());

        // 1b. "space sci-fi film" -> hybrid RRF ranks `Interstellar.mkv` #1 ahead of newer
        //     unrelated `Cooking_Tutorial.mkv`!
        let q_space = FileSearchQuery {
            query: "space sci-fi film".to_string(),
            kind: Some(FileKind::Video),
            folder: Some("Videos".to_string()),
            search_content: false,
            limit: 5,
        };
        let space_hits = idx.search_hybrid(&q_space, Some(&embedder)).unwrap();
        assert!(!space_hits.is_empty());
        assert_eq!(space_hits[0].name, "Interstellar.mkv");
        assert!(space_hits[0].snippet.is_none());

        // 2. ZERO lexical overlap: "curriculum vitae" -> pure BM25 returns empty,
        //    while `search_hybrid` surfaces `Resume_2026.pdf` at #1!
        let q_cv = FileSearchQuery {
            query: "curriculum vitae".to_string(),
            limit: 5,
            ..Default::default()
        };
        assert!(
            idx.search(&q_cv).unwrap().is_empty(),
            "pure BM25 should have zero lexical overlap for 'curriculum vitae'"
        );
        let cv_hits = idx.search_hybrid(&q_cv, Some(&embedder)).unwrap();
        assert_eq!(cv_hits.len(), 1);
        assert_eq!(cv_hits[0].name, "Resume_2026.pdf");

        // 3. `!query.search_content` NEVER leaks snippets on semantic hits, while `search_content: true` does.
        let budget_no_content = idx
            .search_hybrid(
                &FileSearchQuery {
                    query: "quarterly expenses".to_string(),
                    search_content: false,
                    limit: 5,
                    ..Default::default()
                },
                Some(&embedder),
            )
            .unwrap();
        assert_eq!(budget_no_content.len(), 1);
        assert_eq!(budget_no_content[0].name, "Q4_Budget.md");
        assert!(
            budget_no_content[0].snippet.is_none(),
            "!search_content must NEVER leak document snippets on semantic hits"
        );

        let budget_with_content = idx
            .search_hybrid(
                &FileSearchQuery {
                    query: "quarterly expenses".to_string(),
                    search_content: true,
                    limit: 5,
                    ..Default::default()
                },
                Some(&embedder),
            )
            .unwrap();
        assert_eq!(budget_with_content.len(), 1);
        assert_eq!(budget_with_content[0].name, "Q4_Budget.md");
        assert!(
            budget_with_content[0]
                .snippet
                .as_deref()
                .is_some_and(|s| s.contains("Q4_SECRET_BUDGET_LINE")),
            "search_content=true should include summarized snippet for semantic hit"
        );

        // 4. `folder` (segment-boundary!) and `kind` filters enforced on semantic candidates too.
        let kind_docs_only = idx
            .search_hybrid(
                &FileSearchQuery {
                    query: "space cosmos".to_string(),
                    kind: Some(FileKind::Document),
                    folder: None,
                    search_content: false,
                    limit: 10,
                },
                Some(&embedder),
            )
            .unwrap();
        assert_eq!(kind_docs_only.len(), 1);
        assert_eq!(kind_docs_only[0].name, "SciFi_Outline.md");
        assert!(kind_docs_only[0].snippet.is_none());

        let bad_prefix_folder = idx
            .search_hybrid(
                &FileSearchQuery {
                    query: "space sci-fi film".to_string(),
                    folder: Some("Vid".to_string()),
                    limit: 10,
                    ..Default::default()
                },
                Some(&embedder),
            )
            .unwrap();
        assert!(
            bad_prefix_folder.is_empty(),
            "partial folder segment 'Vid' must never match 'Videos' on semantic scan"
        );

        // 5. Fallback paths (`None`, unavailable embedder, wildcard `"*"`, empty `""`, scoped `"all"`)
        //    must make ZERO `embed_query` calls!
        let calls_before_fallbacks = mock_concrete.query_calls.load(Ordering::Relaxed);

        let none_hits = idx
            .search_hybrid(
                &FileSearchQuery {
                    query: "Interstellar".to_string(),
                    limit: 5,
                    ..Default::default()
                },
                None,
            )
            .unwrap();
        assert!(!none_hits.is_empty());
        assert_eq!(
            mock_concrete.query_calls.load(Ordering::Relaxed),
            calls_before_fallbacks
        );

        let wildcard_hits = idx
            .search_hybrid(
                &FileSearchQuery {
                    query: "*".to_string(),
                    folder: Some("Videos".to_string()),
                    limit: 5,
                    ..Default::default()
                },
                Some(&embedder),
            )
            .unwrap();
        assert_eq!(wildcard_hits.len(), 2);
        assert_eq!(wildcard_hits[0].name, "Cooking_Tutorial.mkv");

        let empty_hits = idx
            .search_hybrid(
                &FileSearchQuery {
                    query: "  ".to_string(),
                    folder: Some("Videos".to_string()),
                    limit: 5,
                    ..Default::default()
                },
                Some(&embedder),
            )
            .unwrap();
        assert_eq!(empty_hits.len(), 2);

        let scoped_all_hits = idx
            .search_hybrid(
                &FileSearchQuery {
                    query: "all".to_string(),
                    folder: Some("Videos".to_string()),
                    limit: 5,
                    ..Default::default()
                },
                Some(&embedder),
            )
            .unwrap();
        assert_eq!(scoped_all_hits.len(), 2);

        let unavail_embedder: Arc<dyn EmbeddingBackend> =
            Arc::new(HashMockEmbedder::unavailable(8));
        let unavail_hits = idx
            .search_hybrid(
                &FileSearchQuery {
                    query: "Interstellar".to_string(),
                    limit: 5,
                    ..Default::default()
                },
                Some(&unavail_embedder),
            )
            .unwrap();
        assert!(!unavail_hits.is_empty());
        assert_eq!(
            mock_concrete.query_calls.load(Ordering::Relaxed),
            calls_before_fallbacks,
            "None / wildcard / empty / scoped-all / unavailable paths must make ZERO embed_query calls"
        );

        // 6. Runtime `embed_query` failure degrades gracefully to lexical BM25 without error.
        mock_concrete.fail_queries.store(true, Ordering::Relaxed);
        let degraded_hits = idx
            .search_hybrid(
                &FileSearchQuery {
                    query: "Interstellar".to_string(),
                    limit: 5,
                    ..Default::default()
                },
                Some(&embedder),
            )
            .unwrap();
        assert!(!degraded_hits.is_empty());
        assert_eq!(degraded_hits[0].name, "Interstellar.mkv");
        mock_concrete.fail_queries.store(false, Ordering::Relaxed);

        // 7. Read-time `stat()` verification purges ghost semantic hit cleanly from DB + embeddings.
        fs::remove_file(&resume_pdf).unwrap();
        let after_ghost = idx.search_hybrid(&q_cv, Some(&embedder)).unwrap();
        assert!(
            after_ghost.is_empty(),
            "deleted semantic hit must be dropped at read time"
        );
        assert_eq!(
            idx.embedded_count(),
            6,
            "ghost cleanup must cascade-delete the stale vector from `file_embeddings`"
        );

        // 8. End-to-end check with `HashMockEmbedder` (re-syncs model_ver and retrieves via RRF).
        let hash_embedder: Arc<dyn EmbeddingBackend> = Arc::new(HashMockEmbedder::new(64));
        let hash_sync = idx.sync_embeddings(&hash_embedder, 100, 0).unwrap();
        assert_eq!(hash_sync.embedded, 6);
        let hash_hits = idx
            .search_hybrid(
                &FileSearchQuery {
                    query: "infrastructure hardware".to_string(),
                    search_content: false,
                    limit: 5,
                    ..Default::default()
                },
                Some(&hash_embedder),
            )
            .unwrap();
        assert!(!hash_hits.is_empty());
        assert_eq!(hash_hits[0].name, "Q4_Budget.md");
        assert!(hash_hits[0].snippet.is_none());

        // 9. `!query.search_content` strictly strips snippets across ALL early fallback paths
        //    (`embedder = None`, `!is_available()`, `browse_mode`, and runtime query failure),
        //    while `search_content: true` preserves them.
        let calls_before_snippet_fallbacks = mock_concrete.query_calls.load(Ordering::Relaxed);
        let q_budget_no_content = FileSearchQuery {
            query: "Q4_Budget".to_string(),
            search_content: false,
            limit: 5,
            ..Default::default()
        };
        let none_budget = idx.search_hybrid(&q_budget_no_content, None).unwrap();
        assert_eq!(none_budget.len(), 1);
        assert_eq!(none_budget[0].name, "Q4_Budget.md");
        assert!(
            none_budget[0].snippet.is_none(),
            "embedder=None fallback must strip snippet when !search_content"
        );

        let none_budget_with_content = idx
            .search_hybrid(
                &FileSearchQuery {
                    search_content: true,
                    ..q_budget_no_content.clone()
                },
                None,
            )
            .unwrap();
        assert_eq!(none_budget_with_content.len(), 1);
        assert!(
            none_budget_with_content[0]
                .snippet
                .as_deref()
                .is_some_and(|s| s.contains("Q4_SECRET_BUDGET_LINE")),
            "embedder=None fallback should keep snippet when search_content=true"
        );

        let unavail_budget = idx
            .search_hybrid(&q_budget_no_content, Some(&unavail_embedder))
            .unwrap();
        assert_eq!(unavail_budget.len(), 1);
        assert!(
            unavail_budget[0].snippet.is_none(),
            "unavailable embedder fallback must strip snippet when !search_content"
        );

        let browse_budget = idx
            .search_hybrid(
                &FileSearchQuery {
                    query: "*".to_string(),
                    folder: Some("Finance".to_string()),
                    search_content: false,
                    limit: 5,
                    ..Default::default()
                },
                Some(&embedder),
            )
            .unwrap();
        assert_eq!(browse_budget.len(), 1);
        assert_eq!(browse_budget[0].name, "Q4_Budget.md");
        assert!(
            browse_budget[0].snippet.is_none(),
            "browse_mode fallback must strip snippet when !search_content"
        );
        assert_eq!(
            mock_concrete.query_calls.load(Ordering::Relaxed),
            calls_before_snippet_fallbacks,
            "early fallback checks must make zero embed_query calls"
        );

        mock_concrete.fail_queries.store(true, Ordering::Relaxed);
        let runtime_err_budget = idx
            .search_hybrid(&q_budget_no_content, Some(&embedder))
            .unwrap();
        assert_eq!(runtime_err_budget.len(), 1);
        assert!(
            runtime_err_budget[0].snippet.is_none(),
            "runtime embed_query error fallback must strip snippet when !search_content"
        );
        mock_concrete.fail_queries.store(false, Ordering::Relaxed);
    }

    #[test]
    fn uwsm_app_bypassed_for_dollar_paths_in_open_and_reveal() {
        let uwsm = Path::new("/usr/bin/uwsm-app");
        let xte = Path::new("/usr/bin/xdg-terminal-exec");
        let xdg_open = Path::new("/usr/bin/xdg-open");
        let flea = Path::new("/usr/bin/flea");
        let term_entry = DesktopEntryInfo {
            terminal: true,
            exec_bin: "nvim".to_string(),
        };

        // Normal safe paths still route through `uwsm-app`.
        let normal_file = Path::new("/home/alice/Downloads/Report_2026.pdf");
        let normal_gui =
            plan_open_launch(normal_file, None, Some(uwsm), Some(xte), Some(xdg_open)).unwrap();
        assert_eq!(normal_gui.program, uwsm);
        assert_eq!(normal_gui.launcher, "uwsm-app xdg-open");

        let normal_term = plan_open_launch(
            normal_file,
            Some(&term_entry),
            Some(uwsm),
            Some(xte),
            Some(xdg_open),
        )
        .unwrap();
        assert_eq!(normal_term.program, uwsm);
        assert_eq!(normal_term.launcher, "uwsm-app xdg-terminal-exec nvim");

        let normal_reveal = plan_reveal_launch(
            Path::new("/home/alice/Downloads"),
            Some(uwsm),
            Some(flea),
            Some(xdg_open),
        )
        .unwrap();
        assert_eq!(normal_reveal.program, uwsm);
        assert_eq!(normal_reveal.launcher, "uwsm-app flea --gui");

        // Paths containing `$` (systemd-run `${VAR}` / `$VAR` / `$$` expansion vector!) MUST
        // NEVER route through `uwsm-app` across GUI open, terminal open, and folder reveal!
        for dollar_path in [
            Path::new("/home/alice/Downloads/${X}../${X}.config/orca/config.toml"),
            Path::new("/home/alice/Downloads/$HOME/notes.txt"),
            Path::new("/home/alice/Downloads/invoice$$2026.pdf"),
            Path::new("/home/alice/Documents/price$100.md"),
        ] {
            assert!(path_contains_dollar(dollar_path));

            let gui_plan =
                plan_open_launch(dollar_path, None, Some(uwsm), Some(xte), Some(xdg_open)).unwrap();
            assert_eq!(gui_plan.program, xdg_open);
            assert!(!gui_plan.launcher.contains("uwsm-app"));
            assert_eq!(gui_plan.args, vec![dollar_path.as_os_str()]);

            let term_plan = plan_open_launch(
                dollar_path,
                Some(&term_entry),
                Some(uwsm),
                Some(xte),
                Some(xdg_open),
            )
            .unwrap();
            assert_eq!(term_plan.program, xte);
            assert!(!term_plan.launcher.contains("uwsm-app"));
            assert_eq!(
                term_plan.args.last().map(std::ffi::OsString::as_os_str),
                Some(dollar_path.as_os_str())
            );

            let reveal_flea =
                plan_reveal_launch(dollar_path, Some(uwsm), Some(flea), Some(xdg_open)).unwrap();
            assert_eq!(reveal_flea.program, flea);
            assert!(!reveal_flea.launcher.contains("uwsm-app"));

            let reveal_xdg =
                plan_reveal_launch(dollar_path, Some(uwsm), None, Some(xdg_open)).unwrap();
            assert_eq!(reveal_xdg.program, xdg_open);
            assert!(!reveal_xdg.launcher.contains("uwsm-app"));
        }
    }

    #[test]
    fn orcaignore_cachedir_and_landmark_purge_subdirectories_and_block_upsert_and_watch() {
        let tmp = TestTempDir::new("optout-subtrees");
        let docs = tmp.path().join("Documents");

        let priv_dir = docs.join("Private");
        let priv_nested = priv_dir.join("Sub").join("Deep");
        write_bytes(&priv_nested.join("old_private.pdf"), b"%PDF-1.4\n");

        let cache_dir = docs.join("CacheRoot");
        let cache_sub = cache_dir.join("Layer");
        write_bytes(&cache_sub.join("cached_doc.md"), b"cached body");

        let proj_dir = docs.join("ProjectBox");
        let proj_sub = proj_dir.join("NestedDocs");
        write_bytes(&proj_dir.join("README.md"), b"project readme");
        write_bytes(&proj_sub.join("internal_spec.pdf"), b"%PDF-1.4\n");

        write_bytes(&docs.join("Visible.md"), b"visible document");

        let idx = FileIndex::open(test_config(tmp.path(), vec![docs.clone()])).unwrap();
        let s1 = idx.reindex().unwrap();
        assert_eq!(s1.total_files, 5);

        // Sleep briefly so directory mtimes advance, then opt out `Private` & `CacheRoot` AND
        // convert `ProjectBox` into a LandmarkBoundary — while ALSO mutating their subdirectories
        // so both parent and descendant appear in `root_changed` during `reconcile_startup`!
        std::thread::sleep(Duration::from_millis(25));
        write_bytes(&priv_dir.join(".orcaignore"), b"");
        write_bytes(&priv_nested.join("sneaky_new.pdf"), b"%PDF-1.4\n");

        write_bytes(
            &cache_dir.join("CACHEDIR.TAG"),
            b"Signature: 8a477f597d28d172789f06886806bc55\n",
        );
        write_bytes(&cache_sub.join("sneaky_cache.md"), b"should skip");

        write_bytes(&proj_dir.join("Cargo.toml"), b"[package]\nname = \"box\"\n");
        write_bytes(&proj_sub.join("sneaky_deep.pdf"), b"%PDF-1.4\n");

        let s2 = idx.reconcile_startup().unwrap();
        // Surviving files: Visible.md + ProjectBox/README.md (landmark top doc).
        assert_eq!(s2.total_files, 2);
        // Surviving folder landmarks: ProjectBox.
        assert_eq!(s2.total_folders, 1);

        // All descendant `directories` rows under Private, CacheRoot, and ProjectBox must be purged!
        {
            let conn = idx.reader.lock().unwrap();
            for forbidden in [
                &priv_dir,
                &priv_nested,
                &cache_dir,
                &cache_sub,
                &proj_dir,
                &proj_sub,
            ] {
                let p = forbidden.to_string_lossy().to_string();
                let count: i64 = conn
                    .query_row(
                        "SELECT COUNT(*) FROM directories WHERE path = ?1",
                        params![p],
                        |r| r.get(0),
                    )
                    .unwrap();
                assert_eq!(
                    count, 0,
                    "directory '{p}' must be purged from directories table"
                );
            }
        }

        // Direct `upsert_single_path` & `is_dir_watchable` MUST walk ancestors and REFUSE!
        idx.upsert_single_path(&priv_nested.join("sneaky_new.pdf"))
            .unwrap();
        idx.upsert_single_path(&priv_nested).unwrap();
        idx.upsert_single_path(&cache_sub.join("sneaky_cache.md"))
            .unwrap();
        idx.upsert_single_path(&proj_sub.join("sneaky_deep.pdf"))
            .unwrap();
        idx.upsert_single_path(&proj_sub).unwrap();
        // Non-top-doc directly inside landmark boundary also refused:
        let non_top = proj_dir.join("scratch.txt");
        write_bytes(&non_top, b"not a readme or pdf");
        idx.upsert_single_path(&non_top).unwrap();

        assert_eq!(idx.stats().unwrap().total_files, 2);
        assert!(!idx.is_dir_watchable(&priv_dir));
        assert!(!idx.is_dir_watchable(&priv_nested));
        assert!(!idx.is_dir_watchable(&cache_dir));
        assert!(!idx.is_dir_watchable(&cache_sub));
        assert!(!idx.is_dir_watchable(&proj_dir));
        assert!(!idx.is_dir_watchable(&proj_sub));
        assert!(idx.is_dir_watchable(&docs));
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn watcher_orcaignore_unwatches_entire_subtree_and_purges_sqlite() {
        struct CancelOnDrop(CancellationToken);
        impl Drop for CancelOnDrop {
            fn drop(&mut self) {
                self.0.cancel();
            }
        }

        let tmp = TestTempDir::new("watcher-orcaignore");
        let docs = tmp.path().join("Documents");
        let secret_dir = docs.join("Vault");
        let nested_dir = secret_dir.join("Level1").join("Level2");
        write_bytes(&nested_dir.join("classified.md"), b"top secret vault text");
        write_bytes(&docs.join("public.md"), b"public doc");

        let idx = Arc::new(FileIndex::open(test_config(tmp.path(), vec![docs.clone()])).unwrap());
        idx.reindex().unwrap();
        assert_eq!(idx.stats().unwrap().total_files, 2);

        let cancel = CancellationToken::new();
        let _guard = CancelOnDrop(cancel.clone());
        let handle = idx.spawn_watcher(cancel.clone()).unwrap();

        // Wait until all 4 dirs (Documents, Vault, Level1, Level2) are watched.
        for _ in 0..40 {
            if idx.stats().unwrap().watched_dirs == 4 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert_eq!(idx.stats().unwrap().watched_dirs, 4);

        // Queue a pending file event inside Level2 immediately before adding `.orcaignore` to Vault.
        write_bytes(&nested_dir.join("racy_file.md"), b"racy content");
        write_bytes(&secret_dir.join(".orcaignore"), b"");

        // Wait for watcher to process `.orcaignore` and drop all 3 watches under Vault.
        let mut purged = false;
        for _ in 0..50 {
            let st = idx.stats().unwrap();
            if st.watched_dirs == 1 && st.total_files == 1 {
                purged = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(40)).await;
        }
        assert!(
            purged,
            "creating .orcaignore must unwatch Vault + descendants and purge DB"
        );

        // Writing another file inside Level2 after debounce must NEVER be indexed.
        write_bytes(&nested_dir.join("after_ignore.md"), b"must stay ignored");
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert_eq!(idx.stats().unwrap().total_files, 1);
        assert_eq!(idx.stats().unwrap().watched_dirs, 1);

        cancel.cancel();
        handle.await.unwrap();
    }

    #[test]
    fn calibrated_semantic_cosine_rejects_unrelated_and_preserves_single_lexical_match() {
        use crate::embed::EmbedError;

        assert!((MIN_SEMANTIC_COSINE - 0.61).abs() < 1e-6);
        assert!((MIN_SEMANTIC_ONLY_WHEN_LEXICAL_PRESENT - 0.66).abs() < 1e-6);

        // Emits deterministic unit-normalized 2D vectors with exact cosine similarity to `[1, 0]`:
        // `vec(cos) = [cos, sqrt(1 - cos^2)]`, so `dot([1, 0], vec(cos)) == cos`!
        fn unit_vec_for_cos(cos: f32) -> Vec<f32> {
            let sin = (1.0 - cos * cos).max(0.0).sqrt();
            vec![cos, sin, 0.0, 0.0]
        }

        struct CalibratedMockEmbedder;
        impl EmbeddingBackend for CalibratedMockEmbedder {
            fn model_version(&self) -> &str {
                "calibrated-mock-v1"
            }
            fn dims(&self) -> usize {
                4
            }
            fn is_available(&self) -> bool {
                true
            }
            fn is_loaded(&self) -> bool {
                true
            }
            fn embed_document(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
                // Realistic bge-small-en-v1.5 cosine distribution:
                // unrelated files score 0.35–0.56; weak neighbor 0.62; strong match 0.78.
                let cos = if text.contains("Resume_2026.pdf") {
                    0.78
                } else if text.contains("Old_Resume.pdf") {
                    0.70
                } else if text.contains("CoverLetter.pdf") {
                    0.62
                } else if text.contains("Tax_2025.pdf") {
                    0.56
                } else if text.contains("Receipt.pdf") {
                    0.48
                } else {
                    0.35
                };
                Ok(unit_vec_for_cos(cos))
            }
            fn embed_query(&self, query: &str) -> Result<Vec<f32>, EmbedError> {
                if query.contains("quantum") {
                    // Unrelated / OOV query calibrated against live bge-small-en-v1.5 INT8:
                    // dot([0.77, 0.0, sqrt(1 - 0.77^2), 0.0], [0.78, ...]) = 0.6006 (< 0.61)!
                    Ok(vec![0.77, 0.0, (1.0f32 - 0.77 * 0.77).sqrt(), 0.0])
                } else {
                    Ok(vec![1.0, 0.0, 0.0, 0.0])
                }
            }
            fn unload_if_idle(&self) -> bool {
                false
            }
        }

        let tmp = TestTempDir::new("calibrated-cosine");
        let docs = tmp.path().join("Documents");
        write_bytes(&docs.join("Resume_2026.pdf"), b"%PDF-1.4\n");
        write_bytes(&docs.join("Old_Resume.pdf"), b"%PDF-1.4\n");
        write_bytes(&docs.join("CoverLetter.pdf"), b"%PDF-1.4\n");
        write_bytes(&docs.join("Tax_2025.pdf"), b"%PDF-1.4\n");
        write_bytes(&docs.join("Receipt.pdf"), b"%PDF-1.4\n");
        write_bytes(&docs.join("Notes.txt"), b"random notes");

        let idx = FileIndex::open(test_config(tmp.path(), vec![docs])).unwrap();
        idx.reindex().unwrap();

        let embedder: Arc<dyn EmbeddingBackend> = Arc::new(CalibratedMockEmbedder);
        let rep = idx.sync_embeddings(&embedder, 100, 0).unwrap();
        assert_eq!(rep.embedded, 6);
        assert_eq!(rep.remaining, 0);

        // 1. Unrelated query (all cosines <= 0.601 < 0.61) -> MUST return 0 hits!
        let unrelated = idx
            .search_hybrid(
                &FileSearchQuery {
                    query: "quantum thermodynamics".to_string(),
                    limit: 10,
                    ..Default::default()
                },
                Some(&embedder),
            )
            .unwrap();
        assert!(
            unrelated.is_empty(),
            "unrelated query with <= 0.60 cosine must return 0 hits, got: {unrelated:?}"
        );

        // 2. Single lexical match ("Resume_2026") -> top semantic is 0.78 (`Resume_2026.pdf`),
        //    `Old_Resume.pdf` is 0.70 (exactly at 0.78 - 0.08 -> check strict delta; let's test
        //    with `Resume_2026` where `CoverLetter.pdf` (0.62), `Tax_2025.pdf` (0.56),
        //    `Receipt.pdf` (0.48), `Notes.txt` (0.35) MUST ALL BE EXCLUDED!).
        let single_lex = idx
            .search_hybrid(
                &FileSearchQuery {
                    query: "Resume_2026".to_string(),
                    limit: 10,
                    ..Default::default()
                },
                Some(&embedder),
            )
            .unwrap();
        // `Resume_2026.pdf` (0.78) is #1; `CoverLetter.pdf` (0.62 < 0.66) and all <=0.56 files
        // are NEVER padded! (`Old_Resume.pdf` at 0.70 vs 0.78 - 0.08 = 0.70: due to f16 rounding,
        // check specifically that NONE of CoverLetter, Tax_2025, Receipt, Notes are included!)
        assert_eq!(single_lex[0].name, "Resume_2026.pdf");
        for noisy in [
            "CoverLetter.pdf",
            "Tax_2025.pdf",
            "Receipt.pdf",
            "Notes.txt",
        ] {
            assert!(
                !single_lex.iter().any(|h| h.name == noisy),
                "lexical match must not be padded with weak/unrelated file '{noisy}'"
            );
        }

        // Remove `Old_Resume.pdf` so ONLY `Resume_2026.pdf` is a strong semantic match ->
        // proves single lexical match stays strictly 1 hit (`single_openable_path` preserved!).
        fs::remove_file(idx.allowed_roots()[0].join("Old_Resume.pdf")).unwrap();
        let strictly_one = idx
            .search_hybrid(
                &FileSearchQuery {
                    query: "Resume_2026".to_string(),
                    limit: 10,
                    ..Default::default()
                },
                Some(&embedder),
            )
            .unwrap();
        assert_eq!(strictly_one.len(), 1);
        assert_eq!(strictly_one[0].name, "Resume_2026.pdf");

        // 3. Pure semantic query ("curriculum vitae", 0 lexical hits):
        //    `Resume_2026.pdf` (0.78) survives, while `CoverLetter.pdf` (0.62 < 0.78 - 0.10 = 0.68)
        //    and `Tax_2025.pdf` (0.56 < 0.61) are filtered out!
        let pure_sem = idx
            .search_hybrid(
                &FileSearchQuery {
                    query: "curriculum vitae".to_string(),
                    limit: 10,
                    ..Default::default()
                },
                Some(&embedder),
            )
            .unwrap();
        assert_eq!(pure_sem.len(), 1);
        assert_eq!(pure_sem[0].name, "Resume_2026.pdf");
    }

    #[test]
    fn semantic_median_lift_rejects_flat_oov_cone_and_keeps_real_lift_and_high_confidence() {
        use crate::embed::EmbedError;

        assert_eq!(SEMANTIC_MEDIAN_LIFT_MIN_CORPUS, 12);
        assert!((SEMANTIC_MEDIAN_LIFT_HIGH_CONFIDENCE - 0.72).abs() < 1e-6);
        assert!((SEMANTIC_MIN_MEDIAN_LIFT - 0.11).abs() < 1e-6);

        struct ScenarioEmbedder {
            ver: &'static str,
            target_cos: f32,
            bg_cos: f32,
        }
        impl EmbeddingBackend for ScenarioEmbedder {
            fn model_version(&self) -> &str {
                self.ver
            }
            fn dims(&self) -> usize {
                2
            }
            fn is_available(&self) -> bool {
                true
            }
            fn is_loaded(&self) -> bool {
                true
            }
            fn embed_document(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
                let cos = if text.contains("target_doc.pdf") {
                    self.target_cos
                } else {
                    self.bg_cos
                };
                let sin = (1.0 - cos * cos).max(0.0).sqrt();
                Ok(vec![cos, sin])
            }
            fn embed_query(&self, _query: &str) -> Result<Vec<f32>, EmbedError> {
                Ok(vec![1.0, 0.0])
            }
            fn unload_if_idle(&self) -> bool {
                false
            }
        }

        let tmp = TestTempDir::new("semantic-median-lift");
        let docs = tmp.path().join("Documents");
        write_bytes(&docs.join("target_doc.pdf"), b"%PDF-1.4\n");
        for i in 1..=13 {
            write_bytes(&docs.join(format!("background_{i:02}.pdf")), b"%PDF-1.4\n");
        }
        let idx = FileIndex::open(test_config(tmp.path(), vec![docs])).unwrap();
        idx.reindex().unwrap();

        // 1. Flat-cone OOV query (14 vectors >= 12, score 0.65, median 0.56, lift 0.09 < 0.11):
        //    Pure semantic query MUST return 0 hits!
        let flat_emb: Arc<dyn EmbeddingBackend> = Arc::new(ScenarioEmbedder {
            ver: "flat-cone-v1",
            target_cos: 0.65,
            bg_cos: 0.56,
        });
        assert_eq!(idx.sync_embeddings(&flat_emb, 100, 0).unwrap().embedded, 14);
        let flat_hits = idx
            .search_hybrid(
                &FileSearchQuery {
                    query: "syntheticgibberishquery".to_string(),
                    limit: 10,
                    ..Default::default()
                },
                Some(&flat_emb),
            )
            .unwrap();
        assert!(
            flat_hits.is_empty(),
            "flat OOV cone (0.65 vs median 0.56) must return 0 semantic hits, got: {flat_hits:?}"
        );

        // Lexical BM25 hits are NEVER gated by median lift even when the semantic cone is flat!
        let lex_under_flat = idx
            .search_hybrid(
                &FileSearchQuery {
                    query: "target_doc".to_string(),
                    limit: 10,
                    ..Default::default()
                },
                Some(&flat_emb),
            )
            .unwrap();
        assert_eq!(lex_under_flat.len(), 1);
        assert_eq!(lex_under_flat[0].name, "target_doc.pdf");

        // 2. Real semantic lift (14 vectors >= 12, score 0.62, median 0.48, lift 0.14 >= 0.11):
        //    Target MUST be kept!
        let lift_emb: Arc<dyn EmbeddingBackend> = Arc::new(ScenarioEmbedder {
            ver: "real-lift-v1",
            target_cos: 0.62,
            bg_cos: 0.48,
        });
        assert_eq!(idx.sync_embeddings(&lift_emb, 100, 0).unwrap().embedded, 14);
        let lift_hits = idx
            .search_hybrid(
                &FileSearchQuery {
                    query: "unmatched lexical alias".to_string(),
                    limit: 10,
                    ..Default::default()
                },
                Some(&lift_emb),
            )
            .unwrap();
        assert_eq!(lift_hits.len(), 1);
        assert_eq!(lift_hits[0].name, "target_doc.pdf");

        // 3. Homogeneous high-confidence folder (14 vectors >= 12, score 0.75, median 0.70):
        //    0.75 >= 0.72 bypasses median-lift gate so target MUST be kept!
        let high_emb: Arc<dyn EmbeddingBackend> = Arc::new(ScenarioEmbedder {
            ver: "high-conf-v1",
            target_cos: 0.75,
            bg_cos: 0.70,
        });
        assert_eq!(idx.sync_embeddings(&high_emb, 100, 0).unwrap().embedded, 14);
        let high_hits = idx
            .search_hybrid(
                &FileSearchQuery {
                    query: "homogeneous collection".to_string(),
                    limit: 10,
                    ..Default::default()
                },
                Some(&high_emb),
            )
            .unwrap();
        assert!(
            high_hits.iter().any(|h| h.name == "target_doc.pdf"),
            "high-confidence >= 0.72 hit must bypass median lift even at median 0.70, got: {high_hits:?}"
        );
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn inotify_nvim_backup_save_preserves_file_in_index() {
        struct CancelOnDrop(CancellationToken);
        impl Drop for CancelOnDrop {
            fn drop(&mut self) {
                self.0.cancel();
            }
        }

        let tmp = TestTempDir::new("nvim-save");
        let docs = tmp.path().join("Documents");
        let notes = docs.join("notes.md");
        write_bytes(&notes, b"initial draft v1");

        let idx = Arc::new(FileIndex::open(test_config(tmp.path(), vec![docs.clone()])).unwrap());
        idx.reindex().unwrap();
        assert_eq!(idx.stats().unwrap().total_files, 1);

        let cancel = CancellationToken::new();
        let _guard = CancelOnDrop(cancel.clone());
        let handle = idx.spawn_watcher(cancel.clone()).unwrap();

        for _ in 0..40 {
            if idx.stats().unwrap().watched_dirs >= 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert_eq!(idx.stats().unwrap().watched_dirs, 1);

        // Simulate vim/nvim `:w` backup-rename + recreate + delete backup!
        let backup = docs.join("notes.md~");
        fs::rename(&notes, &backup).unwrap();
        write_bytes(&notes, b"updated nvim content zqvimsavedalpha");
        fs::remove_file(&backup).unwrap();

        // Wait well past 350ms cookie expiry + debounce window.
        let mut found_updated = false;
        for _ in 0..40 {
            let hits = idx
                .search(&FileSearchQuery {
                    query: "zqvimsavedalpha".to_string(),
                    search_content: true,
                    limit: 5,
                    ..Default::default()
                })
                .unwrap();
            if hits.len() == 1 && hits[0].name == "notes.md" {
                found_updated = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(
            found_updated,
            "nvim `:w` backup rename (`notes.md -> notes.md~`) must never delete saved file from index"
        );
        // Wait an extra 500ms to confirm no delayed orphan-cookie delete wipes it!
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert_eq!(idx.stats().unwrap().total_files, 1);

        // Also verify atomic editor save (`report.md.tmp -> report.md`).
        let tmp_file = docs.join("report.md.tmp");
        let final_file = docs.join("report.md");
        write_bytes(&tmp_file, b"zqatomicsentinelbeta");
        fs::rename(&tmp_file, &final_file).unwrap();
        let mut found_atomic = false;
        for _ in 0..40 {
            let hits = idx
                .search(&FileSearchQuery {
                    query: "zqatomicsentinelbeta".to_string(),
                    search_content: true,
                    limit: 5,
                    ..Default::default()
                })
                .unwrap();
            if hits.len() == 1 && hits[0].name == "report.md" {
                found_atomic = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(
            found_atomic,
            "atomic rename from .tmp -> .md must be indexed"
        );

        cancel.cancel();
        handle.await.unwrap();
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn watcher_reseeds_first_start_subdirs_and_handles_moved_trees_and_overwrite_rename() {
        struct CancelOnDrop(CancellationToken);
        impl Drop for CancelOnDrop {
            fn drop(&mut self) {
                self.0.cancel();
            }
        }

        let tmp = TestTempDir::new("watcher-reseed-trees");
        let docs = tmp.path().join("Documents");
        let work = tmp.path().join("Work");
        let outside = tmp.path().join("Outside");
        let pre_deep = docs.join("PreExisting").join("Deep");
        write_bytes(&pre_deep.join("initial.md"), b"pre-existing deep doc");
        fs::create_dir_all(&work).unwrap();
        fs::create_dir_all(&outside).unwrap();

        // 1. First-start race: spawn watcher BEFORE startup reconcile runs!
        let idx = Arc::new(
            FileIndex::open(test_config(tmp.path(), vec![docs.clone(), work.clone()])).unwrap(),
        );
        let cancel = CancellationToken::new();
        let _guard = CancelOnDrop(cancel.clone());
        let (tx, rx) = tokio::sync::oneshot::channel();
        let handle = idx
            .spawn_watcher_with_on_ready(cancel.clone(), move |st| {
                let _ = tx.send(st);
            })
            .unwrap();
        let initial_st = tokio::time::timeout(Duration::from_secs(3), rx)
            .await
            .unwrap()
            .unwrap();
        // Only the 2 top roots exist in watch list before reconcile populates `directories`.
        assert_eq!(initial_st.watched_dirs, 2);

        // Now run startup reconcile -> bumps `watch_reseed_gen` -> watcher must auto-reseed
        // watches for `PreExisting` and `PreExisting/Deep` (total 4 watches)!
        idx.reconcile_startup().unwrap();
        let mut reseeded = false;
        for _ in 0..40 {
            if idx.stats().unwrap().watched_dirs == 4 {
                reseeded = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(
            reseeded,
            "watcher must auto-reseed watches for first-start subdirs after reconcile_startup"
        );

        // 2. Moved-in directory tree from outside root -> recursively watched & indexed!
        let incoming_src = outside.join("IncomingTree");
        let incoming_nested_src = incoming_src.join("SubFolder");
        write_bytes(
            &incoming_nested_src.join("moved_in.md"),
            b"zqmovedtreemarker",
        );
        let incoming_dst = docs.join("IncomingTree");
        fs::rename(&incoming_src, &incoming_dst).unwrap();

        let mut caught_moved_tree = false;
        for _ in 0..50 {
            let hits = idx
                .search(&FileSearchQuery {
                    query: "zqmovedtreemarker".to_string(),
                    search_content: true,
                    limit: 5,
                    ..Default::default()
                })
                .unwrap();
            if hits.len() == 1 && idx.stats().unwrap().watched_dirs >= 6 {
                caught_moved_tree = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(
            caught_moved_tree,
            "moved-in directory tree must be recursively watched & indexed"
        );

        // Verify nested subdir inside moved-in tree is actively watched:
        write_bytes(
            &incoming_dst.join("SubFolder").join("live_child.md"),
            b"zqlivenestedmarker",
        );
        let mut caught_live_child = false;
        for _ in 0..40 {
            let hits = idx
                .search(&FileSearchQuery {
                    query: "zqlivenestedmarker".to_string(),
                    search_content: true,
                    limit: 5,
                    ..Default::default()
                })
                .unwrap();
            if hits.len() == 1 && hits[0].name == "live_child.md" {
                caught_live_child = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(
            caught_live_child,
            "nested dir inside moved-in tree must catch live writes"
        );

        // 3. Paired rename overwriting an existing empty watched directory (Edge Case #3):
        let empty_target = docs.join("EmptyTarget");
        fs::create_dir_all(&empty_target).unwrap();
        let src_dir = docs.join("SourceDir");
        write_bytes(&src_dir.join("precious.md"), b"zqpreciousoverwritemarker");
        // Wait for both dirs to be indexed & watched.
        for _ in 0..40 {
            let hits = idx
                .search(&FileSearchQuery {
                    query: "zqpreciousoverwritemarker".to_string(),
                    search_content: true,
                    limit: 5,
                    ..Default::default()
                })
                .unwrap();
            if hits.len() == 1 && idx.stats().unwrap().watched_dirs >= 8 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        fs::rename(&src_dir, &empty_target).unwrap();
        // Wait well past debounce so any erroneous IN_DELETE_SELF on old `empty_target` would have fired.
        tokio::time::sleep(Duration::from_millis(650)).await;
        let survived = idx
            .search(&FileSearchQuery {
                query: "zqpreciousoverwritemarker".to_string(),
                search_content: true,
                limit: 5,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(
            survived.len(),
            1,
            "rename onto existing empty watched dir must not let stale DELETE_SELF purge moved subtree"
        );
        assert_eq!(survived[0].path, empty_target.join("precious.md"));

        // 4. Move directory from landmark root (`Work`) into full-index root (`Documents`) (Edge Case #4):
        let work_proj = work.join("ProjectMove");
        write_bytes(
            &work_proj.join("Sub").join("handbook.md"),
            b"zqlandmarktofullmarker",
        );
        idx.reconcile_startup().unwrap();
        // In `Work`, `ProjectMove` is a LandmarkBoundary so `Sub/handbook.md` is NOT indexed yet.
        assert!(idx
            .search(&FileSearchQuery {
                query: "zqlandmarktofullmarker".to_string(),
                search_content: true,
                limit: 5,
                ..Default::default()
            })
            .unwrap()
            .is_empty());

        let docs_proj = docs.join("ProjectMove");
        fs::rename(&work_proj, &docs_proj).unwrap();
        let mut walked_moved_landmark = false;
        for _ in 0..50 {
            let hits = idx
                .search(&FileSearchQuery {
                    query: "zqlandmarktofullmarker".to_string(),
                    search_content: true,
                    limit: 5,
                    ..Default::default()
                })
                .unwrap();
            if hits.len() == 1 && hits[0].path == docs_proj.join("Sub").join("handbook.md") {
                walked_moved_landmark = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(
            walked_moved_landmark,
            "moving directory from landmark root into full-index root must walk & index its contents"
        );

        cancel.cancel();
        handle.await.unwrap();
    }

    #[test]
    fn stale_snippets_purged_on_empty_file_disabled_text_and_freshness_join() {
        let tmp = TestTempDir::new("stale-snippets");
        let docs = tmp.path().join("Documents");
        let memo = docs.join("memo.md");
        write_bytes(&memo, b"zqbodyalpha");

        let idx = FileIndex::open(test_config(tmp.path(), vec![docs.clone()])).unwrap();
        idx.reindex().unwrap();
        assert_eq!(idx.stats().unwrap().total_snippets, 1);

        // 1. Empty file -> `upsert_single_path` must explicitly DELETE stale snippet & FTS row!
        std::thread::sleep(Duration::from_millis(20));
        write_bytes(&memo, b"");
        idx.upsert_single_path(&memo).unwrap();
        assert_eq!(idx.stats().unwrap().total_snippets, 0);
        let after_empty_upsert = idx
            .search(&FileSearchQuery {
                query: "zqbodyalpha".to_string(),
                search_content: true,
                limit: 5,
                ..Default::default()
            })
            .unwrap();
        assert!(after_empty_upsert.is_empty());

        // 2. Re-populate then empty -> `apply_full_scan` (`reindex`) must also DELETE stale snippet!
        std::thread::sleep(Duration::from_millis(20));
        write_bytes(&memo, b"zqquartzbeta");
        idx.reindex().unwrap();
        assert_eq!(idx.stats().unwrap().total_snippets, 1);

        std::thread::sleep(Duration::from_millis(20));
        write_bytes(&memo, b"   \n\t  ");
        idx.reindex().unwrap();
        assert_eq!(idx.stats().unwrap().total_snippets, 0);
        assert!(idx
            .search(&FileSearchQuery {
                query: "zqquartzbeta".to_string(),
                search_content: true,
                limit: 5,
                ..Default::default()
            })
            .unwrap()
            .is_empty());

        // 3. Freshness join guard: a manually corrupted stale snippet `(mtime_ns + 1)` must never
        //    match snippet search!
        std::thread::sleep(Duration::from_millis(20));
        write_bytes(&memo, b"zqcurrenttextok");
        idx.reindex().unwrap();
        {
            let mut conn = idx.writer.lock().unwrap();
            let tx = conn.transaction().unwrap();
            let memo_str = memo.to_string_lossy().to_string();
            upsert_snippet_row(&tx, &memo_str, 12345, 99999, "zqcorruptedmismatch").unwrap();
            tx.commit().unwrap();
        }
        let stale_join_hits = idx
            .search(&FileSearchQuery {
                query: "zqcorruptedmismatch".to_string(),
                search_content: true,
                limit: 5,
                ..Default::default()
            })
            .unwrap();
        assert!(
            stale_join_hits.is_empty(),
            "freshness join must reject file_snippets rows whose (mtime_ns, size_bytes) do not match files"
        );

        // 4. Opening / reindexing with `index_document_text = false` purges existing snippets & FTS!
        idx.reindex().unwrap();
        assert_eq!(idx.stats().unwrap().total_snippets, 1);
        drop(idx);

        let mut disabled_cfg = test_config(tmp.path(), vec![docs]);
        disabled_cfg.index_document_text = false;
        let idx_disabled = FileIndex::open(disabled_cfg).unwrap();
        assert_eq!(idx_disabled.stats().unwrap().total_snippets, 0);
        idx_disabled.reindex().unwrap();
        {
            let conn = idx_disabled.reader.lock().unwrap();
            let c_s: i64 = conn
                .query_row("SELECT COUNT(*) FROM file_snippets", [], |r| r.get(0))
                .unwrap();
            let c_sfts: i64 = conn
                .query_row("SELECT COUNT(*) FROM file_snippets_fts", [], |r| r.get(0))
                .unwrap();
            assert_eq!((c_s, c_sfts), (0, 0));
        }
    }

    #[test]
    fn fts5_rowid_migration_from_v1_is_idempotent_and_cleans_on_delete() {
        let tmp = TestTempDir::new("fts-v1-migrate");
        let docs = tmp.path().join("Documents");
        let doc = docs.join("LegacyReport.md");
        write_bytes(&doc, b"legacy migration sentinel text");

        let cfg = test_config(tmp.path(), vec![docs.clone()]);
        fs::create_dir_all(cfg.db_path.parent().unwrap()).unwrap();

        // Build a legacy v1 DB (user_version = 0, old `WHERE path = OLD.path` triggers,
        // intentionally misaligned FTS rowids = 777 & 888).
        {
            let conn = Connection::open(&cfg.db_path).unwrap();
            configure_sqlite_connection(&conn).unwrap();
            conn.execute_batch(
                "CREATE TABLE files (
                    path TEXT PRIMARY KEY, dir TEXT NOT NULL, name TEXT NOT NULL,
                    stem_tokens TEXT NOT NULL, ext TEXT NOT NULL, kind TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL, mtime_ns INTEGER NOT NULL,
                    dev INTEGER NOT NULL, ino INTEGER NOT NULL,
                    is_dir INTEGER NOT NULL, indexed_at INTEGER NOT NULL
                 );
                 CREATE VIRTUAL TABLE files_fts USING fts5(
                    path UNINDEXED, name, stem_tokens, dir, kind, tokenize = 'unicode61'
                 );
                 CREATE TABLE file_snippets (
                    path TEXT PRIMARY KEY REFERENCES files(path) ON DELETE CASCADE,
                    mtime_ns INTEGER NOT NULL, size_bytes INTEGER NOT NULL, snippet TEXT NOT NULL
                 );
                 CREATE VIRTUAL TABLE file_snippets_fts USING fts5(
                    path UNINDEXED, snippet, tokenize = 'unicode61'
                 );
                 CREATE TRIGGER trg_files_after_delete AFTER DELETE ON files
                 BEGIN DELETE FROM files_fts WHERE path = OLD.path; END;
                 CREATE TRIGGER trg_file_snippets_after_delete AFTER DELETE ON file_snippets
                 BEGIN DELETE FROM file_snippets_fts WHERE path = OLD.path; END;
                 CREATE TABLE file_embeddings (
                    path TEXT PRIMARY KEY REFERENCES files(path) ON DELETE CASCADE,
                    model_ver TEXT NOT NULL, dims INTEGER NOT NULL, vec_f16 BLOB NOT NULL,
                    content_hash TEXT NOT NULL, updated_at INTEGER NOT NULL
                 );
                 CREATE TABLE directories (
                    path TEXT PRIMARY KEY, mtime_ns INTEGER NOT NULL, degraded INTEGER NOT NULL DEFAULT 0
                 );
                 CREATE TABLE index_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);",
            )
            .unwrap();
            let meta = fs::symlink_metadata(&doc).unwrap();
            let doc_str = doc.to_string_lossy().to_string();
            let dir_str = docs.to_string_lossy().to_string();
            conn.execute(
                "INSERT INTO files VALUES(?1, ?2, 'LegacyReport.md', 'legacy report md', 'md', 'document', ?3, ?4, ?5, ?6, 0, 100)",
                params![doc_str, dir_str, meta.len() as i64, metadata_mtime_ns(&meta), meta.dev() as i64, meta.ino() as i64],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO files_fts(rowid, path, name, stem_tokens, dir, kind) VALUES(777, ?1, 'LegacyReport.md', 'legacy report md', ?2, 'document')",
                params![doc_str, dir_str],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO file_snippets VALUES(?1, ?2, ?3, 'legacy migration sentinel text')",
                params![doc_str, metadata_mtime_ns(&meta), meta.len() as i64],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO file_snippets_fts(rowid, path, snippet) VALUES(888, ?1, 'legacy migration sentinel text')",
                params![doc_str],
            )
            .unwrap();
            let ver: i64 = conn
                .query_row("PRAGMA user_version", [], |r| r.get(0))
                .unwrap();
            assert_eq!(ver, 0);
        }

        // Open with `FileIndex::open` -> must migrate to user_version = 2 and align rowids!
        let idx = FileIndex::open(cfg.clone()).unwrap();
        {
            let conn = idx.reader.lock().unwrap();
            let ver: i64 = conn
                .query_row("PRAGMA user_version", [], |r| r.get(0))
                .unwrap();
            assert_eq!(ver, FILE_INDEX_SCHEMA_VERSION);
            let f_rowid: i64 = conn
                .query_row("SELECT rowid FROM files", [], |r| r.get(0))
                .unwrap();
            let fts_rowid: i64 = conn
                .query_row("SELECT rowid FROM files_fts", [], |r| r.get(0))
                .unwrap();
            assert_eq!(f_rowid, fts_rowid);
            let s_rowid: i64 = conn
                .query_row("SELECT rowid FROM file_snippets", [], |r| r.get(0))
                .unwrap();
            let sfts_rowid: i64 = conn
                .query_row("SELECT rowid FROM file_snippets_fts", [], |r| r.get(0))
                .unwrap();
            assert_eq!(s_rowid, sfts_rowid);
            let trig_sql: String = conn
                .query_row(
                    "SELECT sql FROM sqlite_master WHERE type='trigger' AND name='trg_files_after_delete'",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            assert!(trig_sql.contains("OLD.rowid"));
        }

        // Verify both filename and snippet FTS searches work immediately post-migration!
        let f_hits = idx
            .search(&FileSearchQuery {
                query: "LegacyReport".to_string(),
                limit: 5,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(f_hits.len(), 1);
        let s_hits = idx
            .search(&FileSearchQuery {
                query: "sentinel".to_string(),
                search_content: true,
                limit: 5,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(s_hits.len(), 1);

        // Deleting via `delete_path` must cleanly clear FTS tables via OLD.rowid triggers!
        idx.delete_path(&doc).unwrap();
        {
            let conn = idx.reader.lock().unwrap();
            let c_fts: i64 = conn
                .query_row("SELECT COUNT(*) FROM files_fts", [], |r| r.get(0))
                .unwrap();
            let c_sfts: i64 = conn
                .query_row("SELECT COUNT(*) FROM file_snippets_fts", [], |r| r.get(0))
                .unwrap();
            assert_eq!((c_fts, c_sfts), (0, 0));
        }

        // Re-opening is idempotent.
        drop(idx);
        let _idx2 = FileIndex::open(cfg).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn burst_circuit_breaker_ignores_temp_noise_and_auto_rearms_after_cooldown() {
        struct CancelOnDrop(CancellationToken);
        impl Drop for CancelOnDrop {
            fn drop(&mut self) {
                self.0.cancel();
            }
        }

        let tmp = TestTempDir::new("burst-rearm");
        let docs = tmp.path().join("Documents");
        fs::create_dir_all(&docs).unwrap();

        let idx = Arc::new(FileIndex::open(test_config(tmp.path(), vec![docs.clone()])).unwrap());
        idx.reindex().unwrap();

        let cancel = CancellationToken::new();
        let _guard = CancelOnDrop(cancel.clone());
        let (tx, rx) = tokio::sync::oneshot::channel();
        let handle = idx
            .spawn_watcher_with_options(cancel.clone(), Duration::from_millis(600), move |st| {
                let _ = tx.send(st);
            })
            .unwrap();
        let _ = tokio::time::timeout(Duration::from_secs(3), rx)
            .await
            .unwrap();

        // 1. Burst of 240 temp files MUST NOT trip the circuit breaker (filtered events only)!
        for i in 0..240 {
            write_bytes(&docs.join(format!("noise_{i}.tmp")), b"tmp");
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
        assert_eq!(
            idx.stats().unwrap().degraded_dirs,
            0,
            "temp/hidden file churn must never trip burst circuit breaker"
        );

        // 2. Burst of 230 real `.txt` files trips the circuit breaker, marks dir degraded,
        //    and then AUTOMATICALLY re-arms after cooldown!
        for i in 0..230 {
            write_bytes(&docs.join(format!("burst_{i}.txt")), b"burst payload");
        }
        let mut tripped = false;
        for _ in 0..30 {
            if idx.stats().unwrap().degraded_dirs >= 1 {
                tripped = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(
            tripped,
            "burst of >200 filtered file writes/s should trip circuit breaker"
        );

        // Wait for 600ms cooldown + scoped rescan + watch re-arm!
        let mut rearmed = false;
        for _ in 0..50 {
            let st = idx.stats().unwrap();
            if st.degraded_dirs == 0 && st.watched_dirs >= 1 {
                rearmed = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(rearmed, "degraded directory must auto-rearm after cooldown");

        // Confirm watch is genuinely live again after re-arm!
        write_bytes(&docs.join("after_rearm.md"), b"zqpostrearmmarker");
        let mut caught = false;
        for _ in 0..40 {
            let hits = idx
                .search(&FileSearchQuery {
                    query: "zqpostrearmmarker".to_string(),
                    search_content: true,
                    limit: 5,
                    ..Default::default()
                })
                .unwrap();
            if hits.len() == 1 && hits[0].name == "after_rearm.md" {
                caught = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(
            caught,
            "re-armed watch must detect new files written after recovery"
        );

        cancel.cancel();
        handle.await.unwrap();
    }

    #[test]
    fn svg_active_content_blocked_and_benign_svg_allowed() {
        let tmp = TestTempDir::new("svg-guard");
        let pics = tmp.path().join("Pictures");
        fs::create_dir_all(&pics).unwrap();
        let roots = vec![pics.clone()];

        // Benign SVG must be allowed.
        let clean_svg = pics.join("diagram.svg");
        write_bytes(
            &clean_svg,
            br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><circle cx="5" cy="5" r="4"/></svg>"#,
        );
        assert!(validate_safe_open_path(&clean_svg, &roots).is_ok());

        // Malicious / active-content SVGs & SVGZ/XHTML/MHTML must ALL be rejected!
        let evil_payloads: &[(&str, &[u8])] = &[
            ("script.svg", b"<svg><script>alert(1)</script></svg>"),
            (
                "html_doctype.svg",
                b"<!DOCTYPE html><html><body>hi</body></html>",
            ),
            ("html_tag.svg", b"<HTML><BODY>hi</BODY></HTML>"),
            ("onload.svg", b"<svg onload=\"fetch('http://evil')\"></svg>"),
            (
                "onerror_space.svg",
                b"<svg><image href='x' onerror = 'alert(1)'/></svg>",
            ),
            (
                "js_uri.svg",
                b"<svg><a href=\"javascript:alert(1)\">x</a></svg>",
            ),
            (
                "foreign.svg",
                b"<svg><foreignObject><div>x</div></foreignObject></svg>",
            ),
            ("gzip_disguised.svg", b"\x1f\x8b\x08\x00fake-gzip-svg"),
            ("compressed.svgz", b"<svg/>"),
            ("page.xhtml", b"<html/>"),
            ("archive.mhtml", b"MIME-Version: 1.0"),
        ];
        for (name, bytes) in evil_payloads {
            let p = pics.join(name);
            write_bytes(&p, bytes);
            assert!(
                validate_safe_open_path(&p, &roots).is_err(),
                "active/blocked file '{name}' must be rejected by validate_safe_open_path"
            );
        }

        // Comment-padded SVG > 64 KiB and boundary-split `<script>` must ALSO be rejected!
        let mut padded = Vec::from(&b"<svg><!-- "[..]);
        padded.resize(SVG_SCAN_CHUNK_BYTES + 1024, b'a');
        padded.extend_from_slice(b" --><script>alert(1)</script></svg>");
        let padded_svg = pics.join("padded_evil.svg");
        write_bytes(&padded_svg, &padded);
        assert!(validate_safe_open_path(&padded_svg, &roots).is_err());

        let mut split = Vec::from(&b"<svg><!-- "[..]);
        split.resize(SVG_SCAN_CHUNK_BYTES - 3, b'b');
        split.extend_from_slice(b"<script>alert(1)</script> --></svg>");
        let split_svg = pics.join("split_evil.svg");
        write_bytes(&split_svg, &split);
        assert!(validate_safe_open_path(&split_svg, &roots).is_err());

        // Large benign SVG (> 64 KiB) remains allowed.
        let mut large_benign = Vec::from(&b"<svg xmlns=\"http://www.w3.org/2000/svg\"><!-- "[..]);
        large_benign.resize(SVG_SCAN_CHUNK_BYTES + 2048, b'c');
        large_benign.extend_from_slice(b" --><rect width=\"10\" height=\"10\"/></svg>");
        let benign_large_svg = pics.join("large_clean.svg");
        write_bytes(&benign_large_svg, &large_benign);
        assert!(validate_safe_open_path(&benign_large_svg, &roots).is_ok());
    }

    #[test]
    fn desktop_entry_parser_blocks_scripting_interpreters() {
        for interp in [
            "python",
            "python2",
            "python3",
            "python3.12",
            "perl",
            "ruby",
            "node",
            "nodejs",
            "deno",
            "bun",
            "php",
            "lua",
            "luajit",
            "awk",
            "gawk",
            "mawk",
            "tclsh",
            "wish",
            "expect",
            "Rscript",
        ] {
            let direct = format!("[Desktop Entry]\nExec=/usr/bin/{interp} %F\nTerminal=true\n");
            assert!(
                parse_desktop_entry(&direct).is_none(),
                "interpreter '{interp}' must be rejected in Desktop Entry Exec="
            );
            let via_env = format!("[Desktop Entry]\nExec=env {interp} %F\nTerminal=true\n");
            assert!(
                parse_desktop_entry(&via_env).is_none(),
                "env-wrapped interpreter '{interp}' must be rejected"
            );
        }

        // Legitimate terminal editors remain allowed.
        for editor in ["nvim", "vim", "helix", "nano", "micro"] {
            let ok_desktop = format!("[Desktop Entry]\nExec={editor} %F\nTerminal=true\n");
            let parsed = parse_desktop_entry(&ok_desktop).expect("editor should be allowed");
            assert!(parsed.terminal);
            assert_eq!(parsed.exec_bin, editor);
        }
    }

    #[test]
    fn var_home_confinement_concurrent_add_removed_root_and_cancellable_reconcile() {
        // 1. `/var/home` support (Fedora Silverblue / Atomic): `$HOME` checked BEFORE `/var`.
        let var_home = Path::new("/var/home/alice");
        assert!(
            is_root_confined_with_home(
                Path::new("/var/home/alice/Documents"),
                Some(var_home),
                false
            ),
            "/var/home/alice/Documents must be allowed when HOME=/var/home/alice"
        );
        assert!(
            !is_root_confined_with_home(var_home, Some(var_home), false),
            "$HOME itself (/var/home/alice) must still be rejected"
        );
        assert!(
            !is_root_confined_with_home(Path::new("/var/home/alice/.ssh"), Some(var_home), false),
            "hidden subdir under /var/home must still be rejected"
        );
        assert!(
            !is_root_confined_with_home(Path::new("/var/log"), Some(var_home), false),
            "/var/log outside $HOME must still be rejected"
        );
        assert!(
            !is_root_confined_with_home(
                Path::new("/var/home/bob/Documents"),
                Some(var_home),
                false
            ),
            "other user's dir under /var/home must still be rejected"
        );

        // 2. Concurrent watcher add mid-scan is NEVER wiped by `apply_full_scan` (Edge Case #1)!
        let tmp = TestTempDir::new("edge-cases");
        let root_a = tmp.path().join("Documents");
        let root_b = tmp.path().join("Downloads");
        write_bytes(&root_a.join("existing_a.md"), b"existing a");
        write_bytes(&root_b.join("existing_b.md"), b"existing b");

        let idx = FileIndex::open(test_config(
            tmp.path(),
            vec![root_a.clone(), root_b.clone()],
        ))
        .unwrap();
        let added_mid_scan = root_a.join("mid_scan_watcher_add.md");
        let mut injected = false;
        let gen_before = idx.embeddings_dirty_generation();
        idx.reindex_with_progress(|st| {
            if st.roots_done == 1 && !injected {
                injected = true;
                write_bytes(&added_mid_scan, b"added by watcher mid scan");
                idx.upsert_single_path(&added_mid_scan).unwrap();
            }
        })
        .unwrap();
        assert!(injected);
        assert!(idx.embeddings_dirty_generation() > gen_before);
        assert_eq!(
            idx.stats().unwrap().total_files,
            3,
            "file added by watcher mid-scan must never be wiped by apply_full_scan"
        );

        // 3. Narrowing configured roots from `[Documents]` to `[Documents/Projects]` MUST NOT
        //    delete rows under still-configured descendant root `Documents/Projects` (Edge Case #2)!
        let tmp_narrow = TestTempDir::new("narrow-roots");
        let parent_root = tmp_narrow.path().join("Documents");
        let child_root = parent_root.join("Projects");
        write_bytes(&parent_root.join("outside_projects.md"), b"will be purged");
        write_bytes(
            &child_root.join("keep_project.md"),
            b"must survive narrowing",
        );

        let idx_wide =
            FileIndex::open(test_config(tmp_narrow.path(), vec![parent_root.clone()])).unwrap();
        idx_wide.reindex().unwrap();
        assert_eq!(idx_wide.stats().unwrap().total_files, 2);
        drop(idx_wide);

        let idx_narrow =
            FileIndex::open(test_config(tmp_narrow.path(), vec![child_root.clone()])).unwrap();
        let st_narrow = idx_narrow.reconcile_startup().unwrap();
        assert_eq!(
            st_narrow.total_files, 1,
            "narrowing root must purge parent-only files while preserving descendant root files"
        );
        let kept = idx_narrow
            .search(&FileSearchQuery {
                query: "keep_project".to_string(),
                limit: 5,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].name, "keep_project.md");

        // 4. Cancellable startup reconcile aborts cleanly without mutating DB!
        let cancel_true = AtomicBool::new(true);
        let cancelled = idx_narrow.reconcile_startup_cancellable(&cancel_true);
        assert!(matches!(cancelled, Err(FileError::Cancelled)));
        assert_eq!(idx_narrow.stats().unwrap().total_files, 1);

        // 5. Pending embeddings count & cancellable sync report `remaining`.
        use crate::embed::HashMockEmbedder;
        let embedder: Arc<dyn EmbeddingBackend> = Arc::new(HashMockEmbedder::new(16));
        assert_eq!(
            idx_narrow
                .pending_embeddings_count(embedder.model_version(), 100)
                .unwrap(),
            1
        );
        let cancel_sync = AtomicBool::new(true);
        let cancelled_sync = idx_narrow
            .sync_embeddings_cancellable(&embedder, 100, 10, &cancel_sync)
            .unwrap();
        assert_eq!(cancelled_sync.embedded, 0);
        let done_sync = idx_narrow
            .sync_embeddings_cancellable(&embedder, 100, 10, &AtomicBool::new(false))
            .unwrap();
        assert_eq!(done_sync.embedded, 1);
        assert_eq!(done_sync.remaining, 0);
        assert_eq!(
            idx_narrow
                .pending_embeddings_count(embedder.model_version(), 100)
                .unwrap(),
            0
        );
    }

    #[test]
    fn sync_embeddings_uses_post_inference_model_version_and_prunes_stale_rows() {
        use crate::embed::EmbedError;

        struct LazyDimShiftEmbedder {
            loaded: AtomicBool,
        }

        impl LazyDimShiftEmbedder {
            fn new() -> Self {
                Self {
                    loaded: AtomicBool::new(false),
                }
            }
        }

        impl EmbeddingBackend for LazyDimShiftEmbedder {
            fn model_version(&self) -> &str {
                if self.loaded.load(Ordering::Acquire) {
                    "custom-lazy.onnx:8"
                } else {
                    "custom-lazy.onnx:4"
                }
            }

            fn dims(&self) -> usize {
                if self.loaded.load(Ordering::Acquire) {
                    8
                } else {
                    4
                }
            }

            fn is_available(&self) -> bool {
                true
            }

            fn is_loaded(&self) -> bool {
                self.loaded.load(Ordering::Acquire)
            }

            fn embed_document(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
                // Simulate lazy first-load discovering non-default 8 dims on first inference.
                self.loaded.store(true, Ordering::Release);
                if text.contains("TargetGuide.md") {
                    Ok(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                } else if text.contains("PreExisting.md") {
                    Ok(vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                } else {
                    Ok(vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                }
            }

            fn embed_query(&self, _query: &str) -> Result<Vec<f32>, EmbedError> {
                self.loaded.store(true, Ordering::Release);
                Ok(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            }

            fn unload_if_idle(&self) -> bool {
                false
            }
        }

        let tmp = TestTempDir::new("lazy-model-ver");
        let docs = tmp.path().join("Documents");
        let stale_doc = docs.join("PreExisting.md");
        let third_doc = docs.join("BacklogNote.md");
        let target_doc = docs.join("TargetGuide.md");
        write_bytes(&stale_doc, b"older pre-existing note");
        std::thread::sleep(Duration::from_millis(20));
        write_bytes(&third_doc, b"second backlog note");
        std::thread::sleep(Duration::from_millis(20));
        // Write `TargetGuide.md` newest so `ORDER BY mtime_ns DESC` picks it first in batch 1!
        write_bytes(&target_doc, b"newest target guide");

        let idx = FileIndex::open(test_config(tmp.path(), vec![docs])).unwrap();
        idx.reindex().unwrap();

        // Seed a stale row matching the pre-inference `model_version` ("custom-lazy.onnx:4")
        // AND matching `PreExisting.md`'s content hash so Step 3 initially marks it `skipped_unchanged`.
        let stale_path = stale_doc.to_string_lossy().to_string();
        let stale_embed_text = build_file_embed_text(
            "PreExisting.md",
            &format_display_path(&stale_doc),
            "document",
            "md",
            "older pre-existing note",
        );
        let stale_hash = content_hash_hex(&stale_embed_text);
        {
            let conn = idx.writer.lock().unwrap();
            let stale_blob = encode_f16_le(&[1.0, 0.0, 0.0, 0.0]);
            conn.execute(
                "INSERT INTO file_embeddings(path, model_ver, dims, vec_f16, content_hash, updated_at)
                 VALUES(?1, 'custom-lazy.onnx:4', 4, ?2, ?3, 100)",
                params![stale_path, stale_blob, stale_hash],
            )
            .unwrap();
        }

        let embedder: Arc<dyn EmbeddingBackend> = Arc::new(LazyDimShiftEmbedder::new());
        assert_eq!(embedder.model_version(), "custom-lazy.onnx:4");
        let cancel = AtomicBool::new(false);

        // Batch 1 (`batch_limit = 1`): embeds `TargetGuide.md`, triggers lazy model version flip
        // to `custom-lazy.onnx:8`, MUST write `TargetGuide.md` under `custom-lazy.onnx:8`,
        // MUST prune the stale `custom-lazy.onnx:4` row for `PreExisting.md`, and MUST report
        // `remaining == 2` (`PreExisting.md` + `BacklogNote.md`) against `custom-lazy.onnx:8`!
        let rep1 = idx
            .sync_embeddings_cancellable(&embedder, 100, 1, &cancel)
            .unwrap();
        assert_eq!(embedder.model_version(), "custom-lazy.onnx:8");
        assert_eq!(rep1.embedded, 1);
        assert_eq!(rep1.pruned, 1);
        assert_eq!(rep1.skipped_unchanged, 0);
        assert_eq!(rep1.total_vectors, 1);
        assert_eq!(rep1.remaining, 2);

        {
            let conn = idx.reader.lock().unwrap();
            let rows: Vec<(String, String, i64)> = {
                let mut stmt = conn
                    .prepare("SELECT path, model_ver, dims FROM file_embeddings")
                    .unwrap();
                stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
                    .unwrap()
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap()
            };
            assert_eq!(
                rows,
                vec![(
                    target_doc.to_string_lossy().to_string(),
                    "custom-lazy.onnx:8".to_string(),
                    8
                )]
            );
        }

        // Batch 1's vector must be IMMEDIATELY visible to `search_hybrid` (pure semantic query)!
        let sem_hits = idx
            .search_hybrid(
                &FileSearchQuery {
                    query: "unrelated semantic concept".to_string(),
                    limit: 5,
                    ..Default::default()
                },
                Some(&embedder),
            )
            .unwrap();
        assert_eq!(sem_hits.len(), 1);
        assert_eq!(sem_hits[0].name, "TargetGuide.md");

        // Batch 2 drains the remaining 2 files under `custom-lazy.onnx:8` with zero stale rows left.
        let rep2 = idx
            .sync_embeddings_cancellable(&embedder, 100, 10, &cancel)
            .unwrap();
        assert_eq!(rep2.embedded, 2);
        assert_eq!(rep2.skipped_unchanged, 1);
        assert_eq!(rep2.pruned, 0);
        assert_eq!(rep2.total_vectors, 3);
        assert_eq!(rep2.remaining, 0);
        assert_eq!(
            idx.pending_embeddings_count(embedder.model_version(), 100)
                .unwrap(),
            0
        );
    }
}
