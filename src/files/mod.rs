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

mod index;
mod preview;
mod search;
mod watcher;

#[cfg(test)]
mod tests;

use std::collections::HashSet;
use std::ffi::OsStr;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::ErrorKind;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use chrono::{DateTime, Local, Utc};
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::fs_safe;

/// Expands a leading `~` or `~/...` against `$HOME`.
pub use crate::fs_safe::expand_tilde_path;

pub use index::{
    classify_extension, extract_pdf_snippet_bwrap, is_hidden_or_sensitive_name,
    is_network_or_fuse_mount, is_sensitive_filename, is_temp_artifact_name,
};
pub use preview::{
    find_and_parse_desktop_entry, open_file, parse_desktop_entry, read_file_preview, reveal_file,
    validate_safe_open_path, DesktopEntryInfo,
};
pub use search::build_file_embed_text;

use index::{
    configure_sqlite_connection, is_root_confined_inner, migrate_file_index_schema,
    query_aggregate_snapshot, root_has_symlink_or_parent_traversal, set_db_permissions_0600,
    FILE_INDEX_SCHEMA,
};

#[cfg(test)]
use index::{
    build_bwrap_pdftotext_args, extract_plaintext_snippet, is_root_confined_with_home,
    metadata_mtime_ns, open_file_nofollow, resolve_pdftotext_bin, upsert_snippet_row,
    FILE_INDEX_SCHEMA_VERSION,
};
#[cfg(test)]
use preview::{path_contains_dollar, plan_open_launch, plan_reveal_launch, SVG_SCAN_CHUNK_BYTES};
#[cfg(test)]
use search::MAX_FILE_EMBED_TEXT_CHARS;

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

/// Strictly allowlisted text extensions for inline preview ([`read_file_preview`]).
pub(super) const PREVIEWABLE_TEXT_EXTS: &[&str] = &[
    "txt", "md", "markdown", "csv", "toml", "yaml", "yml", "json", "log", "ini", "conf",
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

pub(super) fn home_dir_fallback() -> PathBuf {
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"))
}

pub(super) fn canonical_home_dir() -> Option<PathBuf> {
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

pub(super) fn normalize_ext(ext: &str) -> String {
    ext.trim().trim_start_matches('.').to_ascii_lowercase()
}

pub(super) fn path_ext_lowercase(path: &Path) -> String {
    path.extension()
        .and_then(OsStr::to_str)
        .map(normalize_ext)
        .unwrap_or_default()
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

pub(super) fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        s.chars().take(max_chars).collect()
    }
}

pub(super) fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

pub(super) fn kill_process_group(pgid: i32) {
    fs_safe::kill_process_group_sigkill(pgid);
}

#[derive(Debug, Clone, Default)]
pub(super) struct AggregateSnapshot {
    pub(super) total_files: usize,
    pub(super) total_folders: usize,
    pub(super) total_snippets: usize,
    pub(super) embedded_files: usize,
    pub(super) degraded_dirs: usize,
    pub(super) db_size_bytes: u64,
    pub(super) last_scan_unix: Option<i64>,
    pub(super) per_root_counts: Vec<(String, usize)>,
}

#[derive(Debug, Clone)]
pub(super) struct ScanProgressState {
    pub(super) state: &'static str,
    pub(super) roots_total: usize,
    pub(super) roots_done: usize,
    pub(super) cached: AggregateSnapshot,
    pub(super) cached_generation: u64,
}

impl ScanProgressState {
    pub(super) fn to_status(&self, watched_dirs: usize) -> FileIndexStatus {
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

pub(super) struct ScanStateGuard<'a> {
    progress: &'a Arc<Mutex<ScanProgressState>>,
    completed: bool,
}

impl<'a> ScanStateGuard<'a> {
    pub(super) fn begin(progress: &'a Arc<Mutex<ScanProgressState>>, roots_total: usize) -> Self {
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

    pub(super) fn finish_ready(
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

/// High-signal local file discovery, indexing, watching, and search engine.
pub struct FileIndex {
    pub(super) config: FileIndexConfig,
    pub(super) allowed_roots: Vec<PathBuf>,
    pub(super) allow_temp_roots: bool,
    pub(super) writer: Mutex<Connection>,
    pub(super) reader: Mutex<Connection>,
    pub(super) scan_lock: Mutex<()>,
    pub(super) progress: Arc<Mutex<ScanProgressState>>,
    pub(super) db_generation: AtomicU64,
    pub(super) watch_reseed_gen: AtomicU64,
    pub(super) files_dirty_gen: AtomicU64,
    pub(super) watched_dirs: AtomicUsize,
    pub(super) non_utf8_skipped: AtomicU64,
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
        // A file indexed on a previous run may now hold a provider key.
        // Drop cached rows and their dependent snippets/embeddings before
        // serving any queries, even if background reconciliation is off.
        for path in crate::proc::protected_files() {
            writer.execute(
                "DELETE FROM files WHERE path = ?1",
                [path.to_string_lossy().as_ref()],
            )?;
        }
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

    pub(super) fn snapshot_progress_status(&self) -> FileIndexStatus {
        let watched_dirs = self.watched_dirs.load(Ordering::Relaxed);
        let p = self
            .progress
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        p.to_status(watched_dirs)
    }

    pub(super) fn bump_root_done_snapshot(&self) -> FileIndexStatus {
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
}
