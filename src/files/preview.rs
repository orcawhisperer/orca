//! Terminal-aware safe native open, reveal, and bounded inline text preview.
//!
//! Security invariants:
//! - Rejects symlinks (`O_NOFOLLOW`), hidden/sensitive path components, `$HOME` root / system dirs,
//!   executables, scripts, `.desktop` launchers, active `.svg`, Unix `+x` bits, and ELF/`#!` headers.
//! - Uses argv-only spawning (zero `sh -c`) and bypasses `uwsm-app` for paths containing `$`.

use std::ffi::OsStr;
use std::fs;
use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use crate::fs_safe::{expand_tilde_path, find_in_path, is_executable_file};

use super::index::{
    classify_extension, is_hidden_or_sensitive_name, is_root_confined_inner, open_file_nofollow,
    read_bounded, root_has_symlink_or_parent_traversal,
};
use super::{
    format_display_path, home_dir_fallback, kill_process_group, path_ext_lowercase,
    sanitize_text_output, FileError, FileIndex, FileKind, FileOpenOutcome, FilePreview,
    DEFAULT_MAX_TEXT_PREVIEW_CHARS, MAX_PREVIEW_LINES,
};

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

const MAX_SVG_OPEN_SCAN_BYTES: u64 = 8 * 1024 * 1024;
pub(super) const SVG_SCAN_CHUNK_BYTES: usize = 64 * 1024;
const SVG_SCAN_OVERLAP_BYTES: usize = 64;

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

    if crate::proc::is_provider_file(&canon_path) {
        return Err(FileError::PathRejected(
            "provider credential file is private".into(),
        ));
    }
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
        is_executable_file(&p).then_some(p)
    })
}

pub(super) fn path_contains_dollar(path: &Path) -> bool {
    path.as_os_str().as_bytes().contains(&b'$')
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct LaunchPlan {
    pub(super) program: PathBuf,
    pub(super) args: Vec<std::ffi::OsString>,
    pub(super) launcher: String,
    pub(super) mode: String,
}

pub(super) fn plan_open_launch(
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

pub(super) fn plan_reveal_launch(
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
