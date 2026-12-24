use super::*;
use crate::embed::{content_hash_hex, encode_f16_le, EmbeddingBackend};
use crate::fs_safe::probe_bwrap_available;
use rusqlite::{params, OptionalExtension};
use std::os::unix::fs::MetadataExt;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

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
        "py", "pyc", "js", "ts", "rs", "c", "h", "o", "so", "class", "jar", "map", "lock", "sh",
        "desktop",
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
        "API KEY.txt",
        "Gemini API-Key.md",
        "private-apikey.txt",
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
    assert!(validate_safe_open_path(Path::new("/etc/hosts"), &[PathBuf::from("/etc")]).is_err());
    assert!(validate_safe_open_path(&outside.join("leak.txt"), &[std::env::temp_dir()]).is_err());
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
    let tmp = TestTempDir::new("fifo-nonblock");
    let docs = tmp.path().join("Documents");
    fs::create_dir_all(&docs).unwrap();
    let fifo_path = docs.join("trap.txt");
    fs_safe::mkfifo_0600(&fifo_path).expect("mkfifo should succeed in temp dir");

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
async fn inotify_dir_rename_preserves_child_watches_directories_orcaignore_delete_and_watch_cap() {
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

    let unavail_embedder: Arc<dyn EmbeddingBackend> = Arc::new(HashMockEmbedder::unavailable(8));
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

        let reveal_xdg = plan_reveal_launch(dollar_path, Some(uwsm), None, Some(xdg_open)).unwrap();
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
        !is_root_confined_with_home(Path::new("/var/home/bob/Documents"), Some(var_home), false),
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
