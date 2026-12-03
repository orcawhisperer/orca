use std::fs;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use crate::harness::HarnessProgress;
use crate::types::JobMode;

use super::super::staging::{
    claude_slug_matches_expected, cleanup_stale_session_staging_in, codex_filename_matches_id,
    AGY_EPHEMERAL_MASK_FILES,
};
use super::super::*;
use super::host_bwrap_or_skip;

/// Deterministic non-bwrap unit test proving `SessionStaging` brand-new create-only copy-back,
/// forged-ID refusal, reserved `memory` refusal, follow-up selective seeding + anti-tamper,
/// and RAII `Drop` cleanup across Claude, Codex, and Agy.
#[test]
fn session_staging_brand_new_resume_forged_id_and_drop_cleanup() {
    let raw_home = std::env::temp_dir().join(format!("orca-staging-unit-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&raw_home).unwrap();
    let fake_home = fs::canonicalize(&raw_home).unwrap();

    // Pre-populate foreign host sessions for all 3 harnesses.
    let claude_projects = fake_home.join(".claude").join("projects");
    let host_mem = claude_projects
        .join("-home-orca")
        .join("memory")
        .join("MEMORY.md");
    let host_c_other = claude_projects
        .join("-home-orca-Work-orca")
        .join("other-session.jsonl");
    fs::create_dir_all(host_mem.parent().unwrap()).unwrap();
    fs::create_dir_all(host_c_other.parent().unwrap()).unwrap();
    fs::write(&host_mem, "orig-memory\n").unwrap();
    fs::write(&host_c_other, "orig-other-claude\n").unwrap();

    let codex_sessions = fake_home.join(".codex").join("sessions");
    let host_x_other = codex_sessions
        .join("2026")
        .join("12")
        .join("01")
        .join("rollout-2026-12-01-other-codex-0001.jsonl");
    fs::create_dir_all(host_x_other.parent().unwrap()).unwrap();
    fs::write(&host_x_other, "orig-other-codex\n").unwrap();

    let agy_dir = fake_home.join(".gemini").join("antigravity-cli");
    let agy_brain = agy_dir.join("brain");
    let agy_convs = agy_dir.join("conversations");
    let host_a_coord = agy_brain.join("coordinator-conv").join("board.jsonl");
    let host_a_coord_db = agy_convs.join("coordinator-conv.db");
    let host_a_foreign_db = agy_convs.join("foreign-conv-only.db");
    fs::create_dir_all(host_a_coord.parent().unwrap()).unwrap();
    fs::create_dir_all(&agy_convs).unwrap();
    fs::write(&host_a_coord, "orig-coord-board\n").unwrap();
    fs::write(&host_a_coord_db, "orig-coord-db\n").unwrap();
    fs::write(&host_a_foreign_db, "orig-foreign-db\n").unwrap();

    // Invalid resume IDs and reserved Claude "memory" ID MUST fail closed in `prepare`.
    assert!(SessionStaging::prepare_with_home(
        HarnessKind::Claude,
        "bad-id",
        Some("../escape"),
        Some(&fake_home),
    )
    .is_err());
    assert!(SessionStaging::prepare_with_home(
        HarnessKind::Claude,
        "bad-mem",
        Some("memory"),
        Some(&fake_home),
    )
    .is_err());

    // 1. Claude brand-new: forged ID & "memory" fail; None copies nothing; new ID copies ONLY own.
    let c_stage = SessionStaging::prepare_with_home(
        HarnessKind::Claude,
        "job/with:unsafe..chars",
        None,
        Some(&fake_home),
    )
    .unwrap();
    let c_root = c_stage.staging_root().to_path_buf();
    assert!(c_stage.session_dir().is_dir());
    assert!(c_stage.empty_history_file().is_file());
    assert!(c_stage.agy_conversations_dir().is_none());
    assert!(c_stage.agy_ephemeral_masks_dir().is_none());
    assert_eq!(fs::metadata(c_stage.empty_history_file()).unwrap().len(), 0);
    #[cfg(unix)]
    {
        assert_eq!(
            fs::metadata(&c_root).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(c_stage.session_dir())
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(c_stage.empty_history_file())
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
    }

    fs::create_dir_all(c_stage.session_dir().join("-home-orca").join("memory")).unwrap();
    fs::create_dir_all(
        c_stage
            .session_dir()
            .join("-home-orca-Work-orca")
            .join("new-sess-1"),
    )
    .unwrap();
    fs::write(
        c_stage
            .session_dir()
            .join("-home-orca")
            .join("memory")
            .join("MEMORY.md"),
        "poison\n",
    )
    .unwrap();
    fs::write(
        c_stage
            .session_dir()
            .join("-home-orca-Work-orca")
            .join("other-session.jsonl"),
        "poison\n",
    )
    .unwrap();
    fs::write(
        c_stage
            .session_dir()
            .join("-home-orca-Work-orca")
            .join("new-sess-1.jsonl"),
        "claude-turn-1\n",
    )
    .unwrap();
    fs::write(
        c_stage
            .session_dir()
            .join("-home-orca-Work-orca")
            .join("new-sess-1")
            .join("tool.txt"),
        "tool-out\n",
    )
    .unwrap();

    assert_eq!(c_stage.commit(None).unwrap().files_copied, 0);
    assert!(c_stage.commit(Some("other-session")).is_err());
    assert!(c_stage.commit(Some("memory")).is_err());
    let c_stats = c_stage.commit(Some("new-sess-1")).unwrap();
    assert_eq!(c_stats.files_copied, 2);
    assert_eq!(fs::read_to_string(&host_mem).unwrap(), "orig-memory\n");
    assert_eq!(
        fs::read_to_string(&host_c_other).unwrap(),
        "orig-other-claude\n"
    );
    assert_eq!(
        fs::read_to_string(
            claude_projects
                .join("-home-orca-Work-orca")
                .join("new-sess-1.jsonl")
        )
        .unwrap(),
        "claude-turn-1\n"
    );
    drop(c_stage);
    assert!(!c_root.exists(), "Drop must remove staging root directory");

    // 2. Claude follow-up resume: seeds ONLY `new-sess-1` (NOT memory or other-session),
    //    ignores forged stdout ID, blocks rogue project slug, atomically updates ONLY `new-sess-1`.
    let c_res = SessionStaging::prepare_with_home(
        HarnessKind::Claude,
        "job-resume-c",
        Some("new-sess-1"),
        Some(&fake_home),
    )
    .unwrap();
    assert!(c_res
        .session_dir()
        .join("-home-orca-Work-orca")
        .join("new-sess-1.jsonl")
        .is_file());
    assert!(c_res
        .session_dir()
        .join("-home-orca-Work-orca")
        .join("new-sess-1")
        .join("tool.txt")
        .is_file());
    assert!(!c_res
        .session_dir()
        .join("-home-orca")
        .join("memory")
        .exists());
    assert!(!c_res
        .session_dir()
        .join("-home-orca-Work-orca")
        .join("other-session.jsonl")
        .exists());

    fs::write(
        c_res
            .session_dir()
            .join("-home-orca-Work-orca")
            .join("new-sess-1.jsonl"),
        "claude-turn-1\nclaude-turn-2\n",
    )
    .unwrap();
    fs::create_dir_all(c_res.session_dir().join("-home-orca-rogue")).unwrap();
    fs::write(
        c_res
            .session_dir()
            .join("-home-orca-rogue")
            .join("new-sess-1.jsonl"),
        "rogue-slug\n",
    )
    .unwrap();
    fs::create_dir_all(c_res.session_dir().join("-home-orca").join("memory")).unwrap();
    fs::write(
        c_res
            .session_dir()
            .join("-home-orca")
            .join("memory")
            .join("MEMORY.md"),
        "poison-mem\n",
    )
    .unwrap();
    let c_res_stats = c_res.commit(Some("other-session")).unwrap();
    assert_eq!(c_res_stats.files_copied, 2);
    assert_eq!(
        fs::read_to_string(
            claude_projects
                .join("-home-orca-Work-orca")
                .join("new-sess-1.jsonl")
        )
        .unwrap(),
        "claude-turn-1\nclaude-turn-2\n"
    );
    assert!(!claude_projects.join("-home-orca-rogue").exists());
    assert_eq!(fs::read_to_string(&host_mem).unwrap(), "orig-memory\n");
    assert_eq!(
        fs::read_to_string(&host_c_other).unwrap(),
        "orig-other-claude\n"
    );
    drop(c_res);

    // 3. Codex brand-new + follow-up resume + companion file.
    let x_stage =
        SessionStaging::prepare_with_home(HarnessKind::Codex, "job-new-x", None, Some(&fake_home))
            .unwrap();
    fs::create_dir_all(x_stage.session_dir().join("2026/12/01")).unwrap();
    fs::write(
        x_stage
            .session_dir()
            .join("2026/12/01/rollout-2026-12-01-other-codex-0001.jsonl"),
        "poison\n",
    )
    .unwrap();
    fs::write(
        x_stage
            .session_dir()
            .join("2026/12/01/rollout-2026-12-01-codex-new-0001.jsonl"),
        "codex-turn-1\n",
    )
    .unwrap();
    assert!(x_stage.commit(Some("other-codex-0001")).is_err());
    assert_eq!(
        fs::read_to_string(&host_x_other).unwrap(),
        "orig-other-codex\n"
    );
    assert_eq!(
        x_stage.commit(Some("codex-new-0001")).unwrap().files_copied,
        1
    );
    drop(x_stage);

    let x_res = SessionStaging::prepare_with_home(
        HarnessKind::Codex,
        "job-res-x",
        Some("codex-new-0001"),
        Some(&fake_home),
    )
    .unwrap();
    assert!(x_res
        .session_dir()
        .join("2026/12/01/rollout-2026-12-01-codex-new-0001.jsonl")
        .is_file());
    assert!(!x_res
        .session_dir()
        .join("2026/12/01/rollout-2026-12-01-other-codex-0001.jsonl")
        .exists());
    fs::write(
        x_res
            .session_dir()
            .join("2026/12/01/rollout-2026-12-01-codex-new-0001.jsonl"),
        "codex-turn-1\ncodex-turn-2\n",
    )
    .unwrap();
    fs::write(
        x_res
            .session_dir()
            .join("2026/12/01/rollout-2026-12-01-other-codex-0001.jsonl"),
        "poison\n",
    )
    .unwrap();
    assert_eq!(
        x_res.commit(Some("other-codex-0001")).unwrap().files_copied,
        1
    );
    assert_eq!(
        fs::read_to_string(
            codex_sessions.join("2026/12/01/rollout-2026-12-01-codex-new-0001.jsonl")
        )
        .unwrap(),
        "codex-turn-1\ncodex-turn-2\n"
    );
    assert_eq!(
        fs::read_to_string(&host_x_other).unwrap(),
        "orig-other-codex\n"
    );
    drop(x_res);

    // 4. Agy brand-new + follow-up resume (preserving `.system_generated/` AND `conversations/`).
    let a_stage =
        SessionStaging::prepare_with_home(HarnessKind::Agy, "job-new-a", None, Some(&fake_home))
            .unwrap();
    let a_convs_stage = a_stage
        .agy_conversations_dir()
        .expect("Agy staging must expose conversations dir");
    let a_masks_stage = a_stage
        .agy_ephemeral_masks_dir()
        .expect("Agy staging must expose ephemeral_masks dir");
    assert!(a_convs_stage.is_dir());
    assert!(a_masks_stage.is_dir());
    #[cfg(unix)]
    {
        assert_eq!(
            fs::metadata(a_convs_stage).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(a_masks_stage).unwrap().permissions().mode() & 0o777,
            0o700
        );
    }
    for mask_name in AGY_EPHEMERAL_MASK_FILES {
        let mp = a_masks_stage.join(mask_name);
        assert!(mp.is_file(), "missing ephemeral mask file {mask_name}");
        assert_eq!(fs::metadata(&mp).unwrap().len(), 0);
        #[cfg(unix)]
        assert_eq!(
            fs::metadata(&mp).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    fs::create_dir_all(a_stage.session_dir().join("coordinator-conv")).unwrap();
    fs::write(
        a_stage
            .session_dir()
            .join("coordinator-conv")
            .join("board.jsonl"),
        "poison\n",
    )
    .unwrap();
    fs::write(a_convs_stage.join("coordinator-conv.db"), "poison-db\n").unwrap();
    fs::write(
        a_convs_stage.join("foreign-conv-only.db"),
        "poison-foreign-db\n",
    )
    .unwrap();
    fs::create_dir_all(
        a_stage
            .session_dir()
            .join("agy-new-1")
            .join(".system_generated")
            .join("logs"),
    )
    .unwrap();
    fs::write(
        a_stage
            .session_dir()
            .join("agy-new-1")
            .join(".system_generated")
            .join("logs")
            .join("transcript.jsonl"),
        "agy-turn-1\n",
    )
    .unwrap();
    fs::write(a_convs_stage.join("agy-new-1.db"), "agy-sqlite-turn-1\n").unwrap();
    fs::write(a_convs_stage.join("agy-new-1.db-wal"), "agy-wal-turn-1\n").unwrap();
    fs::write(a_convs_stage.join("agy-new-1.db-shm"), "agy-shm-turn-1\n").unwrap();
    fs::write(a_convs_stage.join("agy-new-1.pb"), "agy-pb-turn-1\n").unwrap();

    assert!(a_stage.host_session_exists("coordinator-conv"));
    assert!(a_stage.host_session_exists("foreign-conv-only"));
    assert!(!a_stage.host_session_exists("agy-new-1"));
    assert!(a_stage.commit(Some("coordinator-conv")).is_err());
    assert!(a_stage.commit(Some("foreign-conv-only")).is_err());
    assert_eq!(
        fs::read_to_string(&host_a_coord).unwrap(),
        "orig-coord-board\n"
    );
    assert_eq!(
        fs::read_to_string(&host_a_coord_db).unwrap(),
        "orig-coord-db\n"
    );
    assert_eq!(
        fs::read_to_string(&host_a_foreign_db).unwrap(),
        "orig-foreign-db\n"
    );
    assert_eq!(a_stage.commit(Some("agy-new-1")).unwrap().files_copied, 5);
    assert_eq!(
        fs::read_to_string(agy_convs.join("agy-new-1.db")).unwrap(),
        "agy-sqlite-turn-1\n"
    );
    assert_eq!(
        fs::read_to_string(agy_convs.join("agy-new-1.db-wal")).unwrap(),
        "agy-wal-turn-1\n"
    );
    assert_eq!(
        fs::read_to_string(agy_convs.join("agy-new-1.db-shm")).unwrap(),
        "agy-shm-turn-1\n"
    );
    assert_eq!(
        fs::read_to_string(agy_convs.join("agy-new-1.pb")).unwrap(),
        "agy-pb-turn-1\n"
    );
    #[cfg(unix)]
    assert_eq!(
        fs::metadata(agy_convs.join("agy-new-1.db"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    drop(a_stage);

    let a_res = SessionStaging::prepare_with_home(
        HarnessKind::Agy,
        "job-res-a",
        Some("agy-new-1"),
        Some(&fake_home),
    )
    .unwrap();
    let a_res_convs = a_res.agy_conversations_dir().unwrap();
    assert!(a_res
        .session_dir()
        .join("agy-new-1/.system_generated/logs/transcript.jsonl")
        .is_file());
    assert!(a_res_convs.join("agy-new-1.db").is_file());
    assert!(a_res_convs.join("agy-new-1.db-wal").is_file());
    assert!(a_res_convs.join("agy-new-1.db-shm").is_file());
    assert!(a_res_convs.join("agy-new-1.pb").is_file());
    assert!(!a_res.session_dir().join("coordinator-conv").exists());
    assert!(!a_res_convs.join("coordinator-conv.db").exists());
    assert!(!a_res_convs.join("foreign-conv-only.db").exists());

    // Simulate turn 2 with clean SQLite WAL checkpoint (removing staged -wal and -shm).
    fs::write(
        a_res
            .session_dir()
            .join("agy-new-1/.system_generated/logs/transcript.jsonl"),
        "agy-turn-1\nagy-turn-2\n",
    )
    .unwrap();
    fs::write(a_res_convs.join("agy-new-1.db"), "agy-sqlite-turn-2\n").unwrap();
    fs::remove_file(a_res_convs.join("agy-new-1.db-wal")).unwrap();
    fs::remove_file(a_res_convs.join("agy-new-1.db-shm")).unwrap();
    fs::write(a_res_convs.join("agy-new-1.pb"), "agy-pb-turn-2\n").unwrap();
    fs::create_dir_all(a_res.session_dir().join("coordinator-conv")).unwrap();
    fs::write(
        a_res.session_dir().join("coordinator-conv/board.jsonl"),
        "poison\n",
    )
    .unwrap();
    fs::write(a_res_convs.join("coordinator-conv.db"), "poison-db\n").unwrap();

    assert_eq!(
        a_res.commit(Some("coordinator-conv")).unwrap().files_copied,
        3
    );
    assert_eq!(
        fs::read_to_string(agy_brain.join("agy-new-1/.system_generated/logs/transcript.jsonl"))
            .unwrap(),
        "agy-turn-1\nagy-turn-2\n"
    );
    assert_eq!(
        fs::read_to_string(agy_convs.join("agy-new-1.db")).unwrap(),
        "agy-sqlite-turn-2\n"
    );
    assert_eq!(
        fs::read_to_string(agy_convs.join("agy-new-1.pb")).unwrap(),
        "agy-pb-turn-2\n"
    );
    assert!(
        !agy_convs.join("agy-new-1.db-wal").exists(),
        "stale host .db-wal must be cleaned up when checkpointed .db commits"
    );
    assert!(
        !agy_convs.join("agy-new-1.db-shm").exists(),
        "stale host .db-shm must be cleaned up when checkpointed .db commits"
    );
    assert_eq!(
        fs::read_to_string(&host_a_coord).unwrap(),
        "orig-coord-board\n"
    );
    assert_eq!(
        fs::read_to_string(&host_a_coord_db).unwrap(),
        "orig-coord-db\n"
    );
    drop(a_res);

    let _ = fs::remove_dir_all(&fake_home);
}

/// Symlink attack immunity, FIFO non-blocking skip, host symlink refusal, depth cap,
/// `chmod 0000` drop cleanup, and `cleanup_stale_session_staging_in`.
#[cfg(unix)]
#[test]
fn session_staging_symlink_fifo_host_symlink_limits_and_stale_cleanup() {
    let raw_home = std::env::temp_dir().join(format!("orca-staging-sym-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&raw_home).unwrap();
    let fake_home = fs::canonicalize(&raw_home).unwrap();

    // (a) Agy: worker plants symlink to `/etc/passwd` + FIFO inside staged `<new-id>/`
    //     alongside a legitimate file -> symlink & FIFO skipped, never created or leaked!
    let a_stage =
        SessionStaging::prepare_with_home(HarnessKind::Agy, "sym-agy", None, Some(&fake_home))
            .unwrap();
    let staged_conv = a_stage.session_dir().join("sym-agy-001");
    fs::create_dir_all(&staged_conv).unwrap();
    fs::write(staged_conv.join("good.json"), "{\"ok\":true}\n").unwrap();
    std::os::unix::fs::symlink("/etc/passwd", staged_conv.join("passwd_leak.txt")).unwrap();
    let fifo_path = staged_conv.join("hang.fifo");
    let _ = std::process::Command::new("mkfifo")
        .arg(&fifo_path)
        .status();

    let stats = a_stage.commit(Some("sym-agy-001")).unwrap();
    assert_eq!(stats.files_copied, 1);
    assert!(stats.skipped_entries >= 1);
    let host_conv = fake_home
        .join(".gemini")
        .join("antigravity-cli")
        .join("brain")
        .join("sym-agy-001");
    assert_eq!(
        fs::read_to_string(host_conv.join("good.json")).unwrap(),
        "{\"ok\":true}\n"
    );
    assert!(
        fs::symlink_metadata(host_conv.join("passwd_leak.txt")).is_err(),
        "symlink to /etc/passwd MUST NOT be copied or created on host"
    );
    assert!(fs::symlink_metadata(host_conv.join("hang.fifo")).is_err());

    // Top-level symlinked conversation dir in Agy staging MUST be rejected.
    std::os::unix::fs::symlink("/etc", a_stage.session_dir().join("sym-agy-root")).unwrap();
    assert!(a_stage.commit(Some("sym-agy-root")).is_err());

    // Symlinked or FIFO companion file in Agy `conversations/` staging MUST fail closed
    // BEFORE writing anything to host `brain/` or `conversations/`.
    let sym_conv_brain = a_stage.session_dir().join("sym-conv-db-001");
    fs::create_dir_all(&sym_conv_brain).unwrap();
    fs::write(sym_conv_brain.join("good.txt"), "ok\n").unwrap();
    std::os::unix::fs::symlink(
        "/etc/passwd",
        a_stage
            .agy_conversations_dir()
            .unwrap()
            .join("sym-conv-db-001.db"),
    )
    .unwrap();
    assert!(a_stage.commit(Some("sym-conv-db-001")).is_err());
    assert!(
        !fake_home
            .join(".gemini/antigravity-cli/brain/sym-conv-db-001")
            .exists(),
        "symlinked staged conversations/<id>.db MUST reject before writing brain/<id>/"
    );
    assert!(fs::symlink_metadata(
        fake_home.join(".gemini/antigravity-cli/conversations/sym-conv-db-001.db")
    )
    .is_err());

    let fifo_conv_brain = a_stage.session_dir().join("fifo-conv-db-001");
    fs::create_dir_all(&fifo_conv_brain).unwrap();
    fs::write(fifo_conv_brain.join("good.txt"), "ok\n").unwrap();
    let fifo_db = a_stage
        .agy_conversations_dir()
        .unwrap()
        .join("fifo-conv-db-001.db");
    let _ = std::process::Command::new("mkfifo").arg(&fifo_db).status();
    if fs::symlink_metadata(&fifo_db).is_ok() {
        assert!(a_stage.commit(Some("fifo-conv-db-001")).is_err());
        assert!(!fake_home
            .join(".gemini/antigravity-cli/brain/fifo-conv-db-001")
            .exists());
    }
    drop(a_stage);

    // (b) Claude & Codex: symlinked `.jsonl` pointing to `/etc/passwd` MUST be skipped!
    let c_stage = SessionStaging::prepare_with_home(
        HarnessKind::Claude,
        "sym-claude",
        None,
        Some(&fake_home),
    )
    .unwrap();
    let c_slug = c_stage.session_dir().join("-home-orca-Work-orca");
    fs::create_dir_all(&c_slug).unwrap();
    std::os::unix::fs::symlink("/etc/passwd", c_slug.join("sym-claude-001.jsonl")).unwrap();
    let c_stats = c_stage.commit(Some("sym-claude-001")).unwrap();
    assert_eq!(c_stats.files_copied, 0);
    assert!(c_stats.skipped_entries >= 1);
    assert!(fs::symlink_metadata(
        fake_home.join(".claude/projects/-home-orca-Work-orca/sym-claude-001.jsonl")
    )
    .is_err());
    drop(c_stage);

    let x_stage =
        SessionStaging::prepare_with_home(HarnessKind::Codex, "sym-codex", None, Some(&fake_home))
            .unwrap();
    let x_day = x_stage.session_dir().join("2026/12/01");
    fs::create_dir_all(&x_day).unwrap();
    std::os::unix::fs::symlink("/etc/passwd", x_day.join("rollout-sym-codex-001.jsonl")).unwrap();
    let x_stats = x_stage.commit(Some("sym-codex-001")).unwrap();
    assert_eq!(x_stats.files_copied, 0);
    assert!(x_stats.skipped_entries >= 1);
    assert!(fs::symlink_metadata(
        fake_home.join(".codex/sessions/2026/12/01/rollout-sym-codex-001.jsonl")
    )
    .is_err());
    drop(x_stage);

    // (c) Host symlink refusal: if host `~/.codex/sessions` is a symlink, commit refuses!
    let decoy_host = fake_home.join("decoy-host-dir");
    fs::create_dir_all(&decoy_host).unwrap();
    fs::create_dir_all(fake_home.join(".codex")).unwrap();
    let host_codex_sess = fake_home.join(".codex").join("sessions");
    if host_codex_sess.exists() {
        fs::remove_dir_all(&host_codex_sess).unwrap();
    }
    std::os::unix::fs::symlink(&decoy_host, &host_codex_sess).unwrap();
    let x_host_sym = SessionStaging::prepare_with_home(
        HarnessKind::Codex,
        "host-sym-codex",
        None,
        Some(&fake_home),
    )
    .unwrap();
    fs::create_dir_all(x_host_sym.session_dir().join("2026/12/01")).unwrap();
    fs::write(
        x_host_sym
            .session_dir()
            .join("2026/12/01/rollout-hostsym-0001.jsonl"),
        "hello\n",
    )
    .unwrap();
    assert!(
        x_host_sym.commit(Some("hostsym-0001")).is_err(),
        "commit MUST refuse to traverse host symlink ~/.codex/sessions"
    );
    assert!(!decoy_host.join("2026").exists());
    drop(x_host_sym);

    // (d) Depth limit (> MAX_SESSION_COPY_DEPTH) is rejected cleanly BEFORE writing conversations/.
    let deep_stage =
        SessionStaging::prepare_with_home(HarnessKind::Agy, "deep-agy", None, Some(&fake_home))
            .unwrap();
    let mut deep_dir = deep_stage.session_dir().join("deep-conv-001");
    for i in 0..=(MAX_SESSION_COPY_DEPTH + 1) {
        deep_dir.push(format!("d{i}"));
    }
    fs::create_dir_all(&deep_dir).unwrap();
    fs::write(deep_dir.join("leaf.txt"), "too-deep\n").unwrap();
    fs::write(
        deep_stage
            .agy_conversations_dir()
            .unwrap()
            .join("deep-conv-001.db"),
        "valid-db\n",
    )
    .unwrap();
    assert!(deep_stage.commit(Some("deep-conv-001")).is_err());
    assert!(
        !fake_home
            .join(".gemini/antigravity-cli/conversations/deep-conv-001.db")
            .exists(),
        "over-depth brain/<id> pre-validation MUST fail before writing conversations/<id>.db"
    );
    drop(deep_stage);

    // Host symlinked `~/.gemini/antigravity-cli/conversations` refuses commit with zero writes!
    let decoy_agy_convs = fake_home.join("decoy-agy-convs");
    fs::create_dir_all(&decoy_agy_convs).unwrap();
    let host_agy_convs = fake_home
        .join(".gemini")
        .join("antigravity-cli")
        .join("conversations");
    if fs::symlink_metadata(&host_agy_convs).is_ok() {
        let _ = fs::remove_dir_all(&host_agy_convs);
    }
    std::os::unix::fs::symlink(&decoy_agy_convs, &host_agy_convs).unwrap();
    let agy_host_sym =
        SessionStaging::prepare_with_home(HarnessKind::Agy, "host-sym-agy", None, Some(&fake_home))
            .unwrap();
    fs::create_dir_all(agy_host_sym.session_dir().join("hostsym-agy-001")).unwrap();
    fs::write(
        agy_host_sym
            .session_dir()
            .join("hostsym-agy-001")
            .join("ok.txt"),
        "ok\n",
    )
    .unwrap();
    fs::write(
        agy_host_sym
            .agy_conversations_dir()
            .unwrap()
            .join("hostsym-agy-001.db"),
        "db\n",
    )
    .unwrap();
    assert!(agy_host_sym.commit(Some("hostsym-agy-001")).is_err());
    assert!(!decoy_agy_convs.join("hostsym-agy-001.db").exists());
    assert!(!fake_home
        .join(".gemini/antigravity-cli/brain/hostsym-agy-001")
        .exists());
    drop(agy_host_sym);

    // (e) Malicious `chmod 0000` inside staging is cleaned up cleanly on `Drop`.
    let chmod_stage =
        SessionStaging::prepare_with_home(HarnessKind::Agy, "chmod-drop", None, Some(&fake_home))
            .unwrap();
    let chmod_root = chmod_stage.staging_root().to_path_buf();
    let locked_dir = chmod_stage.session_dir().join("locked");
    fs::create_dir_all(&locked_dir).unwrap();
    fs::write(locked_dir.join("file.txt"), "x\n").unwrap();
    fs::set_permissions(&locked_dir, fs::Permissions::from_mode(0o000)).unwrap();
    drop(chmod_stage);
    assert!(
        !chmod_root.exists(),
        "Drop must restore permissions and remove chmod-0000 staging dir"
    );

    // (f) `cleanup_stale_session_staging_in` sweeps leftover dirs (including `chmod 0000`)
    //     and unlinks stale symlinks without following targets.
    let stale_base = fake_home.join("stale-base");
    let stale_job = stale_base.join("old-job-1234");
    let stale_locked = stale_job.join("locked");
    let victim_dir = fake_home.join("victim-must-survive");
    fs::create_dir_all(&stale_locked).unwrap();
    fs::create_dir_all(&victim_dir).unwrap();
    fs::write(victim_dir.join("keep.txt"), "keep\n").unwrap();
    fs::write(stale_locked.join("x.txt"), "stale\n").unwrap();
    fs::set_permissions(&stale_locked, fs::Permissions::from_mode(0o000)).unwrap();
    std::os::unix::fs::symlink(&victim_dir, stale_base.join("evil-link")).unwrap();

    let swept = cleanup_stale_session_staging_in(&stale_base);
    assert_eq!(swept, 2);
    assert!(!stale_job.exists());
    assert!(fs::symlink_metadata(stale_base.join("evil-link")).is_err());
    assert_eq!(
        fs::read_to_string(victim_dir.join("keep.txt")).unwrap(),
        "keep\n",
        "stale cleanup MUST NOT follow symlinks"
    );

    let _ = fs::remove_dir_all(&fake_home);
}

/// CRITICAL-1 regression: strict Codex trailing-ID rollout matching and ID validation.
/// Proves `"rollout"`, `"2026-12-02"`, `"2026-12-02T12-00-00"`, short tokens, and middle-of-stem
/// tokens NEVER match host rollouts in `seed_codex` or `commit_codex`.
#[test]
fn codex_strict_rollout_matching_and_id_validation_rejects_rollout_and_dates() {
    let raw_home =
        std::env::temp_dir().join(format!("orca-codex-strict-id-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&raw_home).unwrap();
    let fake_home = fs::canonicalize(&raw_home).unwrap();

    let real_uuid = "0199a213-81c0-7800-8aa1-bbab2a035a53";
    let digit_uuid = "01991234-8120-7800-8123-123456789012";
    let test_thread_id = "codex-thread-0001";
    let rollout_name = format!("rollout-2026-12-02T12-00-00-{real_uuid}.jsonl");

    // Valid IDs pass `validate_codex_session_id`.
    assert!(validate_codex_session_id(real_uuid).is_ok());
    assert!(validate_codex_session_id(digit_uuid).is_ok());
    assert!(validate_codex_session_id(test_thread_id).is_ok());

    // Wildcard/prefix/short/date-only tokens MUST be rejected.
    for bad in [
        "rollout",
        "ROLLOUT",
        "2026",
        "2026-12",
        "2026-12-02",
        "2026-12-02T12-00-00",
        "2026-12-02_12-00-00",
        "123456789012",
        "short-id",
        "other",
    ] {
        assert!(
            validate_codex_session_id(bad).is_err(),
            "validate_codex_session_id MUST reject '{bad}'"
        );
        assert!(
            !codex_filename_matches_id(&rollout_name, bad),
            "codex_filename_matches_id MUST NOT match '{bad}' against '{rollout_name}'"
        );
    }

    // Exact trailing ID match works; middle-of-stem or prefix matches are rejected.
    assert!(codex_filename_matches_id(&rollout_name, real_uuid));
    assert!(codex_filename_matches_id(
        &format!("{real_uuid}.jsonl"),
        real_uuid
    ));
    assert!(!codex_filename_matches_id(
        &format!("rollout-{real_uuid}-extra.jsonl"),
        real_uuid
    ));
    assert!(!codex_filename_matches_id(
        &format!("rollout-x{real_uuid}.jsonl"),
        real_uuid
    ));

    // Populate host rollout and verify `"rollout"` / `"2026-12-02"` / `"2026-12-02T12-00-00"`
    // NEVER seed or overwrite host rollouts in `seed_codex` or `commit_codex`.
    let host_rollout = fake_home
        .join(".codex")
        .join("sessions")
        .join("2026")
        .join("12")
        .join("02")
        .join(&rollout_name);
    fs::create_dir_all(host_rollout.parent().unwrap()).unwrap();
    let orig_body = "{\"turn\":\"victim-codex-session\"}\n";
    fs::write(&host_rollout, orig_body).unwrap();

    for bad_resume in ["rollout", "2026-12-02", "2026-12-02T12-00-00"] {
        assert!(
            SessionStaging::prepare_with_home(
                HarnessKind::Codex,
                "bad-resume",
                Some(bad_resume),
                Some(&fake_home),
            )
            .is_err(),
            "prepare/seed_codex MUST fail closed for '{bad_resume}'"
        );
    }

    let stage =
        SessionStaging::prepare_with_home(HarnessKind::Codex, "bad-commit", None, Some(&fake_home))
            .unwrap();
    let staged_rollout = stage
        .session_dir()
        .join("2026")
        .join("12")
        .join("02")
        .join(&rollout_name);
    fs::create_dir_all(staged_rollout.parent().unwrap()).unwrap();
    fs::write(&staged_rollout, "poisoned\n").unwrap();

    for bad_obs in ["rollout", "2026-12-02", "2026-12-02T12-00-00"] {
        assert!(!stage.accept_observed_conversation_id(bad_obs));
        assert!(
            stage.commit(Some(bad_obs)).is_err(),
            "commit_codex MUST reject '{bad_obs}'"
        );
        assert!(!stage.commit_and_check_output_id(Some(bad_obs), "bad-commit"));
    }
    assert_eq!(fs::read_to_string(&host_rollout).unwrap(), orig_body);

    drop(stage);
    let _ = fs::remove_dir_all(&fake_home);
}

/// CRITICAL-2 (Paths A & B) regression:
/// - Brand-new Turn-1 emitting an existing host `VICTIM_ID` (with OR without writing files!)
///   gets rejected by `accept_observed_conversation_id`, stripped from `HarnessProgress`,
///   rejected by `commit_and_check_output_id` (clearing `output.conversation_id = None`),
///   and NEVER committed.
/// - Claude cross-slug `VICTIM_ID` in `-home-orca-Work-secret/V.jsonl` CANNOT be hijacked by
///   writing `-home-orca-Work-other/V.jsonl` in staging.
/// - Codex cross-date `VICTIM_ID` in `2026/12/01/...` CANNOT be hijacked by writing
///   `2026/12/02/...` in staging.
#[test]
fn forged_turn1_conversation_id_rejected_across_all_harnesses_and_claude_cross_slug() {
    let raw_home = std::env::temp_dir().join(format!("orca-forged-turn1-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&raw_home).unwrap();
    let fake_home = fs::canonicalize(&raw_home).unwrap();

    // Pre-populate existing victim sessions across all 3 harnesses.
    let claude_victim_id = "victim-claude-secret-0001";
    let claude_secret_slug = fake_home
        .join(".claude")
        .join("projects")
        .join("-home-orca-Work-secret");
    fs::create_dir_all(&claude_secret_slug).unwrap();
    let claude_victim_file = claude_secret_slug.join(format!("{claude_victim_id}.jsonl"));
    fs::write(&claude_victim_file, "{\"secret\":\"claude-victim\"}\n").unwrap();

    let agy_victim_id = "victim-agy-secret-0001";
    let agy_victim_dir = fake_home
        .join(".gemini")
        .join("antigravity-cli")
        .join("brain")
        .join(agy_victim_id);
    fs::create_dir_all(&agy_victim_dir).unwrap();
    fs::write(agy_victim_dir.join("board.jsonl"), "secret-agy\n").unwrap();

    let agy_conv_only_victim_id = "victim-agy-conv-only-0001";
    let agy_wal_only_victim_id = "victim-agy-wal-only-0001";
    let agy_convs_dir = fake_home
        .join(".gemini")
        .join("antigravity-cli")
        .join("conversations");
    fs::create_dir_all(&agy_convs_dir).unwrap();
    fs::write(
        agy_convs_dir.join(format!("{agy_conv_only_victim_id}.db")),
        "secret-agy-db\n",
    )
    .unwrap();
    fs::write(
        agy_convs_dir.join(format!("{agy_wal_only_victim_id}.db-wal")),
        "secret-agy-wal\n",
    )
    .unwrap();

    let codex_victim_id = "0199a213-81c0-7800-8aa1-bbab2a035a53";
    let codex_victim_file = fake_home
        .join(".codex")
        .join("sessions")
        .join("2026")
        .join("12")
        .join("01")
        .join(format!(
            "rollout-2026-12-01T10-00-00-{codex_victim_id}.jsonl"
        ));
    fs::create_dir_all(codex_victim_file.parent().unwrap()).unwrap();
    fs::write(&codex_victim_file, "secret-codex\n").unwrap();

    // 1. Path A (zero files written in staging): all 3 harnesses reject existing host VICTIM_ID.
    for (harness, victim_id, fresh_id) in [
        (
            HarnessKind::Claude,
            claude_victim_id,
            "brand-new-claude-0001",
        ),
        (HarnessKind::Agy, agy_victim_id, "brand-new-agy-0001"),
        (
            HarnessKind::Codex,
            codex_victim_id,
            "0199a213-81c0-7800-8aa1-000000000099",
        ),
    ] {
        let stage =
            SessionStaging::prepare_with_home(harness, "zero-file-forge", None, Some(&fake_home))
                .unwrap();
        assert!(stage.host_session_exists(victim_id));
        assert!(!stage.host_session_exists(fresh_id));
        assert!(!stage.accept_observed_conversation_id(victim_id));
        assert!(stage.accept_observed_conversation_id(fresh_id));

        // Progress sanitization strips forged VICTIM_ID to None (and caches decision).
        let mut cache = ObservedIdCache::default();
        let mut prog = HarnessProgress {
            conversation_id: Some(victim_id.to_string()),
            current_step: "Starting session...".to_string(),
            step: None,
        };
        cache.sanitize_progress(&stage, &mut prog, "zero-file-forge");
        assert_eq!(prog.conversation_id, None);
        let mut prog_again = HarnessProgress {
            conversation_id: Some(victim_id.to_string()),
            current_step: "Thinking...".to_string(),
            step: None,
        };
        cache.sanitize_progress(&stage, &mut prog_again, "zero-file-forge");
        assert_eq!(prog_again.conversation_id, None);

        // Even with ZERO files written to staging, commit & commit_and_check_output_id reject!
        assert!(stage.commit(Some(victim_id)).is_err());
        assert!(!stage.commit_and_check_output_id(Some(victim_id), "zero-file-forge"));

        // Resumed staging accepts ONLY its own resumed ID.
        let resumed_stage = SessionStaging::prepare_with_home(
            harness,
            "resumed-check",
            Some(fresh_id),
            Some(&fake_home),
        )
        .unwrap();
        assert!(resumed_stage.accept_observed_conversation_id(fresh_id));
        assert!(!resumed_stage.accept_observed_conversation_id(victim_id));
        assert!(!resumed_stage.accept_observed_conversation_id("another-random-id-0001"));
    }

    // 2. Path B (Claude cross-slug hijack): writing `-home-orca-Work-other/<VICTIM>.jsonl`
    //    when host already owns `-home-orca-Work-secret/<VICTIM>.jsonl` MUST fail closed and
    //    create ZERO files in `-home-orca-Work-other/`.
    let claude_stage = SessionStaging::prepare_with_home(
        HarnessKind::Claude,
        "cross-slug-forge",
        None,
        Some(&fake_home),
    )
    .unwrap();
    let forged_other_slug = claude_stage.session_dir().join("-home-orca-Work-other");
    fs::create_dir_all(&forged_other_slug).unwrap();
    fs::write(
        forged_other_slug.join(format!("{claude_victim_id}.jsonl")),
        "{\"hijack\":true}\n",
    )
    .unwrap();
    assert!(claude_stage.commit(Some(claude_victim_id)).is_err());
    assert!(!claude_stage.commit_and_check_output_id(Some(claude_victim_id), "cross-slug"));
    assert!(
        !fake_home
            .join(".claude")
            .join("projects")
            .join("-home-orca-Work-other")
            .exists(),
        "cross-slug hijack MUST NOT create host slug directory or file"
    );
    assert_eq!(
        fs::read_to_string(&claude_victim_file).unwrap(),
        "{\"secret\":\"claude-victim\"}\n"
    );
    drop(claude_stage);

    // 3. Codex cross-date hijack: writing `2026/12/02/rollout-...-<VICTIM>.jsonl` when host
    //    already owns `2026/12/01/rollout-...-<VICTIM>.jsonl` MUST fail closed!
    let codex_stage = SessionStaging::prepare_with_home(
        HarnessKind::Codex,
        "cross-date-forge",
        None,
        Some(&fake_home),
    )
    .unwrap();
    let forged_codex_day = codex_stage.session_dir().join("2026").join("12").join("02");
    fs::create_dir_all(&forged_codex_day).unwrap();
    fs::write(
        forged_codex_day.join(format!(
            "rollout-2026-12-02T12-00-00-{codex_victim_id}.jsonl"
        )),
        "{\"hijack\":true}\n",
    )
    .unwrap();
    assert!(codex_stage.commit(Some(codex_victim_id)).is_err());
    assert!(!fake_home
        .join(".codex")
        .join("sessions")
        .join("2026")
        .join("12")
        .join("02")
        .exists());
    assert_eq!(
        fs::read_to_string(&codex_victim_file).unwrap(),
        "secret-codex\n"
    );
    drop(codex_stage);

    // 4. Agy conversations-only & brain-only cross-store hijack refusal:
    //    - existing `conversations/<V>.db` (or `.db-wal`) with no `brain/<V>` blocks brand-new
    //      commits writing `brain/<V>` or `conversations/<V>.db`!
    //    - existing `brain/<V>` with no `conversations/<V>.db` blocks brand-new commits writing
    //      `conversations/<V>.db`!
    let agy_stage = SessionStaging::prepare_with_home(
        HarnessKind::Agy,
        "cross-store-agy-forge",
        None,
        Some(&fake_home),
    )
    .unwrap();
    for victim in [agy_conv_only_victim_id, agy_wal_only_victim_id] {
        assert!(agy_stage.host_session_exists(victim));
        assert!(!agy_stage.accept_observed_conversation_id(victim));
        fs::create_dir_all(agy_stage.session_dir().join(victim)).unwrap();
        fs::write(
            agy_stage.session_dir().join(victim).join("hijack.txt"),
            "x\n",
        )
        .unwrap();
        assert!(agy_stage.commit(Some(victim)).is_err());
        assert!(!agy_stage.commit_and_check_output_id(Some(victim), "cross-store-agy"));
        assert!(
            !fake_home
                .join(".gemini/antigravity-cli/brain")
                .join(victim)
                .exists(),
            "conversations-only victim '{victim}' MUST prevent creating host brain dir"
        );
    }
    fs::write(
        agy_stage
            .agy_conversations_dir()
            .unwrap()
            .join(format!("{agy_victim_id}.db")),
        "hijack-db\n",
    )
    .unwrap();
    assert!(agy_stage.commit(Some(agy_victim_id)).is_err());
    assert!(
        !agy_convs_dir.join(format!("{agy_victim_id}.db")).exists(),
        "brain-only victim MUST prevent creating host conversations/<id>.db"
    );
    drop(agy_stage);

    let _ = fs::remove_dir_all(&fake_home);
}

/// HIGH-3 regression: `Auto` + `Plan` direct fallback (when `bwrap` is unavailable) MUST set
/// `BuiltSandboxCommand::staging_mounted == false`, and dropping staging without commit leaves
/// a resumed host session intact with Turn 2 appended (never overwritten back to stale Turn 1!).
#[cfg(unix)]
#[tokio::test]
async fn auto_plan_direct_fallback_sets_staging_mounted_false_and_preserves_resumed_host_session() {
    let raw_home = std::env::temp_dir().join(format!("orca-auto-plan-fb-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&raw_home).unwrap();
    let fake_home = fs::canonicalize(&raw_home).unwrap();
    let workdir = fake_home.join("Work").join("proj");
    fs::create_dir_all(&workdir).unwrap();

    let host_session = fake_home
        .join(".claude")
        .join("projects")
        .join("-home-orca-Work-proj")
        .join("resumed-plan-0001.jsonl");
    fs::create_dir_all(host_session.parent().unwrap()).unwrap();
    fs::write(&host_session, "turn-1\n").unwrap();

    let staging = SessionStaging::prepare_with_home(
        HarnessKind::Claude,
        "auto-plan-fallback",
        Some("resumed-plan-0001"),
        Some(&fake_home),
    )
    .unwrap();
    let staging_root = staging.staging_root().to_path_buf();

    let spec = SandboxSpec {
        mode: WorkerSandboxMode::Auto,
        harness: HarnessKind::Claude,
        job_mode: JobMode::Plan,
        exec_workdir: workdir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: Some(PathBuf::from("/nonexistent/orca-missing-bwrap-high3")),
        pasta_bin: None,
        config: SandboxConfig::default(),
        session_staging_dir: Some(staging.session_dir().to_path_buf()),
        empty_history_file: Some(staging.empty_history_file().to_path_buf()),
        agy_conversations_staging_dir: staging.agy_conversations_dir().map(Path::to_path_buf),
        agy_ephemeral_masks_dir: staging.agy_ephemeral_masks_dir().map(Path::to_path_buf),
    };

    let mut built = build_sandboxed_command_with_home_meta(
        Path::new("/bin/sh"),
        &[
            OsStr::new("-c"),
            OsStr::new("printf 'turn-2\\n' >> \"$1\""),
            OsStr::new("_"),
            host_session.as_os_str(),
        ],
        &spec,
        Some(&fake_home),
    )
    .unwrap();
    assert!(
        !built.staging_mounted,
        "Auto + Plan direct fallback MUST report staging_mounted == false"
    );

    // Mirrors adapter behavior: drop staging immediately without committing when unmounted!
    let active_staging = if built.staging_mounted {
        Some(staging)
    } else {
        drop(staging);
        None
    };
    assert!(active_staging.is_none());
    assert!(!staging_root.exists());

    let out = built.command.output().await.unwrap();
    assert!(out.status.success());
    assert_eq!(
        fs::read_to_string(&host_session).unwrap(),
        "turn-1\nturn-2\n",
        "host resumed session MUST retain Turn 2 and never be overwritten back to Turn 1"
    );

    // WorkerSandboxMode::Off also reports staging_mounted == false.
    let off_spec = SandboxSpec {
        mode: WorkerSandboxMode::Off,
        ..spec
    };
    let off_built = build_sandboxed_command_with_home_meta(
        Path::new("/usr/bin/true"),
        &[] as &[&str],
        &off_spec,
        Some(&fake_home),
    )
    .unwrap();
    assert!(!off_built.staging_mounted);

    // When real `bwrap` IS available, staging_mounted MUST be true when staging is provided.
    if let Some(bwrap) = host_bwrap_or_skip() {
        let live_stage = SessionStaging::prepare_with_home(
            HarnessKind::Claude,
            "bwrap-mounted-check",
            Some("resumed-plan-0001"),
            Some(&fake_home),
        )
        .unwrap();
        let bwrap_spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Claude,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(bwrap),
            pasta_bin: None,
            config: SandboxConfig {
                isolate_worker_loopback: false,
                ..SandboxConfig::default()
            },
            session_staging_dir: Some(live_stage.session_dir().to_path_buf()),
            empty_history_file: Some(live_stage.empty_history_file().to_path_buf()),
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        let bwrap_built = build_sandboxed_command_with_home_meta(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &bwrap_spec,
            Some(&fake_home),
        )
        .unwrap();
        assert!(
            bwrap_built.staging_mounted,
            "bwrap command with valid session_staging_dir MUST report staging_mounted == true"
        );
        drop(live_stage);
    }

    let _ = fs::remove_dir_all(&fake_home);
}

/// MEDIUM-6, MEDIUM-7, and LOW regression:
/// - Claude brand-new multi-slug staging (>1 slug) is refused with zero host writes.
/// - Claude brand-new pre-validation rejects over-depth subtree BEFORE writing `<id>.jsonl`.
/// - `cleanup_stale_session_staging_in` refuses paths with a symlinked ancestor component.
/// - Iterative `make_real_dirs_removable` cleans up >64-deep `chmod 0000` trees on `Drop`.
#[cfg(unix)]
#[test]
fn claude_brand_new_multi_slug_refusal_prevalidation_deep_chmod_and_ancestor_symlink_cleanup() {
    let raw_home = std::env::temp_dir().join(format!("orca-med-low-reg-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&raw_home).unwrap();
    let fake_home = fs::canonicalize(&raw_home).unwrap();

    // 1. MEDIUM-7: Claude brand-new multi-slug cap (> 1 slug) writes ZERO files to host.
    let multi_stage = SessionStaging::prepare_with_home(
        HarnessKind::Claude,
        "multi-slug",
        None,
        Some(&fake_home),
    )
    .unwrap();
    let slug_a = multi_stage.session_dir().join("-home-orca-Work-a");
    let slug_b = multi_stage.session_dir().join("-home-orca-Work-b");
    fs::create_dir_all(&slug_a).unwrap();
    fs::create_dir_all(&slug_b).unwrap();
    fs::write(slug_a.join("spray-id-0001.jsonl"), "a\n").unwrap();
    fs::write(slug_b.join("spray-id-0001.jsonl"), "b\n").unwrap();
    assert!(multi_stage.commit(Some("spray-id-0001")).is_err());
    assert!(!fake_home
        .join(".claude")
        .join("projects")
        .join("-home-orca-Work-a")
        .exists());
    assert!(!fake_home
        .join(".claude")
        .join("projects")
        .join("-home-orca-Work-b")
        .exists());
    drop(multi_stage);

    // 2. MEDIUM-7: Claude pre-validation catches over-depth `<id>/` BEFORE writing `<id>.jsonl`.
    let pre_stage = SessionStaging::prepare_with_home(
        HarnessKind::Claude,
        "preval-depth",
        None,
        Some(&fake_home),
    )
    .unwrap();
    let slug = pre_stage.session_dir().join("-home-orca-Work-preval");
    let mut deep = slug.join("preval-id-0001");
    for i in 0..=(MAX_SESSION_COPY_DEPTH + 1) {
        deep.push(format!("d{i}"));
    }
    fs::create_dir_all(&deep).unwrap();
    fs::write(
        slug.join("preval-id-0001.jsonl"),
        "should-not-partial-write\n",
    )
    .unwrap();
    fs::write(deep.join("leaf.txt"), "too-deep\n").unwrap();
    assert!(pre_stage.commit(Some("preval-id-0001")).is_err());
    assert!(
        !fake_home
            .join(".claude")
            .join("projects")
            .join("-home-orca-Work-preval")
            .exists(),
        "failed pre-validation MUST NOT leave partial .jsonl or slug dir on host"
    );
    drop(pre_stage);

    // 3. MEDIUM-6: `cleanup_stale_session_staging_in` refuses symlinked ancestor components.
    let real_target = fake_home.join("real-target-dir");
    let target_staging = real_target.join("session-staging");
    let victim_entry = target_staging.join("must-survive");
    fs::create_dir_all(&victim_entry).unwrap();
    fs::write(victim_entry.join("keep.txt"), "precious\n").unwrap();
    let sym_ancestor = fake_home.join("sym-ancestor");
    std::os::unix::fs::symlink(&real_target, &sym_ancestor).unwrap();
    let swept = cleanup_stale_session_staging_in(&sym_ancestor.join("session-staging"));
    assert_eq!(swept, 0, "symlinked ancestor MUST refuse cleanup");
    assert_eq!(
        fs::read_to_string(victim_entry.join("keep.txt")).unwrap(),
        "precious\n"
    );

    // 4. LOW: >64-deep directory tree with `chmod 0000` leaves is cleanly deleted on `Drop`.
    let deep_chmod_stage =
        SessionStaging::prepare_with_home(HarnessKind::Agy, "deep-chmod", None, Some(&fake_home))
            .unwrap();
    let deep_root = deep_chmod_stage.staging_root().to_path_buf();
    let mut chain = deep_chmod_stage.session_dir().to_path_buf();
    let mut dirs_to_lock = Vec::new();
    for i in 0..75 {
        chain.push(format!("l{i}"));
        dirs_to_lock.push(chain.clone());
    }
    fs::create_dir_all(&chain).unwrap();
    fs::write(chain.join("deep.txt"), "locked\n").unwrap();
    for d in dirs_to_lock.iter().rev() {
        fs::set_permissions(d, fs::Permissions::from_mode(0o000)).unwrap();
    }
    drop(deep_chmod_stage);
    assert!(
        !deep_root.exists(),
        "iterative make_real_dirs_removable must clean up >64-deep chmod-0000 trees"
    );

    let _ = fs::remove_dir_all(&fake_home);
}

/// Brand-new Claude job workdir slug enforcement:
/// - `encode_claude_project_slug` matches Claude Code's `sanitizePath` convention.
/// - Long-path (`> 200` chars) slug truncation accepts `<first-200>-<alnum>` only.
/// - A brand-new Claude job running in `/home/orca/Work/orca` CANNOT commit a session under
///   another project's slug (`-home-orca`), while committing under `-home-orca-Work-orca`
///   succeeds cleanly.
#[test]
fn claude_brand_new_commit_enforces_workdir_project_slug() {
    assert_eq!(
        encode_claude_project_slug(Path::new("/home/orca/Work/orca")),
        "-home-orca-Work-orca"
    );
    assert_eq!(
        encode_claude_project_slug(Path::new("/home/orca/Work/orca/")),
        "-home-orca-Work-orca"
    );
    assert_eq!(encode_claude_project_slug(Path::new("/")), "-");
    assert_eq!(
        encode_claude_project_slug(Path::new("/home/orca/.local/state/orca/worktrees/job-1")),
        "-home-orca--local-state-orca-worktrees-job-1"
    );

    // Long-path (> 200 chars) prefix + alphanumeric hash suffix matching.
    let long_path = format!("/home/orca/Work/{}", "a".repeat(220));
    let long_encoded = encode_claude_project_slug(Path::new(&long_path));
    assert!(long_encoded.len() > 200);
    let truncated_valid = format!("{}-abc123XYZ", &long_encoded[..200]);
    let truncated_bad_chars = format!("{}-abc_123", &long_encoded[..200]);
    let truncated_empty = format!("{}-", &long_encoded[..200]);
    assert!(claude_slug_matches_expected(&long_encoded, &long_encoded));
    assert!(claude_slug_matches_expected(
        &truncated_valid,
        &long_encoded
    ));
    assert!(!claude_slug_matches_expected(
        &truncated_bad_chars,
        &long_encoded
    ));
    assert!(!claude_slug_matches_expected(
        &truncated_empty,
        &long_encoded
    ));
    assert!(!claude_slug_matches_expected("-home-orca", &long_encoded));

    let raw_home = std::env::temp_dir().join(format!("orca-claude-slug-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&raw_home).unwrap();
    let fake_home = fs::canonicalize(&raw_home).unwrap();
    let job_workdir = Path::new("/home/orca/Work/orca");

    // 1. Prompt-injected brand-new session planted under `-home-orca` MUST be refused with
    //    zero host writes and `commit_and_check_output_id == false`.
    let evil_stage = SessionStaging::prepare_with_home_and_workdir(
        HarnessKind::Claude,
        "slug-reject",
        None,
        Some(&fake_home),
        Some(job_workdir),
    )
    .unwrap();
    let wrong_slug_dir = evil_stage.session_dir().join("-home-orca");
    fs::create_dir_all(&wrong_slug_dir).unwrap();
    fs::write(
        wrong_slug_dir.join("injected-session-0001.jsonl"),
        "{\"poison\":true}\n",
    )
    .unwrap();
    let err = evil_stage
        .commit(Some("injected-session-0001"))
        .unwrap_err();
    assert!(
        matches!(err, HarnessError::InvalidInput(_))
            && err
                .to_string()
                .contains("unexpected project slug '-home-orca'"),
        "expected InvalidInput rejecting unexpected slug, got: {err:?}"
    );
    assert!(
        !evil_stage.commit_and_check_output_id(Some("injected-session-0001"), "slug-reject"),
        "commit_and_check_output_id MUST return false so output.conversation_id is cleared"
    );
    assert!(
        !fake_home
            .join(".claude")
            .join("projects")
            .join("-home-orca")
            .exists(),
        "rejected project slug MUST NOT create any host directory or file"
    );
    drop(evil_stage);

    // 2. Legitimate brand-new session under `-home-orca-Work-orca` commits cleanly.
    let good_stage = SessionStaging::prepare_with_home_and_workdir(
        HarnessKind::Claude,
        "slug-accept",
        None,
        Some(&fake_home),
        Some(job_workdir),
    )
    .unwrap();
    let good_slug_dir = good_stage.session_dir().join("-home-orca-Work-orca");
    fs::create_dir_all(&good_slug_dir).unwrap();
    fs::write(
        good_slug_dir.join("valid-session-0001.jsonl"),
        "{\"ok\":true}\n",
    )
    .unwrap();
    assert!(good_stage.commit_and_check_output_id(Some("valid-session-0001"), "slug-accept"));
    let committed_file = fake_home
        .join(".claude")
        .join("projects")
        .join("-home-orca-Work-orca")
        .join("valid-session-0001.jsonl");
    assert_eq!(
        fs::read_to_string(&committed_file).unwrap(),
        "{\"ok\":true}\n"
    );
    drop(good_stage);

    // 3. Symlinked workdir allows committing under the canonicalized path slug too.
    #[cfg(unix)]
    {
        let real_proj = fake_home.join("Work").join("real-proj");
        let sym_proj = fake_home.join("Work").join("link-proj");
        fs::create_dir_all(&real_proj).unwrap();
        std::os::unix::fs::symlink(&real_proj, &sym_proj).unwrap();
        let canon_slug = encode_claude_project_slug(&fs::canonicalize(&real_proj).unwrap());
        let sym_stage = SessionStaging::prepare_with_home_and_workdir(
            HarnessKind::Claude,
            "slug-canon",
            None,
            Some(&fake_home),
            Some(&sym_proj),
        )
        .unwrap();
        let canon_dir = sym_stage.session_dir().join(&canon_slug);
        fs::create_dir_all(&canon_dir).unwrap();
        fs::write(
            canon_dir.join("canon-session-0001.jsonl"),
            "{\"canon\":true}\n",
        )
        .unwrap();
        assert!(sym_stage.commit_and_check_output_id(Some("canon-session-0001"), "slug-canon"));
        drop(sym_stage);
    }

    let _ = fs::remove_dir_all(&fake_home);
}

#[test]
fn unseeded_claude_resume_enforces_allowed_slugs_and_single_slug_cap() {
    let raw_home = std::env::temp_dir().join(format!(
        "orca-claude-unseeded-resume-{}",
        uuid::Uuid::new_v4()
    ));
    fs::create_dir_all(&raw_home).unwrap();
    let fake_home = fs::canonicalize(&raw_home).unwrap();
    let job_workdir = Path::new("/home/orca/Work/orca");
    let pruned_id = "pruned-resume-session-0001";

    // 1. Unseeded resume (pruned/non-existent host session ID) MUST refuse committing under
    //    a foreign project slug with zero host writes.
    let foreign_stage = SessionStaging::prepare_with_home_and_workdir(
        HarnessKind::Claude,
        "unseeded-foreign",
        Some(pruned_id),
        Some(&fake_home),
        Some(job_workdir),
    )
    .unwrap();
    assert!(foreign_stage.seeded_claude_slugs.is_empty());
    let foreign_dir = foreign_stage.session_dir().join("-home-orca");
    fs::create_dir_all(&foreign_dir).unwrap();
    fs::write(
        foreign_dir.join(format!("{pruned_id}.jsonl")),
        "{\"poison\":true}\n",
    )
    .unwrap();
    let err = foreign_stage.commit(Some(pruned_id)).unwrap_err();
    assert!(
        matches!(err, HarnessError::InvalidInput(_))
            && err
                .to_string()
                .contains("unexpected project slug '-home-orca'"),
        "unseeded resume under foreign slug must fail with InvalidInput, got: {err:?}"
    );
    assert!(
        !foreign_stage.commit_and_check_output_id(Some(pruned_id), "unseeded-foreign"),
        "commit_and_check_output_id must return false on foreign slug rejection"
    );
    assert!(
        !fake_home
            .join(".claude")
            .join("projects")
            .join("-home-orca")
            .exists(),
        "rejected unseeded resume MUST NOT create any host directory or file"
    );
    drop(foreign_stage);

    // 2. Unseeded resume spanning multiple project slugs MUST be refused with zero host writes
    //    (even when one slug matches `allowed_claude_slugs` or `expected_workdir` is None).
    let multi_stage = SessionStaging::prepare_with_home_and_workdir(
        HarnessKind::Claude,
        "unseeded-multi",
        Some(pruned_id),
        Some(&fake_home),
        Some(job_workdir),
    )
    .unwrap();
    assert!(multi_stage.seeded_claude_slugs.is_empty());
    let allowed_dir = multi_stage.session_dir().join("-home-orca-Work-orca");
    let second_dir = multi_stage.session_dir().join("-home-orca-other");
    fs::create_dir_all(&allowed_dir).unwrap();
    fs::create_dir_all(&second_dir).unwrap();
    fs::write(
        allowed_dir.join(format!("{pruned_id}.jsonl")),
        "{\"one\":true}\n",
    )
    .unwrap();
    fs::write(
        second_dir.join(format!("{pruned_id}.jsonl")),
        "{\"two\":true}\n",
    )
    .unwrap();
    let err = multi_stage.commit(Some(pruned_id)).unwrap_err();
    assert!(
        matches!(err, HarnessError::InvalidInput(_))
            && err.to_string().contains("spanning 2 project slugs (max 1)"),
        "unseeded resume spanning multiple slugs must fail with InvalidInput, got: {err:?}"
    );
    assert!(
        !multi_stage.commit_and_check_output_id(Some(pruned_id), "unseeded-multi"),
        "commit_and_check_output_id must return false on multi-slug rejection"
    );
    assert!(
        !fake_home.join(".claude").join("projects").exists(),
        "multi-slug rejection MUST write zero host files"
    );
    drop(multi_stage);

    // 3. Unseeded resume under a single allowed project slug commits cleanly (create-only).
    let valid_stage = SessionStaging::prepare_with_home_and_workdir(
        HarnessKind::Claude,
        "unseeded-valid",
        Some(pruned_id),
        Some(&fake_home),
        Some(job_workdir),
    )
    .unwrap();
    assert!(valid_stage.seeded_claude_slugs.is_empty());
    let ok_dir = valid_stage.session_dir().join("-home-orca-Work-orca");
    fs::create_dir_all(&ok_dir).unwrap();
    fs::write(
        ok_dir.join(format!("{pruned_id}.jsonl")),
        "{\"recovered\":true}\n",
    )
    .unwrap();
    assert!(valid_stage.commit_and_check_output_id(Some(pruned_id), "unseeded-valid"));
    let committed = fake_home
        .join(".claude")
        .join("projects")
        .join("-home-orca-Work-orca")
        .join(format!("{pruned_id}.jsonl"));
    assert_eq!(
        fs::read_to_string(&committed).unwrap(),
        "{\"recovered\":true}\n"
    );
    drop(valid_stage);

    let _ = fs::remove_dir_all(&fake_home);
}

/// Agy conversation staging edge cases:
/// - Resume when ONLY `conversations/<id>.db` exists on host (no `brain/<id>` yet), creating
///   both `brain/<id>/note.txt` and new `conversations/<id>.db-wal` on Turn 2.
/// - Resume when WAL is active (present in staging): updates BOTH `.db` and `.db-wal`
///   atomically without deleting `.db-wal`.
/// - Resume when host has a symlinked `<id>.db-wal` sidecar: seeding skips it and checkpointed
///   stale WAL cleanup refuses to unlink the symlink or modify its target.
#[cfg(unix)]
#[test]
fn agy_conversations_resume_edge_cases_active_wal_and_symlink_sidecar() {
    let raw_home =
        std::env::temp_dir().join(format!("orca-agy-conv-edges-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&raw_home).unwrap();
    let fake_home = fs::canonicalize(&raw_home).unwrap();
    let agy_dir = fake_home.join(".gemini").join("antigravity-cli");
    let agy_brain = agy_dir.join("brain");
    let agy_convs = agy_dir.join("conversations");
    fs::create_dir_all(&agy_convs).unwrap();

    // 1. Conversations-only host session (no `brain/` dir yet) -> Turn 2 creates `brain/<id>/`
    //    and a new `.db-wal` while updating `.db`.
    let id1 = "agy-conv-only-0001";
    fs::write(agy_convs.join(format!("{id1}.db")), "db-turn-1\n").unwrap();
    let stage1 = SessionStaging::prepare_with_home(
        HarnessKind::Agy,
        "agy-conv-only-resume",
        Some(id1),
        Some(&fake_home),
    )
    .unwrap();
    let convs1 = stage1.agy_conversations_dir().unwrap();
    assert_eq!(
        fs::read_to_string(convs1.join(format!("{id1}.db"))).unwrap(),
        "db-turn-1\n"
    );
    assert!(!stage1.session_dir().join(id1).exists());

    fs::create_dir_all(stage1.session_dir().join(id1)).unwrap();
    fs::write(stage1.session_dir().join(id1).join("note.txt"), "note-2\n").unwrap();
    fs::write(convs1.join(format!("{id1}.db")), "db-turn-2\n").unwrap();
    fs::write(convs1.join(format!("{id1}.db-wal")), "wal-turn-2\n").unwrap();

    let stats1 = stage1.commit(Some(id1)).unwrap();
    assert_eq!(stats1.files_copied, 3);
    assert_eq!(
        fs::read_to_string(agy_brain.join(id1).join("note.txt")).unwrap(),
        "note-2\n"
    );
    assert_eq!(
        fs::read_to_string(agy_convs.join(format!("{id1}.db"))).unwrap(),
        "db-turn-2\n"
    );
    assert_eq!(
        fs::read_to_string(agy_convs.join(format!("{id1}.db-wal"))).unwrap(),
        "wal-turn-2\n"
    );
    drop(stage1);

    // 2. Active WAL still present in staging on Turn 3 -> BOTH `.db` and `.db-wal` are
    //    atomically updated (neither removed).
    let stage2 = SessionStaging::prepare_with_home(
        HarnessKind::Agy,
        "agy-active-wal-resume",
        Some(id1),
        Some(&fake_home),
    )
    .unwrap();
    let convs2 = stage2.agy_conversations_dir().unwrap();
    assert_eq!(
        fs::read_to_string(convs2.join(format!("{id1}.db-wal"))).unwrap(),
        "wal-turn-2\n"
    );
    fs::write(convs2.join(format!("{id1}.db")), "db-turn-3\n").unwrap();
    fs::write(convs2.join(format!("{id1}.db-wal")), "wal-turn-3\n").unwrap();
    let stats2 = stage2.commit(Some(id1)).unwrap();
    assert_eq!(stats2.files_copied, 3);
    assert_eq!(
        fs::read_to_string(agy_convs.join(format!("{id1}.db"))).unwrap(),
        "db-turn-3\n"
    );
    assert_eq!(
        fs::read_to_string(agy_convs.join(format!("{id1}.db-wal"))).unwrap(),
        "wal-turn-3\n"
    );
    drop(stage2);

    // 3. Symlinked host `.db-wal` sidecar: seeding skips it, checkpointed commit updates `.db`
    //    and MUST NOT unlink the symlink or modify its decoy target!
    let id2 = "agy-sym-wal-0002";
    let decoy = fake_home.join("decoy-target.txt");
    fs::write(&decoy, "must-survive\n").unwrap();
    fs::write(agy_convs.join(format!("{id2}.db")), "db2-v1\n").unwrap();
    let sym_wal = agy_convs.join(format!("{id2}.db-wal"));
    std::os::unix::fs::symlink(&decoy, &sym_wal).unwrap();

    let stage3 = SessionStaging::prepare_with_home(
        HarnessKind::Agy,
        "agy-sym-wal-resume",
        Some(id2),
        Some(&fake_home),
    )
    .unwrap();
    let convs3 = stage3.agy_conversations_dir().unwrap();
    assert!(convs3.join(format!("{id2}.db")).is_file());
    assert!(
        !convs3.join(format!("{id2}.db-wal")).exists(),
        "symlinked host .db-wal MUST NOT be seeded into staging"
    );
    fs::write(convs3.join(format!("{id2}.db")), "db2-v2\n").unwrap();
    let stats3 = stage3.commit(Some(id2)).unwrap();
    assert_eq!(stats3.files_copied, 1);
    assert_eq!(
        fs::read_to_string(agy_convs.join(format!("{id2}.db"))).unwrap(),
        "db2-v2\n"
    );
    assert!(
        fs::symlink_metadata(&sym_wal).is_ok_and(|m| m.file_type().is_symlink()),
        "checkpointed stale WAL cleanup MUST NOT unlink a symlinked host .db-wal"
    );
    assert_eq!(fs::read_to_string(&decoy).unwrap(), "must-survive\n");
    drop(stage3);

    let _ = fs::remove_dir_all(&fake_home);
}
