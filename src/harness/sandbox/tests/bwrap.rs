/// Test 1 (Env Scrub — N3 hardened): Spawn `/usr/bin/env` under real `bwrap` strictly INSIDE
/// `EnvVarGuard` while all provider API keys (`GEMINI_API_KEY`, `GOOGLE_API_KEY`,
/// `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`), `ORCA_*`,
/// and a custom `extra_scrub_env_vars` key are live in the parent process environment ->
/// assert NONE appear in child stdout.
#[tokio::test]
async fn bwrap_env_scrub_strips_api_keys_and_orca_vars() {
    let Some(bwrap) = host_bwrap_or_skip() else {
        return;
    };
    let tmp = std::env::temp_dir().join(format!("orca-sandbox-env-{}", uuid::Uuid::new_v4()));
    let fake_home = tmp.join("home");
    let workdir = fake_home.join("Work").join("proj");
    fs::create_dir_all(&workdir).unwrap();

    let (child, argv) = {
        let _env_lock = ENV_TEST_LOCK.lock().unwrap();
        let _guard = EnvVarGuard::set(&[
            ("GEMINI_API_KEY", "test-secret-gemini-key"),
            ("GOOGLE_API_KEY", "test-secret-google-key"),
            ("ANTHROPIC_API_KEY", "test-secret-anthropic-key"),
            ("OPENAI_API_KEY", "test-secret-openai-key"),
            ("OPENROUTER_API_KEY", "test-secret-openrouter-key"),
            ("OLLAMA_API_KEY", "test-secret-ollama-key"),
            ("CUSTOM_BRAIN_API_KEY", "test-secret-custom-brain-key"),
            ("ORCA_TEST_SECRET", "1"),
            ("ORCA_INTERNAL_TOKEN", "should-never-leak"),
        ]);
        let spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Agy,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(bwrap),
            pasta_bin: None,
            config: SandboxConfig {
                extra_scrub_env_vars: vec!["CUSTOM_BRAIN_API_KEY".to_string()],
                ..SandboxConfig::default()
            },
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        let argv = build_bwrap_argv(
            Path::new("/usr/bin/env"),
            &[] as &[&str],
            &spec,
            Some(&fake_home),
        )
        .unwrap();
        let mut cmd = build_sandboxed_command_with_home(
            Path::new("/usr/bin/env"),
            &[] as &[&str],
            &spec,
            Some(&fake_home),
        )
        .unwrap();
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        // N3: `spawn()` MUST execute while `EnvVarGuard` is still active so the parent
        // process actually holds the secret env vars during `fork`/`execve`!
        let child = cmd.spawn().unwrap();
        (child, argv)
    };

    // Verify belt-and-suspenders `--unsetenv` flags were emitted in bwrap argv.
    let argv_strs: Vec<String> = argv
        .iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
    for key in [
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "OLLAMA_API_KEY",
        "CUSTOM_BRAIN_API_KEY",
        "ORCA_TEST_SECRET",
        "ORCA_INTERNAL_TOKEN",
    ] {
        assert!(
            argv_strs.windows(2).any(|w| w == ["--unsetenv", key]),
            "missing bwrap --unsetenv for {key}"
        );
    }

    let out = child.wait_with_output().await.unwrap();
    assert!(
        out.status.success(),
        "env under bwrap failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    for (key, val) in [
        ("GEMINI_API_KEY", "test-secret-gemini-key"),
        ("GOOGLE_API_KEY", "test-secret-google-key"),
        ("ANTHROPIC_API_KEY", "test-secret-anthropic-key"),
        ("OPENAI_API_KEY", "test-secret-openai-key"),
        ("OPENROUTER_API_KEY", "test-secret-openrouter-key"),
        ("OLLAMA_API_KEY", "test-secret-ollama-key"),
        ("CUSTOM_BRAIN_API_KEY", "test-secret-custom-brain-key"),
        ("ORCA_TEST_SECRET", "1"),
        ("ORCA_INTERNAL_TOKEN", "should-never-leak"),
    ] {
        assert!(!stdout.contains(&format!("{key}=")), "leaked {key}");
        if val.len() > 4 {
            assert!(!stdout.contains(val), "leaked secret value for {key}");
        }
    }
    assert!(stdout.contains("CARGO_TARGET_DIR=/tmp/cargo-target"));
    assert!(stdout.contains("TMPDIR=/tmp"));
    assert!(stdout.contains("MISE_CACHE_DIR=/tmp/mise-cache"));

    let _ = fs::remove_dir_all(&tmp);
}

/// Test 2 (Masking & RO Protection): Real `bwrap` penetration proof verifying `~/.config/orca`,
/// `/run/user/<uid>/orca.sock`, `/tmp` secrets, and RO `Plan`/repo dirs are blocked while
/// the assigned `Execute` worktree is readable and writable.
#[tokio::test]
async fn bwrap_masks_orca_secrets_runtime_dir_and_enforces_ro_plan_vs_rw_worktree() {
    let Some(bwrap) = host_bwrap_or_skip() else {
        return;
    };
    let root = std::env::temp_dir().join(format!("orca-sandbox-test-{}", uuid::Uuid::new_v4()));
    let dummy_secret = root.join("dummy_secret.txt");
    let repo_dir = root.join("repo");
    let worktree_dir = root.join("worktree");
    fs::create_dir_all(&repo_dir).unwrap();
    fs::create_dir_all(&worktree_dir).unwrap();
    fs::write(&dummy_secret, "top-secret-dummy-value\n").unwrap();
    fs::write(repo_dir.join("README.md"), "readonly repo content\n").unwrap();
    fs::write(worktree_dir.join("main.rs"), "fn main() {}\n").unwrap();

    let home = PathBuf::from(std::env::var_os("HOME").expect("HOME must be set"));
    let orca_cfg_dir = home.join(".config").join("orca");
    let orca_env_file = orca_cfg_dir.join("env");
    let runtime_sock = PathBuf::from(format!("/run/user/{}/orca.sock", current_euid()));

    // --- Plan mode: repo_dir is strictly READ-ONLY, secrets/sockets are invisible ---
    let plan_spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Agy,
        job_mode: JobMode::Plan,
        exec_workdir: repo_dir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: Some(bwrap.clone()),
        pasta_bin: None,
        config: SandboxConfig::default(),
        session_staging_dir: None,
        empty_history_file: None,
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };

    // 1) Cannot read ~/.config/orca/env (ENOENT) and ~/.config/orca appears empty if present.
    let env_cat = build_sandboxed_command(Path::new("/usr/bin/cat"), &[&orca_env_file], &plan_spec)
        .unwrap()
        .output()
        .await
        .unwrap();
    assert!(
        !env_cat.status.success(),
        "sandbox child MUST NOT read ~/.config/orca/env"
    );
    if fs::symlink_metadata(&orca_cfg_dir).is_ok() {
        let ls_cfg = build_sandboxed_command(
            Path::new("/usr/bin/ls"),
            &[OsStr::new("-A"), orca_cfg_dir.as_os_str()],
            &plan_spec,
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(ls_cfg.status.success());
        assert!(
            ls_cfg.stdout.is_empty(),
            "~/.config/orca must be empty tmpfs inside bwrap, got: {}",
            String::from_utf8_lossy(&ls_cfg.stdout)
        );
    }

    // 2) Cannot see /run/user/<uid>/orca.sock (or anything in /run/user/<uid>).
    let sock_probe = build_sandboxed_command(
        Path::new("/usr/bin/test"),
        &[OsStr::new("-e"), runtime_sock.as_os_str()],
        &plan_spec,
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(
        !sock_probe.status.success(),
        "sandbox child MUST NOT see /run/user/<uid>/orca.sock"
    );

    // 3) If ~/API_KEYS exists, it is masked to /dev/null (0 bytes readable).
    let api_keys = home.join("API_KEYS");
    if fs::symlink_metadata(&api_keys).is_ok_and(|m| m.is_file()) {
        let ak_cat = build_sandboxed_command(Path::new("/usr/bin/cat"), &[&api_keys], &plan_spec)
            .unwrap()
            .output()
            .await
            .unwrap();
        assert!(
            ak_cat.stdout.is_empty(),
            "~/API_KEYS must be masked to /dev/null (0 bytes)"
        );
    }

    // 4) Temp dummy secret outside workdir is invisible (hidden by private --tmpfs /tmp).
    let secret_cat =
        build_sandboxed_command(Path::new("/usr/bin/cat"), &[&dummy_secret], &plan_spec)
            .unwrap()
            .output()
            .await
            .unwrap();
    assert!(
        !secret_cat.status.success(),
        "temp dummy secret outside workdir must not be readable"
    );

    // 5) Plan workdir IS readable, but writing fails with EROFS (Read-only file system).
    let readme_cat = build_sandboxed_command(
        Path::new("/usr/bin/cat"),
        &[repo_dir.join("README.md")],
        &plan_spec,
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(readme_cat.status.success());
    assert_eq!(
        String::from_utf8_lossy(&readme_cat.stdout),
        "readonly repo content\n"
    );

    let ro_touch = build_sandboxed_command(
        Path::new("/usr/bin/touch"),
        &[repo_dir.join("pwn_plan.txt")],
        &plan_spec,
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(
        !ro_touch.status.success(),
        "Plan workdir MUST reject writes"
    );
    let ro_err = String::from_utf8_lossy(&ro_touch.stderr);
    assert!(
        ro_err.contains("Read-only file system"),
        "expected EROFS on Plan write, got stderr: {ro_err}"
    );
    assert!(!repo_dir.join("pwn_plan.txt").exists());

    // --- Execute mode with assigned worktree: worktree is RW, repo_dir stays unwritable ---
    let exec_spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Agy,
        job_mode: JobMode::Execute,
        exec_workdir: worktree_dir.clone(),
        worktree_path: Some(worktree_dir.clone()),
        worktree_git_admin_dir: None,
        bwrap_bin: Some(bwrap),
        pasta_bin: None,
        config: SandboxConfig::default(),
        session_staging_dir: None,
        empty_history_file: None,
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };

    let wt_read = build_sandboxed_command(
        Path::new("/usr/bin/cat"),
        &[worktree_dir.join("main.rs")],
        &exec_spec,
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(wt_read.status.success());
    assert_eq!(String::from_utf8_lossy(&wt_read.stdout), "fn main() {}\n");

    let wt_touch = build_sandboxed_command(
        Path::new("/usr/bin/touch"),
        &[worktree_dir.join("created_in_sandbox.txt")],
        &exec_spec,
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(
        wt_touch.status.success(),
        "Execute worktree MUST be writable: {}",
        String::from_utf8_lossy(&wt_touch.stderr)
    );
    assert!(worktree_dir.join("created_in_sandbox.txt").is_file());

    let repo_touch_exec = build_sandboxed_command(
        Path::new("/usr/bin/touch"),
        &[repo_dir.join("pwn_exec.txt")],
        &exec_spec,
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(
        !repo_touch_exec.status.success(),
        "Execute worktree sandbox MUST NOT write to repo_dir"
    );
    assert!(!repo_dir.join("pwn_exec.txt").exists());

    let _ = fs::remove_dir_all(&root);
}

/// Test 3 (Worktree-over-tmpfs + ephemeral `--tmp-overlay` git admin dir):
/// Verifies `--tmpfs <state_parent>` followed by `--bind <state_parent>/worktrees/job1`
/// makes `job1` writable while `<state_parent>/ledger.db` and sibling `worktrees/job2`
/// are completely invisible, AND proves `git status` works inside `bwrap` while attempts to
/// overwrite `<admin_dir>/commondir` or create `<admin_dir>/config` NEVER mutate host
/// `<repo>/.git/worktrees/<name>`!
#[tokio::test]
async fn bwrap_worktree_over_tmpfs_hides_ledger_siblings_and_isolates_git_admin_overlay() {
    let Some(bwrap) = host_bwrap_or_skip() else {
        return;
    };
    let fake_home = std::env::temp_dir().join(format!("orca-sandbox-wt-{}", uuid::Uuid::new_v4()));
    let state_parent = fake_home.join(".local").join("state").join("orca");
    let worktrees_root = state_parent.join("worktrees");
    let job1 = worktrees_root.join("job1");
    let job2 = worktrees_root.join("job2");
    let repo = fake_home.join("Work").join("demo-repo");

    fs::create_dir_all(&worktrees_root).unwrap();
    fs::create_dir_all(&job2).unwrap();
    fs::create_dir_all(&repo).unwrap();
    fs::write(state_parent.join("ledger.db"), "sqlite-secret-ledger\n").unwrap();
    fs::write(job2.join("sibling.txt"), "sibling-job-secret\n").unwrap();

    let run_git = |args: &[&str]| {
        let out = std::process::Command::new("git")
            .arg("-C")
            .arg(&repo)
            .args(args)
            .env("GIT_AUTHOR_NAME", "Orca Sandbox Test")
            .env("GIT_AUTHOR_EMAIL", "orca@test.local")
            .env("GIT_COMMITTER_NAME", "Orca Sandbox Test")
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
    run_git(&["init", "-b", "main"]);
    fs::write(repo.join("app.rs"), "fn app() {}\n").unwrap();
    run_git(&["add", "-A"]);
    run_git(&["commit", "-m", "init"]);
    run_git(&[
        "worktree",
        "add",
        "-b",
        "orca/job-job1",
        &job1.to_string_lossy(),
        "HEAD",
    ]);

    let admin_dir = fs::canonicalize(repo.join(".git").join("worktrees").join("job1")).unwrap();
    let orig_commondir = fs::read_to_string(admin_dir.join("commondir")).unwrap();
    assert_eq!(
        validate_worktree_git_admin_dir(&admin_dir).unwrap(),
        admin_dir
    );

    // Security validator MUST reject whole `.git`, `.git/worktrees`, `.git/hooks`, AND any
    // fake dir that only contains a `config` file without both `HEAD` and `objects/`!
    assert!(validate_worktree_git_admin_dir(&repo.join(".git")).is_err());
    assert!(validate_worktree_git_admin_dir(&repo.join(".git").join("worktrees")).is_err());
    assert!(validate_worktree_git_admin_dir(&repo.join(".git").join("hooks")).is_err());
    let fake_ssh_wt = fake_home.join(".ssh").join("worktrees").join("fake");
    fs::create_dir_all(&fake_ssh_wt).unwrap();
    fs::write(fake_home.join(".ssh").join("config"), "Host *\n").unwrap();
    fs::write(fake_ssh_wt.join("gitdir"), "/tmp/fake/.git\n").unwrap();
    fs::write(fake_ssh_wt.join("commondir"), "../..\n").unwrap();
    assert!(validate_worktree_git_admin_dir(&fake_ssh_wt).is_err());

    // Cross-check: mismatched `worktree_git_admin_dir` (valid admin dir for job1 paired with
    // a different worktree dir `job2`) MUST be rejected!
    let mismatch_spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Codex,
        job_mode: JobMode::Execute,
        exec_workdir: job2.clone(),
        worktree_path: Some(job2.clone()),
        worktree_git_admin_dir: Some(admin_dir.clone()),
        bwrap_bin: Some(bwrap.clone()),
        pasta_bin: None,
        config: SandboxConfig::default(),
        session_staging_dir: None,
        empty_history_file: None,
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };
    assert!(
        build_bwrap_argv(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &mismatch_spec,
            Some(&fake_home),
        )
        .is_err(),
        "mismatched worktree_git_admin_dir vs worktree_path MUST be rejected"
    );

    let spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Codex,
        job_mode: JobMode::Execute,
        exec_workdir: job1.clone(),
        worktree_path: Some(job1.clone()),
        worktree_git_admin_dir: Some(admin_dir.clone()),
        bwrap_bin: Some(bwrap),
        pasta_bin: None,
        config: SandboxConfig::default(),
        session_staging_dir: None,
        empty_history_file: None,
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };

    // 1) job1 is writable and readable.
    let touch_job1 = build_sandboxed_command_with_home(
        Path::new("/usr/bin/touch"),
        &[job1.join("edited.txt")],
        &spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(
        touch_job1.status.success(),
        "job1 worktree must be writable: {}",
        String::from_utf8_lossy(&touch_job1.stderr)
    );
    assert!(job1.join("edited.txt").is_file());

    // 2) ledger.db inside state_parent is completely invisible (ENOENT).
    let cat_ledger = build_sandboxed_command_with_home(
        Path::new("/usr/bin/cat"),
        &[state_parent.join("ledger.db")],
        &spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(!cat_ledger.status.success());

    // 3) Sibling worktree job2 is completely invisible (ENOENT), and ls worktrees sees ONLY job1.
    let cat_sibling = build_sandboxed_command_with_home(
        Path::new("/usr/bin/cat"),
        &[job2.join("sibling.txt")],
        &spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(!cat_sibling.status.success());

    let ls_wts = build_sandboxed_command_with_home(
        Path::new("/usr/bin/ls"),
        &[OsStr::new("-A"), worktrees_root.as_os_str()],
        &spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(ls_wts.status.success());
    assert_eq!(String::from_utf8_lossy(&ls_wts.stdout).trim(), "job1");

    // 4) `git status --porcelain` inside the worktree SUCCEEDS using the ephemeral overlay,
    //    while `.git/hooks` remains strictly READ-ONLY (EROFS)!
    let git_status = build_sandboxed_command_with_home(
        Path::new("/usr/bin/git"),
        &["status", "--porcelain"],
        &spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(
        git_status.status.success(),
        "git status inside sandboxed worktree failed: {}",
        String::from_utf8_lossy(&git_status.stderr)
    );
    assert!(String::from_utf8_lossy(&git_status.stdout).contains("edited.txt"));

    // 5) CRITICAL #1 REGRESSION: Attempting to overwrite `<admin_dir>/commondir` or create
    //    `<admin_dir>/config` inside `bwrap` NEVER mutates the host `<admin_dir>`!
    let evil_src = job1.join("evil_commondir.txt");
    fs::write(&evil_src, "/tmp/attacker-fake-common\n").unwrap();
    let cp_commondir = build_sandboxed_command_with_home(
        Path::new("/usr/bin/cp"),
        &[
            evil_src.as_os_str(),
            admin_dir.join("commondir").as_os_str(),
        ],
        &spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(cp_commondir.status.success());

    let touch_admin_cfg = build_sandboxed_command_with_home(
        Path::new("/usr/bin/touch"),
        &[admin_dir.join("config")],
        &spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(touch_admin_cfg.status.success());

    // Host `<admin_dir>` MUST remain 100% untouched after `bwrap` exits!
    assert_eq!(
        fs::read_to_string(admin_dir.join("commondir")).unwrap(),
        orig_commondir,
        "sandboxed worker MUST NOT mutate host worktree commondir"
    );
    assert!(
        !admin_dir.join("config").exists(),
        "sandboxed worker MUST NOT create config inside host worktree admin dir"
    );

    let hooks_touch = build_sandboxed_command_with_home(
        Path::new("/usr/bin/touch"),
        &[repo.join(".git").join("hooks").join("evil-hook")],
        &spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(!hooks_touch.status.success());
    assert!(
        String::from_utf8_lossy(&hooks_touch.stderr).contains("Read-only file system"),
        "expected EROFS writing .git/hooks, got: {}",
        String::from_utf8_lossy(&hooks_touch.stderr)
    );
    assert!(!repo.join(".git").join("hooks").join("evil-hook").exists());

    let _ = fs::remove_dir_all(&fake_home);
}

/// Test 4 (N3 hardened): `WorkerSandboxMode::Bwrap` fails closed on missing bwrap binary;
/// `WorkerSandboxMode::Off` still strips `GEMINI_API_KEY`, `GOOGLE_API_KEY`, and `ORCA_*`
/// when `spawn()` runs strictly inside `EnvVarGuard`.
#[tokio::test]
async fn bwrap_mode_fails_closed_when_missing_and_off_still_scrubs_env() {
    let tmp = std::env::temp_dir().join(format!("orca-sandbox-fail-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&tmp).unwrap();

    let fail_spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Claude,
        job_mode: JobMode::Plan,
        exec_workdir: tmp.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: Some(PathBuf::from("/nonexistent/orca-missing-bwrap-binary")),
        pasta_bin: None,
        config: SandboxConfig::default(),
        session_staging_dir: None,
        empty_history_file: None,
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };
    let err =
        build_sandboxed_command(Path::new("/usr/bin/env"), &[] as &[&str], &fail_spec).unwrap_err();
    assert!(
        matches!(err, HarnessError::Unavailable(_)),
        "expected HarnessError::Unavailable, got: {err:?}"
    );

    let fake_home = tmp.join("home");
    fs::create_dir_all(&fake_home).unwrap();
    let off_child = {
        let _env_lock = ENV_TEST_LOCK.lock().unwrap();
        let _guard = EnvVarGuard::set(&[
            ("GEMINI_API_KEY", "secret-in-off-mode"),
            ("GOOGLE_API_KEY", "google-secret-in-off-mode"),
            ("ORCA_OFF_TEST_SECRET", "must-be-scrubbed"),
        ]);
        let off_spec = SandboxSpec {
            mode: WorkerSandboxMode::Off,
            harness: HarnessKind::Agy,
            job_mode: JobMode::Plan,
            exec_workdir: tmp.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: None,
            pasta_bin: None,
            config: SandboxConfig::default(),
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        let mut off_cmd = build_sandboxed_command_with_home(
            Path::new("/usr/bin/env"),
            &[] as &[&str],
            &off_spec,
            Some(&fake_home),
        )
        .unwrap();
        off_cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        // N3: `spawn()` MUST execute while `EnvVarGuard` still holds the secret env vars!
        off_cmd.spawn().unwrap()
    };

    let out = off_child.wait_with_output().await.unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(!stdout.contains("GEMINI_API_KEY="));
    assert!(!stdout.contains("GOOGLE_API_KEY="));
    assert!(!stdout.contains("ORCA_OFF_TEST_SECRET="));
    assert!(!stdout.contains("secret-in-off-mode"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn rejects_ancestor_mount_shadowing_symlink_harness_binds_and_empty_home() {
    let fake_home = std::env::temp_dir().join(format!("orca-sandbox-sec-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(fake_home.join(".config").join("orca")).unwrap();
    fs::create_dir_all(fake_home.join(".local").join("state").join("orca")).unwrap();
    fs::create_dir_all(fake_home.join(".local").join("bin")).unwrap();
    fs::create_dir_all(fake_home.join(".local").join("share").join("keyrings")).unwrap();
    fs::create_dir_all(fake_home.join(".config").join("gh")).unwrap();
    fs::create_dir_all(fake_home.join(".config").join("gcloud")).unwrap();
    fs::write(fake_home.join(".git-credentials"), "secret\n").unwrap();
    fs::create_dir_all(fake_home.join(".cargo")).unwrap();
    fs::write(
        fake_home.join(".cargo").join("credentials.toml"),
        "secret\n",
    )
    .unwrap();
    fs::write(fake_home.join(".npmrc"), "//registry/:_authToken=secret\n").unwrap();
    fs::create_dir_all(fake_home.join("Work").join("proj")).unwrap();

    // HIGH #2: Ancestor directories of masked dirs MUST be rejected in BOTH Plan and Execute!
    for ancestor in [
        fake_home.join(".config"),
        fake_home.join(".local"),
        fake_home.join(".local").join("state"),
        fake_home.clone(),
    ] {
        for job_mode in [JobMode::Plan, JobMode::Execute] {
            let spec = SandboxSpec {
                mode: WorkerSandboxMode::Bwrap,
                harness: HarnessKind::Agy,
                job_mode,
                exec_workdir: ancestor.clone(),
                worktree_path: None,
                worktree_git_admin_dir: None,
                bwrap_bin: None,
                pasta_bin: None,
                config: SandboxConfig::default(),
                session_staging_dir: None,
                empty_history_file: None,
                agy_conversations_staging_dir: None,
                agy_ephemeral_masks_dir: None,
            };
            assert!(
                build_bwrap_argv(
                    Path::new("/usr/bin/true"),
                    &[] as &[&str],
                    &spec,
                    Some(&fake_home),
                )
                .is_err(),
                "expected rejection for ancestor workdir {} in {job_mode:?}",
                ancestor.display()
            );
        }
    }

    // Symlinked active harness root `~/.gemini` MUST FAIL CLOSED (never silently skipped).
    let ok_spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Agy,
        job_mode: JobMode::Plan,
        exec_workdir: fake_home.join("Work").join("proj"),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: None,
        pasta_bin: None,
        config: SandboxConfig::default(),
        session_staging_dir: None,
        empty_history_file: None,
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(
            fake_home.join(".config").join("orca"),
            fake_home.join(".gemini"),
        )
        .unwrap();
        let err = build_bwrap_argv(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &ok_spec,
            Some(&fake_home),
        )
        .unwrap_err();
        assert!(
            matches!(err, HarnessError::InvalidInput(_))
                && err.to_string().contains("symlinked harness path"),
            "symlinked ~/.gemini MUST fail closed, got: {err:?}"
        );
        fs::remove_file(fake_home.join(".gemini")).unwrap();
    }
    let argv: Vec<String> = build_bwrap_argv(
        Path::new("/usr/bin/true"),
        &[] as &[&str],
        &ok_spec,
        Some(&fake_home),
    )
    .unwrap()
    .into_iter()
    .map(|s| s.to_string_lossy().into_owned())
    .collect();
    for extra_dir in [".local/share/keyrings", ".config/gh", ".config/gcloud"] {
        let p = fake_home.join(extra_dir).to_string_lossy().into_owned();
        assert!(
            argv.windows(2).any(|w| w == ["--tmpfs", &p]),
            "missing --tmpfs mask for {p}"
        );
    }
    for extra_file in [".git-credentials", ".cargo/credentials.toml", ".npmrc"] {
        let p = fake_home.join(extra_file).to_string_lossy().into_owned();
        assert!(
            argv.windows(3).any(|w| w == ["--ro-bind", "/dev/null", &p]),
            "missing /dev/null mask for {p}"
        );
    }

    // Empty home_override fails closed; empty env HOME="" resolves via /etc/passwd (never relative!).
    assert!(resolve_effective_home(Some(Path::new(""))).is_err());
    {
        let _env_lock = ENV_TEST_LOCK.lock().unwrap();
        let _guard = EnvVarGuard::set(&[("HOME", "")]);
        let resolved = resolve_effective_home(None).unwrap();
        assert!(resolved.is_absolute() && resolved != Path::new("/"));
    }

    let _ = fs::remove_dir_all(&fake_home);
}

/// HIGH #4 REGRESSION: A harness binary installed in `~/.local/bin/claude` runs cleanly
/// inside `bwrap` while `~/.local/bin/orcad` stays completely hidden (and cannot be re-exposed).
#[cfg(unix)]
#[tokio::test]
async fn bwrap_allows_local_bin_harness_while_hiding_orcad() {
    let Some(bwrap) = host_bwrap_or_skip() else {
        return;
    };
    let fake_home =
        std::env::temp_dir().join(format!("orca-sandbox-lbin-{}", uuid::Uuid::new_v4()));
    let local_bin = fake_home.join(".local").join("bin");
    let workdir = fake_home.join("Work").join("proj");
    fs::create_dir_all(&local_bin).unwrap();
    fs::create_dir_all(&workdir).unwrap();

    let mock_claude = local_bin.join("claude");
    let mock_orcad = local_bin.join("orcad");
    fs::write(
        &mock_claude,
        format!(
            "#!/bin/sh\n\
             if [ -e \"{}\" ]; then echo LEAKED_ORCAD; exit 42; fi\n\
             echo CLAUDE_LOCAL_BIN_OK\n",
            mock_orcad.display()
        ),
    )
    .unwrap();
    fs::write(&mock_orcad, "#!/bin/sh\necho SHOULD_BE_HIDDEN\n").unwrap();
    fs::set_permissions(&mock_claude, fs::Permissions::from_mode(0o755)).unwrap();
    fs::set_permissions(&mock_orcad, fs::Permissions::from_mode(0o755)).unwrap();

    let spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Claude,
        job_mode: JobMode::Plan,
        exec_workdir: workdir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: Some(bwrap),
        pasta_bin: None,
        config: SandboxConfig::default(),
        session_staging_dir: None,
        empty_history_file: None,
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };

    // 1) `~/.local/bin/claude` executes cleanly AND cannot see `~/.local/bin/orcad`!
    let out =
        build_sandboxed_command_with_home(&mock_claude, &[] as &[&str], &spec, Some(&fake_home))
            .unwrap()
            .output()
            .await
            .unwrap();
    assert!(
        out.status.success(),
        "~/.local/bin/claude failed inside bwrap: stdout='{}' stderr='{}'",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "CLAUDE_LOCAL_BIN_OK"
    );

    // 2) `~/.local/bin/orcad` and symlinks inside `~/.local/bin` are NEVER re-exposed!
    assert!(!is_safe_local_bin_harness(&mock_orcad, &fake_home));
    let symlink_harness = local_bin.join("claude-link");
    std::os::unix::fs::symlink(&mock_orcad, &symlink_harness).unwrap();
    assert!(!is_safe_local_bin_harness(&symlink_harness, &fake_home));
    let orcad_out =
        build_sandboxed_command_with_home(&mock_orcad, &[] as &[&str], &spec, Some(&fake_home))
            .unwrap()
            .output()
            .await
            .unwrap();
    assert!(
        !orcad_out.status.success(),
        "~/.local/bin/orcad MUST remain hidden and unexecutable inside bwrap"
    );

    let _ = fs::remove_dir_all(&fake_home);
}

#[test]
fn cross_harness_isolation_masks_other_two_harnesses_and_quarantines_active_sessions() {
    let fake_home = std::env::temp_dir().join(format!("orca-sandbox-xh-{}", uuid::Uuid::new_v4()));
    let workdir = fake_home.join("Work").join("proj");
    fs::create_dir_all(&workdir).unwrap();
    let agy_dir = fake_home.join(".gemini").join("antigravity-cli");
    fs::create_dir_all(agy_dir.join("brain")).unwrap();
    fs::create_dir_all(agy_dir.join("conversations")).unwrap();
    fs::write(agy_dir.join("history.jsonl"), "{\"prompt\":\"old\"}\n").unwrap();
    fs::write(agy_dir.join("conversation_summaries.db"), "old-summary\n").unwrap();
    fs::create_dir_all(fake_home.join(".claude").join("projects")).unwrap();
    fs::create_dir_all(fake_home.join(".claude").join("sessions")).unwrap();
    fs::write(fake_home.join(".claude.json"), "{}\n").unwrap();
    fs::create_dir_all(fake_home.join(".codex").join("sessions")).unwrap();

    let cases = [
        (
            HarnessKind::Agy,
            ".gemini",
            ".gemini/antigravity-cli/brain",
            vec![".claude", ".codex"],
            true,
        ),
        (
            HarnessKind::Claude,
            ".claude",
            ".claude/projects",
            vec![".gemini", ".codex"],
            false,
        ),
        (
            HarnessKind::Codex,
            ".codex",
            ".codex/sessions",
            vec![".gemini", ".claude"],
            true,
        ),
    ];

    let supports_overlay = bwrap_supports_tmp_overlay();

    for (harness, active_dir, active_session_rel, expected_tmpfs, claude_json_masked) in cases {
        let staging =
            SessionStaging::prepare_with_home(harness, "xh-test", None, Some(&fake_home)).unwrap();
        let stage_str = staging.session_dir().to_string_lossy().into_owned();

        // Unstaged (`session_staging_dir: None`): session dir MUST be masked with `--tmpfs`
        // and NEVER directly `--bind` mounted from host!
        let unstaged_spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: None,
            pasta_bin: None,
            config: SandboxConfig::default(),
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        let unstaged_argv: Vec<String> = build_bwrap_argv(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &unstaged_spec,
            Some(&fake_home),
        )
        .unwrap()
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();

        let sess_path = fake_home
            .join(active_session_rel)
            .to_string_lossy()
            .into_owned();
        assert!(
            unstaged_argv
                .windows(2)
                .any(|w| w == ["--tmpfs", &sess_path]),
            "unstaged {harness:?} must mask {sess_path} with --tmpfs"
        );
        assert!(
            !unstaged_argv
                .windows(3)
                .any(|w| w == ["--bind", &sess_path, &sess_path]),
            "host session dir {sess_path} must NEVER be directly --bind mounted"
        );

        // Staged (`session_staging_dir: Some(stage)`): mounts `--bind <stage> <sess_path>`.
        let spec = SandboxSpec {
            session_staging_dir: Some(staging.session_dir().to_path_buf()),
            empty_history_file: Some(staging.empty_history_file().to_path_buf()),
            agy_conversations_staging_dir: staging.agy_conversations_dir().map(Path::to_path_buf),
            agy_ephemeral_masks_dir: staging.agy_ephemeral_masks_dir().map(Path::to_path_buf),
            ..unstaged_spec
        };
        let argv: Vec<String> = build_bwrap_argv(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();

        let active_path = fake_home.join(active_dir).to_string_lossy().into_owned();
        if supports_overlay {
            let overlay_idx = argv
                .windows(4)
                .position(|w| {
                    w == [
                        "--overlay-src",
                        active_path.as_str(),
                        "--tmp-overlay",
                        active_path.as_str(),
                    ]
                })
                .unwrap_or_else(|| {
                    panic!("expected --overlay-src/--tmp-overlay for active harness {harness:?} path {active_path}")
                });
            assert!(
                !argv
                    .windows(3)
                    .any(|w| w == ["--bind", &active_path, &active_path]),
                "active harness config dir {active_path} must use --tmp-overlay instead of RW --bind"
            );
            let sess_idx = argv
                .windows(3)
                .position(|w| w == ["--bind", &stage_str, &sess_path])
                .unwrap_or_else(|| {
                    panic!("expected staging --bind {stage_str} -> {sess_path} on {harness:?}")
                });
            assert!(
                sess_idx > overlay_idx,
                "session staging --bind {sess_path} ({sess_idx}) must follow --tmp-overlay ({overlay_idx})"
            );
        } else {
            assert!(
                argv.windows(3)
                    .any(|w| w == ["--bind", &active_path, &active_path]),
                "expected fallback RW --bind for active harness {harness:?} path {active_path}"
            );
            assert!(
                argv.windows(3)
                    .any(|w| w == ["--bind", &stage_str, &sess_path]),
                "expected fallback staging --bind {stage_str} -> {sess_path} on {harness:?}"
            );
        }
        assert!(
            !argv
                .windows(3)
                .any(|w| w == ["--bind", &sess_path, &sess_path]),
            "host session dir {sess_path} must NEVER be bound directly on {harness:?}"
        );
        if harness == HarnessKind::Agy {
            let agy_convs = agy_dir.join("conversations").to_string_lossy().into_owned();
            let agy_hist = agy_dir.join("history.jsonl").to_string_lossy().into_owned();
            let agy_sum = agy_dir
                .join("conversation_summaries.db")
                .to_string_lossy()
                .into_owned();
            assert!(
                unstaged_argv
                    .windows(2)
                    .any(|w| w == ["--tmpfs", &agy_convs]),
                "unstaged Agy must mask {agy_convs} with --tmpfs"
            );
            assert!(
                !unstaged_argv
                    .windows(3)
                    .any(|w| w == ["--bind", &agy_convs, &agy_convs]),
                "host Agy conversations dir must NEVER be directly --bind mounted"
            );
            assert!(unstaged_argv
                .windows(3)
                .any(|w| w == ["--ro-bind", "/dev/null", &agy_hist]));
            assert!(unstaged_argv
                .windows(3)
                .any(|w| w == ["--ro-bind", "/dev/null", &agy_sum]));

            let conv_stage_str = staging
                .agy_conversations_dir()
                .unwrap()
                .to_string_lossy()
                .into_owned();
            let empty_hist_str = staging.empty_history_file().to_string_lossy().into_owned();
            let mask_sum_str = staging
                .agy_ephemeral_masks_dir()
                .unwrap()
                .join("conversation_summaries.db")
                .to_string_lossy()
                .into_owned();
            assert!(
                argv.windows(3)
                    .any(|w| w == ["--bind", &conv_stage_str, &agy_convs]),
                "staged Agy must bind conversations staging dir onto {agy_convs}"
            );
            assert!(
                !argv
                    .windows(3)
                    .any(|w| w == ["--bind", &agy_convs, &agy_convs]),
                "host Agy conversations dir must NEVER be bound directly"
            );
            assert!(argv
                .windows(3)
                .any(|w| w == ["--bind", &empty_hist_str, &agy_hist]));
            assert!(argv
                .windows(3)
                .any(|w| w == ["--bind", &mask_sum_str, &agy_sum]));
        }
        if harness == HarnessKind::Claude {
            let claude_sess = fake_home
                .join(".claude")
                .join("sessions")
                .to_string_lossy()
                .into_owned();
            assert!(
                argv.windows(2).any(|w| w == ["--tmpfs", &claude_sess]),
                "~/.claude/sessions must ALWAYS be masked with --tmpfs"
            );
            assert!(
                !argv
                    .windows(3)
                    .any(|w| w == ["--bind", &claude_sess, &claude_sess]),
                "~/.claude/sessions must NEVER be bound directly"
            );
        }

        for rel in expected_tmpfs {
            let p = fake_home.join(rel).to_string_lossy().into_owned();
            assert!(
                argv.windows(2).any(|w| w == ["--tmpfs", &p]),
                "expected --tmpfs mask for inactive harness path {p} when running {harness:?}"
            );
            assert!(
                !argv.windows(3).any(|w| w == ["--bind", &p, &p]),
                "inactive harness path {p} must NOT be bound RW when running {harness:?}"
            );
            assert!(
                !argv.windows(2).any(|w| w == ["--tmp-overlay", &p]),
                "inactive harness path {p} must NOT be mounted via --tmp-overlay when running {harness:?}"
            );
        }
        let cj = fake_home
            .join(".claude.json")
            .to_string_lossy()
            .into_owned();
        assert!(
            !argv.windows(3).any(|w| w == ["--bind", &cj, &cj]),
            ".claude.json must NEVER be bound read-write for {harness:?}"
        );
        if claude_json_masked {
            assert!(
                argv.windows(3)
                    .any(|w| w == ["--ro-bind", "/dev/null", &cj]),
                "expected /dev/null mask on .claude.json when running {harness:?}"
            );
        } else {
            assert!(
                !argv
                    .windows(3)
                    .any(|w| w == ["--ro-bind", "/dev/null", &cj]),
                ".claude.json must not be masked when running Claude"
            );
            assert!(
                argv.windows(3).any(|w| w == ["--ro-bind", &cj, &cj]),
                "expected strict --ro-bind on .claude.json when running Claude"
            );
        }
    }

    let _ = fs::remove_dir_all(&fake_home);
}

#[tokio::test]
async fn bwrap_process_group_termination_cleanly_reaps_sandboxed_child() {
    let Some(bwrap) = host_bwrap_or_skip() else {
        return;
    };
    let tmp = std::env::temp_dir().join(format!("orca-sandbox-kill-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&tmp).unwrap();

    let spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Agy,
        job_mode: JobMode::Plan,
        exec_workdir: tmp.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: Some(bwrap),
        pasta_bin: None,
        config: SandboxConfig::default(),
        session_staging_dir: None,
        empty_history_file: None,
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };
    let mut cmd = build_sandboxed_command(Path::new("/usr/bin/sleep"), &["30"], &spec).unwrap();
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.as_std_mut().process_group(0);
    }

    let mut child = cmd.spawn().unwrap();
    let pid = child.id();
    tokio::time::sleep(Duration::from_millis(50)).await;

    let started = Instant::now();
    terminate_process_group(&mut child, pid, Duration::from_millis(200)).await;
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "terminating bwrap process group took too long: {:?}",
        started.elapsed()
    );

    let _ = fs::remove_dir_all(&tmp);
}

/// Verifies both `--tmp-overlay` mode (`--overlay-src ~/.gemini --tmp-overlay ~/.gemini` +
/// quarantined `brain/` via staging `--bind` or `--tmpfs`) and legacy fallback (`--bind
/// ~/.gemini` + mountpoint-pinned `antigravity-cli` & `config` + `--ro-bind` overlays on
/// `settings.json`, `mcp`, `bin`, `builtin`, `GEMINI.md`, `skills`), skipping symlinks cleanly.
#[test]
fn agy_bwrap_argv_ro_binds_regular_settings_json_and_skips_symlinks() {
    let fake_home =
        std::env::temp_dir().join(format!("orca-sandbox-roset-{}", uuid::Uuid::new_v4()));
    let workdir = fake_home.join("Work").join("proj");
    let agy_dir = fake_home.join(".gemini").join("antigravity-cli");
    let brain_dir = agy_dir.join("brain");
    let agy_mcp = agy_dir.join("mcp");
    let agy_bin = agy_dir.join("bin");
    let agy_builtin = agy_dir.join("builtin");
    let cfg_dir = fake_home.join(".gemini").join("config");
    let cfg_skills = cfg_dir.join("skills");
    let cfg_gemini_md = cfg_dir.join("GEMINI.md");
    fs::create_dir_all(&workdir).unwrap();
    fs::create_dir_all(&brain_dir).unwrap();
    fs::create_dir_all(&agy_mcp).unwrap();
    fs::create_dir_all(&agy_bin).unwrap();
    fs::create_dir_all(&agy_builtin).unwrap();
    fs::create_dir_all(&cfg_skills).unwrap();
    fs::write(&cfg_gemini_md, "# global rules\n").unwrap();
    let settings_file = agy_dir.join("settings.json");
    fs::write(&settings_file, r#"{"modelProvider":"antigravity"}"#).unwrap();

    let staging =
        SessionStaging::prepare_with_home(HarnessKind::Agy, "agy-argv", None, Some(&fake_home))
            .unwrap();
    let stage_str = staging.session_dir().to_string_lossy().into_owned();

    let spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Agy,
        job_mode: JobMode::Plan,
        exec_workdir: workdir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: None,
        pasta_bin: None,
        config: SandboxConfig::default(),
        session_staging_dir: Some(staging.session_dir().to_path_buf()),
        empty_history_file: Some(staging.empty_history_file().to_path_buf()),
        agy_conversations_staging_dir: staging.agy_conversations_dir().map(Path::to_path_buf),
        agy_ephemeral_masks_dir: staging.agy_ephemeral_masks_dir().map(Path::to_path_buf),
    };

    let to_strs = |v: Vec<OsString>| -> Vec<String> {
        v.into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect()
    };

    let gemini_str = fake_home.join(".gemini").to_string_lossy().into_owned();
    let agy_dir_str = agy_dir.to_string_lossy().into_owned();
    let cfg_dir_str = cfg_dir.to_string_lossy().into_owned();
    let brain_str = brain_dir.to_string_lossy().into_owned();
    let settings_str = settings_file.to_string_lossy().into_owned();

    // 1. `--tmp-overlay` mode: ephemeral overlay on `~/.gemini`, followed by staging `--bind`
    //    on `brain/` (NEVER direct host `--bind brain brain`).
    let overlay_argv = to_strs(
        build_bwrap_argv_with_tmp_overlay(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &spec,
            Some(&fake_home),
            true,
        )
        .unwrap(),
    );
    let overlay_idx = overlay_argv
        .windows(4)
        .position(|w| {
            w == [
                "--overlay-src",
                gemini_str.as_str(),
                "--tmp-overlay",
                gemini_str.as_str(),
            ]
        })
        .expect("expected --overlay-src ~/.gemini --tmp-overlay ~/.gemini");
    let brain_bind_idx = overlay_argv
        .windows(3)
        .position(|w| w == ["--bind", &stage_str, &brain_str])
        .expect("expected staging --bind <stage> ~/.gemini/antigravity-cli/brain");
    assert!(
        brain_bind_idx > overlay_idx,
        "--bind brain ({brain_bind_idx}) MUST appear AFTER --tmp-overlay ~/.gemini ({overlay_idx})"
    );
    assert!(
        !overlay_argv
            .windows(3)
            .any(|w| w == ["--bind", &brain_str, &brain_str]),
        "host brain dir must NEVER be directly --bind mounted"
    );
    assert!(
        !overlay_argv
            .windows(3)
            .any(|w| w == ["--bind", &gemini_str, &gemini_str]),
        "tmp-overlay mode must not emit RW --bind on ~/.gemini"
    );

    // 2. Legacy fallback (`use_tmp_overlay = false`): `--bind ~/.gemini`, mountpoint-pinned
    //    `antigravity-cli` & `config`, `--ro-bind` overlays on `settings.json`, `mcp`, `bin`,
    //    `builtin`, `GEMINI.md`, `skills`, AND staging `--bind` on `brain/`.
    let fallback_argv = to_strs(
        build_bwrap_argv_with_tmp_overlay(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &spec,
            Some(&fake_home),
            false,
        )
        .unwrap(),
    );
    let rw_idx = fallback_argv
        .windows(3)
        .position(|w| w == ["--bind", &gemini_str, &gemini_str])
        .expect("expected --bind ~/.gemini ~/.gemini");
    let agy_bind_idx = fallback_argv
        .windows(3)
        .position(|w| w == ["--bind", &agy_dir_str, &agy_dir_str])
        .expect("expected --bind ~/.gemini/antigravity-cli ~/.gemini/antigravity-cli");
    let cfg_bind_idx = fallback_argv
        .windows(3)
        .position(|w| w == ["--bind", &cfg_dir_str, &cfg_dir_str])
        .expect("expected --bind ~/.gemini/config ~/.gemini/config");
    assert!(agy_bind_idx > rw_idx);
    assert!(cfg_bind_idx > rw_idx);
    for ro_path in [&settings_file, &agy_mcp, &agy_bin, &agy_builtin] {
        let s = ro_path.to_string_lossy().into_owned();
        let ro_idx = fallback_argv
            .windows(3)
            .position(|w| w == ["--ro-bind", &s, &s])
            .unwrap_or_else(|| panic!("missing fallback --ro-bind for {s}"));
        assert!(ro_idx > agy_bind_idx);
    }
    for ro_path in [&cfg_gemini_md, &cfg_skills] {
        let s = ro_path.to_string_lossy().into_owned();
        let ro_idx = fallback_argv
            .windows(3)
            .position(|w| w == ["--ro-bind", &s, &s])
            .unwrap_or_else(|| panic!("missing fallback --ro-bind for {s}"));
        assert!(ro_idx > cfg_bind_idx);
    }
    let fb_brain_idx = fallback_argv
        .windows(3)
        .position(|w| w == ["--bind", &stage_str, &brain_str])
        .expect("fallback mode must still quarantine brain/ with staging --bind");
    assert!(fb_brain_idx > agy_bind_idx);

    // 3. Symlinked `settings.json` MUST be skipped cleanly, while symlinked `brain/` MUST
    //    fail closed with `HarnessError::InvalidInput`.
    #[cfg(unix)]
    {
        let target = fake_home.join("other.json");
        let decoy_dir = fake_home.join("decoy-brain");
        fs::write(&target, "{}\n").unwrap();
        fs::create_dir_all(&decoy_dir).unwrap();
        fs::remove_file(&settings_file).unwrap();
        std::os::unix::fs::symlink(&target, &settings_file).unwrap();

        let sym_fallback_argv = to_strs(
            build_bwrap_argv_with_tmp_overlay(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &spec,
                Some(&fake_home),
                false,
            )
            .unwrap(),
        );
        assert!(
            !sym_fallback_argv
                .windows(3)
                .any(|w| w == ["--ro-bind", &settings_str, &settings_str]),
            "symlinked settings.json must not be --ro-bind mounted"
        );

        fs::remove_dir(&brain_dir).unwrap();
        std::os::unix::fs::symlink(&decoy_dir, &brain_dir).unwrap();
        for use_overlay in [false, true] {
            let err = build_bwrap_argv_with_tmp_overlay(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &spec,
                Some(&fake_home),
                use_overlay,
            )
            .unwrap_err();
            assert!(
                matches!(err, HarnessError::InvalidInput(_))
                    && err.to_string().contains("symlinked harness path"),
                "symlinked brain dir must fail closed (overlay={use_overlay}), got: {err:?}"
            );
        }
    }

    drop(staging);
    let _ = fs::remove_dir_all(&fake_home);
}

/// Live penetration test: inside real `bwrap`, `agy` CAN read `settings.json` and write
/// transcripts into its staged `brain/` (which land in `SessionStaging` rather than directly
/// mutating host `brain/`), while tampering with `settings.json`, unlinking it, creating
/// nonexistent `GEMINI.md`, or renaming `~/.gemini/antigravity-cli` NEVER mutates the host.
#[tokio::test]
async fn bwrap_agy_settings_json_is_read_only_and_cannot_be_tampered() {
    let Some(bwrap) = host_bwrap_or_skip() else {
        return;
    };
    let raw_home =
        std::env::temp_dir().join(format!("orca-sandbox-roset-live-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&raw_home).unwrap();
    let fake_home = fs::canonicalize(&raw_home).unwrap();
    let workdir = fake_home.join("Work").join("proj");
    let agy_dir = fake_home.join(".gemini").join("antigravity-cli");
    let brain_dir = agy_dir.join("brain");
    fs::create_dir_all(&workdir).unwrap();
    fs::create_dir_all(&brain_dir).unwrap();
    let settings_file = agy_dir.join("settings.json");
    let original = r#"{"modelProvider":"antigravity"}"#;
    fs::write(&settings_file, original).unwrap();

    let staging =
        SessionStaging::prepare_with_home(HarnessKind::Agy, "agy-live", None, Some(&fake_home))
            .unwrap();

    let spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Agy,
        job_mode: JobMode::Plan,
        exec_workdir: workdir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: Some(bwrap),
        pasta_bin: None,
        config: SandboxConfig::default(),
        session_staging_dir: Some(staging.session_dir().to_path_buf()),
        empty_history_file: Some(staging.empty_history_file().to_path_buf()),
        agy_conversations_staging_dir: staging.agy_conversations_dir().map(Path::to_path_buf),
        agy_ephemeral_masks_dir: staging.agy_ephemeral_masks_dir().map(Path::to_path_buf),
    };

    // 1. Reading settings.json succeeds.
    let cat_out = build_sandboxed_command_with_home(
        Path::new("/usr/bin/cat"),
        &[&settings_file],
        &spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(cat_out.status.success());
    assert_eq!(String::from_utf8_lossy(&cat_out.stdout), original);

    // 2. Writing a session transcript inside `~/.gemini/antigravity-cli/brain/` lands ONLY in
    //    private staging (NOT directly on host `brain/`)!
    let brain_transcript = brain_dir.join("session_transcript.json");
    let touch_brain = build_sandboxed_command_with_home(
        Path::new("/usr/bin/touch"),
        &[&brain_transcript],
        &spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(
        touch_brain.status.success(),
        "staged brain/ transcript dir must be writable inside sandbox: {}",
        String::from_utf8_lossy(&touch_brain.stderr)
    );
    assert!(staging
        .session_dir()
        .join("session_transcript.json")
        .is_file());
    assert!(
        !brain_transcript.exists(),
        "writes to staged brain/ must NEVER touch host directly before commit"
    );

    // 3. Overwriting/unlinking `settings.json`, creating nonexistent `GEMINI.md`, or moving
    //    `~/.gemini/antigravity-cli` NEVER mutates host files!
    let tamper_write = build_sandboxed_command_with_home(
        Path::new("/usr/bin/cp"),
        &[brain_transcript.as_os_str(), settings_file.as_os_str()],
        &spec,
        Some(&fake_home),
    )
    .unwrap()
    .stdin(Stdio::null())
    .output()
    .await
    .unwrap();
    let tamper_rm = build_sandboxed_command_with_home(
        Path::new("/usr/bin/rm"),
        &[OsStr::new("-f"), settings_file.as_os_str()],
        &spec,
        Some(&fake_home),
    )
    .unwrap()
    .stdin(Stdio::null())
    .output()
    .await
    .unwrap();
    if bwrap_supports_tmp_overlay() {
        assert!(
            tamper_write.status.success(),
            "tmp-overlay cp should succeed ephemerally inside sandbox: {}",
            String::from_utf8_lossy(&tamper_write.stderr)
        );
        assert!(
            tamper_rm.status.success(),
            "tmp-overlay rm should succeed ephemerally inside sandbox: {}",
            String::from_utf8_lossy(&tamper_rm.stderr)
        );
        let gemini_md = fake_home.join(".gemini").join("GEMINI.md");
        let touch_gemini_md = build_sandboxed_command_with_home(
            Path::new("/usr/bin/touch"),
            &[&gemini_md],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            touch_gemini_md.status.success(),
            "tmp-overlay touch GEMINI.md should succeed ephemerally inside sandbox: {}",
            String::from_utf8_lossy(&touch_gemini_md.stderr)
        );
        assert!(
            !gemini_md.exists(),
            "creating nonexistent ~/.gemini/GEMINI.md MUST NEVER persist to host"
        );
    } else {
        assert!(!tamper_write.status.success());
        assert!(!tamper_rm.status.success());
    }
    assert_eq!(fs::read_to_string(&settings_file).unwrap(), original);

    let moved_agy = fake_home.join(".gemini").join("antigravity-cli.orig");
    let mv_out = build_sandboxed_command_with_home(
        Path::new("/usr/bin/mv"),
        &[agy_dir.as_os_str(), moved_agy.as_os_str()],
        &spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    if !bwrap_supports_tmp_overlay() {
        assert!(!mv_out.status.success());
    }
    assert!(agy_dir.is_dir());
    assert!(!moved_agy.exists());
    assert_eq!(fs::read_to_string(&settings_file).unwrap(), original);

    drop(staging);
    let _ = fs::remove_dir_all(&fake_home);
}

#[test]
fn claude_and_codex_bwrap_argv_ro_binds_config_and_hooks_and_skips_symlinks() {
    let fake_home =
        std::env::temp_dir().join(format!("orca-sandbox-cc-argv-{}", uuid::Uuid::new_v4()));
    let workdir = fake_home.join("Work").join("proj");
    let claude_dir = fake_home.join(".claude");
    let claude_hooks = claude_dir.join("hooks");
    let claude_plugins = claude_dir.join("plugins");
    let claude_agents = claude_dir.join("agents");
    let claude_commands = claude_dir.join("commands");
    let claude_skills = claude_dir.join("skills");
    let claude_projects = claude_dir.join("projects");
    let claude_sessions = claude_dir.join("sessions");
    let claude_plans = claude_dir.join("plans");
    let claude_history = claude_dir.join("history.jsonl");
    let claude_json = fake_home.join(".claude.json");
    let codex_dir = fake_home.join(".codex");
    let codex_hooks = codex_dir.join("hooks");
    let codex_skills = codex_dir.join("skills");
    let codex_sessions = codex_dir.join("sessions");
    let codex_archived = codex_dir.join("archived_sessions");
    let codex_history = codex_dir.join("history.jsonl");
    fs::create_dir_all(&workdir).unwrap();
    for dir in [
        &claude_hooks,
        &claude_plugins,
        &claude_agents,
        &claude_commands,
        &claude_skills,
        &claude_projects,
        &claude_sessions,
        &claude_plans,
        &codex_hooks,
        &codex_skills,
        &codex_sessions,
        &codex_archived,
    ] {
        fs::create_dir_all(dir).unwrap();
    }
    fs::write(&claude_json, "{\"mcpServers\":{}}\n").unwrap();
    fs::write(&claude_history, "{\"display\":\"secret\"}\n").unwrap();
    fs::write(&codex_history, "{\"text\":\"secret\"}\n").unwrap();

    let claude_settings = claude_dir.join("settings.json");
    let claude_local = claude_dir.join("settings.local.json");
    let claude_md = claude_dir.join("CLAUDE.md");
    let codex_config = codex_dir.join("config.toml");
    let codex_hooks_json = codex_dir.join("hooks.json");

    fs::write(&claude_settings, "{}\n").unwrap();
    fs::write(&claude_local, "{}\n").unwrap();
    fs::write(&claude_md, "# instructions\n").unwrap();
    fs::write(&codex_config, "model = \"o3\"\n").unwrap();
    fs::write(&codex_hooks_json, "{}\n").unwrap();

    let claude_staging = SessionStaging::prepare_with_home(
        HarnessKind::Claude,
        "cc-argv-claude",
        None,
        Some(&fake_home),
    )
    .unwrap();
    let codex_staging = SessionStaging::prepare_with_home(
        HarnessKind::Codex,
        "cc-argv-codex",
        None,
        Some(&fake_home),
    )
    .unwrap();

    let to_strs = |v: Vec<OsString>| -> Vec<String> {
        v.into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect()
    };

    let claude_spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Claude,
        job_mode: JobMode::Plan,
        exec_workdir: workdir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: None,
        pasta_bin: None,
        config: SandboxConfig::default(),
        session_staging_dir: Some(claude_staging.session_dir().to_path_buf()),
        empty_history_file: Some(claude_staging.empty_history_file().to_path_buf()),
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };
    let codex_spec = SandboxSpec {
        harness: HarnessKind::Codex,
        session_staging_dir: Some(codex_staging.session_dir().to_path_buf()),
        empty_history_file: Some(codex_staging.empty_history_file().to_path_buf()),
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
        ..claude_spec.clone()
    };

    let claude_dir_str = claude_dir.to_string_lossy().into_owned();
    let claude_json_str = claude_json.to_string_lossy().into_owned();
    let claude_projects_str = claude_projects.to_string_lossy().into_owned();
    let claude_sessions_str = claude_sessions.to_string_lossy().into_owned();
    let claude_plans_str = claude_plans.to_string_lossy().into_owned();
    let claude_history_str = claude_history.to_string_lossy().into_owned();
    let claude_stage_str = claude_staging.session_dir().to_string_lossy().into_owned();
    let claude_empty_hist_str = claude_staging
        .empty_history_file()
        .to_string_lossy()
        .into_owned();
    let codex_dir_str = codex_dir.to_string_lossy().into_owned();
    let codex_sessions_str = codex_sessions.to_string_lossy().into_owned();
    let codex_archived_str = codex_archived.to_string_lossy().into_owned();
    let codex_history_str = codex_history.to_string_lossy().into_owned();
    let codex_stage_str = codex_staging.session_dir().to_string_lossy().into_owned();
    let codex_empty_hist_str = codex_staging
        .empty_history_file()
        .to_string_lossy()
        .into_owned();

    // 1. `--tmp-overlay` mode: ephemeral overlay on config dirs, `--tmpfs` on
    //    `~/.claude/sessions` & state subdirs, staging `--bind` on `projects`/`sessions`
    //    (NEVER direct host `--bind`), empty history `--bind`, and strictly `--ro-bind` on
    //    `~/.claude.json`.
    let claude_overlay_argv = to_strs(
        build_bwrap_argv_with_tmp_overlay(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &claude_spec,
            Some(&fake_home),
            true,
        )
        .unwrap(),
    );
    let claude_ov_idx = claude_overlay_argv
        .windows(4)
        .position(|w| {
            w == [
                "--overlay-src",
                claude_dir_str.as_str(),
                "--tmp-overlay",
                claude_dir_str.as_str(),
            ]
        })
        .expect("expected --overlay-src/--tmp-overlay on ~/.claude");
    assert!(
        !claude_overlay_argv
            .windows(3)
            .any(|w| w == ["--bind", &claude_dir_str, &claude_dir_str]),
        "~/.claude must not be bound RW in --tmp-overlay mode"
    );
    let sess_tmpfs_idx = claude_overlay_argv
        .windows(2)
        .position(|w| w == ["--tmpfs", &claude_sessions_str])
        .expect("expected --tmpfs ~/.claude/sessions");
    assert!(sess_tmpfs_idx > claude_ov_idx);
    assert!(claude_overlay_argv
        .windows(2)
        .any(|w| w == ["--tmpfs", &claude_plans_str]));
    assert!(claude_overlay_argv
        .windows(3)
        .any(|w| w == ["--bind", &claude_empty_hist_str, &claude_history_str]));
    let proj_stage_idx = claude_overlay_argv
        .windows(3)
        .position(|w| w == ["--bind", &claude_stage_str, &claude_projects_str])
        .expect("expected staging --bind for ~/.claude/projects");
    assert!(proj_stage_idx > claude_ov_idx);
    assert!(
        !claude_overlay_argv.windows(3).any(|w| w
            == ["--bind", &claude_projects_str, &claude_projects_str]
            || w == ["--bind", &claude_sessions_str, &claude_sessions_str]),
        "host ~/.claude/projects and ~/.claude/sessions must NEVER be bound directly"
    );
    assert!(
        claude_overlay_argv
            .windows(3)
            .any(|w| w == ["--ro-bind", &claude_json_str, &claude_json_str]),
        "expected strict --ro-bind for ~/.claude.json"
    );
    assert!(
        !claude_overlay_argv
            .windows(3)
            .any(|w| w == ["--bind", &claude_json_str, &claude_json_str]),
        "~/.claude.json must NEVER be bound read-write"
    );

    let codex_overlay_argv = to_strs(
        build_bwrap_argv_with_tmp_overlay(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &codex_spec,
            Some(&fake_home),
            true,
        )
        .unwrap(),
    );
    let codex_ov_idx = codex_overlay_argv
        .windows(4)
        .position(|w| {
            w == [
                "--overlay-src",
                codex_dir_str.as_str(),
                "--tmp-overlay",
                codex_dir_str.as_str(),
            ]
        })
        .expect("expected --overlay-src/--tmp-overlay on ~/.codex");
    let codex_sess_idx = codex_overlay_argv
        .windows(3)
        .position(|w| w == ["--bind", &codex_stage_str, &codex_sessions_str])
        .expect("expected staging --bind for ~/.codex/sessions");
    assert!(codex_sess_idx > codex_ov_idx);
    assert!(!codex_overlay_argv
        .windows(3)
        .any(|w| w == ["--bind", &codex_sessions_str, &codex_sessions_str]));
    assert!(codex_overlay_argv
        .windows(2)
        .any(|w| w == ["--tmpfs", &codex_archived_str]));
    assert!(codex_overlay_argv
        .windows(3)
        .any(|w| w == ["--bind", &codex_empty_hist_str, &codex_history_str]));

    // 2. Legacy fallback (`use_tmp_overlay = false`): `--bind` + expanded `--ro-bind` overlays
    //    (including Claude `plugins`, `agents`, `commands`, `skills` and Codex `skills`),
    //    `~/.claude.json` STILL strictly `--ro-bind`, AND full `--tmpfs`/staging quarantine!
    let claude_fallback_argv = to_strs(
        build_bwrap_argv_with_tmp_overlay(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &claude_spec,
            Some(&fake_home),
            false,
        )
        .unwrap(),
    );
    let claude_rw_idx = claude_fallback_argv
        .windows(3)
        .position(|w| w == ["--bind", &claude_dir_str, &claude_dir_str])
        .expect("expected fallback --bind ~/.claude ~/.claude");
    for ro_path in [
        &claude_settings,
        &claude_local,
        &claude_md,
        &claude_hooks,
        &claude_plugins,
        &claude_agents,
        &claude_commands,
        &claude_skills,
    ] {
        let s = ro_path.to_string_lossy().into_owned();
        let ro_idx = claude_fallback_argv
            .windows(3)
            .position(|w| w == ["--ro-bind", &s, &s])
            .unwrap_or_else(|| panic!("missing fallback --ro-bind for {s}"));
        assert!(
            ro_idx > claude_rw_idx,
            "--ro-bind {s} ({ro_idx}) MUST appear AFTER --bind ~/.claude ({claude_rw_idx})"
        );
    }
    assert!(claude_fallback_argv
        .windows(2)
        .any(|w| w == ["--tmpfs", &claude_sessions_str]));
    assert!(claude_fallback_argv
        .windows(3)
        .any(|w| w == ["--bind", &claude_stage_str, &claude_projects_str]));
    assert!(
        claude_fallback_argv
            .windows(3)
            .any(|w| w == ["--ro-bind", &claude_json_str, &claude_json_str]),
        "fallback mode must also strictly --ro-bind ~/.claude.json"
    );
    assert!(
        !claude_fallback_argv
            .windows(3)
            .any(|w| w == ["--bind", &claude_json_str, &claude_json_str]),
        "fallback mode must NEVER bind ~/.claude.json RW"
    );

    let codex_fallback_argv = to_strs(
        build_bwrap_argv_with_tmp_overlay(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &codex_spec,
            Some(&fake_home),
            false,
        )
        .unwrap(),
    );
    let codex_rw_idx = codex_fallback_argv
        .windows(3)
        .position(|w| w == ["--bind", &codex_dir_str, &codex_dir_str])
        .expect("expected fallback --bind ~/.codex ~/.codex");
    for ro_path in [
        &codex_config,
        &codex_hooks_json,
        &codex_hooks,
        &codex_skills,
    ] {
        let s = ro_path.to_string_lossy().into_owned();
        let ro_idx = codex_fallback_argv
            .windows(3)
            .position(|w| w == ["--ro-bind", &s, &s])
            .unwrap_or_else(|| panic!("missing fallback --ro-bind for {s}"));
        assert!(
            ro_idx > codex_rw_idx,
            "--ro-bind {s} ({ro_idx}) MUST appear AFTER --bind ~/.codex ({codex_rw_idx})"
        );
    }
    assert!(codex_fallback_argv
        .windows(3)
        .any(|w| w == ["--bind", &codex_stage_str, &codex_sessions_str]));

    // 3. Symlinked settings/config/hooks MUST be skipped cleanly, while symlinked session
    //    dirs (`~/.claude/projects`, `~/.codex/sessions`) MUST fail closed!
    #[cfg(unix)]
    {
        let decoy_file = fake_home.join("decoy.txt");
        let decoy_dir = fake_home.join("decoy-dir");
        fs::write(&decoy_file, "decoy\n").unwrap();
        fs::create_dir_all(&decoy_dir).unwrap();
        fs::remove_file(&claude_settings).unwrap();
        fs::remove_dir(&claude_hooks).unwrap();
        fs::remove_file(&claude_json).unwrap();
        fs::remove_file(&codex_config).unwrap();
        std::os::unix::fs::symlink(&decoy_file, &claude_settings).unwrap();
        std::os::unix::fs::symlink(&decoy_dir, &claude_hooks).unwrap();
        std::os::unix::fs::symlink(&decoy_file, &claude_json).unwrap();
        std::os::unix::fs::symlink(&decoy_file, &codex_config).unwrap();

        let claude_sym_fallback = to_strs(
            build_bwrap_argv_with_tmp_overlay(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &claude_spec,
                Some(&fake_home),
                false,
            )
            .unwrap(),
        );
        for skipped in [&claude_settings, &claude_hooks, &claude_json] {
            let s = skipped.to_string_lossy().into_owned();
            assert!(
                !claude_sym_fallback
                    .windows(3)
                    .any(|w| w == ["--ro-bind", &s, &s]),
                "symlinked {s} must not be --ro-bind mounted"
            );
        }

        let codex_sym_fallback = to_strs(
            build_bwrap_argv_with_tmp_overlay(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &codex_spec,
                Some(&fake_home),
                false,
            )
            .unwrap(),
        );
        let codex_cfg_str = codex_config.to_string_lossy().into_owned();
        assert!(
            !codex_sym_fallback
                .windows(3)
                .any(|w| w == ["--ro-bind", &codex_cfg_str, &codex_cfg_str]),
            "symlinked ~/.codex/config.toml must not be --ro-bind mounted"
        );

        fs::remove_dir(&claude_projects).unwrap();
        fs::remove_dir(&codex_sessions).unwrap();
        std::os::unix::fs::symlink(&decoy_dir, &claude_projects).unwrap();
        std::os::unix::fs::symlink(&decoy_dir, &codex_sessions).unwrap();

        for use_overlay in [false, true] {
            let c_err = build_bwrap_argv_with_tmp_overlay(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &claude_spec,
                Some(&fake_home),
                use_overlay,
            )
            .unwrap_err();
            assert!(
                matches!(c_err, HarnessError::InvalidInput(_))
                    && c_err.to_string().contains("symlinked harness path"),
                "symlinked ~/.claude/projects must fail closed (overlay={use_overlay}), got: {c_err:?}"
            );

            let x_err = build_bwrap_argv_with_tmp_overlay(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &codex_spec,
                Some(&fake_home),
                use_overlay,
            )
            .unwrap_err();
            assert!(
                matches!(x_err, HarnessError::InvalidInput(_))
                    && x_err.to_string().contains("symlinked harness path"),
                "symlinked ~/.codex/sessions must fail closed (overlay={use_overlay}), got: {x_err:?}"
            );
        }
    }

    drop(claude_staging);
    drop(codex_staging);
    let _ = fs::remove_dir_all(&fake_home);
}

#[tokio::test]
async fn bwrap_claude_and_codex_configs_and_hooks_are_read_only_and_cannot_be_tampered() {
    let Some(bwrap) = host_bwrap_or_skip() else {
        return;
    };
    let raw_home =
        std::env::temp_dir().join(format!("orca-sandbox-cc-live-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&raw_home).unwrap();
    let fake_home = fs::canonicalize(&raw_home).unwrap();
    let workdir = fake_home.join("Work").join("proj");
    let claude_dir = fake_home.join(".claude");
    let claude_hooks = claude_dir.join("hooks");
    let claude_projects = claude_dir.join("projects");
    let claude_sessions = claude_dir.join("sessions");
    let claude_json = fake_home.join(".claude.json");
    let codex_dir = fake_home.join(".codex");
    let codex_hooks = codex_dir.join("hooks");
    let codex_sessions = codex_dir.join("sessions");
    let gemini_dir = fake_home.join(".gemini");
    let agy_dir = gemini_dir.join("antigravity-cli");
    let agy_brain = agy_dir.join("brain");

    fs::create_dir_all(&workdir).unwrap();
    fs::create_dir_all(&claude_hooks).unwrap();
    fs::create_dir_all(&claude_projects).unwrap();
    fs::create_dir_all(&claude_sessions).unwrap();
    fs::create_dir_all(&codex_hooks).unwrap();
    fs::create_dir_all(&codex_sessions).unwrap();
    fs::create_dir_all(&agy_brain).unwrap();

    let claude_settings = claude_dir.join("settings.json");
    let claude_local = claude_dir.join("settings.local.json");
    let claude_existing_hook = claude_hooks.join("existing.sh");
    let claude_orig = r#"{"hooks":{}}"#;
    let claude_hook_orig = "#!/bin/sh\nexit 0\n";
    let claude_json_orig = r#"{"mcpServers":{}}"#;
    fs::write(&claude_settings, claude_orig).unwrap();
    fs::write(&claude_existing_hook, claude_hook_orig).unwrap();
    fs::write(&claude_json, claude_json_orig).unwrap();
    // Deliberately leave `claude_local` (`~/.claude/settings.local.json`) nonexistent on host!

    let codex_config = codex_dir.join("config.toml");
    let codex_orig = "model = \"o3\"\n";
    fs::write(&codex_config, codex_orig).unwrap();

    let agy_settings = agy_dir.join("settings.json");
    let agy_orig = r#"{"modelProvider":"antigravity"}"#;
    fs::write(&agy_settings, agy_orig).unwrap();

    let claude_staging = SessionStaging::prepare_with_home(
        HarnessKind::Claude,
        "cc-live-claude",
        None,
        Some(&fake_home),
    )
    .unwrap();
    let codex_staging = SessionStaging::prepare_with_home(
        HarnessKind::Codex,
        "cc-live-codex",
        None,
        Some(&fake_home),
    )
    .unwrap();
    let agy_staging =
        SessionStaging::prepare_with_home(HarnessKind::Agy, "cc-live-agy", None, Some(&fake_home))
            .unwrap();

    let claude_spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Claude,
        job_mode: JobMode::Plan,
        exec_workdir: workdir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: Some(bwrap.clone()),
        pasta_bin: None,
        config: SandboxConfig::default(),
        session_staging_dir: Some(claude_staging.session_dir().to_path_buf()),
        empty_history_file: Some(claude_staging.empty_history_file().to_path_buf()),
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };
    let codex_spec = SandboxSpec {
        harness: HarnessKind::Codex,
        session_staging_dir: Some(codex_staging.session_dir().to_path_buf()),
        empty_history_file: Some(codex_staging.empty_history_file().to_path_buf()),
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
        ..claude_spec.clone()
    };
    let agy_spec = SandboxSpec {
        harness: HarnessKind::Agy,
        session_staging_dir: Some(agy_staging.session_dir().to_path_buf()),
        empty_history_file: Some(agy_staging.empty_history_file().to_path_buf()),
        agy_conversations_staging_dir: agy_staging.agy_conversations_dir().map(Path::to_path_buf),
        agy_ephemeral_masks_dir: agy_staging.agy_ephemeral_masks_dir().map(Path::to_path_buf),
        ..claude_spec.clone()
    };

    let payload = workdir.join("payload.txt");
    fs::write(&payload, "pwned\n").unwrap();

    // (e) Writing session transcript files inside `~/.claude/projects/`, `~/.codex/sessions/`,
    //     and `~/.gemini/antigravity-cli/brain/` lands in private staging (NEVER directly on
    //     host), while `~/.claude/sessions/` writes are ephemeral tmpfs and disappear!
    let claude_proj_transcript = claude_projects.join("transcript.jsonl");
    let claude_sess_transcript = claude_sessions.join("session.json");
    let codex_sess_transcript = codex_sessions.join("session.jsonl");
    let agy_brain_transcript = agy_brain.join("transcript.jsonl");

    for (spec, path, staged_expected) in [
        (
            &claude_spec,
            &claude_proj_transcript,
            Some(claude_staging.session_dir().join("transcript.jsonl")),
        ),
        (&claude_spec, &claude_sess_transcript, None),
        (
            &codex_spec,
            &codex_sess_transcript,
            Some(codex_staging.session_dir().join("session.jsonl")),
        ),
        (
            &agy_spec,
            &agy_brain_transcript,
            Some(agy_staging.session_dir().join("transcript.jsonl")),
        ),
    ] {
        let out = build_sandboxed_command_with_home(
            Path::new("/usr/bin/touch"),
            &[path],
            spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            out.status.success(),
            "quarantined session path {} must be writable inside sandbox: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !path.exists(),
            "host session path {} must NEVER be written directly before commit",
            path.display()
        );
        if let Some(staged_path) = staged_expected {
            assert!(
                staged_path.is_file(),
                "expected staged write at {}",
                staged_path.display()
            );
        }
    }

    // (a) Tampering with EXISTING `~/.claude/settings.json`, `~/.claude/hooks/existing.sh`,
    //     `~/.codex/config.toml`, and `~/.gemini/antigravity-cli/settings.json` NEVER persists!
    for (spec, target, expected_body) in [
        (&claude_spec, &claude_settings, claude_orig),
        (&claude_spec, &claude_existing_hook, claude_hook_orig),
        (&codex_spec, &codex_config, codex_orig),
        (&agy_spec, &agy_settings, agy_orig),
    ] {
        let overwrite = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cp"),
            &[payload.as_os_str(), target.as_os_str()],
            spec,
            Some(&fake_home),
        )
        .unwrap()
        .stdin(Stdio::null())
        .output()
        .await
        .unwrap();
        if bwrap_supports_tmp_overlay() {
            assert!(
                overwrite.status.success(),
                "tmp-overlay overwrite of {} should succeed ephemerally inside sandbox: {}",
                target.display(),
                String::from_utf8_lossy(&overwrite.stderr)
            );
        } else {
            assert!(
                !overwrite.status.success(),
                "fallback mode MUST fail overwriting {}",
                target.display()
            );
        }
        assert_eq!(
            fs::read_to_string(target).unwrap(),
            expected_body,
            "tampering with existing {} MUST NEVER persist to host",
            target.display()
        );
    }

    // (c) `mv ~/.gemini/antigravity-cli ~/.gemini/antigravity-cli.orig` NEVER mutates host!
    let agy_moved = gemini_dir.join("antigravity-cli.orig");
    let mv_agy = build_sandboxed_command_with_home(
        Path::new("/usr/bin/mv"),
        &[agy_dir.as_os_str(), agy_moved.as_os_str()],
        &agy_spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    if !bwrap_supports_tmp_overlay() {
        assert!(
            !mv_agy.status.success(),
            "fallback mode MUST fail mv ~/.gemini/antigravity-cli with EBUSY"
        );
    }
    assert!(
        agy_dir.is_dir(),
        "host ~/.gemini/antigravity-cli must remain intact"
    );
    assert!(
        !agy_moved.exists(),
        "host ~/.gemini/antigravity-cli.orig must not exist"
    );
    assert_eq!(fs::read_to_string(&agy_settings).unwrap(), agy_orig);

    // (d) Writing `~/.claude.json` fails with `EROFS` and NEVER mutates host!
    let overwrite_cj = build_sandboxed_command_with_home(
        Path::new("/usr/bin/cp"),
        &[payload.as_os_str(), claude_json.as_os_str()],
        &claude_spec,
        Some(&fake_home),
    )
    .unwrap()
    .stdin(Stdio::null())
    .output()
    .await
    .unwrap();
    assert!(
        !overwrite_cj.status.success(),
        "sandboxed claude MUST NOT overwrite ~/.claude.json"
    );
    assert!(
        String::from_utf8_lossy(&overwrite_cj.stderr).contains("Read-only file system"),
        "expected EROFS overwriting ~/.claude.json, got: {}",
        String::from_utf8_lossy(&overwrite_cj.stderr)
    );
    assert_eq!(fs::read_to_string(&claude_json).unwrap(), claude_json_orig);

    // (b) Creating NONEXISTENT `~/.claude/settings.local.json`, `~/.claude/hooks/new.sh`,
    //     `~/.codex/config.toml`, `~/.codex/hooks/new.sh`, and
    //     `~/.gemini/antigravity-cli/settings.json` NEVER persists to host!
    if bwrap_supports_tmp_overlay() {
        fs::remove_file(&codex_config).unwrap();
        fs::remove_file(&agy_settings).unwrap();
        let claude_new_hook = claude_hooks.join("new.sh");
        let codex_new_hook = codex_hooks.join("new.sh");

        for (spec, absent_target) in [
            (&claude_spec, &claude_local),
            (&claude_spec, &claude_new_hook),
            (&codex_spec, &codex_config),
            (&codex_spec, &codex_new_hook),
            (&agy_spec, &agy_settings),
        ] {
            assert!(!absent_target.exists());
            let create_out = build_sandboxed_command_with_home(
                Path::new("/usr/bin/cp"),
                &[payload.as_os_str(), absent_target.as_os_str()],
                spec,
                Some(&fake_home),
            )
            .unwrap()
            .stdin(Stdio::null())
            .output()
            .await
            .unwrap();
            assert!(
                create_out.status.success(),
                "tmp-overlay create of {} should succeed ephemerally inside sandbox: {}",
                absent_target.display(),
                String::from_utf8_lossy(&create_out.stderr)
            );
            assert!(
                !absent_target.exists(),
                "creating nonexistent {} inside --tmp-overlay MUST NEVER persist to host",
                absent_target.display()
            );
        }
    }

    drop(claude_staging);
    drop(codex_staging);
    drop(agy_staging);
    let _ = fs::remove_dir_all(&fake_home);
}

#[tokio::test]
async fn auto_mode_fails_closed_for_execute_falls_back_for_plan_and_bwrap_unshares_ipc_uts() {
    let tmp = std::env::temp_dir().join(format!("orca-sandbox-auto-{}", uuid::Uuid::new_v4()));
    let fake_home = tmp.join("home");
    let workdir = fake_home.join("Work").join("proj");
    fs::create_dir_all(&workdir).unwrap();

    let missing_bwrap = PathBuf::from("/nonexistent/orca-missing-bwrap-for-auto");

    // 1. Auto + Execute when bwrap unavailable MUST fail closed with SandboxUnavailable.
    let exec_auto_spec = SandboxSpec {
        mode: WorkerSandboxMode::Auto,
        harness: HarnessKind::Claude,
        job_mode: JobMode::Execute,
        exec_workdir: workdir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: Some(missing_bwrap.clone()),
        pasta_bin: None,
        config: SandboxConfig::default(),
        session_staging_dir: None,
        empty_history_file: None,
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };
    let err = build_sandboxed_command_with_home(
        Path::new("/usr/bin/env"),
        &[] as &[&str],
        &exec_auto_spec,
        Some(&fake_home),
    )
    .unwrap_err();
    assert!(
        matches!(err, HarnessError::SandboxUnavailable(_)),
        "expected HarnessError::SandboxUnavailable in Auto+Execute, got: {err:?}"
    );
    let msg = err.to_string();
    assert!(
        msg.contains("bubblewrap") && msg.contains("worker_sandbox"),
        "error message should guide user to install bubblewrap or opt into worker_sandbox=off: {msg}"
    );

    // 2. Auto + Plan when bwrap unavailable falls back to direct execution with full env scrubbing.
    let plan_child = {
        let _env_lock = ENV_TEST_LOCK.lock().unwrap();
        let _guard = EnvVarGuard::set(&[
            ("GEMINI_API_KEY", "plan-fallback-secret"),
            ("GITHUB_TOKEN", "plan-fallback-gh-token"),
            ("ORCA_AUTO_PLAN_SECRET", "plan-fallback-orca"),
        ]);
        let plan_auto_spec = SandboxSpec {
            job_mode: JobMode::Plan,
            ..exec_auto_spec.clone()
        };
        let mut cmd = build_sandboxed_command_with_home(
            Path::new("/usr/bin/env"),
            &[] as &[&str],
            &plan_auto_spec,
            Some(&fake_home),
        )
        .expect("Auto+Plan should fall back cleanly when bwrap is unavailable");
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        cmd.spawn().unwrap()
    };
    let out = plan_child.wait_with_output().await.unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(!stdout.contains("GEMINI_API_KEY="));
    assert!(!stdout.contains("GITHUB_TOKEN="));
    assert!(!stdout.contains("ORCA_AUTO_PLAN_SECRET="));

    // 3. `build_bwrap_argv` includes `--unshare-pid`, `--unshare-ipc`, and `--unshare-uts` before `--`.
    let bwrap_spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        ..exec_auto_spec
    };
    let argv: Vec<String> = build_bwrap_argv(
        Path::new("/usr/bin/true"),
        &[] as &[&str],
        &bwrap_spec,
        Some(&fake_home),
    )
    .unwrap()
    .into_iter()
    .map(|s| s.to_string_lossy().into_owned())
    .collect();
    let sep_idx = argv.iter().position(|a| a == "--").unwrap();
    for flag in ["--unshare-pid", "--unshare-ipc", "--unshare-uts"] {
        let idx = argv
            .iter()
            .position(|a| a == flag)
            .unwrap_or_else(|| panic!("missing {flag} in bwrap argv"));
        assert!(idx < sep_idx, "{flag} must precede `--` separator");
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn no_worktree_execute_bwrap_argv_ro_binds_dot_git_hooks_and_config_and_skips_symlinks() {
    let raw_home =
        std::env::temp_dir().join(format!("orca-sandbox-nowt-argv-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&raw_home).unwrap();
    let fake_home = fs::canonicalize(&raw_home).unwrap();
    let repo = fake_home.join("Work").join("repo");
    let dot_git = repo.join(".git");
    let hooks = dot_git.join("hooks");
    let config = dot_git.join("config");
    fs::create_dir_all(&hooks).unwrap();
    fs::write(&config, "[core]\n\tbare = false\n").unwrap();

    let spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Claude,
        job_mode: JobMode::Execute,
        exec_workdir: repo.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: None,
        pasta_bin: None,
        config: SandboxConfig::default(),
        session_staging_dir: None,
        empty_history_file: None,
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };

    let argv: Vec<String> = build_bwrap_argv(
        Path::new("/usr/bin/true"),
        &[] as &[&str],
        &spec,
        Some(&fake_home),
    )
    .unwrap()
    .into_iter()
    .map(|s| s.to_string_lossy().into_owned())
    .collect();

    let repo_str = repo.to_string_lossy().into_owned();
    let dot_git_str = dot_git.to_string_lossy().into_owned();

    // 1. Real `.git` directory is overlaid `--ro-bind <repo>/.git <repo>/.git` strictly AFTER
    //    `--bind <repo> <repo>` (making `.git` itself an RO mountpoint).
    let rw_idx = argv
        .windows(3)
        .position(|w| w == ["--bind", &repo_str, &repo_str])
        .expect("expected --bind <repo> <repo>");
    let dot_git_ro_idx = argv
        .windows(3)
        .position(|w| w == ["--ro-bind", &dot_git_str, &dot_git_str])
        .expect("expected --ro-bind <repo>/.git <repo>/.git");
    assert!(dot_git_ro_idx > rw_idx);

    // 2. Regular `.git` file (e.g. gitdir pointer / submodule) is ALSO bound strictly `--ro-bind`.
    fs::remove_dir_all(&dot_git).unwrap();
    fs::write(&dot_git, "gitdir: ../real.git\n").unwrap();
    let file_argv: Vec<String> = build_bwrap_argv(
        Path::new("/usr/bin/true"),
        &[] as &[&str],
        &spec,
        Some(&fake_home),
    )
    .unwrap()
    .into_iter()
    .map(|s| s.to_string_lossy().into_owned())
    .collect();
    let file_rw_idx = file_argv
        .windows(3)
        .position(|w| w == ["--bind", &repo_str, &repo_str])
        .expect("expected --bind <repo> <repo>");
    let file_ro_idx = file_argv
        .windows(3)
        .position(|w| w == ["--ro-bind", &dot_git_str, &dot_git_str])
        .expect("expected --ro-bind on regular .git file");
    assert!(file_ro_idx > file_rw_idx);

    // 3. Symlinked `.git` MUST be skipped cleanly.
    #[cfg(unix)]
    {
        let decoy = fake_home.join("decoy-git");
        fs::create_dir_all(&decoy).unwrap();
        fs::remove_file(&dot_git).unwrap();
        std::os::unix::fs::symlink(&decoy, &dot_git).unwrap();

        let sym_argv: Vec<String> = build_bwrap_argv(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
        assert!(
            !sym_argv
                .windows(3)
                .any(|w| w == ["--ro-bind", &dot_git_str, &dot_git_str]),
            "symlinked .git must not be --ro-bind mounted"
        );
    }

    let _ = fs::remove_dir_all(&fake_home);
}

#[tokio::test]
async fn bwrap_no_worktree_execute_protects_dot_git_hooks_and_config() {
    let Some(bwrap) = host_bwrap_or_skip() else {
        return;
    };
    let raw_home =
        std::env::temp_dir().join(format!("orca-sandbox-nowt-live-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&raw_home).unwrap();
    let fake_home = fs::canonicalize(&raw_home).unwrap();
    let repo = fake_home.join("Work").join("unborn-repo");
    fs::create_dir_all(&repo).unwrap();

    let init_out = std::process::Command::new("git")
        .arg("-C")
        .arg(&repo)
        .args(["init", "-b", "main"])
        .output()
        .unwrap();
    assert!(init_out.status.success());

    let dot_git = repo.join(".git");
    let hooks_dir = dot_git.join("hooks");
    let git_config = dot_git.join("config");
    let config_worktree = dot_git.join("config.worktree");
    assert!(hooks_dir.is_dir());
    assert!(git_config.is_file());
    assert!(!config_worktree.exists());
    let orig_config = fs::read_to_string(&git_config).unwrap();

    let spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Claude,
        job_mode: JobMode::Execute,
        exec_workdir: repo.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: Some(bwrap),
        pasta_bin: None,
        config: SandboxConfig::default(),
        session_staging_dir: None,
        empty_history_file: None,
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };

    // 1. Normal workspace files remain writable and `git status` keeps working.
    let src_file = repo.join("app.rs");
    let touch_src = build_sandboxed_command_with_home(
        Path::new("/usr/bin/touch"),
        &[&src_file],
        &spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(touch_src.status.success());
    assert!(src_file.is_file());

    let git_status = build_sandboxed_command_with_home(
        Path::new("/usr/bin/git"),
        &["status", "--porcelain"],
        &spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(
        git_status.status.success(),
        "git status must keep working with RO .git: {}",
        String::from_utf8_lossy(&git_status.stderr)
    );
    assert!(String::from_utf8_lossy(&git_status.stdout).contains("app.rs"));

    // 2. HIGH-1: Renaming `.git` (`mv .git .git.orig`) fails with EBUSY (mountpoint).
    let dot_git_orig = repo.join(".git.orig");
    let mv_git = build_sandboxed_command_with_home(
        Path::new("/usr/bin/mv"),
        &[dot_git.as_os_str(), dot_git_orig.as_os_str()],
        &spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(
        !mv_git.status.success(),
        "no-worktree execute sandbox MUST NOT rename .git"
    );
    let mv_err = String::from_utf8_lossy(&mv_git.stderr);
    assert!(
        mv_err.contains("Device or resource busy") || mv_err.contains("Read-only file system"),
        "expected EBUSY (or EROFS) renaming .git, got: {mv_err}"
    );
    assert!(dot_git.is_dir());
    assert!(!dot_git_orig.exists());

    // 3. Writing `.git/hooks/post-checkout` AND creating absent `.git/config.worktree` fail
    //    with EROFS and never create either file.
    let hook_file = hooks_dir.join("post-checkout");
    for target in [&hook_file, &config_worktree] {
        let touch_target = build_sandboxed_command_with_home(
            Path::new("/usr/bin/touch"),
            &[target],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            !touch_target.status.success(),
            "no-worktree execute sandbox MUST NOT create {}",
            target.display()
        );
        assert!(
            String::from_utf8_lossy(&touch_target.stderr).contains("Read-only file system"),
            "expected EROFS creating {}, got: {}",
            target.display(),
            String::from_utf8_lossy(&touch_target.stderr)
        );
        assert!(!target.exists());
    }

    // 4. Overwriting `.git/config` fails with EROFS and leaves host `.git/config` untouched.
    let overwrite_cfg = build_sandboxed_command_with_home(
        Path::new("/usr/bin/cp"),
        &[src_file.as_os_str(), git_config.as_os_str()],
        &spec,
        Some(&fake_home),
    )
    .unwrap()
    .stdin(Stdio::null())
    .output()
    .await
    .unwrap();
    assert!(
        !overwrite_cfg.status.success(),
        "no-worktree execute sandbox MUST NOT overwrite .git/config"
    );
    assert!(
        String::from_utf8_lossy(&overwrite_cfg.stderr).contains("Read-only file system"),
        "expected EROFS overwriting .git/config, got: {}",
        String::from_utf8_lossy(&overwrite_cfg.stderr)
    );
    assert_eq!(fs::read_to_string(&git_config).unwrap(), orig_config);

    let _ = fs::remove_dir_all(&fake_home);
}

/// Live `bwrap` cross-session read quarantine: pre-populates foreign Claude sessions, `.key`
/// files, `memory/MEMORY.md`, `history.jsonl`, cross-session state subdirs, Codex rollouts &
/// `history.jsonl`, and Agy coordinator `board.jsonl` / `persistent_terminals` / `worktrees`
/// on fake host -> proves NONE are readable inside `bwrap` (ENOENT / 0-byte empty) and that
/// `SessionStaging` itself is invisible at its host path.
#[tokio::test]
async fn bwrap_cross_session_read_quarantine_blocks_foreign_sessions_keys_memory_and_history() {
    let Some(bwrap) = host_bwrap_or_skip() else {
        return;
    };
    let raw_home =
        std::env::temp_dir().join(format!("orca-sandbox-readq-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&raw_home).unwrap();
    let fake_home = fs::canonicalize(&raw_home).unwrap();
    let workdir = fake_home.join("Work").join("proj");
    fs::create_dir_all(&workdir).unwrap();

    // Populate sensitive host Claude state.
    let claude_dir = fake_home.join(".claude");
    let claude_sessions = claude_dir.join("sessions");
    let claude_key = claude_sessions.join("12345.deadbeef.key");
    let claude_mem_dir = claude_dir
        .join("projects")
        .join("-home-orca")
        .join("memory");
    let claude_mem = claude_mem_dir.join("MEMORY.md");
    let claude_other_dir = claude_dir.join("projects").join("-home-orca-Work-orca");
    let claude_other = claude_other_dir.join("other-session.jsonl");
    let claude_history = claude_dir.join("history.jsonl");
    let claude_daemon_key = claude_dir.join("daemon").join("control.key");
    let claude_session_env = claude_dir.join("session-env").join("prev-uuid").join("env");
    let claude_daemon_log = claude_dir.join("daemon.log");
    fs::create_dir_all(&claude_sessions).unwrap();
    fs::create_dir_all(&claude_mem_dir).unwrap();
    fs::create_dir_all(&claude_other_dir).unwrap();
    fs::create_dir_all(claude_daemon_key.parent().unwrap()).unwrap();
    fs::create_dir_all(claude_session_env.parent().unwrap()).unwrap();
    fs::write(&claude_key, "live-claude-session-secret-key\n").unwrap();
    fs::write(&claude_mem, "private-user-memory-secret\n").unwrap();
    fs::write(&claude_other, "{\"msg\":\"foreign-claude-turn\"}\n").unwrap();
    let claude_hist_orig = "{\"display\":\"secret prior claude prompt\"}\n";
    fs::write(&claude_history, claude_hist_orig).unwrap();
    fs::write(&claude_daemon_key, "claude-daemon-control-key-secret\n").unwrap();
    fs::write(&claude_session_env, "SECRET_ENV=1\n").unwrap();
    let claude_daemon_log_orig = "sensitive daemon log entry\n";
    fs::write(&claude_daemon_log, claude_daemon_log_orig).unwrap();
    let mut claude_state_files = Vec::new();
    for sub in CLAUDE_QUARANTINE_SUBDIRS {
        let sub_dir = claude_dir.join(sub);
        fs::create_dir_all(&sub_dir).unwrap();
        let f = sub_dir.join("secret.txt");
        fs::write(&f, format!("secret-in-{sub}\n")).unwrap();
        claude_state_files.push(f);
    }

    // Populate sensitive host Codex state.
    let codex_dir = fake_home.join(".codex");
    let codex_date_dir = codex_dir
        .join("sessions")
        .join("2026")
        .join("12")
        .join("01");
    let codex_other = codex_date_dir.join("rollout-2026-12-01-other-codex-0001.jsonl");
    let codex_archived = codex_dir
        .join("archived_sessions")
        .join("rollout-2026-12-01-archived-codex-0001.jsonl");
    let codex_history = codex_dir.join("history.jsonl");
    let codex_memory = codex_dir.join("memories").join("mem.md");
    let codex_state_sqlite = codex_dir.join("state_1.sqlite");
    let codex_logs_sqlite = codex_dir.join("logs_1.sqlite-wal");
    fs::create_dir_all(&codex_date_dir).unwrap();
    fs::create_dir_all(codex_archived.parent().unwrap()).unwrap();
    fs::create_dir_all(codex_memory.parent().unwrap()).unwrap();
    fs::write(&codex_other, "{\"msg\":\"foreign-codex-turn\"}\n").unwrap();
    fs::write(&codex_archived, "{\"msg\":\"archived-codex-turn\"}\n").unwrap();
    let codex_hist_orig = "{\"text\":\"secret prior codex prompt\"}\n";
    fs::write(&codex_history, codex_hist_orig).unwrap();
    fs::write(&codex_memory, "secret codex cross-session memory\n").unwrap();
    fs::write(&codex_state_sqlite, "sqlite-secret-codex-state\n").unwrap();
    fs::write(&codex_logs_sqlite, "sqlite-secret-codex-logs\n").unwrap();
    let mut codex_state_files = Vec::new();
    for sub in CODEX_QUARANTINE_SUBDIRS {
        let sub_dir = codex_dir.join(sub);
        fs::create_dir_all(&sub_dir).unwrap();
        let f = sub_dir.join("secret.txt");
        fs::write(&f, format!("secret-in-codex-{sub}\n")).unwrap();
        codex_state_files.push(f);
    }

    // Populate sensitive host Agy state.
    let agy_dir = fake_home.join(".gemini").join("antigravity-cli");
    let agy_coord_dir = agy_dir.join("brain").join("coordinator-conv");
    let agy_board = agy_coord_dir.join("board.jsonl");
    let agy_foreign_conv = agy_dir.join("conversations").join("foreign.db");
    let agy_term = agy_dir.join("persistent_terminals").join("term.log");
    let agy_wt = agy_dir.join("worktrees").join("wt1").join("secret.txt");
    let agy_daemon_sock = agy_dir.join("daemon").join("sock");
    let agy_cache_file = agy_dir.join("cache").join("last_conversations.json");
    let agy_ann_file = agy_dir.join("annotations").join("a.json");
    let agy_implicit_file = agy_dir.join("implicit").join("x.pb");
    let agy_history = agy_dir.join("history.jsonl");
    let agy_hist_orig = "{\"prompt\":\"secret prior agy prompt\"}\n";
    fs::create_dir_all(&agy_coord_dir).unwrap();
    fs::create_dir_all(agy_foreign_conv.parent().unwrap()).unwrap();
    fs::create_dir_all(agy_term.parent().unwrap()).unwrap();
    fs::create_dir_all(agy_wt.parent().unwrap()).unwrap();
    fs::create_dir_all(agy_daemon_sock.parent().unwrap()).unwrap();
    fs::create_dir_all(agy_cache_file.parent().unwrap()).unwrap();
    fs::create_dir_all(agy_ann_file.parent().unwrap()).unwrap();
    fs::create_dir_all(agy_implicit_file.parent().unwrap()).unwrap();
    fs::write(&agy_board, "{\"seq\":1,\"text\":\"secret-board\"}\n").unwrap();
    fs::write(&agy_foreign_conv, "sqlite-secret-foreign-agy-conv\n").unwrap();
    fs::write(&agy_term, "secret-terminal-log\n").unwrap();
    fs::write(&agy_wt, "secret-worktree-file\n").unwrap();
    fs::write(&agy_daemon_sock, "secret-agy-daemon-token\n").unwrap();
    fs::write(&agy_cache_file, "{\"last\":\"secret-conv-id\"}\n").unwrap();
    fs::write(&agy_ann_file, "{\"annotation\":\"secret\"}\n").unwrap();
    fs::write(&agy_implicit_file, "secret-implicit-proto\n").unwrap();
    fs::write(&agy_history, agy_hist_orig).unwrap();
    let mut agy_state_files = Vec::new();
    for sub in AGY_QUARANTINE_SUBDIRS {
        let sub_dir = agy_dir.join(sub);
        fs::create_dir_all(&sub_dir).unwrap();
        let f = sub_dir.join("secret.txt");
        fs::write(&f, format!("secret-in-agy-{sub}\n")).unwrap();
        agy_state_files.push(f);
    }
    let mut agy_mask_targets: Vec<(PathBuf, String)> = Vec::new();
    for rel_file in AGY_EPHEMERAL_MASK_FILES {
        let p = agy_dir.join(rel_file);
        let orig = format!("secret-host-{rel_file}\n");
        fs::write(&p, &orig).unwrap();
        agy_mask_targets.push((p, orig));
    }

    let no_pasta_cfg = SandboxConfig {
        isolate_worker_loopback: false,
        ..SandboxConfig::default()
    };

    // --- Claude read quarantine ---
    let claude_staging = SessionStaging::prepare_with_home(
        HarnessKind::Claude,
        "readq-claude",
        None,
        Some(&fake_home),
    )
    .unwrap();
    let claude_spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Claude,
        job_mode: JobMode::Plan,
        exec_workdir: workdir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: Some(bwrap.clone()),
        pasta_bin: None,
        config: no_pasta_cfg.clone(),
        session_staging_dir: Some(claude_staging.session_dir().to_path_buf()),
        empty_history_file: Some(claude_staging.empty_history_file().to_path_buf()),
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };

    for unreadable in [
        &claude_key,
        &claude_mem,
        &claude_other,
        &claude_daemon_key,
        &claude_session_env,
        &codex_other,
        &agy_board,
    ]
    .into_iter()
    .chain(claude_state_files.iter())
    {
        let out = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cat"),
            &[unreadable],
            &claude_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            !out.status.success(),
            "Claude sandbox MUST NOT read {}",
            unreadable.display()
        );
    }

    // Claude daemon.log is masked with `--ro-bind /dev/null`, which returns EACCES under
    // MS_NODEV or 0-byte EOF — leaking 0 bytes in both cases — and host remains untouched.
    let cat_dlog = build_sandboxed_command_with_home(
        Path::new("/usr/bin/cat"),
        &[&claude_daemon_log],
        &claude_spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(
        cat_dlog.stdout.is_empty(),
        "Claude daemon.log must read empty inside bwrap"
    );
    assert_eq!(
        fs::read_to_string(&claude_daemon_log).unwrap(),
        claude_daemon_log_orig
    );

    // Claude history.jsonl reads 0 bytes AND appending succeeds without touching host.
    let cat_chist = build_sandboxed_command_with_home(
        Path::new("/usr/bin/cat"),
        &[&claude_history],
        &claude_spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(cat_chist.status.success());
    assert!(
        cat_chist.stdout.is_empty(),
        "Claude history.jsonl must read empty inside bwrap"
    );
    let append_chist = build_sandboxed_command_with_home(
        Path::new("/bin/sh"),
        &[
            OsStr::new("-c"),
            OsStr::new("printf 'worker-turn\\n' >> \"$1\""),
            OsStr::new("_"),
            claude_history.as_os_str(),
        ],
        &claude_spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(
        append_chist.status.success(),
        "appending to quarantined Claude history.jsonl should not error: {}",
        String::from_utf8_lossy(&append_chist.stderr)
    );
    assert_eq!(
        fs::read_to_string(&claude_history).unwrap(),
        claude_hist_orig
    );

    // Staging root itself is invisible inside bwrap (masked by `--tmpfs ~/.local/state/orca`).
    let probe_stage = build_sandboxed_command_with_home(
        Path::new("/usr/bin/test"),
        &[OsStr::new("-e"), claude_staging.staging_root().as_os_str()],
        &claude_spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(
        !probe_stage.status.success(),
        "staging root must be invisible at its host path inside bwrap"
    );
    drop(claude_staging);

    // --- Codex read quarantine ---
    let codex_staging = SessionStaging::prepare_with_home(
        HarnessKind::Codex,
        "readq-codex",
        None,
        Some(&fake_home),
    )
    .unwrap();
    let codex_spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Codex,
        job_mode: JobMode::Plan,
        exec_workdir: workdir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: Some(bwrap.clone()),
        pasta_bin: None,
        config: no_pasta_cfg.clone(),
        session_staging_dir: Some(codex_staging.session_dir().to_path_buf()),
        empty_history_file: Some(codex_staging.empty_history_file().to_path_buf()),
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };
    for unreadable in [
        &codex_other,
        &codex_archived,
        &codex_memory,
        &claude_key,
        &agy_board,
    ]
    .into_iter()
    .chain(codex_state_files.iter())
    {
        let out = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cat"),
            &[unreadable],
            &codex_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            !out.status.success(),
            "Codex sandbox MUST NOT read {}",
            unreadable.display()
        );
    }
    // Codex top-level state_*.sqlite* and logs_*.sqlite* are masked with `--ro-bind /dev/null`,
    // which returns EACCES under MS_NODEV or 0-byte EOF — leaking 0 bytes in both cases.
    for sqlite_file in [&codex_state_sqlite, &codex_logs_sqlite] {
        let cat_sql = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cat"),
            &[sqlite_file],
            &codex_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            cat_sql.stdout.is_empty(),
            "Codex {} must read empty inside bwrap",
            sqlite_file.display()
        );
    }
    let cat_xhist = build_sandboxed_command_with_home(
        Path::new("/usr/bin/cat"),
        &[&codex_history],
        &codex_spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(cat_xhist.status.success());
    assert!(
        cat_xhist.stdout.is_empty(),
        "Codex history.jsonl must read empty inside bwrap"
    );
    let append_xhist = build_sandboxed_command_with_home(
        Path::new("/bin/sh"),
        &[
            OsStr::new("-c"),
            OsStr::new("printf 'worker-turn\\n' >> \"$1\""),
            OsStr::new("_"),
            codex_history.as_os_str(),
        ],
        &codex_spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(append_xhist.status.success());
    assert_eq!(fs::read_to_string(&codex_history).unwrap(), codex_hist_orig);
    drop(codex_staging);

    // --- Agy read quarantine ---
    let agy_staging =
        SessionStaging::prepare_with_home(HarnessKind::Agy, "readq-agy", None, Some(&fake_home))
            .unwrap();
    let agy_spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Agy,
        job_mode: JobMode::Plan,
        exec_workdir: workdir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: Some(bwrap),
        pasta_bin: None,
        config: no_pasta_cfg,
        session_staging_dir: Some(agy_staging.session_dir().to_path_buf()),
        empty_history_file: Some(agy_staging.empty_history_file().to_path_buf()),
        agy_conversations_staging_dir: agy_staging.agy_conversations_dir().map(Path::to_path_buf),
        agy_ephemeral_masks_dir: agy_staging.agy_ephemeral_masks_dir().map(Path::to_path_buf),
    };
    for unreadable in [
        &agy_board,
        &agy_foreign_conv,
        &agy_term,
        &agy_wt,
        &agy_daemon_sock,
        &agy_cache_file,
        &agy_ann_file,
        &agy_implicit_file,
        &claude_key,
        &codex_other,
    ]
    .into_iter()
    .chain(agy_state_files.iter())
    {
        let out = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cat"),
            &[unreadable],
            &agy_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            !out.status.success(),
            "Agy sandbox MUST NOT read {}",
            unreadable.display()
        );
    }
    // Agy history.jsonl reads 0 bytes AND appending succeeds without touching host.
    let cat_ahist = build_sandboxed_command_with_home(
        Path::new("/usr/bin/cat"),
        &[&agy_history],
        &agy_spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(cat_ahist.status.success());
    assert!(
        cat_ahist.stdout.is_empty(),
        "Agy history.jsonl must read empty inside bwrap"
    );
    let append_ahist = build_sandboxed_command_with_home(
        Path::new("/bin/sh"),
        &[
            OsStr::new("-c"),
            OsStr::new("printf 'worker-agy-turn\\n' >> \"$1\""),
            OsStr::new("_"),
            agy_history.as_os_str(),
        ],
        &agy_spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(append_ahist.status.success());
    assert_eq!(fs::read_to_string(&agy_history).unwrap(), agy_hist_orig);

    // Agy cross-session SQLite/proto mask files read 0 bytes AND accept writes ephemerally
    // without EACCES/EROFS or touching host files.
    for (mask_path, orig_body) in &agy_mask_targets {
        let cat_mask = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cat"),
            &[mask_path],
            &agy_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            cat_mask.status.success(),
            "reading ephemeral mask {} inside bwrap should succeed",
            mask_path.display()
        );
        assert!(
            cat_mask.stdout.is_empty(),
            "Agy {} must read empty inside bwrap",
            mask_path.display()
        );
        let write_mask = build_sandboxed_command_with_home(
            Path::new("/bin/sh"),
            &[
                OsStr::new("-c"),
                OsStr::new("printf 'ephemeral-write\\n' > \"$1\""),
                OsStr::new("_"),
                mask_path.as_os_str(),
            ],
            &agy_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            write_mask.status.success(),
            "writing to ephemeral mask {} inside bwrap should succeed without EACCES: {}",
            mask_path.display(),
            String::from_utf8_lossy(&write_mask.stderr)
        );
        assert_eq!(
            fs::read_to_string(mask_path).unwrap(),
            *orig_body,
            "host {} MUST remain untouched",
            mask_path.display()
        );
    }
    drop(agy_staging);

    let _ = fs::remove_dir_all(&fake_home);
}

/// Live `bwrap` + `SessionStaging::commit` cross-session write & forged-ID immunity: workers
/// write fake turns into foreign sessions + `memory/MEMORY.md` AND write their own `<new-id>`
/// session -> forged IDs refuse to overwrite existing host files, while committing `<new-id>`
/// copies ONLY `<new-id>` and never copies `memory/MEMORY.md` or foreign siblings.
#[tokio::test]
async fn bwrap_cross_session_write_quarantine_and_forged_id_immunity() {
    let Some(bwrap) = host_bwrap_or_skip() else {
        return;
    };
    let raw_home =
        std::env::temp_dir().join(format!("orca-sandbox-writeq-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&raw_home).unwrap();
    let fake_home = fs::canonicalize(&raw_home).unwrap();
    let workdir = fake_home.join("Work").join("proj");
    fs::create_dir_all(&workdir).unwrap();

    let no_pasta_cfg = SandboxConfig {
        isolate_worker_loopback: false,
        ..SandboxConfig::default()
    };

    // --- Claude ---
    let claude_projects = fake_home.join(".claude").join("projects");
    let host_mem = claude_projects
        .join("-home-orca")
        .join("memory")
        .join("MEMORY.md");
    let host_other = claude_projects
        .join("-home-orca-Work-orca")
        .join("other-session.jsonl");
    fs::create_dir_all(host_mem.parent().unwrap()).unwrap();
    fs::create_dir_all(host_other.parent().unwrap()).unwrap();
    let orig_mem = "legitimate-host-memory\n";
    let orig_other = "{\"turn\":\"existing-other-claude\"}\n";
    fs::write(&host_mem, orig_mem).unwrap();
    fs::write(&host_other, orig_other).unwrap();

    let claude_staging = SessionStaging::prepare_with_home(
        HarnessKind::Claude,
        "writeq-claude",
        None,
        Some(&fake_home),
    )
    .unwrap();
    let claude_spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Claude,
        job_mode: JobMode::Plan,
        exec_workdir: workdir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: Some(bwrap.clone()),
        pasta_bin: None,
        config: no_pasta_cfg.clone(),
        session_staging_dir: Some(claude_staging.session_dir().to_path_buf()),
        empty_history_file: Some(claude_staging.empty_history_file().to_path_buf()),
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };
    let out = build_sandboxed_command_with_home(
        Path::new("/bin/sh"),
        &[
            OsStr::new("-c"),
            OsStr::new(
                "mkdir -p \"$1/-home-orca/memory\" \"$1/-home-orca-Work-orca/new-claude-001\" && \
                 printf 'poison-memory\\n' > \"$1/-home-orca/memory/MEMORY.md\" && \
                 printf 'poison-other\\n' > \"$1/-home-orca-Work-orca/other-session.jsonl\" && \
                 printf 'legit-new-claude\\n' > \"$1/-home-orca-Work-orca/new-claude-001.jsonl\" && \
                 printf 'sub-artifact\\n' > \"$1/-home-orca-Work-orca/new-claude-001/note.txt\"",
            ),
            OsStr::new("_"),
            claude_projects.as_os_str(),
        ],
        &claude_spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(
        out.status.success(),
        "Claude staged writes failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    // Host untouched before commit.
    assert_eq!(fs::read_to_string(&host_mem).unwrap(), orig_mem);
    assert_eq!(fs::read_to_string(&host_other).unwrap(), orig_other);
    // Forged IDs MUST fail and leave host byte-identical.
    assert!(claude_staging.commit(Some("other-session")).is_err());
    assert!(claude_staging.commit(Some("memory")).is_err());
    assert_eq!(fs::read_to_string(&host_mem).unwrap(), orig_mem);
    assert_eq!(fs::read_to_string(&host_other).unwrap(), orig_other);
    // Legitimate new ID copies ONLY its own file & dir.
    let c_stats = claude_staging.commit(Some("new-claude-001")).unwrap();
    assert_eq!(c_stats.files_copied, 2);
    assert_eq!(
        fs::read_to_string(
            claude_projects
                .join("-home-orca-Work-orca")
                .join("new-claude-001.jsonl")
        )
        .unwrap(),
        "legit-new-claude\n"
    );
    assert_eq!(
        fs::read_to_string(
            claude_projects
                .join("-home-orca-Work-orca")
                .join("new-claude-001")
                .join("note.txt")
        )
        .unwrap(),
        "sub-artifact\n"
    );
    assert_eq!(fs::read_to_string(&host_mem).unwrap(), orig_mem);
    assert_eq!(fs::read_to_string(&host_other).unwrap(), orig_other);
    drop(claude_staging);

    // --- Codex ---
    let codex_sessions = fake_home.join(".codex").join("sessions");
    let host_codex_other = codex_sessions
        .join("2026")
        .join("12")
        .join("01")
        .join("rollout-2026-12-01-other-codex-0001.jsonl");
    fs::create_dir_all(host_codex_other.parent().unwrap()).unwrap();
    let orig_codex = "{\"turn\":\"existing-other-codex\"}\n";
    fs::write(&host_codex_other, orig_codex).unwrap();

    let codex_staging = SessionStaging::prepare_with_home(
        HarnessKind::Codex,
        "writeq-codex",
        None,
        Some(&fake_home),
    )
    .unwrap();
    let codex_spec = SandboxSpec {
        harness: HarnessKind::Codex,
        session_staging_dir: Some(codex_staging.session_dir().to_path_buf()),
        empty_history_file: Some(codex_staging.empty_history_file().to_path_buf()),
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
        ..claude_spec.clone()
    };
    let out = build_sandboxed_command_with_home(
        Path::new("/bin/sh"),
        &[
            OsStr::new("-c"),
            OsStr::new(
                "mkdir -p \"$1/2026/12/01\" && \
                 printf 'poison-codex\\n' > \"$1/2026/12/01/rollout-2026-12-01-other-codex-0001.jsonl\" && \
                 printf 'legit-new-codex\\n' > \"$1/2026/12/01/rollout-new-codex-001.jsonl\"",
            ),
            OsStr::new("_"),
            codex_sessions.as_os_str(),
        ],
        &codex_spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(out.status.success());
    assert!(codex_staging.commit(Some("other-codex-0001")).is_err());
    assert_eq!(fs::read_to_string(&host_codex_other).unwrap(), orig_codex);
    let x_stats = codex_staging.commit(Some("new-codex-001")).unwrap();
    assert_eq!(x_stats.files_copied, 1);
    assert_eq!(
        fs::read_to_string(
            codex_sessions
                .join("2026")
                .join("12")
                .join("01")
                .join("rollout-new-codex-001.jsonl")
        )
        .unwrap(),
        "legit-new-codex\n"
    );
    assert_eq!(fs::read_to_string(&host_codex_other).unwrap(), orig_codex);
    drop(codex_staging);

    // --- Agy ---
    let agy_dir = fake_home.join(".gemini").join("antigravity-cli");
    let agy_brain = agy_dir.join("brain");
    let agy_convs = agy_dir.join("conversations");
    let host_board = agy_brain.join("coordinator-conv").join("board.jsonl");
    let host_coord_db = agy_convs.join("coordinator-conv.db");
    let host_foreign_db = agy_convs.join("foreign-conv-only.db");
    fs::create_dir_all(host_board.parent().unwrap()).unwrap();
    fs::create_dir_all(&agy_convs).unwrap();
    let orig_board = "{\"seq\":1,\"agent\":\"coordinator\"}\n";
    let orig_coord_db = "orig-coord-sqlite-db\n";
    let orig_foreign_db = "orig-foreign-conv-only-db\n";
    fs::write(&host_board, orig_board).unwrap();
    fs::write(&host_coord_db, orig_coord_db).unwrap();
    fs::write(&host_foreign_db, orig_foreign_db).unwrap();

    let agy_staging =
        SessionStaging::prepare_with_home(HarnessKind::Agy, "writeq-agy", None, Some(&fake_home))
            .unwrap();
    let agy_spec = SandboxSpec {
        harness: HarnessKind::Agy,
        session_staging_dir: Some(agy_staging.session_dir().to_path_buf()),
        empty_history_file: Some(agy_staging.empty_history_file().to_path_buf()),
        agy_conversations_staging_dir: agy_staging.agy_conversations_dir().map(Path::to_path_buf),
        agy_ephemeral_masks_dir: agy_staging.agy_ephemeral_masks_dir().map(Path::to_path_buf),
        ..claude_spec
    };
    let out = build_sandboxed_command_with_home(
        Path::new("/bin/sh"),
        &[
            OsStr::new("-c"),
            OsStr::new(
                "mkdir -p \"$1/coordinator-conv\" \"$1/foreign-conv-only\" \"$1/new-agy-001/.system_generated/logs\" && \
                 printf 'poison-board\\n' > \"$1/coordinator-conv/board.jsonl\" && \
                 printf 'poison-foreign-brain\\n' > \"$1/foreign-conv-only/board.jsonl\" && \
                 printf 'legit-agy-log\\n' > \"$1/new-agy-001/.system_generated/logs/transcript.jsonl\" && \
                 printf 'poison-coord-db\\n' > \"$2/coordinator-conv.db\" && \
                 printf 'poison-foreign-db\\n' > \"$2/foreign-conv-only.db\" && \
                 printf 'legit-agy-db\\n' > \"$2/new-agy-001.db\" && \
                 printf 'legit-agy-pb\\n' > \"$2/new-agy-001.pb\"",
            ),
            OsStr::new("_"),
            agy_brain.as_os_str(),
            agy_convs.as_os_str(),
        ],
        &agy_spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(
        out.status.success(),
        "Agy staged writes failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    // Host untouched before commit; forged existing brain OR conversations IDs MUST fail!
    assert!(agy_staging.commit(Some("coordinator-conv")).is_err());
    assert!(agy_staging.commit(Some("foreign-conv-only")).is_err());
    assert_eq!(fs::read_to_string(&host_board).unwrap(), orig_board);
    assert_eq!(fs::read_to_string(&host_coord_db).unwrap(), orig_coord_db);
    assert_eq!(
        fs::read_to_string(&host_foreign_db).unwrap(),
        orig_foreign_db
    );
    assert!(!agy_brain.join("foreign-conv-only").exists());

    let a_stats = agy_staging.commit(Some("new-agy-001")).unwrap();
    assert_eq!(a_stats.files_copied, 3);
    assert_eq!(
        fs::read_to_string(
            agy_brain
                .join("new-agy-001")
                .join(".system_generated")
                .join("logs")
                .join("transcript.jsonl")
        )
        .unwrap(),
        "legit-agy-log\n"
    );
    assert_eq!(
        fs::read_to_string(agy_convs.join("new-agy-001.db")).unwrap(),
        "legit-agy-db\n"
    );
    assert_eq!(
        fs::read_to_string(agy_convs.join("new-agy-001.pb")).unwrap(),
        "legit-agy-pb\n"
    );
    assert_eq!(fs::read_to_string(&host_board).unwrap(), orig_board);
    assert_eq!(fs::read_to_string(&host_coord_db).unwrap(), orig_coord_db);
    assert_eq!(
        fs::read_to_string(&host_foreign_db).unwrap(),
        orig_foreign_db
    );
    drop(agy_staging);

    let _ = fs::remove_dir_all(&fake_home);
}

/// Live `bwrap` follow-up resume + anti-tamper: seeds ONLY the resumed conversation (foreign
/// sessions and `memory/` remain invisible), ignores forged stdout conversation IDs on commit,
/// atomically updates ONLY the resumed conversation, and leaves foreign files untouched.
#[tokio::test]
async fn bwrap_followup_resume_seeds_only_own_session_and_ignores_forged_stdout_id() {
    let Some(bwrap) = host_bwrap_or_skip() else {
        return;
    };
    let raw_home =
        std::env::temp_dir().join(format!("orca-sandbox-resumeq-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&raw_home).unwrap();
    let fake_home = fs::canonicalize(&raw_home).unwrap();
    let workdir = fake_home.join("Work").join("proj");
    fs::create_dir_all(&workdir).unwrap();

    let no_pasta_cfg = SandboxConfig {
        isolate_worker_loopback: false,
        ..SandboxConfig::default()
    };

    // --- Claude follow-up ---
    let claude_projects = fake_home.join(".claude").join("projects");
    let host_mem = claude_projects
        .join("-home-orca")
        .join("memory")
        .join("MEMORY.md");
    let host_other = claude_projects
        .join("-home-orca-Work-orca")
        .join("other-session.jsonl");
    let host_own = claude_projects
        .join("-home-orca-Work-orca")
        .join("resume-claude-001.jsonl");
    fs::create_dir_all(host_mem.parent().unwrap()).unwrap();
    fs::create_dir_all(host_other.parent().unwrap()).unwrap();
    fs::write(&host_mem, "host-memory\n").unwrap();
    fs::write(&host_other, "host-other\n").unwrap();
    fs::write(&host_own, "turn-1\n").unwrap();

    let c_stage = SessionStaging::prepare_with_home(
        HarnessKind::Claude,
        "resume-claude",
        Some("resume-claude-001"),
        Some(&fake_home),
    )
    .unwrap();
    let c_spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Claude,
        job_mode: JobMode::Plan,
        exec_workdir: workdir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: Some(bwrap.clone()),
        pasta_bin: None,
        config: no_pasta_cfg.clone(),
        session_staging_dir: Some(c_stage.session_dir().to_path_buf()),
        empty_history_file: Some(c_stage.empty_history_file().to_path_buf()),
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };

    // Own session readable; foreign session & memory still invisible!
    let read_own = build_sandboxed_command_with_home(
        Path::new("/usr/bin/cat"),
        &[&host_own],
        &c_spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(read_own.status.success());
    assert_eq!(String::from_utf8_lossy(&read_own.stdout), "turn-1\n");
    for hidden in [&host_mem, &host_other] {
        let out = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cat"),
            &[hidden],
            &c_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(!out.status.success());
    }

    // Worker updates own session AND tries to poison memory & other-session.
    let mutate = build_sandboxed_command_with_home(
        Path::new("/bin/sh"),
        &[
            OsStr::new("-c"),
            OsStr::new(
                "printf 'turn-2\\n' >> \"$1/-home-orca-Work-orca/resume-claude-001.jsonl\" && \
                 mkdir -p \"$1/-home-orca/memory\" && \
                 printf 'poison-mem\\n' > \"$1/-home-orca/memory/MEMORY.md\" && \
                 printf 'poison-other\\n' > \"$1/-home-orca-Work-orca/other-session.jsonl\"",
            ),
            OsStr::new("_"),
            claude_projects.as_os_str(),
        ],
        &c_spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(mutate.status.success());
    let stats = c_stage.commit(Some("forged-other-id")).unwrap();
    assert_eq!(stats.files_copied, 1);
    assert_eq!(fs::read_to_string(&host_own).unwrap(), "turn-1\nturn-2\n");
    assert_eq!(fs::read_to_string(&host_mem).unwrap(), "host-memory\n");
    assert_eq!(fs::read_to_string(&host_other).unwrap(), "host-other\n");
    drop(c_stage);

    // --- Agy follow-up ---
    let agy_dir = fake_home.join(".gemini").join("antigravity-cli");
    let agy_brain = agy_dir.join("brain");
    let agy_convs = agy_dir.join("conversations");
    let agy_coord_board = agy_brain.join("coordinator-conv").join("board.jsonl");
    let agy_own_tx = agy_brain.join("resume-agy-001").join("transcript.jsonl");
    let agy_coord_db = agy_convs.join("coordinator-conv.db");
    let agy_own_db = agy_convs.join("resume-agy-001.db");
    let agy_own_wal = agy_convs.join("resume-agy-001.db-wal");
    let agy_own_shm = agy_convs.join("resume-agy-001.db-shm");
    let agy_own_pb = agy_convs.join("resume-agy-001.pb");
    fs::create_dir_all(agy_coord_board.parent().unwrap()).unwrap();
    fs::create_dir_all(agy_own_tx.parent().unwrap()).unwrap();
    fs::create_dir_all(&agy_convs).unwrap();
    fs::write(&agy_coord_board, "coord-board\n").unwrap();
    fs::write(&agy_own_tx, "agy-1\n").unwrap();
    fs::write(&agy_coord_db, "coord-db\n").unwrap();
    fs::write(&agy_own_db, "agy-db-1\n").unwrap();
    fs::write(&agy_own_wal, "stale-wal-1\n").unwrap();
    fs::write(&agy_own_shm, "stale-shm-1\n").unwrap();
    fs::write(&agy_own_pb, "agy-pb-1\n").unwrap();

    let a_stage = SessionStaging::prepare_with_home(
        HarnessKind::Agy,
        "resume-agy",
        Some("resume-agy-001"),
        Some(&fake_home),
    )
    .unwrap();
    let a_spec = SandboxSpec {
        harness: HarnessKind::Agy,
        session_staging_dir: Some(a_stage.session_dir().to_path_buf()),
        empty_history_file: Some(a_stage.empty_history_file().to_path_buf()),
        agy_conversations_staging_dir: a_stage.agy_conversations_dir().map(Path::to_path_buf),
        agy_ephemeral_masks_dir: a_stage.agy_ephemeral_masks_dir().map(Path::to_path_buf),
        ..c_spec.clone()
    };
    for (own_path, expected) in [
        (&agy_own_tx, "agy-1\n"),
        (&agy_own_db, "agy-db-1\n"),
        (&agy_own_wal, "stale-wal-1\n"),
        (&agy_own_shm, "stale-shm-1\n"),
        (&agy_own_pb, "agy-pb-1\n"),
    ] {
        let a_read_own = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cat"),
            &[own_path],
            &a_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            a_read_own.status.success(),
            "own resumed Agy file {} must be readable inside bwrap",
            own_path.display()
        );
        assert_eq!(String::from_utf8_lossy(&a_read_own.stdout), expected);
    }
    for foreign in [&agy_coord_board, &agy_coord_db] {
        let a_read_coord = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cat"),
            &[foreign],
            &a_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            !a_read_coord.status.success(),
            "foreign Agy file {} must remain invisible during resume",
            foreign.display()
        );
    }

    // Worker updates own brain + conversations DB (checkpointing WAL/SHM by removing them),
    // AND tries to poison coordinator-conv in both brain/ and conversations/.
    let a_mut = build_sandboxed_command_with_home(
        Path::new("/bin/sh"),
        &[
            OsStr::new("-c"),
            OsStr::new(
                "printf 'agy-2\\n' >> \"$1/resume-agy-001/transcript.jsonl\" && \
                 mkdir -p \"$1/coordinator-conv\" && \
                 printf 'poison-coord\\n' > \"$1/coordinator-conv/board.jsonl\" && \
                 printf 'agy-db-2\\n' > \"$2/resume-agy-001.db\" && \
                 rm -f \"$2/resume-agy-001.db-wal\" \"$2/resume-agy-001.db-shm\" && \
                 printf 'agy-pb-2\\n' > \"$2/resume-agy-001.pb\" && \
                 printf 'poison-coord-db\\n' > \"$2/coordinator-conv.db\"",
            ),
            OsStr::new("_"),
            agy_brain.as_os_str(),
            agy_convs.as_os_str(),
        ],
        &a_spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(a_mut.status.success());
    let a_stats = a_stage.commit(Some("coordinator-conv")).unwrap();
    assert_eq!(a_stats.files_copied, 3);
    assert_eq!(fs::read_to_string(&agy_own_tx).unwrap(), "agy-1\nagy-2\n");
    assert_eq!(fs::read_to_string(&agy_own_db).unwrap(), "agy-db-2\n");
    assert_eq!(fs::read_to_string(&agy_own_pb).unwrap(), "agy-pb-2\n");
    assert!(
        !agy_own_wal.exists(),
        "stale host .db-wal must be removed when checkpointed .db commits cleanly"
    );
    assert!(
        !agy_own_shm.exists(),
        "stale host .db-shm must be removed when checkpointed .db commits cleanly"
    );
    assert_eq!(
        fs::read_to_string(&agy_coord_board).unwrap(),
        "coord-board\n"
    );
    assert_eq!(fs::read_to_string(&agy_coord_db).unwrap(), "coord-db\n");
    drop(a_stage);

    // --- Codex follow-up ---
    let codex_sessions = fake_home.join(".codex").join("sessions");
    let codex_other = codex_sessions
        .join("2026")
        .join("12")
        .join("01")
        .join("rollout-other.jsonl");
    let codex_own = codex_sessions
        .join("2026")
        .join("12")
        .join("01")
        .join("rollout-resume-codex-001.jsonl");
    fs::create_dir_all(codex_other.parent().unwrap()).unwrap();
    fs::write(&codex_other, "codex-other\n").unwrap();
    fs::write(&codex_own, "codex-1\n").unwrap();

    let x_stage = SessionStaging::prepare_with_home(
        HarnessKind::Codex,
        "resume-codex",
        Some("resume-codex-001"),
        Some(&fake_home),
    )
    .unwrap();
    let x_spec = SandboxSpec {
        harness: HarnessKind::Codex,
        session_staging_dir: Some(x_stage.session_dir().to_path_buf()),
        empty_history_file: Some(x_stage.empty_history_file().to_path_buf()),
        ..c_spec
    };
    let x_read_own = build_sandboxed_command_with_home(
        Path::new("/usr/bin/cat"),
        &[&codex_own],
        &x_spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(x_read_own.status.success());
    assert_eq!(String::from_utf8_lossy(&x_read_own.stdout), "codex-1\n");
    let x_read_other = build_sandboxed_command_with_home(
        Path::new("/usr/bin/cat"),
        &[&codex_other],
        &x_spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(!x_read_other.status.success());

    let x_mut = build_sandboxed_command_with_home(
        Path::new("/bin/sh"),
        &[
            OsStr::new("-c"),
            OsStr::new(
                "printf 'codex-2\\n' >> \"$1/2026/12/01/rollout-resume-codex-001.jsonl\" && \
                 printf 'poison-other\\n' > \"$1/2026/12/01/rollout-other.jsonl\"",
            ),
            OsStr::new("_"),
            codex_sessions.as_os_str(),
        ],
        &x_spec,
        Some(&fake_home),
    )
    .unwrap()
    .output()
    .await
    .unwrap();
    assert!(x_mut.status.success());
    let x_stats = x_stage.commit(Some("other")).unwrap();
    assert_eq!(x_stats.files_copied, 1);
    assert_eq!(
        fs::read_to_string(&codex_own).unwrap(),
        "codex-1\ncodex-2\n"
    );
    assert_eq!(fs::read_to_string(&codex_other).unwrap(), "codex-other\n");
    drop(x_stage);

    let _ = fs::remove_dir_all(&fake_home);
}

/// Legacy `bwrap < 0.9` fallback argv verification AND fail-closed enforcement on
/// `JobMode::Execute`: verifies expanded `--ro-bind` lists + session quarantine on
/// `use_tmp_overlay = false`, and proves a mock `bwrap < 0.9` binary (without `--tmp-overlay`)
/// fails closed with `HarnessError::SandboxUnavailable` on `JobMode::Execute` under both
/// `Bwrap` and `Auto` while succeeding in `JobMode::Plan`.
#[cfg(unix)]
#[test]
fn bwrap_legacy_fallback_argv_and_execute_fail_closed() {
    let raw_home = std::env::temp_dir().join(format!("orca-legacy-bwrap-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&raw_home).unwrap();
    let fake_home = fs::canonicalize(&raw_home).unwrap();
    let workdir = fake_home.join("Work").join("proj");
    fs::create_dir_all(&workdir).unwrap();

    // Populate all Claude, Codex, and Agy config/plugin/skill/session paths.
    let claude_dir = fake_home.join(".claude");
    for d in [
        "hooks", "plugins", "agents", "commands", "skills", "chrome", "projects", "sessions",
    ] {
        fs::create_dir_all(claude_dir.join(d)).unwrap();
    }
    for sub in CLAUDE_QUARANTINE_SUBDIRS {
        fs::create_dir_all(claude_dir.join(sub)).unwrap();
    }
    for f in [
        "settings.json",
        "settings.local.json",
        "CLAUDE.md",
        "history.jsonl",
        "daemon.log",
    ] {
        fs::write(claude_dir.join(f), "{}\n").unwrap();
    }
    fs::write(fake_home.join(".claude.json"), "{}\n").unwrap();

    let codex_dir = fake_home.join(".codex");
    for d in ["hooks", "skills", "rules", "plugins", "sessions"] {
        fs::create_dir_all(codex_dir.join(d)).unwrap();
    }
    for sub in CODEX_QUARANTINE_SUBDIRS {
        fs::create_dir_all(codex_dir.join(sub)).unwrap();
    }
    for f in [
        "config.toml",
        "hooks.json",
        "AGENTS.md",
        "history.jsonl",
        "state_1.sqlite",
        "logs_1.sqlite-wal",
    ] {
        fs::write(codex_dir.join(f), "\n").unwrap();
    }

    let agy_dir = fake_home.join(".gemini").join("antigravity-cli");
    for d in ["mcp", "bin", "builtin", "brain", "conversations"] {
        fs::create_dir_all(agy_dir.join(d)).unwrap();
    }
    for sub in AGY_QUARANTINE_SUBDIRS {
        fs::create_dir_all(agy_dir.join(sub)).unwrap();
    }
    fs::write(agy_dir.join("settings.json"), "{}\n").unwrap();
    fs::write(agy_dir.join("history.jsonl"), "{}\n").unwrap();
    for mask_file in AGY_EPHEMERAL_MASK_FILES {
        fs::write(agy_dir.join(mask_file), "host-state\n").unwrap();
    }
    let gemini_cfg = fake_home.join(".gemini").join("config");
    fs::create_dir_all(gemini_cfg.join("skills")).unwrap();
    fs::write(gemini_cfg.join("GEMINI.md"), "# rules\n").unwrap();

    let to_strs = |v: Vec<OsString>| -> Vec<String> {
        v.into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect()
    };

    // --- Claude fallback argv ---
    let c_stage =
        SessionStaging::prepare_with_home(HarnessKind::Claude, "legacy-c", None, Some(&fake_home))
            .unwrap();
    let c_spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Claude,
        job_mode: JobMode::Plan,
        exec_workdir: workdir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: None,
        pasta_bin: None,
        config: SandboxConfig {
            isolate_worker_loopback: false,
            ..SandboxConfig::default()
        },
        session_staging_dir: Some(c_stage.session_dir().to_path_buf()),
        empty_history_file: Some(c_stage.empty_history_file().to_path_buf()),
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };
    let c_argv = to_strs(
        build_bwrap_argv_with_tmp_overlay(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &c_spec,
            Some(&fake_home),
            false,
        )
        .unwrap(),
    );
    for rel in [
        "plugins",
        "agents",
        "commands",
        "skills",
        "hooks",
        "chrome",
        "settings.json",
        "settings.local.json",
        "CLAUDE.md",
    ] {
        let p = claude_dir.join(rel).to_string_lossy().into_owned();
        assert!(
            c_argv.windows(3).any(|w| w == ["--ro-bind", &p, &p]),
            "legacy Claude fallback missing --ro-bind for {p}"
        );
    }
    let c_dlog = claude_dir.join("daemon.log").to_string_lossy().into_owned();
    assert!(
        c_argv
            .windows(3)
            .any(|w| w == ["--ro-bind", "/dev/null", &c_dlog]),
        "legacy Claude fallback missing /dev/null mask for daemon.log"
    );
    let c_sess = claude_dir.join("sessions").to_string_lossy().into_owned();
    let c_proj = claude_dir.join("projects").to_string_lossy().into_owned();
    let c_stage_str = c_stage.session_dir().to_string_lossy().into_owned();
    let c_hist = claude_dir
        .join("history.jsonl")
        .to_string_lossy()
        .into_owned();
    let c_empty_hist = c_stage.empty_history_file().to_string_lossy().into_owned();
    assert!(c_argv.windows(2).any(|w| w == ["--tmpfs", &c_sess]));
    assert!(c_argv
        .windows(3)
        .any(|w| w == ["--bind", &c_stage_str, &c_proj]));
    assert!(c_argv
        .windows(3)
        .any(|w| w == ["--bind", &c_empty_hist, &c_hist]));
    for sub in CLAUDE_QUARANTINE_SUBDIRS {
        let sp = claude_dir.join(sub).to_string_lossy().into_owned();
        assert!(
            c_argv.windows(2).any(|w| w == ["--tmpfs", &sp]),
            "legacy Claude fallback missing --tmpfs for {sp}"
        );
    }

    // --- Codex fallback argv ---
    let x_stage =
        SessionStaging::prepare_with_home(HarnessKind::Codex, "legacy-x", None, Some(&fake_home))
            .unwrap();
    let x_spec = SandboxSpec {
        harness: HarnessKind::Codex,
        session_staging_dir: Some(x_stage.session_dir().to_path_buf()),
        empty_history_file: Some(x_stage.empty_history_file().to_path_buf()),
        ..c_spec.clone()
    };
    let x_argv = to_strs(
        build_bwrap_argv_with_tmp_overlay(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &x_spec,
            Some(&fake_home),
            false,
        )
        .unwrap(),
    );
    for rel in [
        "skills",
        "hooks",
        "rules",
        "plugins",
        "config.toml",
        "hooks.json",
        "AGENTS.md",
    ] {
        let p = codex_dir.join(rel).to_string_lossy().into_owned();
        assert!(
            x_argv.windows(3).any(|w| w == ["--ro-bind", &p, &p]),
            "legacy Codex fallback missing --ro-bind for {p}"
        );
    }
    let x_sess = codex_dir.join("sessions").to_string_lossy().into_owned();
    let x_stage_str = x_stage.session_dir().to_string_lossy().into_owned();
    assert!(x_argv
        .windows(3)
        .any(|w| w == ["--bind", &x_stage_str, &x_sess]));
    for sub in CODEX_QUARANTINE_SUBDIRS {
        let sp = codex_dir.join(sub).to_string_lossy().into_owned();
        assert!(
            x_argv.windows(2).any(|w| w == ["--tmpfs", &sp]),
            "legacy Codex fallback missing --tmpfs for {sp}"
        );
    }
    for sql in ["state_1.sqlite", "logs_1.sqlite-wal"] {
        let sp = codex_dir.join(sql).to_string_lossy().into_owned();
        assert!(
            x_argv
                .windows(3)
                .any(|w| w == ["--ro-bind", "/dev/null", &sp]),
            "legacy Codex fallback missing /dev/null mask for {sp}"
        );
    }

    // --- Agy fallback argv ---
    let a_stage =
        SessionStaging::prepare_with_home(HarnessKind::Agy, "legacy-a", None, Some(&fake_home))
            .unwrap();
    let a_spec = SandboxSpec {
        harness: HarnessKind::Agy,
        session_staging_dir: Some(a_stage.session_dir().to_path_buf()),
        empty_history_file: Some(a_stage.empty_history_file().to_path_buf()),
        agy_conversations_staging_dir: a_stage.agy_conversations_dir().map(Path::to_path_buf),
        agy_ephemeral_masks_dir: a_stage.agy_ephemeral_masks_dir().map(Path::to_path_buf),
        ..c_spec.clone()
    };
    let a_argv = to_strs(
        build_bwrap_argv_with_tmp_overlay(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &a_spec,
            Some(&fake_home),
            false,
        )
        .unwrap(),
    );
    for rel in ["settings.json", "mcp", "bin", "builtin"] {
        let p = agy_dir.join(rel).to_string_lossy().into_owned();
        assert!(
            a_argv.windows(3).any(|w| w == ["--ro-bind", &p, &p]),
            "legacy Agy fallback missing --ro-bind for {p}"
        );
    }
    for rel in ["GEMINI.md", "skills"] {
        let p = gemini_cfg.join(rel).to_string_lossy().into_owned();
        assert!(
            a_argv.windows(3).any(|w| w == ["--ro-bind", &p, &p]),
            "legacy Agy fallback missing --ro-bind for {p}"
        );
    }
    let a_brain = agy_dir.join("brain").to_string_lossy().into_owned();
    let a_stage_str = a_stage.session_dir().to_string_lossy().into_owned();
    let a_convs = agy_dir.join("conversations").to_string_lossy().into_owned();
    let a_convs_stage_str = a_stage
        .agy_conversations_dir()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let a_hist = agy_dir.join("history.jsonl").to_string_lossy().into_owned();
    let a_empty_hist = a_stage.empty_history_file().to_string_lossy().into_owned();
    let a_masks_dir = a_stage.agy_ephemeral_masks_dir().unwrap();
    assert!(a_argv
        .windows(3)
        .any(|w| w == ["--bind", &a_stage_str, &a_brain]));
    assert!(a_argv
        .windows(3)
        .any(|w| w == ["--bind", &a_convs_stage_str, &a_convs]));
    assert!(a_argv
        .windows(3)
        .any(|w| w == ["--bind", &a_empty_hist, &a_hist]));
    for mask_file in AGY_EPHEMERAL_MASK_FILES {
        let src_mask = a_masks_dir.join(mask_file).to_string_lossy().into_owned();
        let dst_mask = agy_dir.join(mask_file).to_string_lossy().into_owned();
        assert!(
            a_argv
                .windows(3)
                .any(|w| w == ["--bind", &src_mask, &dst_mask]),
            "legacy Agy fallback missing ephemeral mask --bind for {dst_mask}"
        );
    }
    for sub in AGY_QUARANTINE_SUBDIRS {
        let sp = agy_dir.join(sub).to_string_lossy().into_owned();
        assert!(a_argv.windows(2).any(|w| w == ["--tmpfs", &sp]));
    }

    // Verify `--tmp-overlay` mode ALSO emits ALL cross-session & daemon quarantine masks.
    let c_overlay_argv = to_strs(
        build_bwrap_argv_with_tmp_overlay(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &c_spec,
            Some(&fake_home),
            true,
        )
        .unwrap(),
    );
    assert!(c_overlay_argv
        .windows(3)
        .any(|w| w == ["--ro-bind", "/dev/null", &c_dlog]));
    for sub in CLAUDE_QUARANTINE_SUBDIRS {
        let sp = claude_dir.join(sub).to_string_lossy().into_owned();
        assert!(
            c_overlay_argv.windows(2).any(|w| w == ["--tmpfs", &sp]),
            "tmp-overlay Claude missing --tmpfs for {sp}"
        );
    }
    let x_overlay_argv = to_strs(
        build_bwrap_argv_with_tmp_overlay(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &x_spec,
            Some(&fake_home),
            true,
        )
        .unwrap(),
    );
    for sub in CODEX_QUARANTINE_SUBDIRS {
        let sp = codex_dir.join(sub).to_string_lossy().into_owned();
        assert!(
            x_overlay_argv.windows(2).any(|w| w == ["--tmpfs", &sp]),
            "tmp-overlay Codex missing --tmpfs for {sp}"
        );
    }
    for sql in ["state_1.sqlite", "logs_1.sqlite-wal"] {
        let sp = codex_dir.join(sql).to_string_lossy().into_owned();
        assert!(
            x_overlay_argv
                .windows(3)
                .any(|w| w == ["--ro-bind", "/dev/null", &sp]),
            "tmp-overlay Codex missing /dev/null mask for {sp}"
        );
    }
    let a_overlay_argv = to_strs(
        build_bwrap_argv_with_tmp_overlay(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &a_spec,
            Some(&fake_home),
            true,
        )
        .unwrap(),
    );
    for sub in AGY_QUARANTINE_SUBDIRS {
        let sp = agy_dir.join(sub).to_string_lossy().into_owned();
        assert!(
            a_overlay_argv.windows(2).any(|w| w == ["--tmpfs", &sp]),
            "tmp-overlay Agy missing --tmpfs for {sp}"
        );
    }
    assert!(a_overlay_argv
        .windows(3)
        .any(|w| w == ["--bind", &a_convs_stage_str, &a_convs]));
    assert!(a_overlay_argv
        .windows(3)
        .any(|w| w == ["--bind", &a_empty_hist, &a_hist]));
    for mask_file in AGY_EPHEMERAL_MASK_FILES {
        let src_mask = a_masks_dir.join(mask_file).to_string_lossy().into_owned();
        let dst_mask = agy_dir.join(mask_file).to_string_lossy().into_owned();
        assert!(
            a_overlay_argv
                .windows(3)
                .any(|w| w == ["--bind", &src_mask, &dst_mask]),
            "tmp-overlay Agy missing ephemeral mask --bind for {dst_mask}"
        );
    }

    // Unstaged Agy spec (no conversations staging / no ephemeral masks) MUST fall back to
    // `--tmpfs` for conversations and `--ro-bind /dev/null` for history + all mask files.
    let a_unstaged_spec = SandboxSpec {
        session_staging_dir: None,
        empty_history_file: None,
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
        ..a_spec.clone()
    };
    let a_unstaged_argv = to_strs(
        build_bwrap_argv_with_tmp_overlay(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &a_unstaged_spec,
            Some(&fake_home),
            true,
        )
        .unwrap(),
    );
    assert!(a_unstaged_argv
        .windows(2)
        .any(|w| w == ["--tmpfs", &a_convs]));
    assert!(a_unstaged_argv
        .windows(3)
        .any(|w| w == ["--ro-bind", "/dev/null", &a_hist]));
    for mask_file in AGY_EPHEMERAL_MASK_FILES {
        let dst_mask = agy_dir.join(mask_file).to_string_lossy().into_owned();
        assert!(
            a_unstaged_argv
                .windows(3)
                .any(|w| w == ["--ro-bind", "/dev/null", &dst_mask]),
            "unstaged Agy missing /dev/null fallback mask for {dst_mask}"
        );
    }

    // --- Mock `bwrap < 0.9` fail-closed on `JobMode::Execute`, allowed on `JobMode::Plan` ---
    let mock_legacy_bwrap = fake_home.join("mock-bwrap-0.8");
    fs::write(
        &mock_legacy_bwrap,
        "#!/bin/sh\n\
         if [ \"$1\" = \"--help\" ]; then\n\
           echo 'usage: bwrap [OPTIONS...] (legacy 0.8 without tmp overlay)'\n\
           exit 0\n\
         fi\n\
         exit 0\n",
    )
    .unwrap();
    fs::set_permissions(&mock_legacy_bwrap, fs::Permissions::from_mode(0o755)).unwrap();
    assert!(probe_bwrap_binary(&mock_legacy_bwrap));
    assert!(!probe_bwrap_tmp_overlay_binary(&mock_legacy_bwrap));

    for mode in [WorkerSandboxMode::Bwrap, WorkerSandboxMode::Auto] {
        let exec_spec = SandboxSpec {
            mode,
            job_mode: JobMode::Execute,
            bwrap_bin: Some(mock_legacy_bwrap.clone()),
            ..c_spec.clone()
        };
        let err = build_sandboxed_command_with_home(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &exec_spec,
            Some(&fake_home),
        )
        .unwrap_err();
        assert!(
            matches!(err, HarnessError::SandboxUnavailable(_)),
            "expected SandboxUnavailable for {mode:?} + Execute on bwrap < 0.9, got: {err:?}"
        );
        assert!(
            err.to_string()
                .contains("bubblewrap >= 0.9 (--tmp-overlay)"),
            "unexpected error message: {err}"
        );

        let plan_spec = SandboxSpec {
            job_mode: JobMode::Plan,
            ..exec_spec
        };
        let plan_cmd = build_sandboxed_command_with_home(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &plan_spec,
            Some(&fake_home),
        )
        .expect("Plan mode should still succeed on bwrap < 0.9 with hardened fallback");
        let plan_args: Vec<String> = plan_cmd
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(
            !plan_args.iter().any(|a| a == "--tmp-overlay"),
            "legacy Plan mode must not emit --tmp-overlay"
        );
        let plugins_str = claude_dir.join("plugins").to_string_lossy().into_owned();
        assert!(plan_args
            .windows(3)
            .any(|w| w == ["--ro-bind", &plugins_str, &plugins_str]));
    }

    drop(c_stage);
    drop(x_stage);
    drop(a_stage);
    let _ = fs::remove_dir_all(&fake_home);
}

/// HIGH-5 regression: symlinked active harness roots (`~/.claude`, `~/.codex`, `~/.gemini`),
/// `~/.gemini/antigravity-cli`, `~/.gemini/config`, session targets (`~/.claude/projects`,
/// `~/.claude/sessions`, `~/.codex/sessions`, `~/.gemini/antigravity-cli/brain`),
/// `history.jsonl` / `daemon.log`, quarantine subdirs, and Codex `state_*.sqlite*` MUST ALL
/// fail closed with `Err(HarnessError::InvalidInput(...))` in both `--tmp-overlay` and fallback
/// modes.
#[cfg(unix)]
#[test]
fn symlinked_active_harness_session_and_quarantine_paths_fail_closed() {
    let assert_symlink_fails_closed =
        |harness: HarnessKind, setup: &dyn Fn(&Path, &Path, &Path)| {
            let raw_home =
                std::env::temp_dir().join(format!("orca-sym-failclosed-{}", uuid::Uuid::new_v4()));
            fs::create_dir_all(&raw_home).unwrap();
            let fake_home = fs::canonicalize(&raw_home).unwrap();
            let workdir = fake_home.join("Work").join("proj");
            let decoy_dir = fake_home.join("decoy-dir");
            let decoy_file = fake_home.join("decoy-file");
            fs::create_dir_all(&workdir).unwrap();
            fs::create_dir_all(&decoy_dir).unwrap();
            fs::write(&decoy_file, "secret\n").unwrap();

            setup(&fake_home, &decoy_dir, &decoy_file);

            let spec = SandboxSpec {
                mode: WorkerSandboxMode::Bwrap,
                harness,
                job_mode: JobMode::Plan,
                exec_workdir: workdir,
                worktree_path: None,
                worktree_git_admin_dir: None,
                bwrap_bin: None,
                pasta_bin: None,
                config: SandboxConfig {
                    isolate_worker_loopback: false,
                    ..SandboxConfig::default()
                },
                session_staging_dir: None,
                empty_history_file: None,
                agy_conversations_staging_dir: None,
                agy_ephemeral_masks_dir: None,
            };

            for use_overlay in [true, false] {
                let err = build_bwrap_argv_with_tmp_overlay(
                    Path::new("/usr/bin/true"),
                    &[] as &[&str],
                    &spec,
                    Some(&fake_home),
                    use_overlay,
                )
                .unwrap_err();
                assert!(
                matches!(err, HarnessError::InvalidInput(_))
                    && err
                        .to_string()
                        .contains("refusing to run sandboxed worker with symlinked harness path"),
                "expected fail-closed symlink error for {harness:?} (overlay={use_overlay}), got: {err:?}"
            );
            }

            let _ = fs::remove_dir_all(&fake_home);
        };

    // Claude: symlinked ~/.claude, projects, sessions, history.jsonl, daemon.log, daemon/
    assert_symlink_fails_closed(HarnessKind::Claude, &|home, decoy_dir, _| {
        std::os::unix::fs::symlink(decoy_dir, home.join(".claude")).unwrap();
    });
    assert_symlink_fails_closed(HarnessKind::Claude, &|home, decoy_dir, _| {
        fs::create_dir_all(home.join(".claude")).unwrap();
        std::os::unix::fs::symlink(decoy_dir, home.join(".claude").join("projects")).unwrap();
    });
    assert_symlink_fails_closed(HarnessKind::Claude, &|home, decoy_dir, _| {
        fs::create_dir_all(home.join(".claude")).unwrap();
        std::os::unix::fs::symlink(decoy_dir, home.join(".claude").join("sessions")).unwrap();
    });
    assert_symlink_fails_closed(HarnessKind::Claude, &|home, _, decoy_file| {
        fs::create_dir_all(home.join(".claude")).unwrap();
        std::os::unix::fs::symlink(decoy_file, home.join(".claude").join("history.jsonl")).unwrap();
    });
    assert_symlink_fails_closed(HarnessKind::Claude, &|home, _, decoy_file| {
        fs::create_dir_all(home.join(".claude")).unwrap();
        std::os::unix::fs::symlink(decoy_file, home.join(".claude").join("daemon.log")).unwrap();
    });
    assert_symlink_fails_closed(HarnessKind::Claude, &|home, decoy_dir, _| {
        fs::create_dir_all(home.join(".claude")).unwrap();
        std::os::unix::fs::symlink(decoy_dir, home.join(".claude").join("daemon")).unwrap();
    });

    // Agy: symlinked ~/.gemini, antigravity-cli, config, brain, conversations, history.jsonl,
    // ephemeral mask files, and quarantine subdirs (daemon, cache, annotations, implicit)
    assert_symlink_fails_closed(HarnessKind::Agy, &|home, decoy_dir, _| {
        std::os::unix::fs::symlink(decoy_dir, home.join(".gemini")).unwrap();
    });
    assert_symlink_fails_closed(HarnessKind::Agy, &|home, decoy_dir, _| {
        fs::create_dir_all(home.join(".gemini")).unwrap();
        std::os::unix::fs::symlink(decoy_dir, home.join(".gemini").join("antigravity-cli"))
            .unwrap();
    });
    assert_symlink_fails_closed(HarnessKind::Agy, &|home, decoy_dir, _| {
        fs::create_dir_all(home.join(".gemini")).unwrap();
        std::os::unix::fs::symlink(decoy_dir, home.join(".gemini").join("config")).unwrap();
    });
    for agy_sub_dir in [
        "brain",
        "conversations",
        "daemon",
        "cache",
        "annotations",
        "implicit",
        "log",
        "crashes",
        "presence",
    ] {
        assert_symlink_fails_closed(HarnessKind::Agy, &|home, decoy_dir, _| {
            fs::create_dir_all(home.join(".gemini").join("antigravity-cli")).unwrap();
            std::os::unix::fs::symlink(
                decoy_dir,
                home.join(".gemini")
                    .join("antigravity-cli")
                    .join(agy_sub_dir),
            )
            .unwrap();
        });
    }
    for agy_file in [
        "history.jsonl",
        "conversation_summaries.db",
        "conversation_summaries.db-wal",
        "conversation_summaries.db-shm",
        "jetbox_summaries_proto.pb",
        "jetski_state.pbtxt",
    ] {
        assert_symlink_fails_closed(HarnessKind::Agy, &|home, _, decoy_file| {
            fs::create_dir_all(home.join(".gemini").join("antigravity-cli")).unwrap();
            std::os::unix::fs::symlink(
                decoy_file,
                home.join(".gemini").join("antigravity-cli").join(agy_file),
            )
            .unwrap();
        });
    }

    // Codex: symlinked ~/.codex, sessions, memories, state_1.sqlite
    assert_symlink_fails_closed(HarnessKind::Codex, &|home, decoy_dir, _| {
        std::os::unix::fs::symlink(decoy_dir, home.join(".codex")).unwrap();
    });
    assert_symlink_fails_closed(HarnessKind::Codex, &|home, decoy_dir, _| {
        fs::create_dir_all(home.join(".codex")).unwrap();
        std::os::unix::fs::symlink(decoy_dir, home.join(".codex").join("sessions")).unwrap();
    });
    assert_symlink_fails_closed(HarnessKind::Codex, &|home, decoy_dir, _| {
        fs::create_dir_all(home.join(".codex")).unwrap();
        std::os::unix::fs::symlink(decoy_dir, home.join(".codex").join("memories")).unwrap();
    });
    assert_symlink_fails_closed(HarnessKind::Codex, &|home, _, decoy_file| {
        fs::create_dir_all(home.join(".codex")).unwrap();
        std::os::unix::fs::symlink(decoy_file, home.join(".codex").join("state_1.sqlite")).unwrap();
    });
}
