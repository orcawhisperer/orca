use std::fs;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use crate::fs_safe::resolve_true_bin;
use crate::types::JobMode;

use super::super::bwrap::build_bwrap_command;
use super::super::cgroup::build_systemd_scope_probe_command;
use super::super::*;
use super::EnvVarGuard;

#[test]
fn systemd_scope_wrapper_preserves_argv_cwd_and_env_scrubbing() {
    let fake_home =
        std::env::temp_dir().join(format!("orca-sandbox-scope-{}", uuid::Uuid::new_v4()));
    let workdir = fake_home.join("Work").join("proj");
    fs::create_dir_all(&workdir).unwrap();

    let systemd_run = Path::new("/usr/bin/systemd-run");
    let (wrapped_direct, wrapped_bwrap, wrapped_codex_a, wrapped_codex_b) = {
        let _env_lock = ENV_TEST_LOCK.lock().unwrap();
        let _guard = EnvVarGuard::set(&[
            ("GEMINI_API_KEY", "test-scope-gemini"),
            ("GOOGLE_API_KEY", "test-scope-google"),
            ("ORCA_SCOPE_SECRET", "test-scope-orca"),
        ]);

        // 1. Direct command (`WorkerSandboxMode::Off`, `HarnessKind::Agy`) with `$VAR`/`${VAR}`/`$$`
        //    and sensitive goal text to verify neither expansion flags nor journal leaks occur.
        let direct_spec = SandboxSpec {
            mode: WorkerSandboxMode::Off,
            harness: HarnessKind::Agy,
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
        let sensitive_goal = "inspect ${HOME} and $GEMINI_API_KEY with literal $$ top-secret-goal";
        let mut inner_direct = build_sandboxed_command_with_home(
            Path::new("/usr/bin/env"),
            &["--null", "-u", "FOO", sensitive_goal],
            &direct_spec,
            Some(&fake_home),
        )
        .unwrap();
        inner_direct.env("CUSTOM_PASSTHROUGH", "ok");
        let wrapped_direct =
            wrap_command_with_systemd_scope(systemd_run, HarnessKind::Agy, inner_direct);

        // 2. `bwrap` command (`HarnessKind::Claude`) — constructed without needing host bwrap.
        let bwrap_spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Claude,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(PathBuf::from("/usr/bin/bwrap")),
            pasta_bin: None,
            config: SandboxConfig::default(),
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        let inner_bwrap = build_bwrap_command(
            Path::new("/usr/bin/bwrap"),
            Path::new("/usr/bin/claude"),
            &["--version", sensitive_goal],
            &bwrap_spec,
            Some(&fake_home),
            false,
        )
        .unwrap();
        let wrapped_bwrap =
            wrap_command_with_systemd_scope(systemd_run, HarnessKind::Claude, inner_bwrap);

        // 3. Two Codex wraps to verify unique unit names and static description.
        let default_cfg = SandboxConfig::default();
        let codex_a = build_direct_command(
            Path::new("/usr/bin/codex"),
            &["--help", sensitive_goal],
            &workdir,
            HarnessKind::Codex,
            &default_cfg,
        );
        let codex_b = build_direct_command(
            Path::new("/usr/bin/codex"),
            &["--help"],
            &workdir,
            HarnessKind::Codex,
            &default_cfg,
        );
        let wrapped_codex_a =
            wrap_command_with_systemd_scope(systemd_run, HarnessKind::Codex, codex_a);
        let wrapped_codex_b =
            wrap_command_with_systemd_scope(systemd_run, HarnessKind::Codex, codex_b);

        (
            wrapped_direct,
            wrapped_bwrap,
            wrapped_codex_a,
            wrapped_codex_b,
        )
    };

    let sensitive_goal = "inspect ${HOME} and $GEMINI_API_KEY with literal $$ top-secret-goal";
    let workdir_str = workdir.to_string_lossy().into_owned();

    let assert_scope_header = |cmd: &tokio::process::Command,
                               expected_harness: &str|
     -> (String, Vec<String>) {
        let std_cmd = cmd.as_std();
        assert_eq!(std_cmd.get_program(), OsStr::new("/usr/bin/systemd-run"));
        assert_eq!(std_cmd.get_current_dir(), Some(workdir.as_path()));
        let args: Vec<String> = std_cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(
            args.len() >= 11,
            "expected systemd-run header + separator + inner program, got: {args:?}"
        );
        let sep_idx = args
            .iter()
            .position(|a| a == "--")
            .expect("systemd-run wrapper argv must include `--` separator");
        let header = &args[..sep_idx];

        assert_eq!(
            &args[0..4],
            &["--user", "--scope", "--quiet", "--expand-environment=no"]
        );
        let expand_idx = header
            .iter()
            .position(|a| a == "--expand-environment=no")
            .expect("wrapper must pass --expand-environment=no before `--`");
        assert!(expand_idx < sep_idx);

        let prefix = format!("--unit=orca-worker-{expected_harness}-");
        let suffix = args[4].strip_prefix(&prefix).unwrap_or_else(|| {
            panic!(
                "expected unit arg starting with '{prefix}', got '{}'",
                args[4]
            )
        });
        assert_eq!(
            suffix.len(),
            8,
            "expected 8-char hex suffix, got '{suffix}'"
        );
        assert!(
            suffix.chars().all(|c| matches!(c, '0'..='9' | 'a'..='f')),
            "expected lowercase hex suffix, got '{suffix}'"
        );

        let expected_desc = format!("--description=Orca {expected_harness} worker");
        assert_eq!(args[5], expected_desc);
        let desc_idx = header
            .iter()
            .position(|a| a == &expected_desc)
            .expect("wrapper must pass static --description before `--`");
        assert!(desc_idx < sep_idx);

        assert_eq!(
            &args[6..10],
            &[
                "--property=ManagedOOMSwap=kill",
                "--property=ManagedOOMMemoryPressure=kill",
                "--property=OOMPolicy=kill",
                "--",
            ]
        );
        assert!(
            !header.iter().any(|a| a.contains("OOMScoreAdjust")),
            "systemd-run --scope rejects OOMScoreAdjust and must never receive it"
        );
        assert!(
                !header
                    .iter()
                    .any(|a| a.contains("top-secret-goal") || a.contains(&workdir_str)),
                "systemd-run header (unit/description) MUST NEVER include goal, prompt, or workdir: {header:?}"
            );
        (args[4].clone(), args[10..].to_vec())
    };

    // Verify direct wrapped command argv + env preservation + scrubbing.
    let (_agy_unit, direct_tail) = assert_scope_header(&wrapped_direct, "agy");
    assert_eq!(
        direct_tail,
        vec!["/usr/bin/env", "--null", "-u", "FOO", sensitive_goal]
    );
    let direct_envs: Vec<(String, Option<String>)> = wrapped_direct
        .as_std()
        .get_envs()
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.map(|val| val.to_string_lossy().into_owned()),
            )
        })
        .collect();
    assert!(direct_envs.contains(&("GEMINI_API_KEY".to_string(), None)));
    assert!(direct_envs.contains(&("GOOGLE_API_KEY".to_string(), None)));
    assert!(direct_envs.contains(&("ORCA_SCOPE_SECRET".to_string(), None)));
    assert!(direct_envs.contains(&("CUSTOM_PASSTHROUGH".to_string(), Some("ok".to_string()))));
    assert!(
        !direct_envs
            .iter()
            .any(|(k, v)| k == "XDG_RUNTIME_DIR" && v.is_none()),
        "XDG_RUNTIME_DIR must stay intact for systemd-run --user"
    );
    assert!(
        !direct_envs
            .iter()
            .any(|(k, v)| k == "DBUS_SESSION_BUS_ADDRESS" && v.is_none()),
        "DBUS_SESSION_BUS_ADDRESS must stay intact for systemd-run --user"
    );

    // Verify bwrap wrapped command preserves inner bwrap program, flags, and env scrubbing.
    let (_claude_unit, bwrap_tail) = assert_scope_header(&wrapped_bwrap, "claude");
    assert_eq!(
        bwrap_tail.first().map(String::as_str),
        Some("/usr/bin/bwrap")
    );
    assert!(
        bwrap_tail.ends_with(&[
            "--".to_string(),
            "/usr/bin/claude".to_string(),
            "--version".to_string(),
            sensitive_goal.to_string(),
        ]),
        "expected inner bwrap argv ending with -- /usr/bin/claude --version <goal>, got: {bwrap_tail:?}"
    );
    let bwrap_envs: Vec<(String, Option<String>)> = wrapped_bwrap
        .as_std()
        .get_envs()
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.map(|val| val.to_string_lossy().into_owned()),
            )
        })
        .collect();
    assert!(bwrap_envs.contains(&("GEMINI_API_KEY".to_string(), None)));
    assert!(bwrap_envs.contains(&("GOOGLE_API_KEY".to_string(), None)));
    assert!(bwrap_envs.contains(&("ORCA_SCOPE_SECRET".to_string(), None)));

    // Verify unique unit names per spawn for Codex.
    let (codex_unit_a, codex_tail_a) = assert_scope_header(&wrapped_codex_a, "codex");
    let (codex_unit_b, _) = assert_scope_header(&wrapped_codex_b, "codex");
    assert_eq!(
        codex_tail_a,
        vec!["/usr/bin/codex", "--help", sensitive_goal]
    );
    assert_ne!(
        codex_unit_a, codex_unit_b,
        "consecutive transient scope wraps must generate unique unit names"
    );

    let _ = fs::remove_dir_all(&fake_home);
}

#[test]
fn systemd_scope_probe_fails_gracefully_when_missing_or_without_runtime_dir() {
    assert!(!probe_systemd_scope_binary(Path::new(
        "/nonexistent/orca-missing-systemd-run"
    )));

    let _env_lock = ENV_TEST_LOCK.lock().unwrap();
    let _guard = EnvVarGuard::set(&[("XDG_RUNTIME_DIR", "")]);
    assert!(
        !probe_systemd_scope_binary(Path::new(resolve_true_bin())),
        "probe must fail gracefully when XDG_RUNTIME_DIR is empty"
    );
}

#[test]
fn systemd_scope_probe_passes_expand_environment_no_before_separator_and_rejects_old_systemd() {
    // 1. Static probe command inspection: `--expand-environment=no` MUST appear BEFORE `--`.
    let probe_cmd = build_systemd_scope_probe_command(Path::new("/usr/bin/systemd-run"));
    assert_eq!(probe_cmd.get_program(), OsStr::new("/usr/bin/systemd-run"));
    let args: Vec<String> = probe_cmd
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    let sep_idx = args
        .iter()
        .position(|a| a == "--")
        .expect("probe argv must include `--` separator");
    let expand_idx = args
        .iter()
        .position(|a| a == "--expand-environment=no")
        .expect("probe argv must include --expand-environment=no");
    assert!(
        expand_idx < sep_idx,
        "--expand-environment=no (idx {expand_idx}) must appear before `--` (idx {sep_idx}): {args:?}"
    );
    assert_eq!(
        args,
        vec![
            "--user",
            "--scope",
            "--quiet",
            "--expand-environment=no",
            "--property=ManagedOOMSwap=kill",
            "--property=ManagedOOMMemoryPressure=kill",
            "--property=OOMPolicy=kill",
            "--",
            resolve_true_bin(),
        ]
    );

    // 2. End-to-end mock probes:
    //    - modern systemd-run accepts `--expand-environment=no` before `--` (probe -> true).
    //    - older systemd < 254 rejects `--expand-environment=no` (probe -> false, clean fallback).
    #[cfg(unix)]
    {
        let tmp = std::env::temp_dir().join(format!("orca-sandbox-probe-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let recorded_args = tmp.join("recorded_args.txt");
        let mock_modern = tmp.join("mock-systemd-run-modern");
        let mock_legacy = tmp.join("mock-systemd-run-legacy");

        fs::write(
            &mock_modern,
            format!(
                "#!/bin/sh\n\
                 printf '%s\\n' \"$@\" > \"{}\"\n\
                 seen_expand=0\n\
                 for arg in \"$@\"; do\n\
                   if [ \"$arg\" = \"--\" ]; then break; fi\n\
                   if [ \"$arg\" = \"--expand-environment=no\" ]; then seen_expand=1; fi\n\
                 done\n\
                 [ \"$seen_expand\" -eq 1 ]\n",
                recorded_args.display()
            ),
        )
        .unwrap();
        fs::write(
            &mock_legacy,
            "#!/bin/sh\n\
             for arg in \"$@\"; do\n\
               if [ \"$arg\" = \"--\" ]; then break; fi\n\
               if [ \"$arg\" = \"--expand-environment=no\" ]; then exit 1; fi\n\
             done\n\
             exit 0\n",
        )
        .unwrap();
        fs::set_permissions(&mock_modern, fs::Permissions::from_mode(0o755)).unwrap();
        fs::set_permissions(&mock_legacy, fs::Permissions::from_mode(0o755)).unwrap();

        let (modern_ok, legacy_ok) = {
            let _env_lock = ENV_TEST_LOCK.lock().unwrap();
            let _guard = EnvVarGuard::set(&[("XDG_RUNTIME_DIR", &tmp.to_string_lossy())]);
            (
                probe_systemd_scope_binary(&mock_modern),
                probe_systemd_scope_binary(&mock_legacy),
            )
        };

        assert!(
            modern_ok,
            "probe must succeed when systemd-run accepts --expand-environment=no"
        );
        assert!(
            !legacy_ok,
            "probe must fail cleanly when legacy systemd (< 254) rejects --expand-environment=no"
        );
        let lines: Vec<String> = fs::read_to_string(&recorded_args)
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect();
        let rec_sep = lines.iter().position(|a| a == "--").unwrap();
        let rec_exp = lines
            .iter()
            .position(|a| a == "--expand-environment=no")
            .unwrap();
        assert!(rec_exp < rec_sep);

        let _ = fs::remove_dir_all(&tmp);
    }
}

#[test]
fn warmup_systemd_scope_probe_is_idempotent() {
    let _env_lock = ENV_TEST_LOCK.lock().unwrap();
    warmup_systemd_scope_probe();
    warmup_systemd_scope_probe();
}

#[cfg(target_os = "linux")]
#[test]
fn direct_command_sets_pdeathsig_and_bwrap_passes_die_with_parent() {
    use std::os::unix::process::ExitStatusExt;

    let tmp = std::env::temp_dir().join(format!("orca-sandbox-pdeath-{}", uuid::Uuid::new_v4()));
    let fake_home = tmp.join("home");
    let workdir = fake_home.join("Work").join("proj");
    fs::create_dir_all(&workdir).unwrap();

    // 1. Verify `bwrap` argv always includes `--die-with-parent` before `--`.
    let bwrap_spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Agy,
        job_mode: JobMode::Plan,
        exec_workdir: workdir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: Some(PathBuf::from("/usr/bin/bwrap")),
        pasta_bin: None,
        config: SandboxConfig::default(),
        session_staging_dir: None,
        empty_history_file: None,
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };
    let bwrap_argv: Vec<String> = build_bwrap_argv(
        Path::new("/usr/bin/true"),
        &[] as &[&str],
        &bwrap_spec,
        Some(&fake_home),
    )
    .unwrap()
    .into_iter()
    .map(|s| s.to_string_lossy().into_owned())
    .collect();
    let bwrap_sep = bwrap_argv.iter().position(|a| a == "--").unwrap();
    let dwp_idx = bwrap_argv
        .iter()
        .position(|a| a == "--die-with-parent")
        .expect("bwrap argv must include --die-with-parent");
    assert!(dwp_idx < bwrap_sep);

    let assert_killed_by_pdeathsig = |mut child: std::process::Child, label: &str| {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            match child.try_wait().unwrap() {
                Some(status) => {
                    assert_eq!(
                        status.signal(),
                        Some(9),
                        "{label}: expected SIGKILL (9) from PR_SET_PDEATHSIG, got {status:?}"
                    );
                    break;
                }
                None => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        panic!(
                            "{label}: child survived spawning thread exit (PR_SET_PDEATHSIG not effective)"
                        );
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
        }
    };

    // 2. Direct (non-bwrap) command spawned on a short-lived thread must die immediately with
    //    SIGKILL when its parent thread exits.
    let direct_workdir = workdir.clone();
    let direct_child = std::thread::spawn(move || {
        let mut cmd = build_direct_command(
            Path::new("/usr/bin/sleep"),
            &["30"],
            &direct_workdir,
            HarnessKind::Agy,
            &SandboxConfig::default(),
        );
        cmd.as_std_mut()
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap()
    })
    .join()
    .unwrap();
    assert_killed_by_pdeathsig(direct_child, "direct command");

    // 3. `wrap_command_with_systemd_scope` must preserve PR_SET_PDEATHSIG across the wrapper
    //    (simulated with an exec-in-place wrapper script mirroring `systemd-run --scope`).
    let mock_wrapper = tmp.join("mock-scope-exec");
    fs::write(
        &mock_wrapper,
        "#!/bin/sh\n\
         while [ \"$#\" -gt 0 ]; do\n\
           if [ \"$1\" = \"--\" ]; then\n\
             shift\n\
             exec \"$@\"\n\
           fi\n\
           shift\n\
         done\n\
         exit 2\n",
    )
    .unwrap();
    fs::set_permissions(&mock_wrapper, fs::Permissions::from_mode(0o755)).unwrap();

    let wrapped_workdir = workdir.clone();
    let wrapped_child = std::thread::spawn(move || {
        let inner = build_direct_command(
            Path::new("/usr/bin/sleep"),
            &["30"],
            &wrapped_workdir,
            HarnessKind::Codex,
            &SandboxConfig::default(),
        );
        let mut wrapped = wrap_command_with_systemd_scope(&mock_wrapper, HarnessKind::Codex, inner);
        wrapped
            .as_std_mut()
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap()
    })
    .join()
    .unwrap();
    assert_killed_by_pdeathsig(wrapped_child, "systemd-scope wrapped command");

    let _ = fs::remove_dir_all(&tmp);
}
