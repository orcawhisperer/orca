/// N4 unit test: verifies `wrap_command_with_pasta` argv construction, cwd & env preservation,
/// `build_pasta_probe_command` flags, mock probe success/failure, and `isolate_worker_loopback`.
#[test]
fn pasta_wrapper_argv_probe_and_graceful_fallback() {
    let fake_home =
        std::env::temp_dir().join(format!("orca-sandbox-pasta-u-{}", uuid::Uuid::new_v4()));
    let workdir = fake_home.join("Work").join("proj");
    fs::create_dir_all(&workdir).unwrap();

    // 1. Verify probe argv blocks host->ns, ns->host, and gw->host loopback forwarding.
    let probe_cmd = build_pasta_probe_command(Path::new("/usr/bin/pasta"));
    assert_eq!(probe_cmd.get_program(), OsStr::new("/usr/bin/pasta"));
    let probe_args: Vec<String> = probe_cmd
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        probe_args,
        vec![
            "--config-net",
            "--no-map-gw",
            "--tcp-ports",
            "none",
            "--udp-ports",
            "none",
            "--tcp-ns",
            "none",
            "--udp-ns",
            "none",
            "--dns",
            "none",
            "--quiet",
            "--",
            resolve_true_bin(),
        ]
    );

    // 2. Verify `wrap_command_with_pasta` preserves inner bwrap program, argv, cwd, and env.
    let wrapped_pasta = {
        let _env_lock = ENV_TEST_LOCK.lock().unwrap();
        let _guard = EnvVarGuard::set(&[
            ("GEMINI_API_KEY", "orcad-key"),
            ("GOOGLE_API_KEY", "google-key"),
            ("ORCA_AGY_GEMINI_API_KEY", "agy-dedicated-key"),
        ]);
        let spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Agy,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(PathBuf::from("/usr/bin/bwrap")),
            pasta_bin: Some(PathBuf::from("/usr/bin/pasta")),
            config: SandboxConfig {
                agy_pass_gemini_api_key: false,
                agy_gemini_api_key_env: Some("ORCA_AGY_GEMINI_API_KEY".to_string()),
                isolate_worker_loopback: true,
                ..SandboxConfig::default()
            },
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        let inner = build_bwrap_command(
            Path::new("/usr/bin/bwrap"),
            Path::new("/usr/local/bin/agy"),
            &["--sandbox"],
            &spec,
            Some(&fake_home),
            true,
        )
        .unwrap();
        wrap_command_with_pasta(Path::new("/usr/bin/pasta"), inner)
    };

    let std_cmd = wrapped_pasta.as_std();
    assert_eq!(std_cmd.get_program(), OsStr::new("/usr/bin/pasta"));
    assert_eq!(std_cmd.get_current_dir(), Some(workdir.as_path()));
    let args: Vec<String> = std_cmd
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    let sep_idx = args.iter().position(|a| a == "--").unwrap();
    assert_eq!(
        &args[..sep_idx],
        &[
            "--config-net",
            "--no-map-gw",
            "--tcp-ports",
            "none",
            "--udp-ports",
            "none",
            "--tcp-ns",
            "none",
            "--udp-ns",
            "none",
            "--dns",
            "none",
            "--quiet",
        ]
    );
    assert_eq!(args[sep_idx + 1], "/usr/bin/bwrap");
    assert!(args.ends_with(&[
        "--".to_string(),
        "/usr/local/bin/agy".to_string(),
        "--sandbox".to_string(),
    ]));
    assert!(!args.iter().any(|a| a.contains("agy-dedicated-key")));

    let envs: Vec<(String, Option<String>)> = std_cmd
        .get_envs()
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.map(|val| val.to_string_lossy().into_owned()),
            )
        })
        .collect();
    assert!(envs.contains(&(
        "GEMINI_API_KEY".to_string(),
        Some("agy-dedicated-key".to_string())
    )));
    assert!(envs.contains(&("GOOGLE_API_KEY".to_string(), None)));
    assert!(envs.contains(&("ORCA_AGY_GEMINI_API_KEY".to_string(), None)));

    // 3. Missing / failing `pasta` probe returns `false` and `resolve_effective_pasta` falls
    //    back gracefully to `None`.
    assert!(!probe_pasta_binary(Path::new(
        "/nonexistent/orca-missing-pasta"
    )));
    let disabled_spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Agy,
        job_mode: JobMode::Plan,
        exec_workdir: workdir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: Some(PathBuf::from("/usr/bin/bwrap")),
        pasta_bin: Some(PathBuf::from(resolve_true_bin())),
        config: SandboxConfig {
            isolate_worker_loopback: false,
            ..SandboxConfig::default()
        },
        session_staging_dir: None,
        empty_history_file: None,
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };
    assert_eq!(resolve_effective_pasta(&disabled_spec), None);

    #[cfg(unix)]
    {
        let mock_ok = fake_home.join("mock-pasta-ok");
        let mock_fail = fake_home.join("mock-pasta-fail");
        fs::write(&mock_ok, "#!/bin/sh\nexit 0\n").unwrap();
        fs::write(&mock_fail, "#!/bin/sh\nexit 1\n").unwrap();
        fs::set_permissions(&mock_ok, fs::Permissions::from_mode(0o755)).unwrap();
        fs::set_permissions(&mock_fail, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(probe_pasta_binary(&mock_ok));
        assert!(!probe_pasta_binary(&mock_fail));

        let fallback_spec = SandboxSpec {
            pasta_bin: Some(mock_fail),
            config: SandboxConfig {
                isolate_worker_loopback: true,
                ..SandboxConfig::default()
            },
            ..disabled_spec
        };
        assert_eq!(resolve_effective_pasta(&fallback_spec), None);
    }

    let _ = fs::remove_dir_all(&fake_home);
}

/// N4 live penetration test: verifies `/usr/bin/pasta` runs unprivileged, exits immediately on
/// child exit, and blocks host `127.0.0.1` loopback listeners (including non-ephemeral ports
/// like Brave DevTools `9222`) when `isolate_worker_loopback = true` (while reaching the same
/// listener when `isolate_worker_loopback = false`).
#[tokio::test]
async fn bwrap_pasta_isolates_host_loopback_and_exits_cleanly() {
    let Some(bwrap) = host_bwrap_or_skip() else {
        return;
    };
    let Some(pasta) = host_pasta_or_skip() else {
        return;
    };

    let fake_home =
        std::env::temp_dir().join(format!("orca-sandbox-pasta-live-{}", uuid::Uuid::new_v4()));
    let workdir = fake_home.join("Work").join("proj");
    fs::create_dir_all(&workdir).unwrap();

    // Bind a host loopback TCP listener on a non-ephemeral port (< 32768) so we ALSO catch
    // any regression where `pasta`'s default `-T auto` forwards non-ephemeral loopback ports!
    let listener = (19_222u16..24_000u16)
        .find_map(|port| std::net::TcpListener::bind(("127.0.0.1", port)).ok())
        .expect("must bind a non-ephemeral host loopback port for test");
    let port = listener.local_addr().unwrap().port();

    let connect_py = format!(
        "import socket; s = socket.socket(); s.settimeout(1.5); s.connect(('127.0.0.1', {port})); print('CONNECTED')"
    );

    // 1. With `isolate_worker_loopback = true`: host 127.0.0.1:<port> MUST be unreachable,
    //    and `pasta` MUST exit promptly after the child finishes.
    let isolated_spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Agy,
        job_mode: JobMode::Plan,
        exec_workdir: workdir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: Some(bwrap.clone()),
        pasta_bin: Some(pasta.clone()),
        config: SandboxConfig {
            isolate_worker_loopback: true,
            ..SandboxConfig::default()
        },
        session_staging_dir: None,
        empty_history_file: None,
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };
    let started = Instant::now();
    let iso_out = spawn_sandboxed_child_with_home(
        Path::new("/usr/bin/python3"),
        &["-c", &connect_py],
        &isolated_spec,
        Some(&fake_home),
        ChildStdio {
            stdin: Stdio::null(),
            stdout: Stdio::piped(),
            stderr: Stdio::piped(),
        },
    )
    .await
    .unwrap()
    .wait_with_output()
    .await
    .unwrap();
    assert!(
        started.elapsed() < Duration::from_secs(4),
        "pasta-isolated bwrap took too long to exit: {:?}",
        started.elapsed()
    );
    assert!(
        !iso_out.status.success(),
        "pasta-isolated bwrap worker MUST NOT reach host 127.0.0.1:{port}; stdout='{}' stderr='{}'",
        String::from_utf8_lossy(&iso_out.stdout),
        String::from_utf8_lossy(&iso_out.stderr)
    );
    assert!(
        !String::from_utf8_lossy(&iso_out.stdout).contains("CONNECTED"),
        "host loopback connection unexpectedly succeeded under pasta"
    );

    // 2. Positive control (`isolate_worker_loopback = false`): host 127.0.0.1:<port> IS reachable.
    let shared_spec = SandboxSpec {
        config: SandboxConfig {
            isolate_worker_loopback: false,
            ..SandboxConfig::default()
        },
        ..isolated_spec
    };
    let shared_out = spawn_sandboxed_child_with_home(
        Path::new("/usr/bin/python3"),
        &["-c", &connect_py],
        &shared_spec,
        Some(&fake_home),
        ChildStdio {
            stdin: Stdio::null(),
            stdout: Stdio::piped(),
            stderr: Stdio::piped(),
        },
    )
    .await
    .unwrap()
    .wait_with_output()
    .await
    .unwrap();
    assert!(
        shared_out.status.success(),
        "positive control with isolate_worker_loopback=false should reach 127.0.0.1:{port}: {}",
        String::from_utf8_lossy(&shared_out.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&shared_out.stdout).trim(),
        "CONNECTED"
    );

    drop(listener);
    let _ = fs::remove_dir_all(&fake_home);
}

/// Unit tests for the inverted PID-attach `bwrap` + `pasta` protocol:
/// - `parse_bwrap_child_pid` strict validation
/// - `build_bwrap_argv_inner` emits `--unshare-user --uid 0 --gid 0 --unshare-net --info-fd --block-fd`
/// - `build_pasta_attach_command` argv and secret scrubbing
/// - `build_sandboxed_command_with_home_meta` does NOT wrap `bwrap` inside `pasta`
/// - `PastaNetGuard` removes its pidfile/dir on drop without signalling unrelated PIDs
#[test]
fn pasta_pid_attach_argv_parser_and_guard_invariants() {
    // 1. `parse_bwrap_child_pid`
    assert_eq!(
        parse_bwrap_child_pid(br#"{"child-pid": 4242, "mnt-namespace": 4026532999}"#).unwrap(),
        4242
    );
    assert!(parse_bwrap_child_pid(b"").is_err());
    assert!(parse_bwrap_child_pid(b"{}").is_err());
    assert!(parse_bwrap_child_pid(br#"{"child-pid": 0}"#).is_err());
    assert!(parse_bwrap_child_pid(br#"{"child-pid": 1}"#).is_err());
    assert!(parse_bwrap_child_pid(br#"{"child-pid": -5}"#).is_err());
    assert!(parse_bwrap_child_pid(br#"{"child-pid": 9999999999999}"#).is_err());

    let fake_home =
        std::env::temp_dir().join(format!("orca-pasta-attach-u-{}", uuid::Uuid::new_v4()));
    let workdir = fake_home.join("Work").join("proj");
    fs::create_dir_all(&workdir).unwrap();

    // 2. `build_bwrap_argv_inner` with `pasta_handshake_fds`
    let spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Agy,
        job_mode: JobMode::Plan,
        exec_workdir: workdir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: Some(PathBuf::from("/usr/bin/bwrap")),
        pasta_bin: Some(PathBuf::from("/usr/bin/pasta")),
        config: SandboxConfig {
            isolate_worker_loopback: true,
            ..SandboxConfig::default()
        },
        session_staging_dir: None,
        empty_history_file: None,
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };
    let env_plan = resolve_harness_env_plan(Some(spec.harness), &spec.config);
    let (argv, _) = build_bwrap_argv_inner(
        Path::new("/usr/bin/true"),
        &[] as &[&str],
        &spec,
        &env_plan,
        BwrapBuildOptions {
            home_override: Some(&fake_home),
            pasta_active: true,
            pasta_handshake_fds: Some((17, 19)),
            use_tmp_overlay: true,
        },
    )
    .unwrap();
    let argv_strs: Vec<String> = argv
        .iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    assert!(
        argv_strs.windows(10).any(|w| {
            w == [
                "--unshare-user",
                "--uid",
                "0",
                "--gid",
                "0",
                "--unshare-net",
                "--info-fd",
                "17",
                "--block-fd",
                "19",
            ]
        }),
        "missing inverted bwrap handshake flags in argv: {argv_strs:?}"
    );

    // 3. `build_pasta_attach_command` argv & env scrubbing
    let pidfile = fake_home.join("pasta.pid");
    let attach_cmd = {
        let _env_lock = ENV_TEST_LOCK.lock().unwrap();
        let _guard = EnvVarGuard::set(&[
            ("GEMINI_API_KEY", "secret-gemini"),
            ("ORCA_INTERNAL_TOKEN", "secret-orca"),
        ]);
        build_pasta_attach_command(Path::new("/usr/bin/pasta"), &pidfile, 4242)
    };
    let std_attach = attach_cmd.as_std();
    assert_eq!(std_attach.get_program(), OsStr::new("/usr/bin/pasta"));
    let attach_args: Vec<String> = std_attach
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    let pidfile_str = pidfile.to_string_lossy().into_owned();
    assert_eq!(
        attach_args,
        vec![
            "--config-net",
            "--no-map-gw",
            "--tcp-ports",
            "none",
            "--udp-ports",
            "none",
            "--tcp-ns",
            "none",
            "--udp-ns",
            "none",
            "--dns",
            "none",
            "--quiet",
            "-P",
            pidfile_str.as_str(),
            "4242",
        ]
    );
    let attach_envs: Vec<(String, Option<String>)> = std_attach
        .get_envs()
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.map(|val| val.to_string_lossy().into_owned()),
            )
        })
        .collect();
    assert!(attach_envs.contains(&("GEMINI_API_KEY".to_string(), None)));
    assert!(attach_envs.contains(&("ORCA_INTERNAL_TOKEN".to_string(), None)));

    // 4. `build_sandboxed_command_with_home_meta` does NOT wrap `bwrap` inside `pasta`.
    #[cfg(unix)]
    {
        let mock_bwrap = fake_home.join("mock-bwrap");
        let mock_pasta = fake_home.join("mock-pasta");
        write_atomic_exec_script(&mock_bwrap, "#!/bin/sh\necho --tmp-overlay\nexit 0\n");
        write_atomic_exec_script(&mock_pasta, "#!/bin/sh\nexit 0\n");
        let mock_spec = SandboxSpec {
            bwrap_bin: Some(mock_bwrap.clone()),
            pasta_bin: Some(mock_pasta),
            ..spec
        };
        let built = build_sandboxed_command_with_home_meta(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &mock_spec,
            Some(&fake_home),
        )
        .unwrap();
        assert_eq!(
            built.command.as_std().get_program(),
            mock_bwrap.as_os_str(),
            "build_sandboxed_command must not wrap bwrap inside pasta in the old broken order"
        );

        // 5. `PastaNetGuard` cleans up pidfile + owned temp dir and refuses to signal
        //    unrelated non-pasta PIDs or same-binary `pasta` PIDs with a different pidfile.
        assert!(cmdline_contains_exact_arg(
            b"/usr/bin/pasta\0-P\0/tmp/orca-pasta-a/pasta.pid\x0012345\0",
            b"/tmp/orca-pasta-a/pasta.pid"
        ));
        assert!(!cmdline_contains_exact_arg(
            b"/usr/bin/pasta\0-P\0/tmp/orca-pasta-a/pasta.pid.other\x0012345\0",
            b"/tmp/orca-pasta-a/pasta.pid"
        ));
        assert!(!cmdline_contains_exact_arg(
            b"/usr/bin/pasta\0-P\0/tmp/orca-pasta-b/pasta.pid\x0012345\0",
            b"/tmp/orca-pasta-a/pasta.pid"
        ));
        assert!(!cmdline_contains_exact_arg(b"/usr/bin/pasta\0-P\0\0", b""));

        let mut sleeper = std::process::Command::new("/bin/sleep")
            .arg("30")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let guard = PastaNetGuard::create_for_staging(None, false).unwrap();
        let guard_pidfile = guard.pidfile().to_path_buf();
        let guard_dir = guard_pidfile.parent().unwrap().to_path_buf();
        fs::write(&guard_pidfile, format!("{}\n", sleeper.id())).unwrap();
        drop(guard);
        assert!(
            !guard_pidfile.exists(),
            "PastaNetGuard must delete pidfile on Drop"
        );
        assert!(
            !guard_dir.exists(),
            "PastaNetGuard must delete owned temp dir on Drop"
        );
        assert!(
            sleeper.try_wait().unwrap().is_none(),
            "PastaNetGuard MUST NOT signal unrelated non-pasta PID"
        );
        let _ = sleeper.kill();
        let _ = sleeper.wait();

        // 6. Same-binary PID-reuse check: a process whose `/proc/<pid>/comm` starts with
        //    `"pasta"` MUST NOT be signalled unless `/proc/<pid>/cmdline` contains this
        //    guard's exact pidfile path.
        let fake_pasta = fake_home.join("pasta-mock");
        write_atomic_exec_script(
            &fake_pasta,
            "#!/usr/bin/python3\nimport time\ntime.sleep(30)\n",
        );
        let other_pidfile = fake_home.join("other-worker-pasta.pid");
        let mut other_pasta = std::process::Command::new(&fake_pasta)
            .arg("-P")
            .arg(&other_pidfile)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        // Wait briefly for execve so `/proc/<pid>/comm` reflects `pasta-mock`.
        let wait_deadline = Instant::now() + Duration::from_secs(2);
        while !proc_comm_starts_with_pasta(other_pasta.id()) && Instant::now() < wait_deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            proc_comm_starts_with_pasta(other_pasta.id()),
            "mock pasta script should have comm starting with 'pasta'"
        );
        assert!(!proc_cmdline_contains_pidfile(
            other_pasta.id(),
            Path::new("/tmp/different-pasta.pid")
        ));
        let guard_other = PastaNetGuard::create_for_staging(None, false).unwrap();
        let guard_other_pidfile = guard_other.pidfile().to_path_buf();
        fs::write(&guard_other_pidfile, format!("{}\n", other_pasta.id())).unwrap();
        drop(guard_other);
        std::thread::sleep(Duration::from_millis(50));
        assert!(
            other_pasta.try_wait().unwrap().is_none(),
            "PastaNetGuard MUST NOT signal a concurrent pasta PID whose cmdline lacks its exact pidfile"
        );
        let _ = other_pasta.kill();
        let _ = other_pasta.wait();

        // Matching comm AND matching exact pidfile in cmdline DOES get terminated on Drop.
        let guard_match = PastaNetGuard::create_for_staging(None, false).unwrap();
        let guard_match_pidfile = guard_match.pidfile().to_path_buf();
        let mut matching_pasta = std::process::Command::new(&fake_pasta)
            .arg("-P")
            .arg(&guard_match_pidfile)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let wait_deadline = Instant::now() + Duration::from_secs(2);
        while (!proc_comm_starts_with_pasta(matching_pasta.id())
            || !proc_cmdline_contains_pidfile(matching_pasta.id(), &guard_match_pidfile))
            && Instant::now() < wait_deadline
        {
            std::thread::sleep(Duration::from_millis(10));
        }
        fs::write(&guard_match_pidfile, format!("{}\n", matching_pasta.id())).unwrap();
        drop(guard_match);
        let term_deadline = Instant::now() + Duration::from_secs(2);
        let mut exited = false;
        while Instant::now() < term_deadline {
            if matching_pasta.try_wait().unwrap().is_some() {
                exited = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        if !exited {
            let _ = matching_pasta.kill();
        }
        let _ = matching_pasta.wait();
        assert!(
            exited,
            "PastaNetGuard MUST terminate a matching pasta PID whose cmdline contains its exact pidfile"
        );
    }

    let _ = fs::remove_dir_all(&fake_home);
}

/// Deterministic end-to-end test of `spawn_sandboxed_child_with_home`'s real Linux `pipe2` +
/// `FD_CLOEXEC` clear + `--info-fd` + `pasta -P <pidfile> <child_pid>` + `--block-fd`
/// handshake using mock `bwrap`/`pasta` scripts (runs everywhere including CI without userns):
/// 1. Happy path: `pasta` attaches & writes marker BEFORE `bwrap` unblocks `--block-fd`;
///    `PastaNetGuard` cleans up `<pidfile>` on drop.
/// 2. `pasta` failure path: blocked `bwrap` is killed BEFORE `--block-fd` closes so worker
///    NEVER runs without `pasta`, and `HarnessError::SpawnFailed` includes `pasta` stderr.
/// 3. Early `bwrap` failure path: `bwrap` exits with error without writing `--info-fd` ->
///    caller receives `SpawnedSandboxedChild` and observes `bwrap`'s real stderr cleanly.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn spawn_sandboxed_child_mock_pasta_handshake_and_failure_paths() {
    let tmp = std::env::temp_dir().join(format!("orca-pasta-hs-mock-{}", uuid::Uuid::new_v4()));
    let fake_home = tmp.join("home");
    let workdir = fake_home.join("Work").join("proj");
    fs::create_dir_all(&workdir).unwrap();

    let pasta_attached_marker = tmp.join("pasta_attached");
    let unblocked_marker = tmp.join("bwrap_unblocked");
    let observed_pidfile_log = tmp.join("observed_pidfile");
    let mock_bwrap = tmp.join("mock-bwrap.py");
    let mock_pasta_ok = tmp.join("mock-pasta-ok.py");
    let mock_pasta_fail_after_probe = tmp.join("mock-pasta-fail.py");
    let pasta_fail_state = tmp.join("pasta_fail_probe_done");
    let mock_bwrap_early_err = tmp.join("mock-bwrap-early-err.py");

    write_atomic_exec_script(
        &mock_bwrap,
        &format!(
            r#"#!/usr/bin/python3
import json, os, sys

args = sys.argv[1:]
if "--help" in args:
    print("--tmp-overlay")
    sys.exit(0)
if "--info-fd" not in args:
    sys.exit(0)

info_fd = int(args[args.index("--info-fd") + 1])
block_fd = int(args[args.index("--block-fd") + 1])

for flag in ("--unshare-user", "--uid", "--gid", "--unshare-net"):
    assert flag in args, f"missing {{flag}} in {{args}}"

os.write(info_fd, json.dumps({{"child-pid": os.getpid()}}).encode("utf-8"))
os.close(info_fd)

b = os.read(block_fd, 1)
os.close(block_fd)
with open({unblocked:?}, "w") as f:
    f.write("UNBLOCKED\n")
if b != b"1":
    sys.stderr.write(f"unexpected block-fd byte: {{b!r}}\n")
    sys.exit(2)
if not os.path.exists({attached:?}):
    sys.stderr.write("pasta did not attach before block-fd unblocked!\n")
    sys.exit(3)
print("HANDSHAKE_OK")
"#,
            unblocked = unblocked_marker.to_string_lossy(),
            attached = pasta_attached_marker.to_string_lossy(),
        ),
    );

    write_atomic_exec_script(
        &mock_pasta_ok,
        &format!(
            r#"#!/usr/bin/python3
import os, sys

args = sys.argv[1:]
if "--" in args:
    sys.exit(0)
if "-P" not in args:
    sys.stderr.write(f"missing -P in {{args}}\n")
    sys.exit(1)
pidfile = args[args.index("-P") + 1]
target_pid = int(args[-1])
assert target_pid > 1
with open(pidfile, "w") as f:
    f.write("99999999\n")
with open({pidfile_log:?}, "w") as f:
    f.write(pidfile)
with open({attached:?}, "w") as f:
    f.write(str(target_pid))
"#,
            pidfile_log = observed_pidfile_log.to_string_lossy(),
            attached = pasta_attached_marker.to_string_lossy(),
        ),
    );

    // 1. Happy path: `pasta` attaches before `bwrap` unblocks, and pidfile is removed on Drop.
    let happy_spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Agy,
        job_mode: JobMode::Execute,
        exec_workdir: workdir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: Some(mock_bwrap.clone()),
        pasta_bin: Some(mock_pasta_ok.clone()),
        config: SandboxConfig {
            isolate_worker_loopback: true,
            ..SandboxConfig::default()
        },
        session_staging_dir: None,
        empty_history_file: None,
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };
    let spawned = spawn_sandboxed_child_with_home(
        Path::new("/usr/bin/true"),
        &[] as &[&str],
        &happy_spec,
        Some(&fake_home),
        ChildStdio {
            stdin: Stdio::null(),
            stdout: Stdio::piped(),
            stderr: Stdio::piped(),
        },
    )
    .await
    .unwrap();
    let pidfile_recorded = PathBuf::from(fs::read_to_string(&observed_pidfile_log).unwrap());
    assert!(
        pidfile_recorded.is_file(),
        "pidfile should exist while SpawnedSandboxedChild is alive"
    );
    let out = spawned.wait_with_output().await.unwrap();
    assert!(
        out.status.success(),
        "mock handshake failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "HANDSHAKE_OK");
    assert!(
        !pidfile_recorded.exists(),
        "PastaNetGuard must delete pidfile after SpawnedSandboxedChild completes"
    );

    // 2. `pasta` failure path: succeeds on probe, fails on attach -> blocked `bwrap` is killed
    //    BEFORE `blk_w` closes so `unblocked_marker` is NEVER created!
    let _ = fs::remove_file(&unblocked_marker);
    let _ = fs::remove_file(&pasta_attached_marker);
    write_atomic_exec_script(
        &mock_pasta_fail_after_probe,
        &format!(
            r#"#!/usr/bin/python3
import os, sys

if not os.path.exists({state:?}):
    with open({state:?}, "w") as f:
        f.write("probed\n")
    sys.exit(0)
sys.stderr.write("mock pasta attach failure\n")
sys.exit(1)
"#,
            state = pasta_fail_state.to_string_lossy(),
        ),
    );
    let fail_pasta_spec = SandboxSpec {
        pasta_bin: Some(mock_pasta_fail_after_probe),
        ..happy_spec.clone()
    };
    let err = spawn_sandboxed_child_with_home(
        Path::new("/usr/bin/true"),
        &[] as &[&str],
        &fail_pasta_spec,
        Some(&fake_home),
        ChildStdio {
            stdin: Stdio::null(),
            stdout: Stdio::piped(),
            stderr: Stdio::piped(),
        },
    )
    .await
    .unwrap_err();
    let err_msg = err.to_string();
    assert!(
        matches!(err, HarnessError::SpawnFailed(_))
            && err_msg.contains("mock pasta attach failure"),
        "expected SpawnFailed with pasta stderr, got: {err_msg}"
    );
    assert!(
        !unblocked_marker.exists(),
        "blocked bwrap MUST be killed before --block-fd closes when pasta fails"
    );

    // 3. Early `bwrap` failure path: `bwrap` exits non-zero without writing to `--info-fd` ->
    //    caller receives `SpawnedSandboxedChild` and captures `bwrap`'s real stderr!
    write_atomic_exec_script(
        &mock_bwrap_early_err,
        r#"#!/usr/bin/python3
import sys

args = sys.argv[1:]
if "--help" in args:
    print("--tmp-overlay")
    sys.exit(0)
if "--info-fd" not in args:
    sys.exit(0)
sys.stderr.write("bwrap: simulated early mount failure\n")
sys.exit(1)
"#,
    );
    let early_err_spec = SandboxSpec {
        bwrap_bin: Some(mock_bwrap_early_err),
        pasta_bin: Some(mock_pasta_ok),
        ..happy_spec
    };
    let early_spawned = spawn_sandboxed_child_with_home(
        Path::new("/usr/bin/true"),
        &[] as &[&str],
        &early_err_spec,
        Some(&fake_home),
        ChildStdio {
            stdin: Stdio::null(),
            stdout: Stdio::piped(),
            stderr: Stdio::piped(),
        },
    )
    .await
    .unwrap();
    let early_out = early_spawned.wait_with_output().await.unwrap();
    assert!(!early_out.status.success());
    assert!(
        String::from_utf8_lossy(&early_out.stderr).contains("bwrap: simulated early mount failure"),
        "expected real bwrap stderr to surface cleanly, got: {}",
        String::from_utf8_lossy(&early_out.stderr)
    );

    let _ = fs::remove_dir_all(&tmp);
}

/// Live `NoNewPrivileges=1` + `pasta` + `bwrap --tmp-overlay` penetration test:
/// Spawns a fresh test subprocess with `prctl(PR_SET_NO_NEW_PRIVS, 1)` (NEVER mutating the
/// cargo test runner process itself!) and proves `NoNewPrivileges=1`, `probe_pasta_binary`,
/// PID-attached `pasta` loopback isolation (`127.0.0.1` unreachable), `bwrap --tmp-overlay`
/// on `~/.gemini`, and `CapEff == 0000000000000000` ALL pass together!
#[cfg(target_os = "linux")]
#[tokio::test]
async fn bwrap_pasta_and_tmp_overlay_work_under_no_new_privileges() {
    const NNP_ENV: &str = "ORCA_TEST_NNP_SUBPROCESS";
    const NNP_PORT_ENV: &str = "ORCA_TEST_NNP_LOOPBACK_PORT";

    if std::env::var_os(NNP_ENV).is_none() {
        let Some(_bwrap) = host_bwrap_or_skip() else {
            return;
        };
        let Some(_pasta) = host_pasta_or_skip() else {
            return;
        };
        if !bwrap_supports_tmp_overlay() {
            eprintln!("skipping NNP tmp-overlay test: host bwrap does not support --tmp-overlay");
            return;
        }

        let listener = (19_222u16..24_000u16)
            .find_map(|port| std::net::TcpListener::bind(("127.0.0.1", port)).ok())
            .expect("must bind a host loopback port for NNP test");
        let port = listener.local_addr().unwrap().port();

        let exe = std::env::current_exe().expect("resolve test binary path");
        let mut cmd = tokio::process::Command::new(exe);
        cmd.args([
            "--exact",
            "harness::sandbox::tests::bwrap_pasta_and_tmp_overlay_work_under_no_new_privileges",
            "--test-threads=1",
            "--nocapture",
        ])
        .env(NNP_ENV, "1")
        .env(NNP_PORT_ENV, port.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

        // Set `PR_SET_NO_NEW_PRIVS = 1` ONLY in the forked child test subprocess (never on
        // the parent cargo test runner process!).
        // SAFETY: Async-signal-safe `prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)` before `execve`.
        unsafe {
            cmd.pre_exec(|| fs_safe::set_no_new_privs());
        }

        let out = cmd
            .output()
            .await
            .expect("failed spawning NNP test subprocess");
        drop(listener);
        assert!(
            out.status.success(),
            "NNP + pasta + bwrap --tmp-overlay test subprocess failed!\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        return;
    }

    // Running inside the `NoNewPrivs=1` child subprocess: verify kernel enforced NNP!
    let self_status = fs::read_to_string("/proc/self/status").unwrap();
    assert!(
        self_status.lines().any(|l| l.trim() == "NoNewPrivs:\t1"),
        "subprocess must run with NoNewPrivs=1, got:\n{self_status}"
    );

    let bwrap = resolve_bwrap_bin(None).expect("bwrap must be present in NNP subprocess");
    let pasta = resolve_pasta_bin(None).expect("pasta must be present in NNP subprocess");
    assert!(
        probe_pasta_binary(&pasta),
        "probe_pasta_binary MUST succeed under NoNewPrivileges=1"
    );
    let port: u16 = std::env::var(NNP_PORT_ENV)
        .expect("NNP loopback port env must be set")
        .parse()
        .expect("valid port");

    let raw_home =
        std::env::temp_dir().join(format!("orca-nnp-pasta-ovl-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&raw_home).unwrap();
    let fake_home = fs::canonicalize(&raw_home).unwrap();
    let workdir = fake_home.join("Work").join("proj");
    let agy_dir = fake_home.join(".gemini").join("antigravity-cli");
    fs::create_dir_all(&workdir).unwrap();
    fs::create_dir_all(&agy_dir).unwrap();
    let host_settings = agy_dir.join("settings.json");
    let orig_settings = r#"{"model":"orig-host-settings"}"#;
    fs::write(&host_settings, orig_settings).unwrap();

    let spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Agy,
        job_mode: JobMode::Execute,
        exec_workdir: workdir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: Some(bwrap),
        pasta_bin: Some(pasta),
        config: SandboxConfig {
            isolate_worker_loopback: true,
            ..SandboxConfig::default()
        },
        session_staging_dir: None,
        empty_history_file: None,
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };

    let verify_py = format!(
        r#"import os, socket, sys

status = dict(
    line.split(":", 1)
    for line in open("/proc/self/status")
    if ":" in line
)
nnp = status["NoNewPrivs"].strip()
cap_eff = status["CapEff"].strip()
assert nnp == "1", f"expected NoNewPrivs=1, got {{nnp}}"
assert cap_eff == "0000000000000000", f"expected CapEff=0, got {{cap_eff}}"

settings_path = {settings:?}
assert open(settings_path).read() == {orig:?}, "host settings unreadable inside tmp-overlay"
with open(settings_path, "w") as f:
    f.write("mutated-in-ephemeral-overlay")
ephemeral_path = os.path.join(os.path.dirname(settings_path), "ephemeral.txt")
with open(ephemeral_path, "w") as f:
    f.write("only-in-tmpfs")
assert open(ephemeral_path).read() == "only-in-tmpfs"

s = socket.socket()
s.settimeout(1.5)
try:
    s.connect(("127.0.0.1", {port}))
    sys.stderr.write("ERROR: host loopback unexpectedly reachable under pasta!\n")
    sys.exit(42)
except OSError:
    pass
finally:
    s.close()

print("NNP_PASTA_OVERLAY_OK")
"#,
        settings = host_settings.to_string_lossy(),
        orig = orig_settings,
        port = port,
    );

    let started = Instant::now();
    let out = spawn_sandboxed_child_with_home(
        Path::new("/usr/bin/python3"),
        &["-c", &verify_py],
        &spec,
        Some(&fake_home),
        ChildStdio {
            stdin: Stdio::null(),
            stdout: Stdio::piped(),
            stderr: Stdio::piped(),
        },
    )
    .await
    .expect("spawn_sandboxed_child MUST succeed under NoNewPrivileges=1 with pasta + --tmp-overlay")
    .wait_with_output()
    .await
    .unwrap();

    assert!(
        started.elapsed() < Duration::from_secs(5),
        "NNP pasta+bwrap run took too long: {:?}",
        started.elapsed()
    );
    assert!(
        out.status.success(),
        "NNP + pasta + --tmp-overlay worker failed: stdout='{}' stderr='{}'",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "NNP_PASTA_OVERLAY_OK"
    );
    assert_eq!(
        fs::read_to_string(&host_settings).unwrap(),
        orig_settings,
        "host ~/.gemini/antigravity-cli/settings.json MUST remain unmodified after --tmp-overlay"
    );
    assert!(
        !agy_dir.join("ephemeral.txt").exists(),
        "ephemeral overlay file MUST NOT appear on host"
    );

    let _ = fs::remove_dir_all(&fake_home);
}
