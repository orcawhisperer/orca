use std::collections::HashSet;
use std::ffi::OsString;
use std::fs;
use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant};

use crate::types::JobMode;

use super::super::*;
use super::EnvVarGuard;

#[test]
fn worker_sandbox_mode_serde_and_from_str() {
    assert_eq!(WorkerSandboxMode::default(), WorkerSandboxMode::Bwrap);
    assert_eq!(
        serde_json::to_string(&WorkerSandboxMode::Auto).unwrap(),
        "\"auto\""
    );
    assert_eq!(
        serde_json::to_string(&WorkerSandboxMode::Bwrap).unwrap(),
        "\"bwrap\""
    );
    assert_eq!(
        serde_json::to_string(&WorkerSandboxMode::Off).unwrap(),
        "\"off\""
    );
    assert_eq!(
        "bwrap".parse::<WorkerSandboxMode>().unwrap(),
        WorkerSandboxMode::Bwrap
    );
    assert_eq!(
        "off".parse::<WorkerSandboxMode>().unwrap(),
        WorkerSandboxMode::Off
    );
    assert!("bogus".parse::<WorkerSandboxMode>().is_err());
}

/// N1 & N2 regression: `GEMINI_API_KEY` policy is controlled strictly by `orcad`-owned
/// [`SandboxConfig`] — NEVER by sandbox-writable `~/.gemini/antigravity-cli/settings.json`
/// (which also eliminates the FIFO blocking hang).
#[tokio::test]
async fn agy_gemini_key_policy_is_orcad_owned_and_ignores_settings_json_and_fifos() {
    let fake_home =
        std::env::temp_dir().join(format!("orca-sandbox-agy-gem-{}", uuid::Uuid::new_v4()));
    let workdir = fake_home.join("Work").join("proj");
    let agy_cfg_dir = fake_home.join(".gemini").join("antigravity-cli");
    fs::create_dir_all(&workdir).unwrap();
    fs::create_dir_all(&agy_cfg_dir).unwrap();
    let settings_file = agy_cfg_dir.join("settings.json");

    // Even if sandboxed `agy` wrote `{"modelProvider":"gemini"}` into settings.json, default
    // `SandboxConfig` (`agy_pass_gemini_api_key = false`) MUST still scrub `GEMINI_API_KEY`!
    fs::write(&settings_file, r#"{"modelProvider":"gemini"}"#).unwrap();

    let default_cfg = SandboxConfig::default();
    assert!(!default_cfg.agy_pass_gemini_api_key);
    assert_eq!(default_cfg.agy_gemini_api_key_env, None);
    assert!(!default_cfg.claude_pass_anthropic_api_key);
    assert!(!default_cfg.codex_pass_openai_api_key);
    assert!(default_cfg.extra_scrub_env_vars.is_empty());
    assert!(default_cfg.isolate_worker_loopback);

    let opt_in_cfg = SandboxConfig {
        agy_pass_gemini_api_key: true,
        ..SandboxConfig::default()
    };
    let dedicated_orca_cfg = SandboxConfig {
        agy_gemini_api_key_env: Some("ORCA_AGY_GEMINI_API_KEY".to_string()),
        ..SandboxConfig::default()
    };
    let dedicated_custom_cfg = SandboxConfig {
        agy_gemini_api_key_env: Some("CUSTOM_AGY_GEMINI_KEY".to_string()),
        ..SandboxConfig::default()
    };
    let dedicated_unset_cfg = SandboxConfig {
        agy_pass_gemini_api_key: true,
        agy_gemini_api_key_env: Some("ORCA_UNSET_AGY_KEY".to_string()),
        ..SandboxConfig::default()
    };
    let invalid_env_cfg = SandboxConfig {
        agy_gemini_api_key_env: Some("bad-env-name".to_string()),
        ..SandboxConfig::default()
    };

    let to_strs = |v: Vec<OsString>| -> Vec<String> {
        v.into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect()
    };
    let mk_spec = |harness, mode, config| SandboxSpec {
        mode,
        harness,
        job_mode: JobMode::Plan,
        exec_workdir: workdir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: None,
        pasta_bin: None,
        config,
        session_staging_dir: None,
        empty_history_file: None,
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };

    // Invalid `agy_gemini_api_key_env` MUST fail closed!
    assert!(matches!(
        build_sandboxed_command_with_home(
            Path::new("/usr/bin/env"),
            &[] as &[&str],
            &mk_spec(HarnessKind::Agy, WorkerSandboxMode::Off, invalid_env_cfg),
            Some(&fake_home),
        ),
        Err(HarnessError::InvalidInput(_))
    ));

    let (
        default_agy_keys,
        default_agy_argv,
        optin_agy_keys,
        optin_claude_keys,
        optin_codex_keys,
        optin_none_keys,
        optin_agy_argv,
        optin_claude_argv,
        dedicated_agy_argv,
        dedicated_claude_argv,
        unset_agy_keys,
        default_agy_child,
        optin_agy_child,
        optin_claude_child,
        dedicated_orca_agy_child,
        dedicated_custom_agy_child,
        dedicated_custom_claude_child,
        dedicated_custom_codex_child,
    ) = {
        let _env_lock = ENV_TEST_LOCK.lock().unwrap();
        let _guard = EnvVarGuard::set(&[
            ("GEMINI_API_KEY", "orcad-primary-gemini-key"),
            ("GOOGLE_API_KEY", "test-google-secret"),
            ("ORCA_SECRET_TOKEN", "test-orca-secret"),
            ("ORCA_AGY_GEMINI_API_KEY", "dedicated-orca-agy-key"),
            ("CUSTOM_AGY_GEMINI_KEY", "dedicated-custom-agy-key"),
        ]);
        // Ensure ORCA_UNSET_AGY_KEY is absent for the fail-closed check.
        std::env::remove_var("ORCA_UNSET_AGY_KEY");

        let default_agy_keys =
            collect_scrubbed_env_keys_for_harness(Some(HarnessKind::Agy), &default_cfg);
        let default_agy_argv = to_strs(
            build_bwrap_argv(
                Path::new("/usr/bin/env"),
                &[] as &[&str],
                &mk_spec(
                    HarnessKind::Agy,
                    WorkerSandboxMode::Bwrap,
                    default_cfg.clone(),
                ),
                Some(&fake_home),
            )
            .unwrap(),
        );

        let optin_agy_keys =
            collect_scrubbed_env_keys_for_harness(Some(HarnessKind::Agy), &opt_in_cfg);
        let optin_claude_keys =
            collect_scrubbed_env_keys_for_harness(Some(HarnessKind::Claude), &opt_in_cfg);
        let optin_codex_keys =
            collect_scrubbed_env_keys_for_harness(Some(HarnessKind::Codex), &opt_in_cfg);
        let optin_none_keys = collect_scrubbed_env_keys_for_harness(None, &opt_in_cfg);

        let optin_agy_argv = to_strs(
            build_bwrap_argv(
                Path::new("/usr/bin/env"),
                &[] as &[&str],
                &mk_spec(
                    HarnessKind::Agy,
                    WorkerSandboxMode::Bwrap,
                    opt_in_cfg.clone(),
                ),
                Some(&fake_home),
            )
            .unwrap(),
        );
        let optin_claude_argv = to_strs(
            build_bwrap_argv(
                Path::new("/usr/bin/env"),
                &[] as &[&str],
                &mk_spec(
                    HarnessKind::Claude,
                    WorkerSandboxMode::Bwrap,
                    opt_in_cfg.clone(),
                ),
                Some(&fake_home),
            )
            .unwrap(),
        );
        let dedicated_agy_argv = to_strs(
            build_bwrap_argv(
                Path::new("/usr/bin/env"),
                &[] as &[&str],
                &mk_spec(
                    HarnessKind::Agy,
                    WorkerSandboxMode::Bwrap,
                    dedicated_custom_cfg.clone(),
                ),
                Some(&fake_home),
            )
            .unwrap(),
        );
        let dedicated_claude_argv = to_strs(
            build_bwrap_argv(
                Path::new("/usr/bin/env"),
                &[] as &[&str],
                &mk_spec(
                    HarnessKind::Claude,
                    WorkerSandboxMode::Bwrap,
                    dedicated_custom_cfg.clone(),
                ),
                Some(&fake_home),
            )
            .unwrap(),
        );
        let unset_agy_keys =
            collect_scrubbed_env_keys_for_harness(Some(HarnessKind::Agy), &dedicated_unset_cfg);

        let spawn_off = |harness, cfg| {
            let mut cmd = build_sandboxed_command_with_home(
                Path::new("/usr/bin/env"),
                &[] as &[&str],
                &mk_spec(harness, WorkerSandboxMode::Off, cfg),
                Some(&fake_home),
            )
            .unwrap();
            cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
            cmd.spawn().unwrap()
        };

        let default_agy_child = spawn_off(HarnessKind::Agy, default_cfg.clone());
        let optin_agy_child = spawn_off(HarnessKind::Agy, opt_in_cfg.clone());
        let optin_claude_child = spawn_off(HarnessKind::Claude, opt_in_cfg.clone());
        let dedicated_orca_agy_child = spawn_off(HarnessKind::Agy, dedicated_orca_cfg.clone());
        let dedicated_custom_agy_child = spawn_off(HarnessKind::Agy, dedicated_custom_cfg.clone());
        let dedicated_custom_claude_child =
            spawn_off(HarnessKind::Claude, dedicated_custom_cfg.clone());
        let dedicated_custom_codex_child =
            spawn_off(HarnessKind::Codex, dedicated_custom_cfg.clone());

        (
            default_agy_keys,
            default_agy_argv,
            optin_agy_keys,
            optin_claude_keys,
            optin_codex_keys,
            optin_none_keys,
            optin_agy_argv,
            optin_claude_argv,
            dedicated_agy_argv,
            dedicated_claude_argv,
            unset_agy_keys,
            default_agy_child,
            optin_agy_child,
            optin_claude_child,
            dedicated_orca_agy_child,
            dedicated_custom_agy_child,
            dedicated_custom_claude_child,
            dedicated_custom_codex_child,
        )
    };

    // 1. Secure-by-default: `GEMINI_API_KEY` is scrubbed even for `agy` with gemini settings.json!
    assert!(default_agy_keys.contains(&OsString::from("GEMINI_API_KEY")));
    assert!(default_agy_keys.contains(&OsString::from("GOOGLE_API_KEY")));
    assert!(default_agy_argv
        .windows(2)
        .any(|w| w == ["--unsetenv", "GEMINI_API_KEY"]));
    let default_agy_out = default_agy_child.wait_with_output().await.unwrap();
    let default_agy_stdout = String::from_utf8_lossy(&default_agy_out.stdout);
    assert!(!default_agy_stdout.contains("GEMINI_API_KEY="));
    assert!(!default_agy_stdout.contains("orcad-primary-gemini-key"));
    assert!(!default_agy_stdout.contains("ORCA_SECRET_TOKEN="));

    // 2. Explicit `agy_pass_gemini_api_key = true`: preserves `GEMINI_API_KEY` ONLY for `agy`.
    assert!(!optin_agy_keys.contains(&OsString::from("GEMINI_API_KEY")));
    assert!(optin_agy_keys.contains(&OsString::from("GOOGLE_API_KEY")));
    assert!(optin_agy_keys.contains(&OsString::from("ORCA_SECRET_TOKEN")));
    assert!(!optin_agy_argv
        .windows(2)
        .any(|w| w == ["--unsetenv", "GEMINI_API_KEY"]));
    for other in [&optin_claude_keys, &optin_codex_keys, &optin_none_keys] {
        assert!(other.contains(&OsString::from("GEMINI_API_KEY")));
        assert!(other.contains(&OsString::from("GOOGLE_API_KEY")));
        assert!(other.contains(&OsString::from("ORCA_SECRET_TOKEN")));
    }
    assert!(optin_claude_argv
        .windows(2)
        .any(|w| w == ["--unsetenv", "GEMINI_API_KEY"]));

    let optin_agy_out = optin_agy_child.wait_with_output().await.unwrap();
    let optin_agy_stdout = String::from_utf8_lossy(&optin_agy_out.stdout);
    assert!(optin_agy_stdout.contains("GEMINI_API_KEY=orcad-primary-gemini-key"));
    assert!(!optin_agy_stdout.contains("GOOGLE_API_KEY="));
    assert!(!optin_agy_stdout.contains("ORCA_SECRET_TOKEN="));

    let optin_claude_out = optin_claude_child.wait_with_output().await.unwrap();
    let optin_claude_stdout = String::from_utf8_lossy(&optin_claude_out.stdout);
    assert!(!optin_claude_stdout.contains("GEMINI_API_KEY="));
    assert!(!optin_claude_stdout.contains("GOOGLE_API_KEY="));
    assert!(!optin_claude_stdout.contains("ORCA_SECRET_TOKEN="));

    // 3. Dedicated `agy_gemini_api_key_env`: injects ONLY into `agy` as `GEMINI_API_KEY`
    //    (NEVER on bwrap argv!) and scrubs the dedicated var from EVERY harness.
    assert!(!dedicated_agy_argv
        .iter()
        .any(|a| a.contains("dedicated-custom-agy-key")));
    assert!(!dedicated_agy_argv
        .windows(2)
        .any(|w| w == ["--unsetenv", "GEMINI_API_KEY"]));
    assert!(dedicated_agy_argv
        .windows(2)
        .any(|w| w == ["--unsetenv", "CUSTOM_AGY_GEMINI_KEY"]));
    assert!(dedicated_claude_argv
        .windows(2)
        .any(|w| w == ["--unsetenv", "GEMINI_API_KEY"]));
    assert!(dedicated_claude_argv
        .windows(2)
        .any(|w| w == ["--unsetenv", "CUSTOM_AGY_GEMINI_KEY"]));

    let ded_orca_out = dedicated_orca_agy_child.wait_with_output().await.unwrap();
    let ded_orca_stdout = String::from_utf8_lossy(&ded_orca_out.stdout);
    assert!(ded_orca_stdout.contains("GEMINI_API_KEY=dedicated-orca-agy-key"));
    assert!(!ded_orca_stdout.contains("orcad-primary-gemini-key"));
    assert!(!ded_orca_stdout.contains("ORCA_AGY_GEMINI_API_KEY="));

    let ded_custom_agy_out = dedicated_custom_agy_child.wait_with_output().await.unwrap();
    let ded_custom_agy_stdout = String::from_utf8_lossy(&ded_custom_agy_out.stdout);
    assert!(ded_custom_agy_stdout.contains("GEMINI_API_KEY=dedicated-custom-agy-key"));
    assert!(!ded_custom_agy_stdout.contains("orcad-primary-gemini-key"));
    assert!(!ded_custom_agy_stdout.contains("CUSTOM_AGY_GEMINI_KEY="));

    for other_child in [dedicated_custom_claude_child, dedicated_custom_codex_child] {
        let out = other_child.wait_with_output().await.unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(!stdout.contains("GEMINI_API_KEY="));
        assert!(!stdout.contains("CUSTOM_AGY_GEMINI_KEY="));
        assert!(!stdout.contains("dedicated-custom-agy-key"));
        assert!(!stdout.contains("ORCA_AGY_GEMINI_API_KEY="));
    }

    // 4. Configured dedicated env var that is UNSET fails closed (scrubs `GEMINI_API_KEY`).
    assert!(unset_agy_keys.contains(&OsString::from("GEMINI_API_KEY")));

    // 5. N2 regression: replacing `settings.json` with a real FIFO MUST NEVER block!
    #[cfg(unix)]
    {
        fs::remove_file(&settings_file).unwrap();
        let mkfifo = std::process::Command::new("mkfifo")
            .arg(&settings_file)
            .status();
        if mkfifo.is_ok_and(|s| s.success()) {
            let started = Instant::now();
            let fifo_argv = build_bwrap_argv(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &mk_spec(HarnessKind::Agy, WorkerSandboxMode::Bwrap, default_cfg),
                Some(&fake_home),
            )
            .unwrap();
            assert!(
                started.elapsed() < Duration::from_secs(1),
                "FIFO settings.json must never block sandbox construction"
            );
            let settings_str = settings_file.to_string_lossy().into_owned();
            let argv_strs = to_strs(fifo_argv);
            assert!(
                !argv_strs
                    .windows(3)
                    .any(|w| w == ["--ro-bind", &settings_str, &settings_str]),
                "FIFO settings.json must not be --ro-bind mounted"
            );
        }
    }

    let _ = fs::remove_dir_all(&fake_home);
}

#[test]
fn extra_scrub_env_vars_validation_fails_closed() {
    let tmp = std::env::temp_dir().join(format!("orca-sandbox-val-{}", uuid::Uuid::new_v4()));
    let fake_home = tmp.join("home");
    let workdir = fake_home.join("Work").join("proj");
    fs::create_dir_all(&workdir).unwrap();

    let valid_cfg = SandboxConfig {
        extra_scrub_env_vars: vec![
            "CUSTOM_BRAIN_KEY".to_string(),
            "PROVIDER_2_TOKEN".to_string(),
            "A".repeat(128),
        ],
        ..SandboxConfig::default()
    };
    assert!(valid_cfg.validate().is_ok());

    let too_long = "A".repeat(129);
    for bad in [
        "",
        "   ",
        "lower_case",
        "BAD-NAME",
        "FOO=BAR",
        "HAS SPACE",
        "FOO$BAR",
        " LEADING",
        "TRAILING ",
        too_long.as_str(),
    ] {
        let bad_cfg = SandboxConfig {
            extra_scrub_env_vars: vec!["VALID_KEY".to_string(), bad.to_string()],
            ..SandboxConfig::default()
        };
        let err = bad_cfg.validate().unwrap_err();
        assert!(
            matches!(err, HarnessError::InvalidInput(_)),
            "expected InvalidInput for extra_scrub_env_vars entry '{bad}', got: {err:?}"
        );

        for mode in [WorkerSandboxMode::Off, WorkerSandboxMode::Bwrap] {
            let spec = SandboxSpec {
                mode,
                harness: HarnessKind::Claude,
                job_mode: JobMode::Plan,
                exec_workdir: workdir.clone(),
                worktree_path: None,
                worktree_git_admin_dir: None,
                bwrap_bin: None,
                pasta_bin: None,
                config: bad_cfg.clone(),
                session_staging_dir: None,
                empty_history_file: None,
                agy_conversations_staging_dir: None,
                agy_ephemeral_masks_dir: None,
            };
            assert!(
                matches!(
                    build_sandboxed_command_with_home(
                        Path::new("/usr/bin/env"),
                        &[] as &[&str],
                        &spec,
                        Some(&fake_home),
                    ),
                    Err(HarnessError::InvalidInput(_))
                ),
                "expected build_sandboxed_command_with_home to fail closed for '{bad}' in {mode:?}"
            );
            assert!(
                matches!(
                    build_bwrap_argv(
                        Path::new("/usr/bin/env"),
                        &[] as &[&str],
                        &spec,
                        Some(&fake_home),
                    ),
                    Err(HarnessError::InvalidInput(_))
                ),
                "expected build_bwrap_argv to fail closed for '{bad}'"
            );
        }
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn multi_provider_env_scrub_plan_and_per_harness_opt_in_matrix() {
    let tmp = std::env::temp_dir().join(format!("orca-sandbox-multi-{}", uuid::Uuid::new_v4()));
    let fake_home = tmp.join("home");
    let workdir = fake_home.join("Work").join("proj");
    fs::create_dir_all(&workdir).unwrap();

    let _env_lock = ENV_TEST_LOCK.lock().unwrap();
    let _guard = EnvVarGuard::set(&[
        ("GEMINI_API_KEY", "test-gemini-key"),
        ("GOOGLE_API_KEY", "test-google-key"),
        ("ANTHROPIC_API_KEY", "test-anthropic-key"),
        ("OPENAI_API_KEY", "test-openai-key"),
        ("OPENROUTER_API_KEY", "test-openrouter-key"),
        ("OLLAMA_API_KEY", "test-ollama-key"),
        ("ORCA_MULTI_KEY_SECRET", "test-orca-secret"),
        ("CUSTOM_BRAIN_API_KEY", "test-custom-brain-key"),
        ("HARMLESS_KEEP_VAR", "keep-value"),
    ]);

    let all_six_keys = [
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "OLLAMA_API_KEY",
    ];

    // 1. Plain `scrub_child_env` and `scrub_std_child_env` strip all 6 keys + ORCA_*.
    let mut tokio_cmd = tokio::process::Command::new("/usr/bin/env");
    scrub_child_env(&mut tokio_cmd);
    let removed_tokio: Vec<String> = tokio_cmd
        .as_std()
        .get_envs()
        .filter(|(_, v)| v.is_none())
        .map(|(k, _)| k.to_string_lossy().into_owned())
        .collect();
    for key in all_six_keys.iter().chain(["ORCA_MULTI_KEY_SECRET"].iter()) {
        assert!(
            removed_tokio.iter().any(|k| k == key),
            "scrub_child_env must remove {key}"
        );
    }
    assert!(!removed_tokio.iter().any(|k| k == "HARMLESS_KEEP_VAR"));

    let mut std_cmd = std::process::Command::new("/usr/bin/env");
    scrub_std_child_env(&mut std_cmd);
    let removed_std: Vec<String> = std_cmd
        .get_envs()
        .filter(|(_, v)| v.is_none())
        .map(|(k, _)| k.to_string_lossy().into_owned())
        .collect();
    for key in all_six_keys.iter().chain(["ORCA_MULTI_KEY_SECRET"].iter()) {
        assert!(
            removed_std.iter().any(|k| k == key),
            "scrub_std_child_env must remove {key}"
        );
    }

    let assert_unique = |keys: &[OsString], label: &str| {
        let mut seen = HashSet::new();
        for k in keys {
            assert!(
                seen.insert(k.clone()),
                "{label}: duplicate key {:?} in remove_keys",
                k
            );
        }
    };

    let bwrap_unsetenv_keys = |harness: HarnessKind, cfg: &SandboxConfig| -> Vec<String> {
        let spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: None,
            pasta_bin: None,
            config: cfg.clone(),
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        let argv: Vec<String> = build_bwrap_argv(
            Path::new("/usr/bin/env"),
            &[] as &[&str],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
        argv.windows(2)
            .filter(|w| w[0] == "--unsetenv")
            .map(|w| w[1].clone())
            .collect()
    };

    // 2. Default policy + duplicate `extra_scrub_env_vars` strips everything across all harnesses
    //    and plain children, with strict deduplication.
    let default_with_extra = SandboxConfig {
        extra_scrub_env_vars: vec![
            "CUSTOM_BRAIN_API_KEY".to_string(),
            "CUSTOM_BRAIN_API_KEY".to_string(),
            "OPENAI_API_KEY".to_string(),
        ],
        ..SandboxConfig::default()
    };
    for harness in [
        Some(HarnessKind::Agy),
        Some(HarnessKind::Claude),
        Some(HarnessKind::Codex),
        None,
    ] {
        let plan = resolve_harness_env_plan(harness, &default_with_extra);
        assert_unique(&plan.remove_keys, "default_with_extra");
        assert!(plan.inject_gemini_api_key.is_none());
        for key in all_six_keys
            .iter()
            .chain(["ORCA_MULTI_KEY_SECRET", "CUSTOM_BRAIN_API_KEY"].iter())
        {
            assert!(
                plan.remove_keys.contains(&OsString::from(key)),
                "default policy must strip {key} for {harness:?}"
            );
        }
        if let Some(h) = harness {
            let unset = bwrap_unsetenv_keys(h, &default_with_extra);
            for key in all_six_keys
                .iter()
                .chain(["ORCA_MULTI_KEY_SECRET", "CUSTOM_BRAIN_API_KEY"].iter())
            {
                assert!(
                    unset.iter().any(|k| k == key),
                    "bwrap --unsetenv must strip {key} for {h:?}"
                );
            }
        }
    }

    // 3. `claude_pass_anthropic_api_key = true`: passes `ANTHROPIC_API_KEY` ONLY to `Claude`
    //    (even when also listed in `extra_scrub_env_vars`), still strips all other keys, and
    //    NEVER passes `ANTHROPIC_API_KEY` to `Agy`, `Codex`, or plain children.
    let claude_opt_in = SandboxConfig {
        claude_pass_anthropic_api_key: true,
        extra_scrub_env_vars: vec![
            "ANTHROPIC_API_KEY".to_string(),
            "CUSTOM_BRAIN_API_KEY".to_string(),
        ],
        ..SandboxConfig::default()
    };
    let claude_plan = resolve_harness_env_plan(Some(HarnessKind::Claude), &claude_opt_in);
    assert_unique(&claude_plan.remove_keys, "claude_opt_in");
    assert!(
        !claude_plan
            .remove_keys
            .contains(&OsString::from("ANTHROPIC_API_KEY")),
        "claude opt-in must preserve ANTHROPIC_API_KEY for Claude"
    );
    let claude_unset = bwrap_unsetenv_keys(HarnessKind::Claude, &claude_opt_in);
    assert!(!claude_unset.iter().any(|k| k == "ANTHROPIC_API_KEY"));
    for key in [
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "OLLAMA_API_KEY",
        "ORCA_MULTI_KEY_SECRET",
        "CUSTOM_BRAIN_API_KEY",
    ] {
        assert!(
            claude_plan.remove_keys.contains(&OsString::from(key)),
            "claude opt-in must still strip {key}"
        );
        assert!(
            claude_unset.iter().any(|k| k == key),
            "claude opt-in bwrap --unsetenv must still strip {key}"
        );
    }
    for other in [Some(HarnessKind::Agy), Some(HarnessKind::Codex), None] {
        let plan = resolve_harness_env_plan(other, &claude_opt_in);
        assert_unique(&plan.remove_keys, "claude_opt_in_other");
        assert!(
            plan.remove_keys
                .contains(&OsString::from("ANTHROPIC_API_KEY")),
            "claude_pass_anthropic_api_key must NEVER pass ANTHROPIC_API_KEY to {other:?}"
        );
        if let Some(h) = other {
            let unset = bwrap_unsetenv_keys(h, &claude_opt_in);
            assert!(unset.iter().any(|k| k == "ANTHROPIC_API_KEY"));
        }
    }

    // 4. `codex_pass_openai_api_key = true`: passes `OPENAI_API_KEY` ONLY to `Codex`
    //    (even when also listed in `extra_scrub_env_vars`), still strips all other keys, and
    //    NEVER passes `OPENAI_API_KEY` to `Agy`, `Claude`, or plain children.
    let codex_opt_in = SandboxConfig {
        codex_pass_openai_api_key: true,
        extra_scrub_env_vars: vec![
            "OPENAI_API_KEY".to_string(),
            "CUSTOM_BRAIN_API_KEY".to_string(),
        ],
        ..SandboxConfig::default()
    };
    let codex_plan = resolve_harness_env_plan(Some(HarnessKind::Codex), &codex_opt_in);
    assert_unique(&codex_plan.remove_keys, "codex_opt_in");
    assert!(
        !codex_plan
            .remove_keys
            .contains(&OsString::from("OPENAI_API_KEY")),
        "codex opt-in must preserve OPENAI_API_KEY for Codex"
    );
    let codex_unset = bwrap_unsetenv_keys(HarnessKind::Codex, &codex_opt_in);
    assert!(!codex_unset.iter().any(|k| k == "OPENAI_API_KEY"));
    for key in [
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
        "OLLAMA_API_KEY",
        "ORCA_MULTI_KEY_SECRET",
        "CUSTOM_BRAIN_API_KEY",
    ] {
        assert!(
            codex_plan.remove_keys.contains(&OsString::from(key)),
            "codex opt-in must still strip {key}"
        );
        assert!(
            codex_unset.iter().any(|k| k == key),
            "codex opt-in bwrap --unsetenv must still strip {key}"
        );
    }
    for other in [Some(HarnessKind::Agy), Some(HarnessKind::Claude), None] {
        let plan = resolve_harness_env_plan(other, &codex_opt_in);
        assert_unique(&plan.remove_keys, "codex_opt_in_other");
        assert!(
            plan.remove_keys.contains(&OsString::from("OPENAI_API_KEY")),
            "codex_pass_openai_api_key must NEVER pass OPENAI_API_KEY to {other:?}"
        );
        if let Some(h) = other {
            let unset = bwrap_unsetenv_keys(h, &codex_opt_in);
            assert!(unset.iter().any(|k| k == "OPENAI_API_KEY"));
        }
    }

    // 5. `agy_pass_gemini_api_key = true` also exempts `GEMINI_API_KEY` from
    //    `extra_scrub_env_vars` ONLY for `Agy`.
    let agy_opt_in = SandboxConfig {
        agy_pass_gemini_api_key: true,
        extra_scrub_env_vars: vec![
            "GEMINI_API_KEY".to_string(),
            "CUSTOM_BRAIN_API_KEY".to_string(),
        ],
        ..SandboxConfig::default()
    };
    let agy_plan = resolve_harness_env_plan(Some(HarnessKind::Agy), &agy_opt_in);
    assert!(!agy_plan
        .remove_keys
        .contains(&OsString::from("GEMINI_API_KEY")));
    assert!(agy_plan
        .remove_keys
        .contains(&OsString::from("CUSTOM_BRAIN_API_KEY")));
    assert!(
        resolve_harness_env_plan(Some(HarnessKind::Claude), &agy_opt_in)
            .remove_keys
            .contains(&OsString::from("GEMINI_API_KEY"))
    );

    let _ = fs::remove_dir_all(&tmp);
}

/// Spawn-inside-guard non-bwrap `Off` mode + plain `scrub_child_env` verification (runs in
/// both sandboxed CI and host): proves all 6 provider keys, `ORCA_*`, and custom
/// `extra_scrub_env_vars` are absent inside live spawned child processes by default, while
/// per-harness opt-in flags pass ONLY their own key to their own harness.
#[tokio::test]
async fn off_mode_env_scrub_strips_all_provider_keys_orca_and_extra_vars() {
    let tmp = std::env::temp_dir().join(format!("orca-sandbox-off-{}", uuid::Uuid::new_v4()));
    let fake_home = tmp.join("home");
    let workdir = fake_home.join("Work").join("proj");
    fs::create_dir_all(&workdir).unwrap();

    let secrets = [
        ("GEMINI_API_KEY", "off-secret-gemini"),
        ("GOOGLE_API_KEY", "off-secret-google"),
        ("ANTHROPIC_API_KEY", "off-secret-anthropic"),
        ("OPENAI_API_KEY", "off-secret-openai"),
        ("OPENROUTER_API_KEY", "off-secret-openrouter"),
        ("OLLAMA_API_KEY", "off-secret-ollama"),
        ("ORCA_OFF_MULTI_SECRET", "off-secret-orca"),
        ("CUSTOM_BRAIN_OFF_KEY", "off-secret-custom-brain"),
    ];

    let mk_off_spec = |harness, config| SandboxSpec {
        mode: WorkerSandboxMode::Off,
        harness,
        job_mode: JobMode::Plan,
        exec_workdir: workdir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: None,
        pasta_bin: None,
        config,
        session_staging_dir: None,
        empty_history_file: None,
        agy_conversations_staging_dir: None,
        agy_ephemeral_masks_dir: None,
    };

    let (
        plain_child,
        default_children,
        claude_optin_claude,
        claude_optin_agy,
        claude_optin_codex,
        codex_optin_codex,
        codex_optin_agy,
        codex_optin_claude,
    ) = {
        let _env_lock = ENV_TEST_LOCK.lock().unwrap();
        let mut env_pairs: Vec<(&str, &str)> = secrets.to_vec();
        env_pairs.push(("HARMLESS_OFF_VAR", "visible-to-child"));
        let _guard = EnvVarGuard::set(&env_pairs);

        let mut plain_cmd = tokio::process::Command::new("/usr/bin/env");
        plain_cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        scrub_child_env(&mut plain_cmd);
        let plain_child = plain_cmd.spawn().unwrap();

        let spawn_off = |harness, cfg| {
            let mut cmd = build_sandboxed_command_with_home(
                Path::new("/usr/bin/env"),
                &[] as &[&str],
                &mk_off_spec(harness, cfg),
                Some(&fake_home),
            )
            .unwrap();
            cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
            cmd.spawn().unwrap()
        };

        let default_cfg = SandboxConfig {
            extra_scrub_env_vars: vec!["CUSTOM_BRAIN_OFF_KEY".to_string()],
            ..SandboxConfig::default()
        };
        let default_children = [
            (
                HarnessKind::Agy,
                spawn_off(HarnessKind::Agy, default_cfg.clone()),
            ),
            (
                HarnessKind::Claude,
                spawn_off(HarnessKind::Claude, default_cfg.clone()),
            ),
            (
                HarnessKind::Codex,
                spawn_off(HarnessKind::Codex, default_cfg),
            ),
        ];

        let claude_optin_cfg = SandboxConfig {
            claude_pass_anthropic_api_key: true,
            extra_scrub_env_vars: vec!["CUSTOM_BRAIN_OFF_KEY".to_string()],
            ..SandboxConfig::default()
        };
        let claude_optin_claude = spawn_off(HarnessKind::Claude, claude_optin_cfg.clone());
        let claude_optin_agy = spawn_off(HarnessKind::Agy, claude_optin_cfg.clone());
        let claude_optin_codex = spawn_off(HarnessKind::Codex, claude_optin_cfg);

        let codex_optin_cfg = SandboxConfig {
            codex_pass_openai_api_key: true,
            extra_scrub_env_vars: vec!["CUSTOM_BRAIN_OFF_KEY".to_string()],
            ..SandboxConfig::default()
        };
        let codex_optin_codex = spawn_off(HarnessKind::Codex, codex_optin_cfg.clone());
        let codex_optin_agy = spawn_off(HarnessKind::Agy, codex_optin_cfg.clone());
        let codex_optin_claude = spawn_off(HarnessKind::Claude, codex_optin_cfg);

        (
            plain_child,
            default_children,
            claude_optin_claude,
            claude_optin_agy,
            claude_optin_codex,
            codex_optin_codex,
            codex_optin_agy,
            codex_optin_claude,
        )
    };

    // 1. Plain `scrub_child_env` child sees HARMLESS_OFF_VAR and NONE of the 6 keys / ORCA_*.
    let plain_out = plain_child.wait_with_output().await.unwrap();
    assert!(plain_out.status.success());
    let plain_stdout = String::from_utf8_lossy(&plain_out.stdout);
    assert!(plain_stdout.contains("HARMLESS_OFF_VAR=visible-to-child"));
    for (key, val) in &secrets[..7] {
        assert!(
            !plain_stdout.contains(&format!("{key}=")),
            "plain scrub_child_env leaked {key}"
        );
        assert!(
            !plain_stdout.contains(val),
            "plain scrub_child_env leaked value for {key}"
        );
    }

    // 2. Default Off-mode harness spawns strip ALL 6 keys + ORCA_* + custom extra_scrub_env_vars.
    for (harness, child) in default_children {
        let out = child.wait_with_output().await.unwrap();
        assert!(out.status.success());
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("HARMLESS_OFF_VAR=visible-to-child"));
        for (key, val) in &secrets {
            assert!(
                !stdout.contains(&format!("{key}=")),
                "default Off mode for {harness:?} leaked {key}"
            );
            assert!(
                !stdout.contains(val),
                "default Off mode for {harness:?} leaked value for {key}"
            );
        }
    }

    // 3. `claude_pass_anthropic_api_key = true` passes ONLY ANTHROPIC_API_KEY to Claude.
    let co_claude_stdout =
        String::from_utf8_lossy(&claude_optin_claude.wait_with_output().await.unwrap().stdout)
            .into_owned();
    assert!(co_claude_stdout.contains("ANTHROPIC_API_KEY=off-secret-anthropic"));
    for (key, val) in &secrets {
        if *key != "ANTHROPIC_API_KEY" {
            assert!(!co_claude_stdout.contains(&format!("{key}=")));
            assert!(!co_claude_stdout.contains(val));
        }
    }
    for (label, child) in [("agy", claude_optin_agy), ("codex", claude_optin_codex)] {
        let stdout =
            String::from_utf8_lossy(&child.wait_with_output().await.unwrap().stdout).into_owned();
        for (key, val) in &secrets {
            assert!(
                !stdout.contains(&format!("{key}=")),
                "claude_pass_anthropic_api_key leaked {key} to {label}"
            );
            assert!(!stdout.contains(val));
        }
    }

    // 4. `codex_pass_openai_api_key = true` passes ONLY OPENAI_API_KEY to Codex.
    let xo_codex_stdout =
        String::from_utf8_lossy(&codex_optin_codex.wait_with_output().await.unwrap().stdout)
            .into_owned();
    assert!(xo_codex_stdout.contains("OPENAI_API_KEY=off-secret-openai"));
    for (key, val) in &secrets {
        if *key != "OPENAI_API_KEY" {
            assert!(!xo_codex_stdout.contains(&format!("{key}=")));
            assert!(!xo_codex_stdout.contains(val));
        }
    }
    for (label, child) in [("agy", codex_optin_agy), ("claude", codex_optin_claude)] {
        let stdout =
            String::from_utf8_lossy(&child.wait_with_output().await.unwrap().stdout).into_owned();
        for (key, val) in &secrets {
            assert!(
                !stdout.contains(&format!("{key}=")),
                "codex_pass_openai_api_key leaked {key} to {label}"
            );
            assert!(!stdout.contains(val));
        }
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn delegated_harnesses_scrub_ambient_secrets_while_plain_children_keep_ssh_auth_sock() {
    let _env_lock = ENV_TEST_LOCK.lock().unwrap();
    let _guard = EnvVarGuard::set(&[
        ("ANTHROPIC_WORKSPACE_ID", "ws-secret-123"),
        ("GITHUB_TOKEN", "ghp_secret_123"),
        ("GH_TOKEN", "gho_secret_456"),
        ("SSH_AUTH_SOCK", "/run/user/1000/ssh-agent.sock"),
        ("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE123"),
        ("AWS_SECRET_ACCESS_KEY", "aws-secret-xyz"),
        ("AWS_SESSION_TOKEN", "aws-sess-tok"),
        ("STRIPE_API_KEY", "sk_live_test"),
        ("APP_SIGNING_SECRET", "signing-secret"),
        ("CLOUD_SECRET_KEY", "cloud-secret-key"),
        ("STORAGE_ACCESS_KEY", "storage-access-key"),
        ("NPM_TOKEN", "npm-tok-123"),
        ("XDG_SESSION_TOKEN", "xdg-session-ok"),
        ("XDG_ACTIVATION_TOKEN", "xdg-activation-ok"),
        ("HARMLESS_SYSTEM_VAR", "keep-me"),
        ("ANTHROPIC_API_KEY", "anthropic-key-123"),
        ("OPENAI_API_KEY", "openai-key-123"),
        ("GEMINI_API_KEY", "gemini-key-123"),
    ]);

    let default_cfg = SandboxConfig::default();

    // 1. Plain children (`harness == None`): strip ANTHROPIC_WORKSPACE_ID and provider keys,
    //    but DO NOT strip SSH_AUTH_SOCK or user session tokens!
    let plain_plan = resolve_harness_env_plan(None, &default_cfg);
    assert!(plain_plan
        .remove_keys
        .contains(&OsString::from("ANTHROPIC_WORKSPACE_ID")));
    assert!(plain_plan
        .remove_keys
        .contains(&OsString::from("GEMINI_API_KEY")));
    assert!(
        !plain_plan
            .remove_keys
            .contains(&OsString::from("SSH_AUTH_SOCK")),
        "plain user terminals/children must keep SSH_AUTH_SOCK"
    );
    assert!(!plain_plan
        .remove_keys
        .contains(&OsString::from("XDG_SESSION_TOKEN")));
    assert!(!plain_plan
        .remove_keys
        .contains(&OsString::from("HARMLESS_SYSTEM_VAR")));

    // 2. Delegated harnesses (`Some(...)`): strip explicit secret vars + ambient patterns,
    //    preserving XDG_* session tokens and harmless vars.
    for harness in [HarnessKind::Agy, HarnessKind::Claude, HarnessKind::Codex] {
        let plan = resolve_harness_env_plan(Some(harness), &default_cfg);
        for expected_scrub in [
            "ANTHROPIC_WORKSPACE_ID",
            "GITHUB_TOKEN",
            "GH_TOKEN",
            "SSH_AUTH_SOCK",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "STRIPE_API_KEY",
            "APP_SIGNING_SECRET",
            "CLOUD_SECRET_KEY",
            "STORAGE_ACCESS_KEY",
            "NPM_TOKEN",
            "ANTHROPIC_API_KEY",
            "OPENAI_API_KEY",
            "GEMINI_API_KEY",
        ] {
            assert!(
                plan.remove_keys.contains(&OsString::from(expected_scrub)),
                "delegated harness {harness:?} must scrub {expected_scrub}"
            );
        }
        for expected_keep in [
            "XDG_SESSION_TOKEN",
            "XDG_ACTIVATION_TOKEN",
            "HARMLESS_SYSTEM_VAR",
        ] {
            assert!(
                !plan.remove_keys.contains(&OsString::from(expected_keep)),
                "delegated harness {harness:?} must preserve {expected_keep}"
            );
        }
    }

    // 3. Explicit per-harness opt-in pass-through STILL works despite `*_API_KEY` ambient rule!
    let claude_optin = SandboxConfig {
        claude_pass_anthropic_api_key: true,
        ..SandboxConfig::default()
    };
    let claude_plan = resolve_harness_env_plan(Some(HarnessKind::Claude), &claude_optin);
    assert!(!claude_plan
        .remove_keys
        .contains(&OsString::from("ANTHROPIC_API_KEY")));
    assert!(claude_plan
        .remove_keys
        .contains(&OsString::from("STRIPE_API_KEY")));
    assert!(claude_plan
        .remove_keys
        .contains(&OsString::from("OPENAI_API_KEY")));

    let codex_optin = SandboxConfig {
        codex_pass_openai_api_key: true,
        ..SandboxConfig::default()
    };
    let codex_plan = resolve_harness_env_plan(Some(HarnessKind::Codex), &codex_optin);
    assert!(!codex_plan
        .remove_keys
        .contains(&OsString::from("OPENAI_API_KEY")));
    assert!(codex_plan
        .remove_keys
        .contains(&OsString::from("ANTHROPIC_API_KEY")));

    let agy_optin = SandboxConfig {
        agy_pass_gemini_api_key: true,
        ..SandboxConfig::default()
    };
    let agy_plan = resolve_harness_env_plan(Some(HarnessKind::Agy), &agy_optin);
    assert!(!agy_plan
        .remove_keys
        .contains(&OsString::from("GEMINI_API_KEY")));
    assert!(agy_plan
        .remove_keys
        .contains(&OsString::from("GOOGLE_API_KEY")));
}

#[test]
fn proc_registered_extra_scrubbed_env_vars_are_unioned_into_sandbox() {
    let tmp = std::env::temp_dir().join(format!("orca-sandbox-proc-u-{}", uuid::Uuid::new_v4()));
    let fake_home = tmp.join("home");
    let workdir = fake_home.join("Work").join("proj");
    fs::create_dir_all(&workdir).unwrap();

    let custom_brain_key = "CUSTOM_PROC_REGISTERED_SANDBOX_KEY";
    let custom_agy_key = "CUSTOM_PROC_REGISTERED_AGY_KEY";

    let _env_lock = ENV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    crate::proc::register_extra_scrubbed_env_var(custom_brain_key);
    crate::proc::register_extra_scrubbed_env_var(custom_agy_key);

    let _guard = EnvVarGuard::set(&[
        (custom_brain_key, "proc-secret-brain"),
        (custom_agy_key, "proc-secret-agy"),
        ("GEMINI_API_KEY", "proc-secret-gemini"),
        ("ANTHROPIC_API_KEY", "proc-secret-anthropic"),
        ("OPENAI_API_KEY", "proc-secret-openai"),
    ]);

    // 1. Plain `collect_scrubbed_env_keys()` includes keys registered in `crate::proc`.
    let plain_keys = collect_scrubbed_env_keys();
    assert!(
        plain_keys.contains(&OsString::from(custom_brain_key)),
        "collect_scrubbed_env_keys must include crate::proc registered key"
    );
    assert!(
        plain_keys.contains(&OsString::from(custom_agy_key)),
        "collect_scrubbed_env_keys must include crate::proc registered agy key"
    );

    // 2. Default `resolve_harness_env_plan` scrubs both across ALL harnesses and `None`,
    //    and emits `--unsetenv` in `build_bwrap_argv`.
    let default_cfg = SandboxConfig::default();
    for harness in [
        Some(HarnessKind::Agy),
        Some(HarnessKind::Claude),
        Some(HarnessKind::Codex),
        None,
    ] {
        let plan = resolve_harness_env_plan(harness, &default_cfg);
        assert!(
            plan.remove_keys.contains(&OsString::from(custom_brain_key)),
            "resolve_harness_env_plan({harness:?}) must scrub {custom_brain_key}"
        );
        assert!(
            plan.remove_keys.contains(&OsString::from(custom_agy_key)),
            "resolve_harness_env_plan({harness:?}) must scrub {custom_agy_key}"
        );
    }

    let spec = SandboxSpec {
        mode: WorkerSandboxMode::Bwrap,
        harness: HarnessKind::Claude,
        job_mode: JobMode::Plan,
        exec_workdir: workdir.clone(),
        worktree_path: None,
        worktree_git_admin_dir: None,
        bwrap_bin: None,
        pasta_bin: None,
        config: default_cfg,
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
    assert!(
        argv.windows(2)
            .any(|w| w == ["--unsetenv", custom_brain_key]),
        "bwrap argv must emit --unsetenv for proc-registered key"
    );

    // 3. Opted-in harness pass-throughs are STILL respected when `crate::proc` is unioned:
    //    - `agy_pass_gemini_api_key = true` preserves `GEMINI_API_KEY` for Agy only
    //    - `agy_gemini_api_key_env = Some(custom_agy_key)` injects its value as `GEMINI_API_KEY`
    //      for Agy while scrubbing `custom_agy_key` itself and `custom_brain_key`
    //    - `claude_pass_anthropic_api_key = true` preserves `ANTHROPIC_API_KEY` for Claude only
    //    - `codex_pass_openai_api_key = true` preserves `OPENAI_API_KEY` for Codex only
    let agy_optin = SandboxConfig {
        agy_pass_gemini_api_key: true,
        ..SandboxConfig::default()
    };
    let agy_plan = resolve_harness_env_plan(Some(HarnessKind::Agy), &agy_optin);
    assert!(!agy_plan
        .remove_keys
        .contains(&OsString::from("GEMINI_API_KEY")));
    assert!(agy_plan
        .remove_keys
        .contains(&OsString::from(custom_brain_key)));

    let agy_dedicated = SandboxConfig {
        agy_gemini_api_key_env: Some(custom_agy_key.to_string()),
        ..SandboxConfig::default()
    };
    let agy_ded_plan = resolve_harness_env_plan(Some(HarnessKind::Agy), &agy_dedicated);
    assert_eq!(
        agy_ded_plan.inject_gemini_api_key,
        Some(OsString::from("proc-secret-agy"))
    );
    assert!(!agy_ded_plan
        .remove_keys
        .contains(&OsString::from("GEMINI_API_KEY")));
    assert!(agy_ded_plan
        .remove_keys
        .contains(&OsString::from(custom_agy_key)));
    assert!(agy_ded_plan
        .remove_keys
        .contains(&OsString::from(custom_brain_key)));

    let claude_optin = SandboxConfig {
        claude_pass_anthropic_api_key: true,
        ..SandboxConfig::default()
    };
    let claude_plan = resolve_harness_env_plan(Some(HarnessKind::Claude), &claude_optin);
    assert!(!claude_plan
        .remove_keys
        .contains(&OsString::from("ANTHROPIC_API_KEY")));
    assert!(claude_plan
        .remove_keys
        .contains(&OsString::from(custom_brain_key)));

    let codex_optin = SandboxConfig {
        codex_pass_openai_api_key: true,
        ..SandboxConfig::default()
    };
    let codex_plan = resolve_harness_env_plan(Some(HarnessKind::Codex), &codex_optin);
    assert!(!codex_plan
        .remove_keys
        .contains(&OsString::from("OPENAI_API_KEY")));
    assert!(codex_plan
        .remove_keys
        .contains(&OsString::from(custom_brain_key)));

    let _ = fs::remove_dir_all(&tmp);
}
