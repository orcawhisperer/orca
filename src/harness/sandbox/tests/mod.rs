use std::ffi::OsString;
use std::fs;
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

#[cfg(target_os = "linux")]
use crate::fs_safe;
use crate::fs_safe::resolve_true_bin;
use crate::harness::terminate_process_group;
use crate::types::JobMode;

use super::bwrap::{
    build_bwrap_argv_inner, build_bwrap_argv_with_tmp_overlay, build_bwrap_command,
    is_safe_local_bin_harness, probe_bwrap_tmp_overlay_binary, BwrapBuildOptions,
    AGY_QUARANTINE_SUBDIRS, CLAUDE_QUARANTINE_SUBDIRS, CODEX_QUARANTINE_SUBDIRS,
};
use super::pasta::{
    build_pasta_attach_command, build_pasta_probe_command, cmdline_contains_exact_arg,
    parse_bwrap_child_pid, resolve_effective_pasta, PastaNetGuard,
};
#[cfg(target_os = "linux")]
use super::pasta::{proc_cmdline_contains_pidfile, proc_comm_starts_with_pasta};
use super::staging::AGY_EPHEMERAL_MASK_FILES;
use super::*;

mod cgroup;
mod env;
mod staging;

struct EnvVarGuard {
    saved: Vec<(String, Option<OsString>)>,
}

impl EnvVarGuard {
    fn set(pairs: &[(&str, &str)]) -> Self {
        let mut saved = Vec::with_capacity(pairs.len());
        for (k, v) in pairs {
            saved.push(((*k).to_string(), std::env::var_os(k)));
            std::env::set_var(k, v);
        }
        Self { saved }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        for (k, prev) in self.saved.drain(..).rev() {
            match prev {
                Some(val) => std::env::set_var(&k, val),
                None => std::env::remove_var(&k),
            }
        }
    }
}

fn require_bwrap_tests_strict() -> bool {
    std::env::var_os("ORCA_REQUIRE_BWRAP_TESTS")
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

fn host_bwrap_or_skip() -> Option<PathBuf> {
    let strict = require_bwrap_tests_strict();
    match resolve_bwrap_bin(None) {
        Some(bin) if probe_bwrap_binary(&bin) => Some(bin),
        None if strict => {
            panic!("bwrap must be installed on host (ORCA_REQUIRE_BWRAP_TESTS is enabled)")
        }
        Some(_) if strict => panic!(
            "bwrap namespace probe failed — run host bwrap penetration tests outside restricted seccomp (ORCA_REQUIRE_BWRAP_TESTS is enabled)"
        ),
        _ => {
            eprintln!(
                "skipping bwrap test: bubblewrap unavailable or unprivileged user namespaces disabled (set ORCA_REQUIRE_BWRAP_TESTS=1 to fail instead)"
            );
            None
        }
    }
}

fn host_pasta_or_skip() -> Option<PathBuf> {
    let strict = require_bwrap_tests_strict();
    match resolve_pasta_bin(None) {
        Some(bin) if probe_pasta_binary(&bin) => Some(bin),
        None if strict => panic!(
            "pasta must be installed on host to run host loopback isolation penetration test (ORCA_REQUIRE_BWRAP_TESTS is enabled)"
        ),
        Some(_) if strict => panic!(
            "pasta unprivileged probe failed — run host penetration tests outside restricted seccomp (ORCA_REQUIRE_BWRAP_TESTS is enabled)"
        ),
        _ => {
            eprintln!(
                "skipping bwrap pasta test: pasta unavailable or unprivileged user/net namespaces disabled (set ORCA_REQUIRE_BWRAP_TESTS=1 to fail instead)"
            );
            None
        }
    }
}

#[cfg(unix)]
fn write_atomic_exec_script(path: &Path, body: &str) {
    let tmp = path
        .parent()
        .unwrap()
        .join(format!(".script-{}.tmp", uuid::Uuid::new_v4()));
    {
        let mut f = fs::File::create(&tmp).unwrap();
        f.write_all(body.as_bytes()).unwrap();
        f.sync_all().unwrap();
    }
    fs::set_permissions(&tmp, fs::Permissions::from_mode(0o755)).unwrap();
    fs::rename(&tmp, path).unwrap();
}

// Keep `bwrap_*` and `bwrap_pasta_*` tests directly inside `harness::sandbox::tests` so CI
// `--skip harness::sandbox::tests::bwrap_` / `--skip harness::sandbox::tests::bwrap_pasta_`
// filters and `--exact` self-reexec tests retain identical module paths.
include!("bwrap.rs");
include!("pasta.rs");
