//! System inspection, suspend, Omarchy utilities, clipboard write, and hardened git probes.

use std::collections::HashSet;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::OnceLock;
use std::time::{Duration, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::AsyncWriteExt;
use tokio::time::timeout;

use crate::fs_safe;
use crate::tool_policy::{
    cap_utf8_bytes, validate_clipboard_write_text, validate_keyboard_brightness_value,
    validate_power_profile_arg, validate_screenrecord_mode, KeyboardBrightnessArg,
};

use super::{
    first_non_empty, optional_str, required_str, run_argv, run_argv_status_only,
    run_omarchy_checked, wrap_untrusted_local_content, ActionOutcome, CmdOut, CMD_TIMEOUT,
    MAX_INSPECT_OUTPUT_BYTES, SHORT_CMD_TIMEOUT, UNTRUSTED_LOCAL_NOTICE,
};

/// Maximum byte size permitted when pre-scanning a local git config file (256 KiB).
const MAX_GIT_CONFIG_BYTES: usize = 256 * 1024;

/// Timeout for screen recording start (`omarchy-capture-screenrecording` allows 15s backend startup).
const RECORDING_CMD_TIMEOUT: Duration = Duration::from_secs(20);

/// Generous timeout for screen recording stop + ffmpeg finalization.
const RECORDING_STOP_TIMEOUT: Duration = Duration::from_secs(30);

fn home_dir() -> PathBuf {
    std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp"))
}

#[cfg(unix)]
fn current_euid() -> u32 {
    fs_safe::current_euid()
}

// ============================================================================
// 6. Omarchy Utility Actions (`omarchy_utility`)
// ============================================================================

/// Returns the saved-brightness state file path used by `omarchy-brightness-keyboard` for `device`.
pub fn keyboard_backlight_saved_state_path(runtime_dir: Option<&Path>, device: &str) -> PathBuf {
    let base = runtime_dir
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("/tmp"));
    base.join(format!("omarchy-brightness-keyboard-{device}"))
}

/// Reads a saved integer keyboard backlight level from `path` safely (non-symlink, bounded size).
pub fn read_saved_keyboard_brightness(path: &Path) -> Option<u64> {
    let raw = read_bounded_small_text_nofollow(path, 64).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

/// Evaluates whether a keyboard backlight `"restore"` actually restored a saved brightness state.
pub fn evaluate_keyboard_restore_outcome(
    saved_level: Option<u64>,
    before: Option<u64>,
    after: Option<u64>,
) -> Result<String, String> {
    let Some(saved) = saved_level else {
        return Err(
            "No saved keyboard backlight brightness was found to restore. Try turning keyboard brightness up or setting a percentage instead."
                .to_string(),
        );
    };
    if let Some(now) = after {
        if now == saved {
            if saved == 0 && before == Some(0) {
                return Ok(
                    "Restored the keyboard backlight (saved brightness level was already off)."
                        .to_string(),
                );
            }
            return Ok("Restored the keyboard backlight.".to_string());
        }
        if before.is_some_and(|prev| prev != now) {
            return Ok("Restored the keyboard backlight.".to_string());
        }
        return Err(format!(
            "Keyboard backlight brightness did not change when restoring (still at {now}, expected {saved})."
        ));
    }
    Ok("Restored the keyboard backlight.".to_string())
}

async fn read_keyboard_backlight_level(device: &str) -> Option<u64> {
    let out = run_argv("brightnessctl", &["-d", device, "get"], SHORT_CMD_TIMEOUT)
        .await
        .ok()?;
    if !out.success {
        return None;
    }
    out.stdout.trim().parse::<u64>().ok()
}

async fn screenrecording_is_active() -> bool {
    run_argv_status_only(
        "omarchy",
        &["capture", "screenrecording", "--status"],
        SHORT_CMD_TIMEOUT,
    )
    .await
    .unwrap_or(false)
}

fn find_keyboard_backlight_device(leds_root: &Path) -> Option<String> {
    let entries = fs::read_dir(leds_root).ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if name.contains("kbd_backlight")
            && !name.is_empty()
            && !name.starts_with('-')
            && name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | ':'))
        {
            return Some(name);
        }
    }
    None
}

/// Parses `omarchy network status` TSV output into a concise spoken status string.
pub fn parse_omarchy_network_status(stdout: &str) -> (String, Value) {
    let line = stdout.lines().next().unwrap_or("").trim();
    if line.is_empty() {
        return (
            "Network status is unavailable.".to_string(),
            json!({ "state": "unknown" }),
        );
    }
    let cols: Vec<&str> = line.split('\t').map(str::trim).collect();
    match cols.first().copied().unwrap_or("") {
        "disconnected" => (
            "The network is disconnected.".to_string(),
            json!({ "state": "disconnected" }),
        ),
        "ethernet" => {
            let dev = cols.get(1).copied().filter(|s| !s.is_empty());
            let summary = match dev {
                Some(d) => format!("Connected via Ethernet on {d}."),
                None => "Connected via Ethernet.".to_string(),
            };
            (summary, json!({ "state": "ethernet", "device": dev }))
        }
        "wifi" => {
            let ssid = cols.get(1).copied().filter(|s| !s.is_empty());
            let signal = cols.get(2).copied().filter(|s| !s.is_empty());
            let freq = cols.get(3).copied().filter(|s| !s.is_empty());
            let summary = match (ssid, signal) {
                (Some(s), Some(sig)) => format!("Connected to Wi-Fi {s} with {sig}% signal."),
                (Some(s), None) => format!("Connected to Wi-Fi {s}."),
                (None, _) => "Connected to Wi-Fi.".to_string(),
            };
            (
                summary,
                json!({ "state": "wifi", "ssid": ssid, "signal": signal, "freq_mhz": freq }),
            )
        }
        other => (
            format!("Network status: {other}."),
            json!({ "state": other, "raw": line }),
        ),
    }
}

/// Executes `omarchy_utility` desktop utility actions.
pub async fn exec_omarchy_utility(args: &Value) -> ActionOutcome {
    let action = required_str(args, "action")?.to_ascii_lowercase();
    match action.as_str() {
        "screenrecord" => {
            let mode = validate_screenrecord_mode(optional_str(args, "mode"))?;
            let with_desktop_audio = args
                .get("with_desktop_audio")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let with_mic_audio = args
                .get("with_microphone_audio")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            let is_active = screenrecording_is_active().await;

            match mode {
                "stop" => {
                    if !is_active {
                        return Ok((
                            "No screen recording is currently running.".to_string(),
                            Some(json!({ "recording": false })),
                        ));
                    }
                    let ok = run_argv_status_only(
                        "omarchy",
                        &["capture", "screenrecording", "--stop-recording"],
                        RECORDING_STOP_TIMEOUT,
                    )
                    .await?;
                    let still_active = screenrecording_is_active().await;
                    if !ok || still_active {
                        return Err(
                            "Failed to stop the screen recording; recorder is still active."
                                .to_string(),
                        );
                    }
                    Ok((
                        "Stopped and saved the screen recording.".to_string(),
                        Some(json!({ "recording": false })),
                    ))
                }
                "start" => {
                    if is_active {
                        return Ok((
                            "Screen recording is already running.".to_string(),
                            Some(json!({ "recording": true })),
                        ));
                    }
                    let mut argv = vec!["capture", "screenrecording", "--fullscreen"];
                    if with_desktop_audio {
                        argv.push("--with-desktop-audio");
                    }
                    if with_mic_audio {
                        argv.push("--with-microphone-audio");
                    }
                    let ok = run_argv_status_only("omarchy", &argv, RECORDING_CMD_TIMEOUT).await?;
                    let active_now = screenrecording_is_active().await;
                    if !ok || !active_now {
                        return Err(
                            "Failed to start screen recording (recorder did not become active)."
                                .to_string(),
                        );
                    }
                    Ok((
                        "Started fullscreen screen recording.".to_string(),
                        Some(json!({ "recording": true })),
                    ))
                }
                _ => {
                    // "toggle"
                    if is_active {
                        let ok = run_argv_status_only(
                            "omarchy",
                            &["capture", "screenrecording", "--stop-recording"],
                            RECORDING_STOP_TIMEOUT,
                        )
                        .await?;
                        let still_active = screenrecording_is_active().await;
                        if !ok || still_active {
                            return Err(
                                "Failed to stop the screen recording; recorder is still active."
                                    .to_string(),
                            );
                        }
                        Ok((
                            "Stopped and saved the screen recording.".to_string(),
                            Some(json!({ "recording": false })),
                        ))
                    } else {
                        let mut argv = vec!["capture", "screenrecording", "--fullscreen"];
                        if with_desktop_audio {
                            argv.push("--with-desktop-audio");
                        }
                        if with_mic_audio {
                            argv.push("--with-microphone-audio");
                        }
                        let ok =
                            run_argv_status_only("omarchy", &argv, RECORDING_CMD_TIMEOUT).await?;
                        let active_now = screenrecording_is_active().await;
                        if !ok || !active_now {
                            return Err(
                                "Failed to start screen recording (recorder did not become active)."
                                    .to_string(),
                            );
                        }
                        Ok((
                            "Started fullscreen screen recording.".to_string(),
                            Some(json!({ "recording": true })),
                        ))
                    }
                }
            }
        }
        "wallpaper_next" => {
            run_omarchy_checked(&["theme", "bg", "next"], CMD_TIMEOUT).await?;
            Ok(("Switched to the next wallpaper.".to_string(), None))
        }
        "power_profile" => {
            let profile = validate_power_profile_arg(optional_str(args, "profile"))?;
            if profile == "status" {
                let (cur_res, list_res) = tokio::join!(
                    run_argv("powerprofilesctl", &["get"], SHORT_CMD_TIMEOUT),
                    run_argv("omarchy", &["powerprofiles", "list"], SHORT_CMD_TIMEOUT),
                );
                let active = cur_res
                    .ok()
                    .filter(|o| o.success)
                    .map(|o| o.stdout.trim().to_string())
                    .filter(|s| !s.is_empty());
                let available: Vec<String> = list_res
                    .ok()
                    .filter(|o| o.success)
                    .map(|o| {
                        o.stdout
                            .lines()
                            .map(str::trim)
                            .filter(|l| !l.is_empty())
                            .map(ToOwned::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();
                let summary = match &active {
                    Some(cur) => format!("Power profile is currently set to {cur}."),
                    None => "Power profile status is unavailable.".to_string(),
                };
                Ok((
                    summary,
                    Some(json!({ "active": active, "available": available })),
                ))
            } else {
                run_omarchy_checked(
                    &["powerprofiles", "set", "autodetect", profile],
                    CMD_TIMEOUT,
                )
                .await?;
                Ok((
                    format!("Switched power profile to {profile}."),
                    Some(json!({ "profile": profile })),
                ))
            }
        }
        "weather" => {
            let out = run_omarchy_checked(&["weather", "status"], CMD_TIMEOUT).await?;
            let text = out.trim().to_string();
            if text.is_empty() {
                return Err("Weather information is currently unavailable.".to_string());
            }
            Ok((text.clone(), Some(json!({ "weather": text }))))
        }
        "network_status" => {
            let out = run_omarchy_checked(&["network", "status"], SHORT_CMD_TIMEOUT).await?;
            let (summary, data) = parse_omarchy_network_status(&out);
            Ok((summary, Some(data)))
        }
        "keyboard_brightness" => {
            let raw = required_str(args, "value")?;
            let parsed = validate_keyboard_brightness_value(raw)?;
            match parsed {
                KeyboardBrightnessArg::Up => {
                    run_omarchy_checked(&["brightness", "keyboard", "up"], CMD_TIMEOUT).await?;
                    Ok(("Turned keyboard brightness up.".to_string(), Some(json!({ "value": "up" }))))
                }
                KeyboardBrightnessArg::Down => {
                    run_omarchy_checked(&["brightness", "keyboard", "down"], CMD_TIMEOUT).await?;
                    Ok(("Turned keyboard brightness down.".to_string(), Some(json!({ "value": "down" }))))
                }
                KeyboardBrightnessArg::Cycle => {
                    run_omarchy_checked(&["brightness", "keyboard", "cycle"], CMD_TIMEOUT).await?;
                    Ok(("Cycled keyboard brightness.".to_string(), Some(json!({ "value": "cycle" }))))
                }
                KeyboardBrightnessArg::Off => {
                    run_omarchy_checked(&["brightness", "keyboard", "off"], CMD_TIMEOUT).await?;
                    Ok(("Turned off the keyboard backlight.".to_string(), Some(json!({ "value": "off" }))))
                }
                KeyboardBrightnessArg::Restore => {
                    let device = find_keyboard_backlight_device(Path::new("/sys/class/leds"))
                        .ok_or_else(|| "No keyboard backlight device was found.".to_string())?;
                    let runtime_dir = std::env::var_os("XDG_RUNTIME_DIR")
                        .filter(|v| !v.is_empty())
                        .map(PathBuf::from);
                    let saved_path =
                        keyboard_backlight_saved_state_path(runtime_dir.as_deref(), &device);
                    let saved_level = read_saved_keyboard_brightness(&saved_path);
                    if saved_level.is_none() {
                        return Err(
                            "No saved keyboard backlight brightness was found to restore. Try turning keyboard brightness up or setting a percentage instead."
                                .to_string(),
                        );
                    }
                    let before = read_keyboard_backlight_level(&device).await;
                    run_omarchy_checked(&["brightness", "keyboard", "restore"], CMD_TIMEOUT)
                        .await?;
                    let after = read_keyboard_backlight_level(&device).await;
                    let summary = evaluate_keyboard_restore_outcome(saved_level, before, after)?;
                    Ok((
                        summary,
                        Some(json!({
                            "value": "restore",
                            "device": device,
                            "saved_level": saved_level,
                            "before_level": before,
                            "after_level": after
                        })),
                    ))
                }
                KeyboardBrightnessArg::Percent(pct) => {
                    let device = find_keyboard_backlight_device(Path::new("/sys/class/leds"))
                        .ok_or_else(|| "No keyboard backlight device was found.".to_string())?;
                    let pct_arg = format!("{pct}%");
                    let out = run_argv(
                        "brightnessctl",
                        &["-d", &device, "set", &pct_arg],
                        CMD_TIMEOUT,
                    )
                    .await?;
                    if !out.success {
                        let detail = first_non_empty(&[&out.stderr, &out.stdout])
                            .unwrap_or("brightnessctl failed");
                        return Err(format!("failed to set keyboard brightness: {detail}"));
                    }
                    Ok((
                        format!("Set keyboard brightness to {pct}%."),
                        Some(json!({ "device": device, "percent": pct })),
                    ))
                }
            }
        }
        "reminder_clear" => {
            run_omarchy_checked(&["reminder", "clear"], CMD_TIMEOUT).await?;
            Ok(("Cleared all active reminders.".to_string(), None))
        }
        "system_suspend" => Err(
            "system_suspend is not allowed via omarchy_utility; use the explicit system_suspend tool."
                .to_string(),
        ),
        other => Err(format!(
            "invalid omarchy_utility action '{other}': expected 'screenrecord', 'wallpaper_next', 'power_profile', 'weather', 'network_status', 'keyboard_brightness', or 'reminder_clear'"
        )),
    }
}

/// Suspends the host via `systemctl suspend`.
///
/// Exposed strictly as a dedicated executor (separate from `exec_omarchy_utility`) so `actions.rs`
/// gates it exclusively under `RiskClass::ExplicitOnly` (Tier-0 exact voice command only).
pub async fn exec_system_suspend() -> ActionOutcome {
    let out = run_argv("systemctl", &["suspend"], CMD_TIMEOUT).await?;
    if !out.success {
        let detail =
            first_non_empty(&[&out.stderr, &out.stdout]).unwrap_or("systemctl suspend failed");
        return Err(format!("failed to suspend system: {detail}"));
    }
    Ok(("Suspending the system now.".to_string(), None))
}

// ============================================================================
// 7. Write Clipboard (`write_clipboard`)
// ============================================================================

/// Pipes validated UTF-8 text to `wl-copy --type text/plain;charset=utf-8` (`kill_on_drop(true)`,
/// 3s timeout, null stdout/stderr so Wayland clipboard daemon child never blocks pipe EOF).
pub async fn exec_write_clipboard(args: &Value) -> ActionOutcome {
    let raw = args
        .get("text")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing or invalid string argument 'text'".to_string())?;
    let text = validate_clipboard_write_text(raw)?;
    let byte_len = text.len();

    let mut cmd = crate::proc::tokio_command("wl-copy");
    cmd.args(["--type", "text/plain;charset=utf-8"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn 'wl-copy': {e}"))?;

    let write_and_wait = async {
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(text.as_bytes())
                .await
                .map_err(|e| format!("failed to write to wl-copy stdin: {e}"))?;
            stdin
                .shutdown()
                .await
                .map_err(|e| format!("failed to close wl-copy stdin: {e}"))?;
        }
        let status = child
            .wait()
            .await
            .map_err(|e| format!("failed waiting on wl-copy: {e}"))?;
        if !status.success() {
            return Err(format!("wl-copy exited with status {status}"));
        }
        Ok(())
    };

    timeout(SHORT_CMD_TIMEOUT, write_and_wait)
        .await
        .map_err(|_| "wl-copy timed out after 3s".to_string())??;

    Ok((
        format!("Copied {byte_len} bytes to your clipboard."),
        Some(json!({ "copied": true, "bytes": byte_len })),
    ))
}

// ============================================================================
// 8. System Inspect (`system_inspect` — 100% Read-Only Engineer Probes)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProcessSummary {
    pub pid: u32,
    pub command: String,
    pub cpu_pct: f64,
    pub mem_pct: f64,
}

/// Parses `ps -eo pid,comm,pcpu,pmem --sort=...` stdout into structured process rows.
pub fn parse_top_processes(stdout: &str, limit: usize) -> Vec<ProcessSummary> {
    let mut out = Vec::new();
    for line in stdout.lines().skip(1) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() < 4 {
            continue;
        }
        let Ok(pid) = parts[0].parse::<u32>() else {
            continue;
        };
        let mem_pct = parts[parts.len() - 1].parse::<f64>().unwrap_or(0.0);
        let cpu_pct = parts[parts.len() - 2].parse::<f64>().unwrap_or(0.0);
        let command = parts[1..parts.len() - 2].join(" ");
        if command == "ps" {
            continue;
        }
        out.push(ProcessSummary {
            pid,
            command,
            cpu_pct,
            mem_pct,
        });
        if out.len() >= limit {
            break;
        }
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ListeningPortSummary {
    pub proto: String,
    pub state: String,
    pub local_addr: String,
    pub process: Option<String>,
}

/// Parses `ss -tulpn` stdout into bounded, deduplicated listening socket summaries,
/// prioritizing TCP `LISTEN` rows ahead of UDP/other sockets so TCP listeners are never dropped.
pub fn parse_listening_ports(stdout: &str, limit: usize) -> Vec<ListeningPortSummary> {
    let mut parsed = Vec::new();
    let mut seen: HashSet<(String, String, String, Option<String>)> = HashSet::new();
    for line in stdout.lines().skip(1) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() < 5 {
            continue;
        }
        let proto = cols[0].to_string();
        let state = cols[1].to_string();
        let local_addr = cols[4].to_string();
        let process = cols.get(6).and_then(|raw| extract_ss_process_name(raw));
        let dedup_key = (
            proto.to_ascii_lowercase(),
            state.to_ascii_uppercase(),
            local_addr.clone(),
            process.clone(),
        );
        if !seen.insert(dedup_key) {
            continue;
        }
        parsed.push(ListeningPortSummary {
            proto,
            state,
            local_addr,
            process,
        });
    }
    parsed.sort_by_key(|entry| {
        let is_tcp = entry.proto.eq_ignore_ascii_case("tcp");
        let is_listen = entry.state.eq_ignore_ascii_case("listen");
        match (is_tcp, is_listen) {
            (true, true) => 0u8,
            (true, false) => 1u8,
            (false, true) => 2u8,
            (false, false) => 3u8,
        }
    });
    parsed.truncate(limit);
    parsed
}

fn extract_ss_process_name(raw: &str) -> Option<String> {
    let start = raw.find("((\"")? + 3;
    let rest = &raw[start..];
    let end = rest.find('"')?;
    let name = rest[..end].trim();
    if name.is_empty() {
        None
    } else {
        Some(name.to_string())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FailedServiceEntry {
    pub scope: String,
    pub unit: String,
    pub sub_state: String,
    pub description: String,
}

/// Parses `systemctl --failed --no-legend --plain` stdout for system and user scopes.
pub fn parse_failed_services(system_stdout: &str, user_stdout: &str) -> Vec<FailedServiceEntry> {
    let mut out = Vec::new();
    for (scope, text) in [("system", system_stdout), ("user", user_stdout)] {
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let parts: Vec<&str> = trimmed.split_whitespace().collect();
            if parts.len() < 4 {
                continue;
            }
            out.push(FailedServiceEntry {
                scope: scope.to_string(),
                unit: parts[0].to_string(),
                sub_state: parts[3].to_string(),
                description: parts[4..].join(" "),
            });
            if out.len() >= 25 {
                return out;
            }
        }
    }
    out
}

/// Resolves a `git_status` / `git_log` project strictly inside `work_root` (`~/Work`) with
/// canonicalization and prefix containment checking (blocking `..`, NULs, and symlink escapes).
pub fn resolve_work_project_dir(
    project: Option<&str>,
    work_root: &Path,
) -> Result<PathBuf, String> {
    let canon_root = fs::canonicalize(work_root).map_err(|e| {
        format!(
            "Work directory '{}' is unavailable: {e}",
            work_root.display()
        )
    })?;

    let Some(raw) = project.map(str::trim).filter(|s| !s.is_empty()) else {
        if canon_root.join(".git").exists() {
            return Ok(canon_root);
        }
        return Err(
            "Specify a project folder name under ~/Work (for example, 'orca').".to_string(),
        );
    };

    if raw.contains('\0') || raw.chars().any(|c| c.is_control()) {
        return Err("project path contains disallowed control characters".to_string());
    }

    // Normalize common prefixes ("~/Work/orca", "Work/orca", "./orca", "/home/.../Work/orca").
    let stripped = if let Some(rest) = raw.strip_prefix("~/Work/") {
        rest
    } else if let Some(rest) = raw.strip_prefix("Work/") {
        rest
    } else if let Some(rest) = raw.strip_prefix("./") {
        rest
    } else {
        raw
    };

    let candidate_path = Path::new(stripped);
    if candidate_path
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err("project path cannot contain '..' traversal".to_string());
    }

    let joined = if candidate_path.is_absolute() {
        candidate_path.to_path_buf()
    } else {
        canon_root.join(candidate_path)
    };

    // If exact path doesn't exist and input is a single relative segment, allow case-insensitive match.
    let resolved = if joined.is_dir() {
        joined
    } else if !candidate_path.is_absolute() && candidate_path.components().count() == 1 {
        let target_lower = stripped.to_ascii_lowercase();
        let matched = fs::read_dir(&canon_root).ok().and_then(|rd| {
            rd.flatten().find_map(|entry| {
                let name = entry.file_name().to_string_lossy().to_string();
                if !name.starts_with('.')
                    && name.to_ascii_lowercase() == target_lower
                    && entry.path().is_dir()
                {
                    Some(entry.path())
                } else {
                    None
                }
            })
        });
        matched.ok_or_else(|| format!("project '{raw}' was not found under ~/Work"))?
    } else {
        return Err(format!("project '{raw}' was not found under ~/Work"));
    };

    let canon_target = fs::canonicalize(&resolved)
        .map_err(|e| format!("failed to resolve project '{raw}': {e}"))?;

    if !canon_target.starts_with(&canon_root) {
        return Err(format!(
            "Security denied: project '{raw}' resolves outside ~/Work."
        ));
    }

    Ok(canon_target)
}

/// Canonicalized and validated git metadata directories for a repository confined inside `~/Work`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedGitDirs {
    pub git_dir: PathBuf,
    pub common_dir: PathBuf,
}

/// Critical entries inside `git_dir` and `common_dir` that must never be symlinks escaping `~/Work`.
const CRITICAL_GIT_ENTRIES: &[&str] = &[
    "objects",
    "refs",
    "HEAD",
    "packed-refs",
    "config",
    "config.worktree",
    "info",
    "logs",
    "commondir",
    "index",
    "hooks",
];

/// Critical nested subpaths inside `git_dir` / `common_dir` checked for escaping symlinks.
const CRITICAL_GIT_SUBENTRIES: &[&str] = &[
    "objects/info",
    "objects/pack",
    "objects/info/alternates",
    "info/attributes",
    "info/exclude",
    "info/grafts",
    "refs/heads",
    "refs/tags",
    "refs/remotes",
];

/// Opens `path` as a non-symlink regular file using `O_NOFOLLOW | O_NONBLOCK` on Linux and reads
/// at most `max_bytes` raw bytes (rejecting symlinks, FIFOs, devices, oversized files, and NULs).
fn read_bounded_bytes_nofollow(path: &Path, max_bytes: usize) -> Result<Vec<u8>, String> {
    let sym_meta = fs::symlink_metadata(path)
        .map_err(|e| format!("failed to inspect '{}': {e}", path.display()))?;
    if sym_meta.file_type().is_symlink() {
        return Err(format!(
            "Security denied: refusing symlink file '{}'.",
            path.display()
        ));
    }
    if !sym_meta.file_type().is_file() {
        return Err(format!(
            "Security denied: '{}' is not a regular file.",
            path.display()
        ));
    }

    let file = fs_safe::open_file_nofollow(path).map_err(|e| {
        format!(
            "Security denied: failed to open '{}' safely: {e}",
            path.display()
        )
    })?;

    let mut buf = Vec::new();
    file.take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    if buf.len() > max_bytes {
        return Err(format!(
            "Security denied: file '{}' exceeds maximum allowed size of {max_bytes} bytes.",
            path.display()
        ));
    }
    if buf.contains(&0) {
        return Err(format!(
            "Security denied: file '{}' contains NUL bytes.",
            path.display()
        ));
    }
    Ok(buf)
}

fn read_bounded_small_text_nofollow(path: &Path, max_bytes: usize) -> Result<String, String> {
    let buf = read_bounded_bytes_nofollow(path, max_bytes)?;
    String::from_utf8(buf).map_err(|e| format!("file '{}' is not valid UTF-8: {e}", path.display()))
}

fn read_bounded_config_text_nofollow(path: &Path, max_bytes: usize) -> Result<String, String> {
    let buf = read_bounded_bytes_nofollow(path, max_bytes)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn scan_git_config_text_collecting_worktrees(content: &str) -> Result<Vec<String>, String> {
    if content.contains('\0') {
        return Err("Security denied: git config contains NUL bytes.".to_string());
    }
    let chars: Vec<char> = content.chars().collect();
    let len = chars.len();
    let mut i = 0usize;
    let mut current_section = String::new();
    let mut worktrees = Vec::new();

    while i < len {
        // Skip leading whitespace.
        while i < len && matches!(chars[i], ' ' | '\t' | '\r' | '\n') {
            i += 1;
        }
        if i >= len {
            break;
        }

        // Skip `#` or `;` comments (comments never line-continue).
        if matches!(chars[i], '#' | ';') {
            while i < len && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }

        // Section header: `[section]` / `[section "subsection"]` / `[section.subsection]`
        if chars[i] == '[' {
            i += 1;
            let mut header = String::new();
            let mut in_quotes = false;
            let mut closed = false;
            while i < len {
                let c = chars[i];
                if matches!(c, '\n' | '\r') {
                    return Err("Security denied: malformed git config section header.".to_string());
                }
                if in_quotes {
                    if c == '\\' && i + 1 < len {
                        header.push(c);
                        header.push(chars[i + 1]);
                        i += 2;
                        continue;
                    }
                    if c == '"' {
                        in_quotes = false;
                    }
                    header.push(c);
                    i += 1;
                } else if c == '"' {
                    in_quotes = true;
                    header.push(c);
                    i += 1;
                } else if c == ']' {
                    closed = true;
                    i += 1;
                    break;
                } else {
                    header.push(c);
                    i += 1;
                }
            }
            if !closed {
                return Err("Security denied: unclosed git config section header.".to_string());
            }

            let trimmed_header = header.trim_start();
            let section: String = trimmed_header
                .chars()
                .take_while(|c| !c.is_whitespace() && !matches!(c, '.' | '"'))
                .map(|c| c.to_ascii_lowercase())
                .collect();
            if section.is_empty() {
                return Err("Security denied: empty git config section header.".to_string());
            }
            if matches!(
                section.as_str(),
                "filter" | "include" | "includeif" | "pager"
            ) {
                return Err(format!(
                    "Security denied: local git config defines disallowed section '[{section}]'."
                ));
            }
            current_section = section;
            continue;
        }

        // Read config key (supporting backslash line continuation).
        let mut key = String::new();
        while i < len {
            let c = chars[i];
            if c == '\\' {
                if i + 1 < len && chars[i + 1] == '\n' {
                    i += 2;
                    continue;
                }
                if i + 2 < len && chars[i + 1] == '\r' && chars[i + 2] == '\n' {
                    i += 3;
                    continue;
                }
            }
            if matches!(c, '=' | '\n' | '\r' | '#' | ';' | ' ' | '\t') {
                break;
            }
            key.push(c);
            i += 1;
        }

        // Skip horizontal whitespace (and line continuations) before optional `=`.
        while i < len {
            let c = chars[i];
            if matches!(c, ' ' | '\t') {
                i += 1;
            } else if c == '\\' && i + 1 < len && chars[i + 1] == '\n' {
                i += 2;
            } else if c == '\\' && i + 2 < len && chars[i + 1] == '\r' && chars[i + 2] == '\n' {
                i += 3;
            } else {
                break;
            }
        }

        // Read optional `= value` (properly handling quotes, escapes, continuations, and inline comments).
        let mut val = String::new();
        if i < len && chars[i] == '=' {
            i += 1;
            let mut in_quotes = false;
            while i < len {
                let c = chars[i];
                if c == '\\' {
                    if i + 1 < len && chars[i + 1] == '\n' {
                        i += 2;
                        continue;
                    }
                    if i + 2 < len && chars[i + 1] == '\r' && chars[i + 2] == '\n' {
                        i += 3;
                        continue;
                    }
                    if i + 1 < len {
                        val.push(chars[i + 1]);
                        i += 2;
                        continue;
                    }
                }
                if c == '"' {
                    in_quotes = !in_quotes;
                    i += 1;
                    continue;
                }
                if !in_quotes && matches!(c, '\n' | '\r') {
                    break;
                }
                if !in_quotes && matches!(c, '#' | ';') {
                    while i < len && chars[i] != '\n' {
                        i += 1;
                    }
                    break;
                }
                val.push(c);
                i += 1;
            }
        } else {
            while i < len && chars[i] != '\n' {
                i += 1;
            }
        }

        let key_lower = key.trim().to_ascii_lowercase();
        if key_lower.is_empty() {
            continue;
        }

        let disallowed: Option<&str> = match (current_section.as_str(), key_lower.as_str()) {
            ("filter", _) => Some("filter"),
            ("include", _) => Some("include"),
            ("includeif", _) => Some("includeIf"),
            ("pager", _) => Some("pager"),
            (_, "textconv") | (_, "cachetextconv") => Some("textconv"),
            ("diff", "command") => Some("diff.*.command"),
            ("diff", "external") => Some("diff.external"),
            (_, "fsmonitor") => Some("fsmonitor"),
            (_, "hookspath") => Some("hooksPath"),
            (_, "sshcommand") => Some("sshCommand"),
            (_, "pager") => Some("pager"),
            ("credential", "helper") => Some("credential.helper"),
            ("credential", "askpass") => Some("credential.askpass"),
            ("gpg", "program") => Some("gpg.program"),
            ("merge", "driver") => Some("merge.driver"),
            ("protocol", "allow") => Some("protocol.allow"),
            ("core", "askpass") => Some("core.askpass"),
            ("core", "gitproxy") => Some("core.gitproxy"),
            ("core", "alternaterefscommand") => Some("core.alternateRefsCommand"),
            _ => None,
        };
        if let Some(directive) = disallowed {
            return Err(format!(
                "Security denied: local git config defines disallowed directive '{directive}'."
            ));
        }

        if current_section == "core" && key_lower == "worktree" {
            let trimmed_val = val.trim();
            if !trimmed_val.is_empty() {
                worktrees.push(trimmed_val.to_string());
            }
        }
    }

    Ok(worktrees)
}

/// Pure pre-scanner for local git config contents (K35): refuses any config defining
/// `[filter ...]`, `textconv`, `diff.*.command` / `diff.external`, `include`, `includeIf`,
/// `fsmonitor`, `hooksPath`, `sshCommand`, `pager`, `credential.helper`, or related RCE hooks.
pub fn scan_git_config_text(content: &str) -> Result<(), String> {
    scan_git_config_text_collecting_worktrees(content).map(|_| ())
}

/// Opens a local git config file (`config` / `config.worktree`) safely via `O_NOFOLLOW`,
/// pre-scans its directives with [`scan_git_config_text`], and verifies any `core.worktree`
/// stays strictly inside `canon_work_root`.
pub fn validate_git_config_file(
    config_path: &Path,
    git_dir: &Path,
    canon_work_root: &Path,
) -> Result<(), String> {
    match fs::symlink_metadata(config_path) {
        Ok(_) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => {
            return Err(format!(
                "Security denied: failed to inspect git config '{}': {err}",
                config_path.display()
            ));
        }
    }

    let content = read_bounded_config_text_nofollow(config_path, MAX_GIT_CONFIG_BYTES)?;
    let worktrees = scan_git_config_text_collecting_worktrees(&content)?;
    for wt in worktrees {
        let candidate = if Path::new(&wt).is_absolute() {
            PathBuf::from(&wt)
        } else {
            git_dir.join(&wt)
        };
        let canon_wt = fs::canonicalize(&candidate).map_err(|e| {
            format!("Security denied: git core.worktree target cannot be resolved ({e})")
        })?;
        if !canon_wt.starts_with(canon_work_root) {
            return Err("Security denied: git core.worktree resolves outside ~/Work.".to_string());
        }
    }
    Ok(())
}

fn validate_single_git_dir_entries(dir: &Path, canon_work_root: &Path) -> Result<(), String> {
    for &entry in CRITICAL_GIT_ENTRIES {
        let p = dir.join(entry);
        match fs::symlink_metadata(&p) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    // `config` and `config.worktree` must never be symlinks (also enforced by O_NOFOLLOW).
                    if matches!(entry, "config" | "config.worktree" | "commondir") {
                        return Err(format!(
                            "Security denied: git metadata entry '{entry}' cannot be a symlink."
                        ));
                    }
                    let canon = fs::canonicalize(&p).map_err(|e| {
                        format!("Security denied: unreadable symlink in git entry '{entry}' ({e})")
                    })?;
                    if !canon.starts_with(canon_work_root) {
                        return Err(format!(
                            "Security denied: git entry '{entry}' symlink resolves outside ~/Work."
                        ));
                    }
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(format!(
                    "Security denied: failed to inspect git entry '{entry}': {err}"
                ));
            }
        }
    }

    for &sub in CRITICAL_GIT_SUBENTRIES {
        let p = dir.join(sub);
        match fs::symlink_metadata(&p) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    let canon = fs::canonicalize(&p).map_err(|e| {
                        format!("Security denied: unreadable symlink in git entry '{sub}' ({e})")
                    })?;
                    if !canon.starts_with(canon_work_root) {
                        return Err(format!(
                            "Security denied: git entry '{sub}' symlink resolves outside ~/Work."
                        ));
                    }
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(format!(
                    "Security denied: failed to inspect git entry '{sub}': {err}"
                ));
            }
        }
    }

    // If `objects/info/alternates` exists, require every alternate object dir to remain in ~/Work.
    let alternates = dir.join("objects").join("info").join("alternates");
    if let Ok(alt_meta) = fs::symlink_metadata(&alternates) {
        if alt_meta.file_type().is_symlink() {
            return Err(
                "Security denied: objects/info/alternates cannot be a symlink.".to_string(),
            );
        }
        if alt_meta.is_file() {
            let text = read_bounded_small_text_nofollow(&alternates, 8192)?;
            let objects_dir = dir.join("objects");
            for line in text.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                let alt_path = if Path::new(trimmed).is_absolute() {
                    PathBuf::from(trimmed)
                } else {
                    objects_dir.join(trimmed)
                };
                let canon_alt = fs::canonicalize(&alt_path).map_err(|e| {
                    format!("Security denied: unreadable git alternates path ({e})")
                })?;
                if !canon_alt.starts_with(canon_work_root) {
                    return Err(
                        "Security denied: git objects/info/alternates points outside ~/Work."
                            .to_string(),
                    );
                }
            }
        }
    }

    Ok(())
}

fn resolve_commondir_confined(git_dir: &Path, canon_work_root: &Path) -> Result<PathBuf, String> {
    let commondir_path = git_dir.join("commondir");
    match fs::symlink_metadata(&commondir_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err("Security denied: .git/commondir cannot be a symlink.".to_string());
            }
            if !meta.is_file() {
                return Err("Security denied: .git/commondir is not a regular file.".to_string());
            }
            let raw = read_bounded_small_text_nofollow(&commondir_path, 4096)?;
            let rel = raw.trim();
            if rel.is_empty() || rel.chars().any(|c| c.is_control()) {
                return Err("Security denied: malformed .git/commondir file.".to_string());
            }
            let target = if Path::new(rel).is_absolute() {
                PathBuf::from(rel)
            } else {
                git_dir.join(rel)
            };
            let canon_common = fs::canonicalize(&target)
                .map_err(|e| format!("Security denied: unreadable .git/commondir target ({e})"))?;
            if !canon_common.starts_with(canon_work_root) {
                return Err("Security denied: .git/commondir resolves outside ~/Work.".to_string());
            }
            if !canon_common.is_dir() {
                return Err(
                    "Security denied: .git/commondir target is not a directory.".to_string()
                );
            }
            // Reject chained commondir redirections.
            if canon_common != git_dir && canon_common.join("commondir").exists() {
                return Err("Security denied: chained .git/commondir is not allowed.".to_string());
            }
            Ok(canon_common)
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(git_dir.to_path_buf()),
        Err(err) => Err(format!(
            "Security denied: failed to inspect .git/commondir: {err}"
        )),
    }
}

fn validate_git_dir_and_common_dir(
    git_dir: PathBuf,
    canon_work_root: &Path,
) -> Result<ValidatedGitDirs, String> {
    if !git_dir.starts_with(canon_work_root) {
        return Err("Security denied: git_dir resolves outside ~/Work.".to_string());
    }
    if !git_dir.is_dir() {
        return Err("Security denied: git_dir is not a directory.".to_string());
    }
    let common_dir = resolve_commondir_confined(&git_dir, canon_work_root)?;

    validate_single_git_dir_entries(&git_dir, canon_work_root)?;
    if common_dir != git_dir {
        validate_single_git_dir_entries(&common_dir, canon_work_root)?;
    }

    // Pre-scan local git config files (`git_dir/config`, `common_dir/config`, and `config.worktree`).
    validate_git_config_file(&git_dir.join("config"), &git_dir, canon_work_root)?;
    validate_git_config_file(&git_dir.join("config.worktree"), &git_dir, canon_work_root)?;
    if common_dir != git_dir {
        validate_git_config_file(&common_dir.join("config"), &git_dir, canon_work_root)?;
        validate_git_config_file(
            &common_dir.join("config.worktree"),
            &git_dir,
            canon_work_root,
        )?;
    }

    Ok(ValidatedGitDirs {
        git_dir,
        common_dir,
    })
}

/// Resolves and validates a repository's `git_dir` and `common_dir` strictly inside
/// `canon_work_root`, checking `.git` directories, `.git` gitfiles (`gitdir: ...`), symlinks,
/// `commondir`, critical internal symlinks (`objects`, `refs`, `HEAD`, `packed-refs`, `config`,
/// `info`, `logs`, etc.), and pre-scanning local git config files (`O_NOFOLLOW`) against RCE
/// directives (`[filter ...]`, `textconv`, `diff.*.command`, `include`, `includeIf`, `fsmonitor`,
/// `hooksPath`, `sshCommand`, `pager`, `credential.helper`).
pub fn resolve_and_validate_git_dirs(
    project_dir: &Path,
    canon_work_root: &Path,
) -> Result<Option<ValidatedGitDirs>, String> {
    if !project_dir.starts_with(canon_work_root) {
        return Err("Security denied: project directory resolves outside ~/Work.".to_string());
    }

    let mut cur = project_dir.to_path_buf();
    loop {
        let dot_git = cur.join(".git");
        match fs::symlink_metadata(&dot_git) {
            Ok(meta) => {
                let resolved_git_dir = if meta.file_type().is_symlink() {
                    let canon_git = fs::canonicalize(&dot_git)
                        .map_err(|e| format!("Security denied: unreadable .git symlink ({e})"))?;
                    if !canon_git.starts_with(canon_work_root) {
                        return Err(
                            "Security denied: .git symlink resolves outside ~/Work.".to_string()
                        );
                    }
                    if canon_git.is_file() {
                        resolve_gitfile_target(&canon_git, &cur, canon_work_root)?
                    } else if canon_git.is_dir() {
                        canon_git
                    } else {
                        return Err(
                            "Security denied: .git symlink target is neither file nor directory."
                                .to_string(),
                        );
                    }
                } else if meta.is_file() {
                    resolve_gitfile_target(&dot_git, &cur, canon_work_root)?
                } else if meta.is_dir() {
                    let canon_git = fs::canonicalize(&dot_git)
                        .map_err(|e| format!("Security denied: unreadable .git directory ({e})"))?;
                    if !canon_git.starts_with(canon_work_root) {
                        return Err(
                            "Security denied: .git directory resolves outside ~/Work.".to_string()
                        );
                    }
                    canon_git
                } else {
                    return Err(
                        "Security denied: .git entry has unsupported file type.".to_string()
                    );
                };

                return validate_git_dir_and_common_dir(resolved_git_dir, canon_work_root)
                    .map(Some);
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(format!("failed to inspect .git metadata: {err}"));
            }
        }

        if cur == canon_work_root {
            break;
        }
        let Some(parent) = cur.parent() else {
            break;
        };
        if !parent.starts_with(canon_work_root) {
            break;
        }
        cur = parent.to_path_buf();
    }

    // Fallback: detect a bare repository directly at `project_dir` (`HEAD` + `objects`).
    if project_dir.join("HEAD").exists() && project_dir.join("objects").exists() {
        return validate_git_dir_and_common_dir(project_dir.to_path_buf(), canon_work_root)
            .map(Some);
    }

    Ok(None)
}

/// Validates that any `.git` directory, symlink, gitfile (`gitdir: ...`), `commondir`, critical
/// internal git entries, and local git config along `project_dir` up to `canon_work_root` stay
/// strictly confined inside `canon_work_root` and contain zero disallowed RCE config directives.
pub fn validate_git_dir_confinement(
    project_dir: &Path,
    canon_work_root: &Path,
) -> Result<(), String> {
    resolve_and_validate_git_dirs(project_dir, canon_work_root).map(|_| ())
}

fn resolve_gitfile_target(
    gitfile_path: &Path,
    repo_dir: &Path,
    canon_work_root: &Path,
) -> Result<PathBuf, String> {
    let raw = read_bounded_small_text_nofollow(gitfile_path, 4096)?;
    let first_line = raw.lines().next().unwrap_or("").trim();
    let Some(target_raw) = first_line.strip_prefix("gitdir:").map(str::trim) else {
        return Err("Security denied: malformed .git gitfile.".to_string());
    };
    if target_raw.is_empty()
        || target_raw.contains('\0')
        || target_raw.chars().any(|c| c.is_control())
    {
        return Err("Security denied: empty or invalid .git gitdir target.".to_string());
    }
    let candidate = if Path::new(target_raw).is_absolute() {
        PathBuf::from(target_raw)
    } else {
        repo_dir.join(target_raw)
    };
    let canon_gitdir = fs::canonicalize(&candidate)
        .map_err(|e| format!("Security denied: .git gitdir target cannot be resolved ({e})"))?;
    if !canon_gitdir.starts_with(canon_work_root) {
        return Err("Security denied: .git gitfile points outside ~/Work.".to_string());
    }
    if !canon_gitdir.is_dir() {
        return Err(
            "Security denied: .git gitfile target must resolve to a directory.".to_string(),
        );
    }
    Ok(canon_gitdir)
}

/// Cached one-time availability probe for read-only `bwrap` git sandboxing.
static GIT_BWRAP_PROBE: OnceLock<Option<PathBuf>> = OnceLock::new();

fn probe_git_bwrap_available() -> Option<PathBuf> {
    GIT_BWRAP_PROBE
        .get_or_init(|| {
            let bwrap = PathBuf::from("/usr/bin/bwrap");
            if !bwrap.is_file() {
                return None;
            }
            let true_bin = if Path::new("/usr/bin/true").is_file() {
                "/usr/bin/true"
            } else {
                "/bin/true"
            };
            let mut cmd = crate::proc::std_command(&bwrap);
            cmd.args([
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--tmpfs",
                "/tmp",
                "--unshare-net",
                "--unshare-pid",
                "--die-with-parent",
                "--new-session",
                "--",
                true_bin,
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
            cmd.status().ok().filter(|st| st.success()).map(|_| bwrap)
        })
        .clone()
}

/// Builds the tight read-only `bwrap` argument vector for read-only `system_inspect` git probes.
pub fn build_sandboxed_git_bwrap_args(
    home: &Path,
    canon_work_root: &Path,
    run_user_dir: Option<&Path>,
    git_bin: &str,
    git_argv: &[String],
) -> Vec<String> {
    let mut args = vec![
        "--ro-bind".to_string(),
        "/".to_string(),
        "/".to_string(),
        "--dev".to_string(),
        "/dev".to_string(),
        "--proc".to_string(),
        "/proc".to_string(),
        "--tmpfs".to_string(),
        "/tmp".to_string(),
    ];

    if home.is_absolute() && home != Path::new("/") && home != Path::new("/tmp") {
        if let Some(home_str) = home.to_str() {
            args.push("--tmpfs".to_string());
            args.push(home_str.to_string());
        }
    }

    if let Some(work_str) = canon_work_root.to_str() {
        args.push("--ro-bind".to_string());
        args.push(work_str.to_string());
        args.push(work_str.to_string());
    }

    if let Some(run_dir) = run_user_dir.and_then(Path::to_str) {
        args.push("--tmpfs".to_string());
        args.push(run_dir.to_string());
    }

    args.extend([
        "--unshare-net".to_string(),
        "--unshare-pid".to_string(),
        "--die-with-parent".to_string(),
        "--new-session".to_string(),
        "--".to_string(),
        git_bin.to_string(),
    ]);
    args.extend(git_argv.iter().cloned());
    args
}

/// Inherited git environment variables unconditionally cleared before any read-only git probe.
const SCRUBBED_GIT_ENV_VARS: &[&str] = &[
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_COMMON_DIR",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_CONFIG",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_COUNT",
    "GIT_EXTERNAL_DIFF",
    "GIT_PAGER",
    "GIT_SSH",
    "GIT_SSH_COMMAND",
    "GIT_ASKPASS",
    "SSH_ASKPASS",
];

pub(super) async fn run_hardened_git_probe(
    project_dir: &Path,
    canon_work_root: &Path,
    subcmd_args: &[&str],
) -> Result<CmdOut, String> {
    let dir_str = project_dir
        .to_str()
        .ok_or_else(|| "project path is not valid UTF-8".to_string())?;
    let ceiling_str = canon_work_root
        .to_str()
        .ok_or_else(|| "Work root path is not valid UTF-8".to_string())?;

    let git_argv = build_hardened_git_argv(dir_str, subcmd_args);
    let git_bin = if Path::new("/usr/bin/git").is_file() {
        "/usr/bin/git"
    } else {
        "git"
    };

    let bwrap_bin = tokio::task::spawn_blocking(probe_git_bwrap_available)
        .await
        .ok()
        .flatten();

    let mut cmd = if let Some(bwrap_path) = bwrap_bin {
        let home_raw = home_dir();
        let home_canon = fs::canonicalize(&home_raw).unwrap_or(home_raw);
        #[cfg(unix)]
        let run_user_candidate = PathBuf::from(format!("/run/user/{}", current_euid()));
        #[cfg(not(unix))]
        let run_user_candidate = PathBuf::new();
        let run_user_opt =
            if !run_user_candidate.as_os_str().is_empty() && run_user_candidate.exists() {
                Some(run_user_candidate.as_path())
            } else {
                None
            };
        let bwrap_args = build_sandboxed_git_bwrap_args(
            &home_canon,
            canon_work_root,
            run_user_opt,
            git_bin,
            &git_argv,
        );
        let mut c = crate::proc::tokio_command(bwrap_path);
        c.args(&bwrap_args);
        c
    } else {
        let mut c = crate::proc::tokio_command(git_bin);
        c.args(&git_argv);
        c
    };

    for &key in SCRUBBED_GIT_ENV_VARS {
        cmd.env_remove(key);
    }
    cmd.env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CEILING_DIRECTORIES", ceiling_str)
        .env("LC_ALL", "C")
        .stdin(Stdio::null())
        .kill_on_drop(true);

    let output = timeout(CMD_TIMEOUT, cmd.output())
        .await
        .map_err(|_| {
            format!(
                "git probe timed out after {}s",
                CMD_TIMEOUT.as_secs().max(1)
            )
        })?
        .map_err(|e| format!("failed to spawn git probe: {e}"))?;

    Ok(CmdOut {
        success: output.status.success(),
        stdout: String::from_utf8_lossy(&output.stdout).to_string(),
        stderr: String::from_utf8_lossy(&output.stderr).to_string(),
    })
}

/// Formats a concise, tag-free spoken summary for `system_inspect(probe="git_status")`.
pub fn format_git_status_summary(
    project_name: &str,
    branch_line: &str,
    changed_count: usize,
) -> String {
    let raw_branch = branch_line
        .trim()
        .trim_start_matches("## ")
        .split("...")
        .next()
        .unwrap_or("")
        .trim();
    let safe_branch = if !raw_branch.is_empty()
        && raw_branch.len() <= 40
        && raw_branch
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '/'))
    {
        Some(raw_branch)
    } else {
        None
    };

    let prefix = match safe_branch {
        Some(b) => format!("{project_name} ({b})"),
        None => project_name.to_string(),
    };
    match changed_count {
        0 => format!("{prefix} has a clean working tree."),
        1 => format!("{prefix} has 1 modified or untracked path."),
        n => format!("{prefix} has {n} modified or untracked paths."),
    }
}

/// Formats a concise, tag-free spoken summary for `system_inspect(probe="git_log")`.
pub fn format_git_log_summary(project_name: &str, commits: &[&str]) -> String {
    let Some(latest) = commits.first() else {
        return format!("{project_name} has no commits yet.");
    };
    let latest_hash = latest
        .split_whitespace()
        .next()
        .filter(|tok| (7..=40).contains(&tok.len()) && tok.bytes().all(|b| b.is_ascii_hexdigit()));
    let noun = if commits.len() == 1 {
        "commit"
    } else {
        "commits"
    };
    match latest_hash {
        Some(hash) => format!(
            "Loaded {} recent {noun} for {project_name} (latest {hash}).",
            commits.len()
        ),
        None => format!("Loaded {} recent {noun} for {project_name}.", commits.len()),
    }
}

/// Formats a concise, tag-free spoken summary for `system_inspect(probe="recent_files")`.
pub fn format_recent_files_summary(scope: &str, count: usize) -> String {
    match count {
        0 => format!("No recent non-sensitive files found in {scope}."),
        1 => format!("Found 1 recent file in {scope}."),
        n => format!("Found {n} recent files in {scope}."),
    }
}

/// Builds the hardened, non-executing read-only `git` argv for `system_inspect`.
pub fn build_hardened_git_argv(dir: &str, subcmd_args: &[&str]) -> Vec<String> {
    let mut argv = vec![
        "--no-pager".to_string(),
        "-C".to_string(),
        dir.to_string(),
        "-c".to_string(),
        "core.fsmonitor=false".to_string(),
        "-c".to_string(),
        "core.hooksPath=/dev/null".to_string(),
        "-c".to_string(),
        "log.showSignature=false".to_string(),
        "-c".to_string(),
        "gpg.program=/bin/false".to_string(),
        "-c".to_string(),
        "gpg.ssh.program=/bin/false".to_string(),
        "-c".to_string(),
        "core.pager=cat".to_string(),
        "-c".to_string(),
        "diff.external=".to_string(),
        "-c".to_string(),
        "core.sshCommand=false".to_string(),
        "-c".to_string(),
        "credential.helper=".to_string(),
        "-c".to_string(),
        "protocol.ext.allow=never".to_string(),
        "--no-optional-locks".to_string(),
    ];
    for &arg in subcmd_args {
        argv.push(arg.to_string());
    }
    argv
}

/// Returns `true` for filenames that may contain secrets, private keys, tokens, or env files
/// and must never be disclosed by `recent_files`.
pub fn is_sensitive_filename(name: &str) -> bool {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed.starts_with('.') {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();

    // Env files ("env", "env.local", "prod.env", "app_env.yaml", "dotenv")
    if lower == "env"
        || lower.starts_with("env.")
        || lower.ends_with(".env")
        || lower.contains(".env.")
        || lower.contains("_env")
        || lower.contains("-env")
        || lower.contains("dotenv")
    {
        return true;
    }

    // Secret / credential / token / key markers
    const SENSITIVE_SUBSTRINGS: &[&str] = &[
        "secret",
        "token",
        "key",
        "password",
        "passwd",
        "credential",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "netrc",
        "kubeconfig",
    ];
    if SENSITIVE_SUBSTRINGS.iter().any(|s| lower.contains(s)) {
        return true;
    }

    const SENSITIVE_EXTS: &[&str] = &[
        ".pem", ".p12", ".pfx", ".jks", ".kdbx", ".asc", ".gpg", ".crt", ".der",
    ];
    SENSITIVE_EXTS.iter().any(|ext| lower.ends_with(ext))
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RecentFileEntry {
    pub relative_path: String,
    pub size_bytes: u64,
    pub modified_epoch_secs: u64,
}

/// Walks `root` up to `max_depth` (depth 2: root files + immediate non-hidden subdirs),
/// strictly skipping hidden entries (`.foo`), escaping symlinks, and sensitive filenames.
pub fn collect_recent_files(
    root: &Path,
    max_depth: usize,
    limit: usize,
) -> Result<Vec<RecentFileEntry>, String> {
    let canon_root = fs::canonicalize(root)
        .map_err(|e| format!("directory '{}' is unavailable: {e}", root.display()))?;

    let mut entries = Vec::new();
    let mut stack: Vec<(PathBuf, usize)> = vec![(canon_root.clone(), 0)];
    let mut visited_dirs: usize = 0;

    while let Some((dir, depth)) = stack.pop() {
        visited_dirs += 1;
        if visited_dirs > 200 {
            break;
        }
        let Ok(read_dir) = fs::read_dir(&dir) else {
            continue;
        };
        for item in read_dir.flatten() {
            let file_name = item.file_name().to_string_lossy().to_string();
            if file_name.starts_with('.') {
                continue;
            }
            let path = item.path();
            let Ok(sym_meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            // Strictly skip ALL symlinks so links cannot escape root or alias hidden/sensitive files.
            if sym_meta.file_type().is_symlink() {
                continue;
            }
            let meta = sym_meta;

            if meta.is_dir() {
                if depth + 1 < max_depth {
                    stack.push((path, depth + 1));
                }
                continue;
            }

            if !meta.is_file() || is_sensitive_filename(&file_name) {
                continue;
            }

            let modified_epoch_secs = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);

            let rel = path
                .strip_prefix(&canon_root)
                .unwrap_or(&path)
                .to_string_lossy()
                .to_string();

            entries.push(RecentFileEntry {
                relative_path: rel,
                size_bytes: meta.len(),
                modified_epoch_secs,
            });
        }
    }

    entries.sort_by(|a, b| {
        b.modified_epoch_secs
            .cmp(&a.modified_epoch_secs)
            .then_with(|| a.relative_path.cmp(&b.relative_path))
    });
    entries.truncate(limit);
    Ok(entries)
}

fn resolve_recent_files_scope_dir(
    scope: &str,
    home: &Path,
) -> Result<(&'static str, PathBuf), String> {
    match scope.trim().to_ascii_lowercase().as_str() {
        "downloads" => Ok(("downloads", home.join("Downloads"))),
        "screenshots" => {
            let pics_ss = home.join("Pictures").join("Screenshots");
            if pics_ss.is_dir() {
                Ok(("screenshots", pics_ss))
            } else if home.join("Screenshots").is_dir() {
                Ok(("screenshots", home.join("Screenshots")))
            } else {
                Ok(("screenshots", home.join("Pictures")))
            }
        }
        "documents" => Ok(("documents", home.join("Documents"))),
        "work" => Ok(("work", home.join("Work"))),
        other => Err(format!(
            "invalid recent_files scope '{other}': expected 'downloads', 'screenshots', 'documents', or 'work'"
        )),
    }
}

/// Executes allowlisted 100% read-only engineer probes (`top_processes`, `listening_ports`,
/// `git_status`, `git_log`, `failed_services`, `recent_files`) with bounded `<= 4 KiB` output.
pub async fn exec_system_inspect(args: &Value) -> ActionOutcome {
    let probe = required_str(args, "probe")?.to_ascii_lowercase();
    match probe.as_str() {
        "top_processes" => {
            let sort_raw = optional_str(args, "sort").unwrap_or("cpu").to_ascii_lowercase();
            let (sort_flag, sort_label) = match sort_raw.as_str() {
                "cpu" => ("--sort=-pcpu", "cpu"),
                "memory" | "mem" => ("--sort=-pmem", "memory"),
                other => {
                    return Err(format!(
                        "invalid top_processes sort '{other}': expected 'cpu' or 'memory'"
                    ))
                }
            };
            let out = run_argv(
                "ps",
                &["-eo", "pid,comm,pcpu,pmem", sort_flag],
                SHORT_CMD_TIMEOUT,
            )
            .await?;
            if !out.success {
                return Err("failed to inspect running processes".to_string());
            }
            let procs = parse_top_processes(&out.stdout, 10);
            let top3: Vec<String> = procs
                .iter()
                .take(3)
                .map(|p| {
                    if sort_label == "memory" {
                        format!("{} ({:.1}% mem)", p.command, p.mem_pct)
                    } else {
                        format!("{} ({:.1}% CPU)", p.command, p.cpu_pct)
                    }
                })
                .collect();
            let summary = if top3.is_empty() {
                "No process telemetry available.".to_string()
            } else {
                format!("Top processes by {sort_label}: {}.", top3.join(", "))
            };
            Ok((
                summary,
                Some(json!({
                    "probe": "top_processes",
                    "sort": sort_label,
                    "processes": procs
                })),
            ))
        }
        "listening_ports" => {
            let out = run_argv("ss", &["-tulpn"], SHORT_CMD_TIMEOUT).await?;
            if !out.success {
                let detail =
                    first_non_empty(&[&out.stderr, &out.stdout]).unwrap_or("ss command failed");
                return Err(format!("failed to inspect listening ports: {detail}"));
            }
            let ports = parse_listening_ports(&out.stdout, 100);
            let summary = if ports.is_empty() {
                "No listening TCP or UDP sockets found.".to_string()
            } else {
                let preview: Vec<String> = ports
                    .iter()
                    .take(5)
                    .map(|p| match &p.process {
                        Some(proc_name) => format!("{} {} ({proc_name})", p.proto, p.local_addr),
                        None => format!("{} {}", p.proto, p.local_addr),
                    })
                    .collect();
                format!(
                    "Found {} listening sockets: {}.",
                    ports.len(),
                    preview.join(", ")
                )
            };
            Ok((
                summary,
                Some(json!({
                    "probe": "listening_ports",
                    "count": ports.len(),
                    "ports": ports
                })),
            ))
        }
        "git_status" | "git_log" => {
            let work_root = home_dir().join("Work");
            let canon_work_root = fs::canonicalize(&work_root).map_err(|e| {
                format!(
                    "Work directory '{}' is unavailable: {e}",
                    work_root.display()
                )
            })?;
            let project_dir = resolve_work_project_dir(optional_str(args, "project"), &work_root)?;
            let pre_validated = resolve_and_validate_git_dirs(&project_dir, &canon_work_root)?;
            let raw_project_name = project_dir
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("repo");
            let project_name: String = raw_project_name
                .chars()
                .filter(|c| !c.is_control() && !matches!(c, '<' | '>'))
                .take(64)
                .collect();
            let Some(validated_dirs) = pre_validated else {
                return Err(format!(
                    "'{project_name}' is not a git repository under ~/Work."
                ));
            };
            let project_rel_path: Option<String> = project_dir
                .strip_prefix(&canon_work_root)
                .ok()
                .and_then(|rel| {
                    let s = rel.to_string_lossy().replace('\\', "/");
                    let trimmed = s.trim_matches('/');
                    if trimmed.is_empty()
                        || trimmed.contains("..")
                        || trimmed.chars().any(|c| c.is_control() || matches!(c, '<' | '>'))
                    {
                        None
                    } else {
                        Some(trimmed.to_string())
                    }
                });

            // Cross-check git's own resolved `--git-dir` and `--git-common-dir` inside the
            // hardened/sandboxed runner before executing `status` or `log` (N12).
            let rev_out = run_hardened_git_probe(
                &project_dir,
                &canon_work_root,
                &["rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir"],
            )
            .await?;
            if !rev_out.success {
                let detail = first_non_empty(&[&rev_out.stderr, &rev_out.stdout])
                    .unwrap_or("not a valid git repository");
                return Err(format!("git probe failed for {project_name}: {detail}"));
            }
            let rev_lines: Vec<&str> = rev_out
                .stdout
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect();
            if rev_lines.len() < 2 {
                return Err(format!(
                    "Security denied: could not confirm git-dir and git-common-dir for {project_name}."
                ));
            }
            let rev_git_dir = fs::canonicalize(rev_lines[0]).map_err(|e| {
                format!("Security denied: git rev-parse git-dir cannot be resolved ({e})")
            })?;
            let rev_common_dir = fs::canonicalize(rev_lines[1]).map_err(|e| {
                format!("Security denied: git rev-parse git-common-dir cannot be resolved ({e})")
            })?;
            if !rev_git_dir.starts_with(&canon_work_root)
                || !rev_common_dir.starts_with(&canon_work_root)
            {
                return Err(
                    "Security denied: git rev-parse resolved outside ~/Work.".to_string(),
                );
            }
            if rev_git_dir != validated_dirs.git_dir || rev_common_dir != validated_dirs.common_dir
            {
                validate_git_dir_and_common_dir(rev_git_dir, &canon_work_root)?;
                validate_git_dir_and_common_dir(rev_common_dir, &canon_work_root)?;
            }

            if probe == "git_status" {
                let out = run_hardened_git_probe(
                    &project_dir,
                    &canon_work_root,
                    &["status", "--short", "--branch"],
                )
                .await?;
                if !out.success {
                    let detail = first_non_empty(&[&out.stderr, &out.stdout])
                        .unwrap_or("git status failed");
                    return Err(format!("git status failed for {project_name}: {detail}"));
                }
                let (capped, truncated) =
                    cap_utf8_bytes(out.stdout.trim(), MAX_INSPECT_OUTPUT_BYTES);
                let mut lines = capped.lines();
                let branch_line = lines.next().unwrap_or("").trim().trim_start_matches("## ");
                let changed_count = lines.filter(|l| !l.trim().is_empty()).count();
                let (wrapped_branch, _) =
                    wrap_untrusted_local_content("git_status", branch_line, 128);
                let (wrapped_output, _) =
                    wrap_untrusted_local_content("git_status", &capped, MAX_INSPECT_OUTPUT_BYTES);
                let summary =
                    format_git_status_summary(&project_name, branch_line, changed_count);
                Ok((
                    summary,
                    Some(json!({
                        "probe": "git_status",
                        "project": project_name,
                        "project_rel_path": project_rel_path,
                        "branch": wrapped_branch,
                        "changed_count": changed_count,
                        "output": wrapped_output,
                        "truncated": truncated,
                        "security_notice": UNTRUSTED_LOCAL_NOTICE
                    })),
                ))
            } else {
                let count = args
                    .get("count")
                    .and_then(Value::as_i64)
                    .unwrap_or(10)
                    .clamp(1, 20);
                let count_arg = format!("-n{count}");
                let out = run_hardened_git_probe(
                    &project_dir,
                    &canon_work_root,
                    &["log", &count_arg, "--oneline", "--decorate"],
                )
                .await?;
                if !out.success {
                    let detail = first_non_empty(&[&out.stderr, &out.stdout])
                        .unwrap_or("git log failed");
                    return Err(format!("git log failed for {project_name}: {detail}"));
                }
                let (capped, truncated) =
                    cap_utf8_bytes(out.stdout.trim(), MAX_INSPECT_OUTPUT_BYTES);
                let commits: Vec<&str> = capped.lines().filter(|l| !l.trim().is_empty()).collect();
                let (wrapped_output, _) =
                    wrap_untrusted_local_content("git_log", &capped, MAX_INSPECT_OUTPUT_BYTES);
                let wrapped_latest = commits
                    .first()
                    .map(|latest| wrap_untrusted_local_content("git_log", latest, 200).0);
                let summary = format_git_log_summary(&project_name, &commits);
                Ok((
                    summary,
                    Some(json!({
                        "probe": "git_log",
                        "project": project_name,
                        "project_rel_path": project_rel_path,
                        "count": commits.len(),
                        "latest": wrapped_latest,
                        "output": wrapped_output,
                        "truncated": truncated,
                        "security_notice": UNTRUSTED_LOCAL_NOTICE
                    })),
                ))
            }
        }
        "failed_services" => {
            let (sys_res, usr_res) = tokio::join!(
                run_argv(
                    "systemctl",
                    &["--failed", "--no-legend", "--plain"],
                    SHORT_CMD_TIMEOUT,
                ),
                run_argv(
                    "systemctl",
                    &["--user", "--failed", "--no-legend", "--plain"],
                    SHORT_CMD_TIMEOUT,
                ),
            );
            let sys_out = sys_res
                .ok()
                .filter(|o| o.success)
                .map(|o| o.stdout)
                .unwrap_or_default();
            let usr_out = usr_res
                .ok()
                .filter(|o| o.success)
                .map(|o| o.stdout)
                .unwrap_or_default();

            let failed = parse_failed_services(&sys_out, &usr_out);
            let summary = if failed.is_empty() {
                "No failed systemd services found.".to_string()
            } else {
                let names: Vec<String> = failed
                    .iter()
                    .take(5)
                    .map(|f| format!("{} ({})", f.unit, f.scope))
                    .collect();
                format!(
                    "Found {} failed systemd services: {}.",
                    failed.len(),
                    names.join(", ")
                )
            };
            Ok((
                summary,
                Some(json!({
                    "probe": "failed_services",
                    "count": failed.len(),
                    "services": failed
                })),
            ))
        }
        "recent_files" => {
            let scope_raw = optional_str(args, "scope").unwrap_or("downloads");
            let (scope, root) = resolve_recent_files_scope_dir(scope_raw, &home_dir())?;
            let files = collect_recent_files(&root, 2, 15)?;

            let wrapped_files: Vec<Value> = files
                .iter()
                .map(|f| {
                    let (wrapped_path, _) =
                        wrap_untrusted_local_content("recent_files", &f.relative_path, 256);
                    json!({
                        "relative_path": wrapped_path,
                        "size_bytes": f.size_bytes,
                        "modified_epoch_secs": f.modified_epoch_secs,
                    })
                })
                .collect();

            let summary = format_recent_files_summary(scope, files.len());

            Ok((
                summary,
                Some(json!({
                    "probe": "recent_files",
                    "scope": scope,
                    "count": files.len(),
                    "files": wrapped_files,
                    "security_notice": UNTRUSTED_LOCAL_NOTICE
                })),
            ))
        }
        other => Err(format!(
            "invalid system_inspect probe '{other}': expected 'top_processes', 'listening_ports', 'git_status', 'git_log', 'failed_services', or 'recent_files'"
        )),
    }
}
