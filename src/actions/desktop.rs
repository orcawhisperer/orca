//! Desktop, window, workspace, volume, brightness, MPRIS media, clipboard, app, and URL executors.

use std::fs;
use std::path::Path;
use std::time::Duration;

use serde_json::{json, Value};
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;

use crate::context::{
    hyprland_dispatch, hyprland_request, hyprland_request_on_path, hyprland_socket_path,
    read_desktop_context, DEFAULT_DISPATCH_TIMEOUT,
};
use crate::os_tools::{is_valid_window_address, parse_active_window_json, parse_hypr_clients_json};
use crate::router_t0::is_native_video_player;
use crate::tool_policy::{
    cap_utf8_bytes, required_i64, required_str, resolve_focus_app_alias, validate_app_name,
    validate_brightness_value, validate_fullscreen_action, validate_fullscreen_mode,
    validate_launch_app, validate_media_action, validate_media_player, validate_mute_action,
    validate_reminder, validate_screenshot_mode, validate_theme_name, validate_url,
    validate_volume_delta, validate_workspace, MediaAction, MuteAction, VolumeDelta,
    MAX_CLIPBOARD_BYTES,
};
use crate::types::DesktopContext;

use super::dispatch::DesktopStatusPrivacy;
use super::ActionOutcome;

/// Default timeout for short desktop CLI actions.
pub(super) const CMD_TIMEOUT: Duration = Duration::from_secs(5);

/// Longer timeout for theme switching or screenshot capture.
const SLOW_CMD_TIMEOUT: Duration = Duration::from_secs(15);

/// Brief delay after spawning a detached app launcher to catch immediate startup failures.
pub(super) const DETACHED_STARTUP_CHECK: Duration = Duration::from_millis(150);

/// Timeout for MPRIS D-Bus calls over `zbus`.
const MPRIS_TIMEOUT: Duration = Duration::from_secs(3);

/// Per-player D-Bus metadata probe timeout so one hung MPRIS player (e.g. Electron/browser)
/// can never starve healthy players like Spotify.
const MPRIS_PLAYER_PROBE_TIMEOUT: Duration = Duration::from_millis(300);

// ============================================================================
// Subprocess Helpers (Strictly Argv-Only — NEVER `sh -c`)
// ============================================================================

pub(super) struct CmdOut {
    pub(super) success: bool,
    pub(super) stdout: String,
    pub(super) stderr: String,
}

pub(super) async fn run_argv(
    program: &str,
    args: &[&str],
    cmd_timeout: Duration,
) -> Result<CmdOut, String> {
    let mut cmd = crate::proc::tokio_command(program);
    cmd.args(args).kill_on_drop(true);

    let output = timeout(cmd_timeout, cmd.output())
        .await
        .map_err(|_| {
            format!(
                "command '{program}' timed out after {}s",
                cmd_timeout.as_secs()
            )
        })?
        .map_err(|e| format!("failed to spawn '{program}': {e}"))?;

    Ok(CmdOut {
        success: output.status.success(),
        stdout: String::from_utf8_lossy(&output.stdout).to_string(),
        stderr: String::from_utf8_lossy(&output.stderr).to_string(),
    })
}

async fn run_omarchy_checked(args: &[&str], cmd_timeout: Duration) -> Result<String, String> {
    let out = run_argv("omarchy", args, cmd_timeout).await?;
    if !out.success {
        let detail = if !out.stderr.trim().is_empty() {
            out.stderr.trim().to_string()
        } else if !out.stdout.trim().is_empty() {
            out.stdout.trim().to_string()
        } else {
            "command failed".to_string()
        };
        return Err(format!("omarchy {} failed: {detail}", args.join(" ")));
    }
    Ok(out.stdout)
}

/// Spawns a long-lived desktop launcher completely detached from `orcad` (own process group,
/// null stdio, `kill_on_drop(false)`) so opened GUI/terminal apps are never SIGKILLed after a
/// timeout. Polls `child.try_wait()` after `startup_check_delay` to surface immediate launch errors.
pub(super) async fn spawn_detached(
    program: &str,
    args: &[&str],
    startup_check_delay: Duration,
) -> Result<Option<u32>, String> {
    let mut cmd = crate::proc::tokio_command(program);
    cmd.args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(false);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.as_std_mut().process_group(0);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn '{program}': {e}"))?;
    let pid = child.id();

    if !startup_check_delay.is_zero() {
        tokio::time::sleep(startup_check_delay).await;
    }

    match child.try_wait() {
        Ok(Some(status)) if !status.success() => {
            Err(format!("{program} {} failed ({status})", args.join(" ")))
        }
        Ok(Some(_)) | Ok(None) => Ok(pid),
        Err(err) => Err(format!("failed to check '{program}' status: {err}")),
    }
}

// ============================================================================
// Action Implementations (All 20 Actions + 2 Read-Only Grounding Helpers)
// ============================================================================

pub(super) async fn exec_workspace_switch(args: &Value) -> ActionOutcome {
    let ws = validate_workspace(required_i64(args, "workspace")?)?;
    let ws_str = ws.to_string();
    hyprland_dispatch("workspace", Some(&ws_str)).await?;
    Ok((
        format!("Switched to workspace {ws}."),
        Some(json!({ "workspace": ws })),
    ))
}

pub(super) async fn exec_window_move_workspace(args: &Value) -> ActionOutcome {
    let ws = validate_workspace(required_i64(args, "workspace")?)?;
    let ws_str = ws.to_string();
    hyprland_dispatch("movetoworkspace", Some(&ws_str)).await?;
    Ok((
        format!("Moved window to workspace {ws}."),
        Some(json!({ "workspace": ws })),
    ))
}

pub(super) async fn exec_window_focus_app(args: &Value) -> ActionOutcome {
    let requested = validate_app_name(required_str(args, "app_name")?)?;
    let ctx = read_desktop_context().await;
    let (resolved, display_label) = resolve_focus_app_alias(&requested, &ctx.open_apps);
    let target = validate_app_name(&resolved)?;
    if run_omarchy_checked(&["hyprland", "focus", "app", &target], CMD_TIMEOUT)
        .await
        .is_err()
    {
        return Err(format!("I couldn't find an open {display_label} window."));
    }
    Ok((
        format!("Focused {display_label}."),
        Some(json!({ "app_name": target, "requested": requested })),
    ))
}

pub(super) async fn exec_window_close_active(cancel: &CancellationToken) -> ActionOutcome {
    WindowCommand::Close.execute(cancel).await
}

pub(super) async fn exec_close_video_player(cancel: &CancellationToken) -> ActionOutcome {
    WindowCommand::CloseVideo.execute(cancel).await
}

pub(super) async fn exec_window_press_escape(cancel: &CancellationToken) -> ActionOutcome {
    WindowCommand::Escape.execute(cancel).await
}

/// The only key sent directly to an application is an unmodified Escape.
/// Close uses the same graceful request as Omarchy's Super+Q binding.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum WindowCommand {
    Close,
    CloseVideo,
    Escape,
}

impl WindowCommand {
    async fn execute(self, cancel: &CancellationToken) -> ActionOutcome {
        let socket = hyprland_socket_path().ok_or("I couldn't connect to the desktop.")?;
        self.execute_on(&socket, cancel).await
    }

    pub(super) async fn execute_on(
        self,
        socket: &Path,
        cancel: &CancellationToken,
    ) -> ActionOutcome {
        let raw = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err("Cancelled.".into()),
            reply = hyprland_request_on_path(socket, "j/activewindow", DEFAULT_DISPATCH_TIMEOUT) =>
                reply.map_err(|_| "I couldn't check the focused window.")?,
        };
        let window = parse_active_window_json(&raw)?;
        if !window.mapped || window.hidden || window.address[2..].bytes().all(|b| b == b'0') {
            return Err("No visible window is focused.".into());
        }
        if self == Self::CloseVideo {
            // Omaview also opens photos and music. A title can veto a close,
            // but it can never identify an unrecognized app as a player.
            let title = window.title.trim().trim_end_matches(" — Omaview");
            let non_video = Path::new(title)
                .extension()
                .and_then(|ext| ext.to_str())
                .and_then(crate::files::classify_extension)
                .is_some_and(|kind| kind != crate::files::FileKind::Video);
            if !is_native_video_player(&window.class) || non_video {
                return Err("Focus the video player first.".into());
            }
        }

        // The strict hex address comes from the compositor. Never target by
        // title, feed a transcript into Lua, or retry against a new focus.
        let target = format!("address:{}", window.address);
        let (lua, legacy) = match self {
            Self::Close | Self::CloseVideo => (
                format!(r#"dispatch hl.dsp.window.close({{ window = "{target}" }})"#),
                format!("dispatch closewindow {target}"),
            ),
            Self::Escape => (
                format!(
                    r#"dispatch hl.dsp.send_shortcut({{ mods = "", key = "Escape", window = "{target}" }})"#
                ),
                format!("dispatch sendshortcut ,Escape,{target}"),
            ),
        };
        for command in [&lua, &legacy] {
            if cancel.is_cancelled() {
                return Err("Cancelled.".into());
            }
            let response = hyprland_request_on_path(socket, command, DEFAULT_DISPATCH_TIMEOUT)
                .await
                .map_err(|_| "I couldn't verify the window command.")?;
            let reply = response.trim().to_ascii_lowercase();
            if reply == "ok" {
                break;
            }
            // Only a known pre-dispatch rejection permits a legacy retry.
            // A lost reply can mean the first action already took effect.
            if command == &lua
                && (reply.starts_with("invalid dispatcher")
                    || reply.starts_with("unknown dispatcher"))
            {
                continue;
            }
            return Err("I couldn't verify the window command.".into());
        }
        if self == Self::Escape {
            return Ok(("Sent Escape.".into(), None));
        }

        // A successful dispatch only asks the client to close. An editor
        // can still show a save prompt, and focus moving is not proof.
        for delay in [20, 60, 120, 200] {
            tokio::select! {
                _ = cancel.cancelled() => return Err("Cancelled.".into()),
                _ = tokio::time::sleep(Duration::from_millis(delay)) => {}
            }
            let Ok(raw) =
                hyprland_request_on_path(socket, "j/clients", DEFAULT_DISPATCH_TIMEOUT).await
            else {
                break;
            };
            let Ok(clients) = parse_hypr_clients_json(&raw) else {
                break;
            };
            if clients.iter().all(|c| {
                is_valid_window_address(&c.address)
                    && !c.address.eq_ignore_ascii_case(&window.address)
            }) {
                let message = match self {
                    Self::CloseVideo => "Closed the video player.",
                    _ => "Closed the window.",
                };
                return Ok((message.into(), None));
            }
        }
        Err("I asked the window to close. Check for a prompt.".into())
    }
}

/// Parsed Hyprland fullscreen bitmasks from `hyprctl activewindow -j`.
///
/// Hyprland fullscreen mode flags:
/// - `0`: not fullscreen
/// - `1`: maximized (`FSMODE_MAXIMIZED`)
/// - `2`: real fullscreen (`FSMODE_FULLSCREEN`)
/// - `3`: both maximized and fullscreen
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActiveWindowFullscreenState {
    pub fullscreen: i64,
    pub fullscreen_client: i64,
}

impl ActiveWindowFullscreenState {
    pub fn is_real_fullscreen(self) -> bool {
        (self.fullscreen & 2) != 0
    }

    pub fn is_maximized(self) -> bool {
        (self.fullscreen & 1) != 0
    }

    pub fn is_tiled_fake_fullscreen(self) -> bool {
        self.fullscreen == 0 && self.fullscreen_client != 0
    }

    pub fn is_any_fullscreen(self) -> bool {
        self.fullscreen != 0 || self.fullscreen_client != 0
    }
}

/// Parses `hyprctl activewindow -j` (or `j/activewindow` socket) JSON into
/// [`ActiveWindowFullscreenState`]. Fails cleanly if no window is focused (`{}`).
pub fn parse_active_window_fullscreen_state(
    raw: &str,
) -> Result<ActiveWindowFullscreenState, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "{}" || trimmed == "null" {
        return Err("No active window is currently focused.".to_string());
    }
    let val: Value = serde_json::from_str(trimmed)
        .map_err(|e| format!("failed to parse hyprctl activewindow JSON: {e}"))?;
    let Some(obj) = val.as_object() else {
        return Err("No active window is currently focused.".to_string());
    };
    let addr = obj
        .get("address")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if addr.is_empty() {
        return Err("No active window is currently focused.".to_string());
    }
    let fullscreen = obj.get("fullscreen").and_then(Value::as_i64).unwrap_or(0);
    let fullscreen_client = obj
        .get("fullscreenClient")
        .and_then(Value::as_i64)
        .unwrap_or(0);
    Ok(ActiveWindowFullscreenState {
        fullscreen,
        fullscreen_client,
    })
}

/// Deterministic Hyprland dispatch operation planned for `window_toggle_fullscreen`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FullscreenOp {
    ToggleFullscreen,
    ToggleMaximized,
    ToggleTiled,
    SetFullscreen,
    SetMaximized,
    UnsetFullscreen,
    UnsetMaximized,
    ClearFullscreenState,
}

/// Pure planner mapping `(mode, action, current_state)` to `(ops_to_dispatch, spoken_summary)`.
///
/// Guarantees:
/// - `action == "unset"` NEVER emits a toggle or `SetFullscreen` when the window is not
///   fullscreen (returns empty ops + `"Window is not fullscreen."`), and ONLY unsets whichever
///   fullscreen/maximized/client state is actually active.
/// - `action == "set"` NEVER emits a blind toggle when the window is already in the requested
///   fullscreen state.
pub fn plan_fullscreen_ops(
    mode: &str,
    action: &str,
    state: Option<ActiveWindowFullscreenState>,
) -> (Vec<FullscreenOp>, &'static str) {
    match action {
        "toggle" => match mode {
            "maximized" => (
                vec![FullscreenOp::ToggleMaximized],
                "Toggled maximized window.",
            ),
            "tiled" => (vec![FullscreenOp::ToggleTiled], "Toggled tiled fullscreen."),
            _ => (vec![FullscreenOp::ToggleFullscreen], "Toggled fullscreen."),
        },
        "unset" => {
            let st = state.unwrap_or(ActiveWindowFullscreenState {
                fullscreen: 0,
                fullscreen_client: 0,
            });
            if !st.is_any_fullscreen() {
                return (vec![], "Window is not fullscreen.");
            }
            let mut ops = Vec::new();
            if st.is_real_fullscreen() {
                ops.push(FullscreenOp::UnsetFullscreen);
            }
            if st.is_maximized() {
                ops.push(FullscreenOp::UnsetMaximized);
            }
            if st.is_tiled_fake_fullscreen() {
                ops.push(FullscreenOp::ClearFullscreenState);
            }
            let summary = if st.is_maximized() && !st.is_real_fullscreen() && mode == "maximized" {
                "Exited maximized window."
            } else if st.is_tiled_fake_fullscreen() && mode == "tiled" {
                "Exited tiled fullscreen."
            } else {
                "Exited fullscreen."
            };
            (ops, summary)
        }
        "set" => {
            let st = state.unwrap_or(ActiveWindowFullscreenState {
                fullscreen: 0,
                fullscreen_client: 0,
            });
            match mode {
                "maximized" => {
                    if st.is_maximized() && !st.is_real_fullscreen() {
                        (vec![], "Window is already maximized.")
                    } else if st.is_real_fullscreen() && st.is_maximized() {
                        (vec![FullscreenOp::UnsetFullscreen], "Maximized window.")
                    } else if st.is_real_fullscreen() {
                        (
                            vec![FullscreenOp::UnsetFullscreen, FullscreenOp::SetMaximized],
                            "Maximized window.",
                        )
                    } else {
                        (vec![FullscreenOp::SetMaximized], "Maximized window.")
                    }
                }
                "tiled" => {
                    if st.is_tiled_fake_fullscreen() {
                        (vec![], "Window is already in tiled fullscreen.")
                    } else {
                        let mut ops = Vec::new();
                        if st.is_real_fullscreen() {
                            ops.push(FullscreenOp::UnsetFullscreen);
                        }
                        if st.is_maximized() {
                            ops.push(FullscreenOp::UnsetMaximized);
                        }
                        ops.push(FullscreenOp::ToggleTiled);
                        (ops, "Entered tiled fullscreen.")
                    }
                }
                _ => {
                    if st.is_real_fullscreen() {
                        (vec![], "Window is already fullscreen.")
                    } else {
                        (vec![FullscreenOp::SetFullscreen], "Entered fullscreen.")
                    }
                }
            }
        }
        _ => (vec![FullscreenOp::ToggleFullscreen], "Toggled fullscreen."),
    }
}

async fn query_active_window_fullscreen_state() -> Result<ActiveWindowFullscreenState, String> {
    if let Ok(raw) = hyprland_request("j/activewindow", CMD_TIMEOUT).await {
        if let Ok(state) = parse_active_window_fullscreen_state(&raw) {
            return Ok(state);
        }
    }
    let out = run_argv("hyprctl", &["activewindow", "-j"], CMD_TIMEOUT).await?;
    if !out.success {
        let detail = out.stderr.trim();
        let detail = if detail.is_empty() {
            out.stdout.trim()
        } else {
            detail
        };
        return Err(if detail.is_empty() {
            "hyprctl activewindow -j failed".to_string()
        } else {
            format!("hyprctl activewindow -j failed: {detail}")
        });
    }
    parse_active_window_fullscreen_state(&out.stdout)
}

async fn hyprland_dispatch_lua_or_legacy(
    lua_expr: &str,
    legacy_dispatcher: &str,
    legacy_arg: Option<&str>,
) -> Result<(), String> {
    if lua_expr.is_empty() || lua_expr.chars().any(|c| c.is_control()) {
        return Err("invalid Hyprland Lua dispatch expression".to_string());
    }
    let lua_sock_cmd = format!("dispatch {lua_expr}");
    if let Ok(resp) = hyprland_request(&lua_sock_cmd, CMD_TIMEOUT).await {
        let trimmed = resp.trim();
        if trimmed.eq_ignore_ascii_case("ok") || trimmed.is_empty() {
            return Ok(());
        }
    }
    if let Ok(out) = run_argv("hyprctl", &["--", "dispatch", lua_expr], CMD_TIMEOUT).await {
        let trimmed = out.stdout.trim();
        if out.success && (trimmed.eq_ignore_ascii_case("ok") || trimmed.is_empty()) {
            return Ok(());
        }
    }
    hyprland_dispatch(legacy_dispatcher, legacy_arg)
        .await
        .map(|_| ())
}

async fn exec_fullscreen_op(op: FullscreenOp) -> Result<(), String> {
    match op {
        FullscreenOp::ToggleFullscreen => {
            hyprland_dispatch_lua_or_legacy(
                "hl.dsp.window.fullscreen({ mode = \"fullscreen\" })",
                "fullscreen",
                Some("0"),
            )
            .await
        }
        FullscreenOp::ToggleMaximized => {
            hyprland_dispatch_lua_or_legacy(
                "hl.dsp.window.fullscreen({ mode = \"maximized\" })",
                "fullscreen",
                Some("1"),
            )
            .await
        }
        FullscreenOp::ToggleTiled => run_omarchy_checked(
            &["hyprland", "window", "tiled", "fullscreen", "toggle"],
            CMD_TIMEOUT,
        )
        .await
        .map(|_| ()),
        FullscreenOp::SetFullscreen => {
            hyprland_dispatch_lua_or_legacy(
                "hl.dsp.window.fullscreen({ mode = \"fullscreen\", action = \"set\" })",
                "fullscreen",
                Some("0"),
            )
            .await
        }
        FullscreenOp::SetMaximized => {
            hyprland_dispatch_lua_or_legacy(
                "hl.dsp.window.fullscreen({ mode = \"maximized\", action = \"set\" })",
                "fullscreen",
                Some("1"),
            )
            .await
        }
        FullscreenOp::UnsetFullscreen => {
            hyprland_dispatch_lua_or_legacy(
                "hl.dsp.window.fullscreen({ mode = \"fullscreen\", action = \"unset\" })",
                "fullscreen",
                Some("0"),
            )
            .await
        }
        FullscreenOp::UnsetMaximized => {
            hyprland_dispatch_lua_or_legacy(
                "hl.dsp.window.fullscreen({ mode = \"maximized\", action = \"unset\" })",
                "fullscreen",
                Some("1"),
            )
            .await
        }
        FullscreenOp::ClearFullscreenState => {
            hyprland_dispatch_lua_or_legacy(
                "hl.dsp.window.fullscreen_state({ internal = 0, client = 0 })",
                "fullscreenstate",
                Some("0 0"),
            )
            .await
        }
    }
}

pub(super) async fn exec_window_toggle_fullscreen(args: &Value) -> ActionOutcome {
    let mode = validate_fullscreen_mode(args.get("mode").and_then(Value::as_str))?;
    let action = validate_fullscreen_action(args.get("action").and_then(Value::as_str))?;
    let current_state = if action == "toggle" {
        None
    } else {
        Some(query_active_window_fullscreen_state().await?)
    };
    let (ops, summary) = plan_fullscreen_ops(mode, action, current_state);
    let changed = !ops.is_empty();
    for op in ops {
        exec_fullscreen_op(op).await?;
    }
    Ok((
        summary.to_string(),
        Some(json!({ "mode": mode, "action": action, "changed": changed })),
    ))
}

pub(super) async fn exec_workspace_layout_toggle() -> ActionOutcome {
    run_omarchy_checked(&["hyprland", "workspace", "layout", "toggle"], CMD_TIMEOUT).await?;
    Ok(("Toggled workspace layout.".to_string(), None))
}

pub(super) async fn exec_volume_adjust(args: &Value) -> ActionOutcome {
    let delta = validate_volume_delta(required_str(args, "delta")?)?;
    match delta {
        VolumeDelta::Raise => {
            run_omarchy_checked(&["audio", "output", "volume", "raise"], CMD_TIMEOUT).await?;
            Ok((
                "Turned volume up.".to_string(),
                Some(json!({ "delta": "raise" })),
            ))
        }
        VolumeDelta::Lower => {
            run_omarchy_checked(&["audio", "output", "volume", "lower"], CMD_TIMEOUT).await?;
            Ok((
                "Turned volume down.".to_string(),
                Some(json!({ "delta": "lower" })),
            ))
        }
        VolumeDelta::RelativePlus(n) => {
            let arg = format!("+{n}");
            run_omarchy_checked(&["audio", "output", "volume", &arg], CMD_TIMEOUT).await?;
            Ok((
                format!("Increased volume by {n} percent."),
                Some(json!({ "delta": arg })),
            ))
        }
        VolumeDelta::RelativeMinus(n) => {
            let arg = format!("-{n}");
            run_omarchy_checked(&["audio", "output", "volume", &arg], CMD_TIMEOUT).await?;
            Ok((
                format!("Decreased volume by {n} percent."),
                Some(json!({ "delta": arg })),
            ))
        }
        VolumeDelta::AbsolutePercent(target) => {
            // `omarchy audio output volume` supports +N/-N and updates the Omarchy OSD.
            // Resolve current sink volume to compute exact relative delta when possible.
            if let Some(current) = read_current_volume_percent().await {
                let diff = i16::from(target) - i16::from(current);
                let delta_arg = if diff >= 0 {
                    format!("+{diff}")
                } else {
                    format!("{diff}")
                };
                run_omarchy_checked(&["audio", "output", "volume", &delta_arg], CMD_TIMEOUT)
                    .await?;
            } else {
                let pct_arg = format!("{target}%");
                let out = run_argv(
                    "wpctl",
                    &["set-volume", "@DEFAULT_AUDIO_SINK@", &pct_arg],
                    CMD_TIMEOUT,
                )
                .await?;
                if !out.success {
                    return Err(format!(
                        "failed to set volume to {target}%: {}",
                        out.stderr.trim()
                    ));
                }
            }
            Ok((
                format!("Set volume to {target} percent."),
                Some(json!({ "volume_percent": target })),
            ))
        }
    }
}

/// Same output selector used by Omarchy volume actions. Treat missing,
/// ambiguous and failed probes as unknown rather than guessing a device.
pub async fn current_output_sink() -> Option<String> {
    let out = run_argv(
        "omarchy",
        &["audio", "output", "sink"],
        Duration::from_secs(2),
    )
    .await
    .ok()?;
    let sink = out.stdout.trim();
    (out.success && !sink.is_empty() && !sink.contains(['\r', '\n'])).then(|| sink.to_owned())
}

async fn read_current_volume_percent() -> Option<u8> {
    let sink = current_output_sink().await?;

    let vol_out = run_argv("pactl", &["get-sink-volume", &sink], Duration::from_secs(2))
        .await
        .ok()?;
    if !vol_out.success {
        return None;
    }
    let first_line = vol_out.stdout.lines().next()?;
    for token in first_line.split_whitespace() {
        if let Some(num) = token.strip_suffix('%') {
            if let Ok(pct) = num.parse::<u16>() {
                return Some(pct.min(100) as u8);
            }
        }
    }
    None
}

async fn read_sink_muted() -> Option<bool> {
    let sink = current_output_sink().await?;
    let mute_out = run_argv("pactl", &["get-sink-mute", &sink], Duration::from_secs(2))
        .await
        .ok()?;
    if !mute_out.success {
        return None;
    }
    let lower = mute_out.stdout.to_ascii_lowercase();
    if lower.contains("yes") {
        Some(true)
    } else if lower.contains("no") {
        Some(false)
    } else {
        None
    }
}

pub(super) async fn exec_volume_mute_toggle(args: &Value) -> ActionOutcome {
    let action = validate_mute_action(args.get("action").and_then(Value::as_str))?;
    match action {
        MuteAction::Toggle => {
            run_omarchy_checked(&["audio", "output", "volume", "mute-toggle"], CMD_TIMEOUT).await?;
            Ok((
                "Toggled audio mute.".to_string(),
                Some(json!({ "action": "toggle" })),
            ))
        }
        MuteAction::Unmute => {
            // Verified against omarchy-audio-output-volume: `+0` unmutes and displays OSD cleanly.
            run_omarchy_checked(&["audio", "output", "volume", "+0"], CMD_TIMEOUT).await?;
            Ok((
                "Unmuted audio.".to_string(),
                Some(json!({ "action": "unmute" })),
            ))
        }
        MuteAction::Mute => {
            if read_sink_muted().await == Some(true) {
                return Ok((
                    "Audio is already muted.".to_string(),
                    Some(json!({ "action": "mute", "already_muted": true })),
                ));
            }
            run_omarchy_checked(&["audio", "output", "volume", "mute-toggle"], CMD_TIMEOUT).await?;
            Ok((
                "Muted audio.".to_string(),
                Some(json!({ "action": "mute" })),
            ))
        }
    }
}

pub(super) async fn exec_mic_mute_toggle() -> ActionOutcome {
    run_omarchy_checked(&["audio", "input", "mute"], CMD_TIMEOUT).await?;
    Ok(("Toggled microphone mute.".to_string(), None))
}

pub(super) async fn exec_brightness_adjust(args: &Value) -> ActionOutcome {
    let val = validate_brightness_value(required_str(args, "value")?)?;
    run_omarchy_checked(&["brightness", "display", &val], CMD_TIMEOUT).await?;

    let summary = if val.starts_with('+') {
        format!("Increased brightness by {}.", val.trim_start_matches('+'))
    } else if val.ends_with("%-") {
        format!("Decreased brightness by {}.", val.trim_end_matches('-'))
    } else {
        format!("Set brightness to {val}.")
    };
    Ok((summary, Some(json!({ "value": val }))))
}

/// Discovered MPRIS D-Bus player metadata used for deterministic target selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MprisPlayerInfo {
    pub bus_name: String,
    pub identity: Option<String>,
    pub desktop_entry: Option<String>,
    pub playback_status: Option<String>,
}

impl MprisPlayerInfo {
    /// Human-readable short player name derived from D-Bus `Identity`, `DesktopEntry`, or bus suffix.
    pub fn display_name(&self) -> String {
        if let Some(id) = self
            .identity
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return id.to_string();
        }
        if let Some(de) = self
            .desktop_entry
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return de.to_string();
        }
        let suffix = self
            .bus_name
            .strip_prefix("org.mpris.MediaPlayer2.")
            .unwrap_or(&self.bus_name);
        suffix
            .split(".instance")
            .next()
            .unwrap_or(suffix)
            .to_string()
    }

    fn matches_filter(&self, filter_lower: &str) -> bool {
        let suffix = self
            .bus_name
            .strip_prefix("org.mpris.MediaPlayer2.")
            .unwrap_or(&self.bus_name)
            .to_ascii_lowercase();
        if suffix.contains(filter_lower) {
            return true;
        }
        if self
            .identity
            .as_deref()
            .is_some_and(|id| id.to_ascii_lowercase().contains(filter_lower))
        {
            return true;
        }
        if self
            .desktop_entry
            .as_deref()
            .is_some_and(|de| de.to_ascii_lowercase().contains(filter_lower))
        {
            return true;
        }
        false
    }

    fn playback_priority(&self) -> u8 {
        match self.playback_status.as_deref() {
            Some("Playing") => 3,
            Some("Paused") => 2,
            _ => 1,
        }
    }
}

/// Deterministically selects the target MPRIS player from `players`.
///
/// When `requested_player` is `Some(name)`:
/// - Matches ONLY players whose bus name, D-Bus `Identity`, or `DesktopEntry` contains `name`
///   (case-insensitive).
/// - If NO player matches, fails closed with an honest error listing active players and guiding
///   web-app players (e.g. Spotify in browser) to `browser_switch_tab` / `browser_act` — NEVER
///   silently hijacking an unrelated player such as Brave/YouTube!
pub fn select_mpris_player(
    players: &[MprisPlayerInfo],
    requested_player: Option<&str>,
) -> Result<MprisPlayerInfo, String> {
    let filter = requested_player.map(str::trim).filter(|s| !s.is_empty());

    if players.is_empty() {
        return match filter {
            Some(req) => Err(format!(
                "No active MPRIS media player matched '{req}' (active players: none). If {req} is open as a web app in your browser, use browser_switch_tab or browser_act instead."
            )),
            None => Err("No active media player found.".to_string()),
        };
    }

    let eligible: Vec<&MprisPlayerInfo> = if let Some(req) = filter {
        let req_lower = req.to_ascii_lowercase();
        let matched: Vec<&MprisPlayerInfo> = players
            .iter()
            .filter(|p| p.matches_filter(&req_lower))
            .collect();
        if matched.is_empty() {
            let active_list: Vec<String> =
                players.iter().map(MprisPlayerInfo::display_name).collect();
            return Err(format!(
                "No active MPRIS media player matched '{req}' (active players: {}). If {req} is open as a web app in your browser, use browser_switch_tab or browser_act instead.",
                active_list.join(", ")
            ));
        }
        matched
    } else {
        players.iter().collect()
    };

    let mut best: Option<&MprisPlayerInfo> = None;
    for candidate in eligible {
        if best.is_none_or(|b| candidate.playback_priority() > b.playback_priority()) {
            best = Some(candidate);
        }
    }

    best.cloned()
        .ok_or_else(|| "No active media player found.".to_string())
}

pub(super) async fn exec_media_control(args: &Value) -> ActionOutcome {
    let action = validate_media_action(required_str(args, "action")?)?;
    let requested_player = validate_media_player(args.get("player").and_then(Value::as_str))?;
    let matched = mpris_control(action, requested_player.as_deref()).await?;
    let display = matched.display_name();
    let summary = if requested_player.is_some() {
        match action {
            MediaAction::PlayPause => format!("Toggled playback on {display}."),
            MediaAction::Play => format!("Resumed playback on {display}."),
            MediaAction::Pause => format!("Paused playback on {display}."),
            MediaAction::Next => format!("Skipped to the next track on {display}."),
            MediaAction::Previous => format!("Went back to the previous track on {display}."),
        }
    } else {
        action.spoken_summary().to_string()
    };
    Ok((
        summary,
        Some(json!({
            "action": action.dbus_method(),
            "player": matched.bus_name,
            "player_name": display
        })),
    ))
}

/// Controls the active (or specifically requested) MPRIS media player directly over session D-Bus
/// via `zbus` (inspecting bus names + D-Bus `Identity` / `DesktopEntry` / `PlaybackStatus`).
async fn mpris_control(
    action: MediaAction,
    requested_player: Option<&str>,
) -> Result<MprisPlayerInfo, String> {
    timeout(MPRIS_TIMEOUT, async {
        let conn = zbus::Connection::session()
            .await
            .map_err(|e| format!("failed to connect to session D-Bus: {e}"))?;

        let dbus = zbus::fdo::DBusProxy::new(&conn)
            .await
            .map_err(|e| format!("failed to open D-Bus proxy: {e}"))?;

        let names = dbus
            .list_names()
            .await
            .map_err(|e| format!("failed to list D-Bus names: {e}"))?;

        let bus_names: Vec<String> = names
            .into_iter()
            .map(|n| n.as_str().to_string())
            .filter(|n| n.starts_with("org.mpris.MediaPlayer2."))
            .collect();

        // M4: Probe players concurrently with a strict 300ms per-player timeout so a single
        // hung browser/Electron MPRIS player can never starve healthy players like Spotify.
        // Fast-path bus-name matches first when `requested_player` is specified.
        let req_filter = requested_player
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase);
        let players: Vec<MprisPlayerInfo> = if let Some(ref req_lower) = req_filter {
            let (priority_names, rest_names): (Vec<String>, Vec<String>) =
                bus_names.into_iter().partition(|b| {
                    b.strip_prefix("org.mpris.MediaPlayer2.")
                        .unwrap_or(b)
                        .to_ascii_lowercase()
                        .contains(req_lower)
                });
            if !priority_names.is_empty() {
                probe_mpris_players_concurrent(&conn, priority_names).await
            } else {
                probe_mpris_players_concurrent(&conn, rest_names).await
            }
        } else {
            probe_mpris_players_concurrent(&conn, bus_names).await
        };

        let target = select_mpris_player(&players, requested_player)?;

        let proxy = zbus::Proxy::new(
            &conn,
            target.bus_name.as_str(),
            "/org/mpris/MediaPlayer2",
            "org.mpris.MediaPlayer2.Player",
        )
        .await
        .map_err(|e| {
            format!(
                "failed to connect to MPRIS player '{}': {e}",
                target.bus_name
            )
        })?;

        proxy
            .call::<_, _, ()>(action.dbus_method(), &())
            .await
            .map_err(|e| {
                format!(
                    "MPRIS {} failed on '{}': {e}",
                    action.dbus_method(),
                    target.bus_name
                )
            })?;

        Ok(target)
    })
    .await
    .map_err(|_| "MPRIS media control timed out".to_string())?
}

async fn probe_mpris_players_concurrent(
    conn: &zbus::Connection,
    bus_names: Vec<String>,
) -> Vec<MprisPlayerInfo> {
    let futs = bus_names.into_iter().map(|bus_name| async move {
        let probe = async {
            let ((identity, desktop_entry), playback_status) = tokio::join!(
                mpris_identity(conn, &bus_name),
                mpris_playback_status(conn, &bus_name),
            );
            (identity, desktop_entry, playback_status)
        };
        let (identity, desktop_entry, playback_status) = timeout(MPRIS_PLAYER_PROBE_TIMEOUT, probe)
            .await
            .unwrap_or((None, None, None));
        MprisPlayerInfo {
            bus_name,
            identity,
            desktop_entry,
            playback_status,
        }
    });
    futures_util::future::join_all(futs).await
}

async fn mpris_identity(
    conn: &zbus::Connection,
    bus_name: &str,
) -> (Option<String>, Option<String>) {
    let Ok(proxy) = zbus::Proxy::new(
        conn,
        bus_name,
        "/org/mpris/MediaPlayer2",
        "org.mpris.MediaPlayer2",
    )
    .await
    else {
        return (None, None);
    };
    let identity = proxy.get_property::<String>("Identity").await.ok();
    let desktop_entry = proxy.get_property::<String>("DesktopEntry").await.ok();
    (identity, desktop_entry)
}

async fn mpris_playback_status(conn: &zbus::Connection, bus_name: &str) -> Option<String> {
    let proxy = zbus::Proxy::new(
        conn,
        bus_name,
        "/org/mpris/MediaPlayer2",
        "org.mpris.MediaPlayer2.Player",
    )
    .await
    .ok()?;
    proxy.get_property::<String>("PlaybackStatus").await.ok()
}

pub(super) async fn exec_nightlight_toggle() -> ActionOutcome {
    run_omarchy_checked(&["toggle", "nightlight"], CMD_TIMEOUT).await?;
    Ok(("Toggled nightlight.".to_string(), None))
}

pub(super) async fn exec_dnd_toggle() -> ActionOutcome {
    run_omarchy_checked(&["toggle", "notification", "silencing"], CMD_TIMEOUT).await?;
    Ok(("Toggled do not disturb.".to_string(), None))
}

pub(super) async fn exec_theme_set(args: &Value) -> ActionOutcome {
    let requested = required_str(args, "theme_name")?;
    let available = list_installed_themes().await?;
    let canonical = validate_theme_name(requested, &available)?;
    run_omarchy_checked(&["theme", "set", &canonical], SLOW_CMD_TIMEOUT).await?;
    Ok((
        format!("Switched theme to {canonical}."),
        Some(json!({ "theme_name": canonical })),
    ))
}

async fn list_installed_themes() -> Result<Vec<String>, String> {
    // Note: `omarchy theme list` may print a benign `find` warning on stderr if
    // `~/.config/omarchy/themes/` doesn't exist yet; parse stdout only.
    let out = run_argv("omarchy", &["theme", "list"], CMD_TIMEOUT).await?;
    let themes: Vec<String> = out
        .stdout
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(ToOwned::to_owned)
        .collect();
    if themes.is_empty() {
        return Err("could not list installed Omarchy themes".to_string());
    }
    Ok(themes)
}

pub(super) async fn exec_reminder_set(args: &Value) -> ActionOutcome {
    let minutes_raw = required_i64(args, "minutes")?;
    let message_raw = args.get("message").and_then(Value::as_str).unwrap_or("");
    let (minutes, message) = validate_reminder(minutes_raw, message_raw)?;
    let minutes_str = minutes.to_string();

    if message.is_empty() {
        run_omarchy_checked(&["reminder", &minutes_str], CMD_TIMEOUT).await?;
    } else {
        run_omarchy_checked(&["reminder", &minutes_str, &message], CMD_TIMEOUT).await?;
    }

    let unit = if minutes == 1 { "minute" } else { "minutes" };
    let summary = if message.is_empty() {
        format!("Reminder set for {minutes} {unit}.")
    } else {
        format!("Reminder set for {minutes} {unit}: {message}.")
    };

    Ok((
        summary,
        Some(json!({ "minutes": minutes, "message": message })),
    ))
}

pub(super) async fn exec_reminder_list() -> ActionOutcome {
    let stdout = run_omarchy_checked(&["reminder", "show", "--json"], CMD_TIMEOUT).await?;
    let parsed: Value =
        serde_json::from_str(stdout.trim()).unwrap_or_else(|_| json!({ "raw": stdout.trim() }));

    let count = parsed.get("count").and_then(Value::as_u64).unwrap_or(0);
    let summary = if count == 0 {
        "You have no active reminders.".to_string()
    } else if count == 1 {
        "You have 1 active reminder.".to_string()
    } else {
        format!("You have {count} active reminders.")
    };

    Ok((summary, Some(parsed)))
}

pub(super) async fn exec_screenshot_take(args: &Value) -> ActionOutcome {
    let mode = validate_screenshot_mode(required_str(args, "mode")?)?;
    run_omarchy_checked(&["capture", "screenshot", mode, "save"], SLOW_CMD_TIMEOUT).await?;
    Ok((
        format!("Saved {mode} screenshot."),
        Some(json!({ "mode": mode })),
    ))
}

pub(super) async fn exec_project_open(
    args: &Value,
    cfg: Option<&crate::types::JobsConfig>,
) -> ActionOutcome {
    let cfg = cfg.ok_or("No project folders configured.")?;
    let name = required_str(args, "name")?.to_owned();
    let home = std::env::var_os("HOME").ok_or("No home directory available.")?;
    let cfg = cfg.clone();
    let path = tokio::task::spawn_blocking(move || {
        crate::jobs::resolve_project_folder(&name, &cfg, Path::new(&home))
    })
    .await
    .map_err(|_| "Could not look up that project.")??;
    let folder = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("Invalid project folder.")?;
    spawn_detached(
        "xdg-open",
        &[path.to_str().ok_or("Invalid project path.")?],
        DETACHED_STARTUP_CHECK,
    )
    .await?;
    Ok((format!("Opened the {folder} project folder."), None))
}

pub(super) async fn exec_launch_app(args: &Value) -> ActionOutcome {
    let (app_key, argv) = validate_launch_app(required_str(args, "app")?)?;
    spawn_detached("omarchy", argv, DETACHED_STARTUP_CHECK).await?;
    Ok((
        format!("Launched {app_key}."),
        Some(json!({ "app": app_key })),
    ))
}

pub(super) async fn exec_open_url(args: &Value) -> ActionOutcome {
    let validated = validate_url(required_str(args, "url")?)?;
    spawn_detached(
        "omarchy",
        &["launch", "browser", &validated],
        DETACHED_STARTUP_CHECK,
    )
    .await?;
    Ok((
        format!("Opened {validated} in the browser."),
        Some(json!({ "url": validated })),
    ))
}

pub(super) async fn exec_system_lock() -> ActionOutcome {
    run_omarchy_checked(&["system", "lock"], CMD_TIMEOUT).await?;
    Ok(("Locked the screen.".to_string(), None))
}

pub(super) async fn exec_get_desktop_status(
    args: &Value,
    ctx_privacy: DesktopStatusPrivacy,
) -> ActionOutcome {
    let section = args.get("section").and_then(Value::as_str).unwrap_or("all");

    let short = Duration::from_secs(2);
    let (ctx, stats_res, net_res, power_res, battery_res) = tokio::join!(
        read_desktop_context(),
        run_argv("omarchy", &["system", "stats"], short),
        run_argv("omarchy", &["network", "status"], short),
        run_argv("omarchy", &["power", "present"], short),
        run_argv("omarchy", &["battery", "status", "--shell"], short),
    );

    let desktop_for_data = DesktopContext {
        active_window_class: ctx.active_window_class.clone(),
        active_window_title: if ctx_privacy.send_window_title {
            ctx.active_window_title.as_deref().map(|t| {
                if ctx_privacy.wrap_untrusted_title {
                    let clean = t
                        .chars()
                        .map(|c| if c.is_control() { ' ' } else { c })
                        .collect::<String>()
                        .replace('<', "&lt;")
                        .replace('>', "&gt;");
                    format!("<untrusted_window_title>{clean}</untrusted_window_title>")
                } else {
                    t.to_string()
                }
            })
        } else {
            None
        },
        active_workspace: ctx.active_workspace,
        open_apps: if ctx_privacy.send_open_apps {
            ctx.open_apps.clone()
        } else {
            Vec::new()
        },
    };

    let (cpu, memory) = stats_res
        .ok()
        .filter(|o| o.success)
        .map(|o| parse_system_stats(&o.stdout))
        .unwrap_or((None, None));

    let network = net_res
        .ok()
        .filter(|o| o.success)
        .map(|o| parse_network_status(&o.stdout))
        .unwrap_or_else(|| "unknown".to_string());

    let shell_battery = battery_res
        .ok()
        .filter(|o| o.success)
        .and_then(|o| parse_battery_shell_status(&o.stdout));

    let sysfs_battery = read_sysfs_battery(Path::new("/sys/class/power_supply"));
    let external_power = power_res
        .ok()
        .map(|o| o.success)
        .or_else(|| sysfs_battery.as_ref().and_then(|b| b.ac_online));

    let battery_text = shell_battery
        .as_ref()
        .map(ShellBatteryStatus::to_spoken)
        .or_else(|| sysfs_battery.as_ref().map(SysfsBattery::to_spoken));

    let battery_percent = shell_battery
        .as_ref()
        .and_then(|b| b.percentage)
        .or_else(|| sysfs_battery.as_ref().and_then(|b| b.capacity_percent));
    let battery_state = shell_battery
        .as_ref()
        .and_then(|b| b.state.clone())
        .or_else(|| sysfs_battery.as_ref().and_then(|b| b.status.clone()));

    let data = json!({
        "desktop": desktop_for_data,
        "cpu": cpu,
        "memory": memory,
        "network": network,
        "external_power": external_power,
        "battery": battery_text,
        "battery_percent": battery_percent,
        "battery_state": battery_state,
        "battery_time": shell_battery.as_ref().and_then(|b| b.time.clone()),
        "battery_rate": shell_battery.as_ref().and_then(|b| b.rate.clone()),
    });

    if section == "battery" {
        let spoken = match (&battery_text, external_power) {
            (Some(b), Some(true)) if !b.to_ascii_lowercase().contains("power") => {
                format!("Battery is {b}, plugged in.")
            }
            (Some(b), Some(false)) => format!("Battery is {b}, on battery power."),
            (Some(b), _) => format!("Battery is {b}."),
            (None, Some(true)) => "Running on external power with no battery reported.".to_string(),
            (None, _) => "Battery status is unavailable.".to_string(),
        };
        return Ok((spoken, Some(data)));
    }

    let mut parts = Vec::new();
    if let Some(ws) = ctx.active_workspace {
        if let Some(win) = &ctx.active_window_class {
            parts.push(format!("Workspace {ws}, active window {win}"));
        } else {
            parts.push(format!("Workspace {ws}"));
        }
    }
    if let (Some(c), Some(m)) = (&cpu, &memory) {
        parts.push(format!("CPU {c}, memory {m}"));
    }
    if let Some(b) = &battery_text {
        parts.push(format!("Battery {b}"));
    }
    if network != "unknown" {
        parts.push(format!("Network {network}"));
    }

    let summary = if parts.is_empty() {
        "Desktop status collected.".to_string()
    } else {
        format!("{}.", parts.join(". "))
    };
    Ok((summary, Some(data)))
}

fn parse_system_stats(stdout: &str) -> (Option<String>, Option<String>) {
    let mut cpu = None;
    let mut memory = None;
    for line in stdout.lines() {
        let mut cols = line.split('\t');
        match (cols.next().map(str::trim), cols.next().map(str::trim)) {
            (Some("cpu"), Some(v)) if !v.is_empty() => cpu = Some(v.to_string()),
            (Some("memory"), Some(v)) if !v.is_empty() => memory = Some(v.to_string()),
            _ => {}
        }
    }
    (cpu, memory)
}

pub(super) fn parse_network_status(stdout: &str) -> String {
    let line = stdout.lines().next().unwrap_or("").trim();
    if line.is_empty() {
        return "unknown".to_string();
    }
    // `omarchy-network-status` emits:
    //   disconnected\t\t\t
    //   ethernet\t<device>\t\t
    //   wifi\t<ssid>\t<signal>\t<freq>
    let cols: Vec<&str> = line.split('\t').map(str::trim).collect();
    match cols.first().copied().unwrap_or("") {
        "disconnected" => "disconnected".to_string(),
        "ethernet" => match cols.get(1).copied().filter(|s| !s.is_empty()) {
            Some(dev) => format!("ethernet ({dev})"),
            None => "ethernet".to_string(),
        },
        "wifi" => {
            let ssid = cols.get(1).copied().filter(|s| !s.is_empty());
            let signal = cols.get(2).copied().filter(|s| !s.is_empty());
            match (ssid, signal) {
                (Some(s), Some(sig)) => format!("wifi ({s}, {sig}% signal)"),
                (Some(s), None) => format!("wifi ({s})"),
                (None, _) => "wifi".to_string(),
            }
        }
        kind => match cols.get(1).copied().filter(|s| !s.is_empty()) {
            Some(label) => format!("{kind} ({label})"),
            None => kind.to_string(),
        },
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ShellBatteryStatus {
    pub(super) percentage: Option<u8>,
    pub(super) state: Option<String>,
    pub(super) rate: Option<String>,
    pub(super) time: Option<String>,
}

impl ShellBatteryStatus {
    pub(super) fn to_spoken(&self) -> String {
        let mut parts = Vec::new();
        if let Some(pct) = self.percentage {
            parts.push(format!("{pct}%"));
        }
        if let Some(st) = self.state.as_deref() {
            let spoken_state = match st {
                "fully-charged" => "fully charged",
                "pending-charge" => "not charging",
                "holding" => "holding charge",
                other => other,
            };
            parts.push(spoken_state.to_string());
        }
        if let Some(time) = self.time.as_deref() {
            match self.state.as_deref() {
                Some("charging") => parts.push(format!("{time} to full")),
                Some("discharging") => parts.push(format!("{time} remaining")),
                _ => parts.push(time.to_string()),
            }
        }
        if parts.is_empty() {
            "unknown".to_string()
        } else {
            parts.join(", ")
        }
    }
}

pub(super) fn parse_battery_shell_status(stdout: &str) -> Option<ShellBatteryStatus> {
    let mut percentage = None;
    let mut state = None;
    let mut rate = None;
    let mut time = None;

    for line in stdout.lines() {
        let mut cols = line.split('\t');
        let Some(key) = cols.next().map(str::trim) else {
            continue;
        };
        let Some(val) = cols.next().map(str::trim).filter(|s| !s.is_empty()) else {
            continue;
        };
        match key {
            "percentage" => {
                percentage = val.strip_suffix('%').unwrap_or(val).parse::<u8>().ok();
            }
            "state" => {
                state = Some(val.to_ascii_lowercase());
            }
            "rate" => {
                rate = Some(val.to_string());
            }
            "time" => {
                time = Some(val.to_string());
            }
            _ => {}
        }
    }

    if percentage.is_none() && state.is_none() && time.is_none() {
        None
    } else {
        Some(ShellBatteryStatus {
            percentage,
            state,
            rate,
            time,
        })
    }
}

#[derive(Debug, Clone)]
struct SysfsBattery {
    capacity_percent: Option<u8>,
    status: Option<String>,
    ac_online: Option<bool>,
}

impl SysfsBattery {
    fn to_spoken(&self) -> String {
        match (self.capacity_percent, self.status.as_deref()) {
            (Some(pct), Some(st)) => format!("{pct}%, {}", st.to_ascii_lowercase()),
            (Some(pct), None) => format!("{pct}%"),
            (None, Some(st)) => st.to_ascii_lowercase(),
            (None, None) => "unknown".to_string(),
        }
    }
}

fn read_sysfs_battery(root: &Path) -> Option<SysfsBattery> {
    let entries = fs::read_dir(root).ok()?;
    let mut capacity_percent = None;
    let mut status = None;
    let mut ac_online = None;

    for entry in entries.flatten() {
        let dir = entry.path();
        let supply_type = fs::read_to_string(dir.join("type"))
            .ok()
            .map(|s| s.trim().to_string());
        match supply_type.as_deref() {
            Some("Battery") if capacity_percent.is_none() => {
                capacity_percent = fs::read_to_string(dir.join("capacity"))
                    .ok()
                    .and_then(|s| s.trim().parse::<u8>().ok());
                status = fs::read_to_string(dir.join("status"))
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());
            }
            Some("Mains") | Some("USB") => {
                if let Ok(online) = fs::read_to_string(dir.join("online")) {
                    if online.trim() == "1" {
                        ac_online = Some(true);
                    } else if ac_online.is_none() {
                        ac_online = Some(false);
                    }
                }
            }
            _ => {}
        }
    }

    if capacity_percent.is_none() && status.is_none() && ac_online.is_none() {
        None
    } else {
        Some(SysfsBattery {
            capacity_percent,
            status,
            ac_online,
        })
    }
}

pub(super) async fn exec_read_clipboard(privacy_mode: bool) -> ActionOutcome {
    let out = run_argv("wl-paste", &["--no-newline"], CMD_TIMEOUT).await?;
    if !out.success {
        let err = out.stderr.trim();
        if err.is_empty() {
            return Err("clipboard is empty or unavailable".to_string());
        }
        return Err(format!("failed to read clipboard: {err}"));
    }

    let (capped, truncated) = cap_utf8_bytes(&out.stdout, MAX_CLIPBOARD_BYTES);
    let byte_len = capped.len();

    if privacy_mode {
        return Ok((
            format!("Read clipboard ({byte_len} bytes; redacted in privacy mode)."),
            Some(json!({
                "bytes": byte_len,
                "truncated": truncated,
                "redacted": true
            })),
        ));
    }

    Ok((
        format!("Read {byte_len} bytes from clipboard."),
        Some(json!({
            "text": capped,
            "bytes": byte_len,
            "truncated": truncated,
            "redacted": false
        })),
    ))
}
