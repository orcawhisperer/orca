//! Desktop, window, workspace, volume, brightness, MPRIS media, clipboard, app, and URL executors.

use std::fs;
use std::path::Path;
use std::time::Duration;

use serde_json::{json, Value};
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;

use crate::context::{
    hyprland_request_on_path, hyprland_socket_path, read_desktop_context, FocusTarget,
    DEFAULT_DISPATCH_TIMEOUT, FOCUS_CHANGED,
};
use crate::os_tools::{is_valid_window_address, parse_active_window_json, parse_hypr_clients_json};
use crate::router_t0::is_native_video_player;
use crate::tool_policy::{
    cap_utf8_bytes, required_str, validate_brightness_value, validate_launch_app,
    validate_media_action, validate_media_player, validate_screenshot_mode, validate_theme_name,
    validate_url, MediaAction, MAX_CLIPBOARD_BYTES,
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

/// Limit simultaneous MPRIS discovery. A partial roster is not sufficient
/// to choose an active player.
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
    if program == "pactl" {
        cmd.env("LC_ALL", "C");
    }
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

mod windows;
pub(super) use windows::{
    exec_window_focus_app, exec_window_move_workspace, exec_window_toggle_fullscreen,
    exec_workspace_switch,
};

pub(super) async fn exec_window_close_active(
    focus: Option<&FocusTarget>,
    cancel: &CancellationToken,
) -> ActionOutcome {
    WindowCommand::Close.execute(focus, cancel).await
}

pub(super) async fn exec_close_video_player(
    focus: Option<&FocusTarget>,
    cancel: &CancellationToken,
) -> ActionOutcome {
    WindowCommand::CloseVideo.execute(focus, cancel).await
}

pub(super) async fn exec_window_press_escape(
    focus: Option<&FocusTarget>,
    cancel: &CancellationToken,
) -> ActionOutcome {
    WindowCommand::Escape.execute(focus, cancel).await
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
    async fn execute(
        self,
        focus: Option<&FocusTarget>,
        cancel: &CancellationToken,
    ) -> ActionOutcome {
        let socket = hyprland_socket_path().ok_or("I couldn't connect to the desktop.")?;
        self.execute_on(&socket, focus, cancel).await
    }

    pub(super) async fn execute_on(
        self,
        socket: &Path,
        focus: Option<&FocusTarget>,
        cancel: &CancellationToken,
    ) -> ActionOutcome {
        let raw = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err("Cancelled.".into()),
            reply = hyprland_request_on_path(socket, "j/activewindow", DEFAULT_DISPATCH_TIMEOUT) =>
                reply.map_err(|_| "I couldn't check the focused window.")?,
        };
        if focus.is_some_and(|expected| !expected.matches(socket, &raw)) {
            return Err(FOCUS_CHANGED.into());
        }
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
            if command == &legacy {
                if let Some(focus) = focus {
                    if !focus.current().await || cancel.is_cancelled() {
                        return Err(FOCUS_CHANGED.into());
                    }
                }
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
                _ = cancel.cancelled() => break,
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

mod session;
pub(super) use session::{exec_system_lock, exec_workspace_layout_toggle};

mod audio;
pub use audio::current_output_sink;
pub(super) use audio::{exec_mute, exec_volume_adjust};

mod display;
pub(super) use display::exec_brightness_adjust;

mod media;
pub(super) use media::exec_media_control;
pub use media::{select_mpris_player, MprisPlayerInfo};

mod settings;
pub(super) use settings::{exec_dnd_toggle, exec_nightlight_toggle};

pub(super) async fn exec_theme_set(args: &Value, cancel: &CancellationToken) -> ActionOutcome {
    let requested = required_str(args, "theme_name")?;
    let available = list_installed_themes().await?;
    let canonical = validate_theme_name(requested, &available)?;
    if cancel.is_cancelled() {
        return Err("Theme change cancelled.".into());
    }
    // Reapplying a theme also refreshes generated configuration. A failed
    // refresh can leave the selection in place, so require both signals.
    let applied = run_omarchy_checked(&["theme", "set", &canonical], SLOW_CMD_TIMEOUT)
        .await
        .is_ok();
    let current = run_omarchy_checked(&["theme", "current"], CMD_TIMEOUT).await;
    if !applied
        || !current.is_ok_and(|s| {
            s.trim().eq_ignore_ascii_case(&canonical) && !s.trim().eq_ignore_ascii_case("unknown")
        })
    {
        return Err("I couldn’t confirm the theme change. Check Appearance.".into());
    }
    Ok((
        format!("Omarchy selected {canonical}."),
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
    if !out.success || themes.is_empty() {
        return Err("could not list installed Omarchy themes".to_string());
    }
    Ok(themes)
}

pub(super) async fn exec_screenshot_take(args: &Value) -> ActionOutcome {
    let mode = validate_screenshot_mode(required_str(args, "mode")?)?;
    // Omasnap can close an existing overlay or a cancelled selection with
    // exit status zero and no file. Only a request is confirmed here.
    run_omarchy_checked(&["capture", "screenshot", mode, "save"], SLOW_CMD_TIMEOUT)
        .await
        .map_err(|_| "I couldn’t confirm the screenshot. Check your screenshots folder.")?;
    Ok((
        "I requested a screenshot. Check the capture notification to confirm it was saved.".into(),
        Some(json!({ "mode": mode, "save_requested": true, "save_verified": false })),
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
    Ok((
        format!("Asked the file manager to open the {folder} project folder."),
        Some(json!({"launch_requested":true})),
    ))
}

pub(super) async fn exec_launch_app(args: &Value) -> ActionOutcome {
    let (app_key, argv) = validate_launch_app(required_str(args, "app")?)?;
    spawn_detached("omarchy", argv, DETACHED_STARTUP_CHECK).await?;
    Ok((
        format!("Requested launch of {app_key}."),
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
        format!("Asked the browser to open {validated}."),
        Some(json!({ "url": validated })),
    ))
}

async fn power_status(short: Duration) -> (String, Value) {
    let (power_res, battery_res) = tokio::join!(
        run_argv("omarchy", &["power", "present"], short),
        run_argv("omarchy", &["battery", "status", "--shell"], short),
    );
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
        "external_power": external_power,
        "battery": battery_text,
        "battery_percent": battery_percent,
        "battery_state": battery_state,
        "battery_time": shell_battery.as_ref().and_then(|b| b.time.clone()),
        "battery_rate": shell_battery.as_ref().and_then(|b| b.rate.clone()),
    });

    let spoken = match (&battery_text, external_power) {
        (Some(b), Some(true)) if !b.to_ascii_lowercase().contains("power") => {
            format!("Battery is {b}, plugged in.")
        }
        (Some(b), Some(false)) => format!("Battery is {b}, on battery power."),
        (Some(b), _) => format!("Battery is {b}."),
        (None, Some(true)) => "Running on external power with no battery reported.".to_string(),
        (None, _) => "Battery status is unavailable.".to_string(),
    };
    (spoken, data)
}

async fn network_status(short: Duration, for_model: bool) -> String {
    let Some(raw) = run_argv("omarchy", &["network", "status"], short)
        .await
        .ok()
        .filter(|o| o.success)
    else {
        return "unknown".into();
    };
    // The label is both a location hint and attacker-controlled text.
    // A model only needs to know how the computer is connected.
    if for_model {
        return raw
            .stdout
            .split_whitespace()
            .next()
            .filter(|value| matches!(*value, "wifi" | "ethernet" | "disconnected"))
            .unwrap_or("unknown")
            .into();
    }
    parse_network_status(&raw.stdout)
}

async fn desktop_info(ctx_privacy: DesktopStatusPrivacy) -> DesktopContext {
    let ctx = read_desktop_context().await;
    DesktopContext {
        active_window_class: ctx
            .active_window_class
            .clone()
            .filter(|_| ctx_privacy.send_open_apps),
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
        active_workspace: ctx.active_workspace.filter(|_| ctx_privacy.send_open_apps),
        open_apps: if ctx_privacy.send_open_apps {
            ctx.open_apps.clone()
        } else {
            Vec::new()
        },
    }
}

pub(super) async fn exec_get_desktop_status(
    args: &Value,
    ctx_privacy: DesktopStatusPrivacy,
) -> ActionOutcome {
    let section = args["section"].as_str().unwrap_or("all").trim();
    let short = Duration::from_secs(2);
    let for_model = ctx_privacy.wrap_untrusted_title;
    match section {
        "battery" => {
            let (spoken, data) = power_status(short).await;
            return Ok((spoken, Some(data)));
        }
        "network" => {
            let network = network_status(short, for_model).await;
            return Ok((
                format!("Network: {network}."),
                Some(json!({"network":network})),
            ));
        }
        "workspace" => {
            let workspace = read_desktop_context()
                .await
                .active_workspace
                .ok_or_else(|| "The current workspace is unavailable.".to_owned())?;
            return Ok((
                format!("Workspace {workspace}."),
                Some(json!({"desktop":{"active_workspace":workspace}})),
            ));
        }
        "apps" => {
            if !ctx_privacy.send_open_apps && !ctx_privacy.send_window_title {
                return Err("Window and app sharing is off.".into());
            }
            let desktop = desktop_info(ctx_privacy).await;
            let summary = match desktop.open_apps.len() {
                0 => "No open applications reported.".into(),
                count => format!("{count} open applications."),
            };
            return Ok((summary, Some(json!({"desktop":desktop}))));
        }
        _ => {}
    }
    let (desktop_for_data, stats_res, network, (_, mut data)) = tokio::join!(
        desktop_info(ctx_privacy),
        run_argv("omarchy", &["system", "stats"], short),
        network_status(short, for_model),
        power_status(short),
    );
    let (cpu, memory) = stats_res
        .ok()
        .filter(|o| o.success)
        .map(|o| parse_system_stats(&o.stdout))
        .unwrap_or((None, None));

    data["desktop"] = json!(desktop_for_data);
    data["cpu"] = json!(cpu);
    data["memory"] = json!(memory);
    data["network"] = json!(network);
    let mut parts = Vec::new();
    if let Some(ws) = desktop_for_data.active_workspace {
        if let Some(win) = &desktop_for_data.active_window_class {
            parts.push(format!("Workspace {ws}, active window {win}"));
        } else {
            parts.push(format!("Workspace {ws}"));
        }
    }
    if let (Some(c), Some(m)) = (&cpu, &memory) {
        parts.push(format!("CPU {c}, memory {m}"));
    }
    if let Some(b) = data["battery"].as_str() {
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
