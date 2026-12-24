//! The selected window can lose focus between the last read and dispatch.
//! Only send an explicit, absolute change. Verify it on the same surface.
use std::path::Path;
use std::time::Duration;

use serde::Deserialize;
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use super::{plan_fullscreen_ops, ActionOutcome, ActiveWindowFullscreenState};
use crate::context::{
    hyprland_request_on_path, hyprland_socket_path, parse_active_workspace_json, FocusTarget,
    DEFAULT_DISPATCH_TIMEOUT, FOCUS_CHANGED,
};
use crate::os_tools::{
    find_client_for_app, is_valid_window_address, parse_active_window_json, parse_hypr_clients_json,
};
use crate::tool_policy::{
    required_i64, required_str, resolve_focus_app_alias, validate_app_name,
    validate_fullscreen_action, validate_fullscreen_mode, validate_workspace,
};

// Unlike a listing for the UI, a missing field is never proof of a zero state.
#[derive(Deserialize, PartialEq, Eq)]
struct Workspace {
    id: i64,
}

#[derive(Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
struct Window {
    address: String,
    pid: i64,
    class: String,
    mapped: bool,
    hidden: bool,
    workspace: Workspace,
    fullscreen: i64,
    fullscreen_client: i64,
}

impl Window {
    async fn active(
        socket: &Path,
        focus: Option<&FocusTarget>,
        cancel: &CancellationToken,
    ) -> Result<Self, String> {
        let raw = inspect(socket, "j/activewindow", cancel).await?;
        if focus.is_some_and(|expected| !expected.matches(socket, &raw)) {
            return Err(FOCUS_CHANGED.into());
        }
        let window: Self = serde_json::from_str(&raw).map_err(|_| FOCUS_CHANGED)?;
        if !window.mapped
            || window.hidden
            || window.pid <= 0
            || !is_valid_window_address(&window.address)
            || window.address[2..].bytes().all(|c| c == b'0')
        {
            return Err(FOCUS_CHANGED.into());
        }
        Ok(window)
    }

    fn confirmed(&self, raw: &str, test: impl Fn(&Self) -> bool) -> bool {
        let Ok(clients) = serde_json::from_str::<Vec<Self>>(raw) else {
            return false;
        };
        let mut found = clients
            .iter()
            .filter(|w| w.address.eq_ignore_ascii_case(&self.address));
        found
            .next()
            .is_some_and(|w| w.mapped && w.pid == self.pid && w.class == self.class && test(w))
            && found.next().is_none()
    }
}

async fn inspect(
    socket: &Path,
    command: &str,
    cancel: &CancellationToken,
) -> Result<String, String> {
    tokio::select! {
        biased;
        _ = cancel.cancelled() => Err("Cancelled.".to_owned()),
        reply = hyprland_request_on_path(socket, command, DEFAULT_DISPATCH_TIMEOUT) =>
            reply.map_err(|_| "I couldn't check the desktop.".to_owned()),
    }
}

async fn send(socket: &Path, command: &str, cancel: &CancellationToken) -> Result<bool, String> {
    if cancel.is_cancelled() {
        return Err("Cancelled.".into());
    }
    // Only a known pre-dispatch rejection permits a legacy fallback.
    // A dropped reply or timeout still requires readback, never another write.
    let reply = hyprland_request_on_path(socket, command, DEFAULT_DISPATCH_TIMEOUT)
        .await
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    Ok(!reply.starts_with("invalid dispatcher") && !reply.starts_with("unknown dispatcher"))
}

async fn confirm(
    socket: &Path,
    query: &str,
    cancel: &CancellationToken,
    test: impl Fn(&str) -> bool,
    uncertain: &'static str,
) -> Result<(), String> {
    for delay in [0, 30, 85, 180] {
        if delay > 0 {
            tokio::select! {
                _ = cancel.cancelled() => break,
                _ = tokio::time::sleep(Duration::from_millis(delay)) => {}
            }
        }
        let Ok(raw) = inspect(socket, query, cancel).await else {
            break;
        };
        if test(&raw) {
            return Ok(());
        }
    }
    Err(uncertain.into())
}

pub(in crate::actions) async fn exec_workspace_switch(
    args: &Value,
    cancel: &CancellationToken,
) -> ActionOutcome {
    let ws = validate_workspace(required_i64(args, "workspace")?)?;
    let socket = hyprland_socket_path().ok_or("I couldn't connect to the desktop.")?;
    let current = inspect(&socket, "j/activeworkspace", cancel).await?;
    let at_target = |s: &str| parse_active_workspace_json(s) == Some(i64::from(ws));
    if at_target(&current) {
        return Ok((
            format!("Already on workspace {ws}."),
            Some(json!({"workspace":ws,"changed":false})),
        ));
    }
    let command = format!("dispatch hl.dsp.focus({{ workspace = {ws} }})");
    if !send(&socket, &command, cancel).await? {
        send(&socket, &format!("dispatch workspace {ws}"), cancel).await?;
    }
    confirm(
        &socket,
        "j/activeworkspace",
        cancel,
        at_target,
        "I couldn't confirm the workspace switch.",
    )
    .await?;
    Ok((
        format!("Switched to workspace {ws}."),
        Some(json!({"workspace":ws,"changed":true})),
    ))
}

pub(in crate::actions) async fn exec_window_move_workspace(
    args: &Value,
    focus: Option<&FocusTarget>,
    cancel: &CancellationToken,
) -> ActionOutcome {
    let ws = validate_workspace(required_i64(args, "workspace")?)?;
    let socket = hyprland_socket_path().ok_or("I couldn't connect to the desktop.")?;
    let window = Window::active(&socket, focus, cancel).await?;
    if window.workspace.id == i64::from(ws) {
        return Ok((
            format!("Window is already on workspace {ws}."),
            Some(json!({"workspace":ws,"changed":false})),
        ));
    }
    let target = format!("address:{}", window.address);
    let command = format!(
        r#"dispatch hl.dsp.window.move({{ window = "{target}", workspace = "{ws}", follow = true }})"#
    );
    if !send(&socket, &command, cancel).await? {
        if Window::active(&socket, focus, cancel).await? != window {
            return Err(FOCUS_CHANGED.into());
        }
        send(
            &socket,
            &format!("dispatch movetoworkspace {ws},{target}"),
            cancel,
        )
        .await?;
    }
    confirm(
        &socket,
        "j/clients",
        cancel,
        |s| window.confirmed(s, |w| w.workspace.id == i64::from(ws)),
        "I couldn't confirm the window moved.",
    )
    .await?;
    Ok((
        format!("Moved window to workspace {ws}."),
        Some(json!({"workspace":ws,"changed":true})),
    ))
}

pub(in crate::actions) async fn exec_window_toggle_fullscreen(
    args: &Value,
    focus: Option<&FocusTarget>,
    cancel: &CancellationToken,
) -> ActionOutcome {
    let mode = validate_fullscreen_mode(args.get("mode").and_then(Value::as_str))?;
    let action = validate_fullscreen_action(args.get("action").and_then(Value::as_str))?;
    let socket = hyprland_socket_path().ok_or("I couldn't connect to the desktop.")?;
    let window = Window::active(&socket, focus, cancel).await?;
    let state = ActiveWindowFullscreenState {
        fullscreen: window.fullscreen,
        fullscreen_client: window.fullscreen_client,
    };
    let (set, set_summary) = plan_fullscreen_ops(mode, "set", Some(state));
    let clear = action == "unset" || (action == "toggle" && set.is_empty());
    let (ops, summary) = if clear {
        plan_fullscreen_ops(mode, "unset", Some(state))
    } else {
        (set, set_summary)
    };
    let changed = !ops.is_empty();
    if changed {
        // Replace the old multi-step toggle sequence with a single addressed
        // state change. A blind legacy toggle can affect the wrong window.
        let (internal, client) = match (clear, mode) {
            (true, _) => (0, 0),
            (_, "maximized") => (1, 1),
            (_, "tiled") => (0, 2),
            _ => (2, 2),
        };
        let command = format!(
            r#"dispatch hl.dsp.window.fullscreen_state({{ window = "address:{}", internal = {internal}, client = {client}, action = "set" }})"#,
            window.address
        );
        if !send(&socket, &command, cancel).await? {
            return Err("This desktop doesn't support targeted fullscreen changes.".into());
        }
        confirm(
            &socket,
            "j/clients",
            cancel,
            |s| {
                window.confirmed(s, |w| {
                    w.fullscreen == internal && w.fullscreen_client == client
                })
            },
            "I couldn't confirm the window's display mode.",
        )
        .await?;
    }
    Ok((
        summary.into(),
        Some(json!({"mode": mode, "action":action, "changed":changed})),
    ))
}

pub(in crate::actions) async fn exec_window_focus_app(
    args: &Value,
    cancel: &CancellationToken,
) -> ActionOutcome {
    let requested = validate_app_name(required_str(args, "app_name")?)?;
    let (_, label) = resolve_focus_app_alias(&requested, &[]);
    let socket = hyprland_socket_path().ok_or("I couldn't connect to the desktop.")?;
    let inspect_clients = || inspect(&socket, "j/clients", cancel);
    let clients = parse_hypr_clients_json(&inspect_clients().await?)
        .map_err(|_| "I couldn't check the open apps.")?;
    let target = find_client_for_app(&clients, &requested, None)
        .filter(|w| {
            w.pid > 0
                && !w.hidden
                && w.workspace.id > 0
                && w.address[2..].bytes().any(|b| b != b'0')
        })
        .ok_or_else(|| format!("I couldn't find an open {label} window."))?;
    let same = |w: &crate::os_tools::HyprClientInfo| {
        w.mapped
            && !w.hidden
            && w.pid == target.pid
            && w.address.eq_ignore_ascii_case(&target.address)
            && w.class == target.class
            && w.initial_class == target.initial_class
    };
    let focused = |raw: &str| parse_active_window_json(raw).is_ok_and(|w| same(&w));
    let changed = !focused(&inspect(&socket, "j/activewindow", cancel).await?);
    let summary = if changed {
        let address = format!("address:{}", target.address);
        let command = format!(r#"dispatch hl.dsp.focus({{ window = "{address}" }})"#);
        if !send(&socket, &command, cancel).await? {
            let again =
                parse_hypr_clients_json(&inspect_clients().await?).map_err(|_| FOCUS_CHANGED)?;
            if !find_client_for_app(&again, &requested, None).is_some_and(same) {
                return Err(FOCUS_CHANGED.into());
            }
            send(&socket, &format!("dispatch focuswindow {address}"), cancel).await?;
        }
        confirm(
            &socket,
            "j/activewindow",
            cancel,
            focused,
            "I couldn't confirm the app came to the front.",
        )
        .await?;
        format!("Focused {label}.")
    } else {
        format!("{label} is already focused.")
    };
    Ok((
        summary,
        Some(json!({"app_name":requested, "changed":changed})),
    ))
}
