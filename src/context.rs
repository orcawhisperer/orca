mod focus;
pub use focus::{FocusTarget, BROWSER_CHANGED, FOCUS_CHANGED};

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;
use tokio::time::timeout;
use tracing::debug;

use crate::types::DesktopContext;

/// Default total timeout budget for reading Hyprland desktop context (<100ms).
pub const DEFAULT_CONTEXT_TIMEOUT: Duration = Duration::from_millis(90);

/// Default timeout for a single Hyprland dispatch action.
pub const DEFAULT_DISPATCH_TIMEOUT: Duration = Duration::from_millis(500);

/// Hard cap on bytes read from Hyprland's IPC socket per response (1 MiB).
const MAX_HYPR_RESPONSE_BYTES: usize = 1024 * 1024;

#[derive(Debug, Deserialize)]
struct HyprWorkspaceRef {
    id: i64,
}

#[derive(Debug, Deserialize)]
struct HyprActiveWindow {
    #[serde(default)]
    class: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    workspace: Option<HyprWorkspaceRef>,
}

#[derive(Debug, Deserialize)]
struct HyprActiveWorkspace {
    id: i64,
}

#[derive(Debug, Deserialize)]
struct HyprClient {
    #[serde(default)]
    class: String,
}

/// Resolves Hyprland's primary Unix domain socket path:
/// `$XDG_RUNTIME_DIR/hypr/$HYPRLAND_INSTANCE_SIGNATURE/.socket.sock`
/// (falling back to `/run/user/<uid>/hypr/...` when `XDG_RUNTIME_DIR` is unset).
pub fn hyprland_socket_path() -> Option<PathBuf> {
    let sig = std::env::var("HYPRLAND_INSTANCE_SIGNATURE").ok()?;
    if sig.trim().is_empty() || sig.contains('/') || sig.contains("..") {
        return None;
    }

    let runtime_dir = std::env::var("XDG_RUNTIME_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(fallback_runtime_dir)?;

    Some(runtime_dir.join("hypr").join(sig).join(".socket.sock"))
}

fn fallback_runtime_dir() -> Option<PathBuf> {
    let uid = current_uid()?;
    Some(PathBuf::from(format!("/run/user/{uid}")))
}

fn current_uid() -> Option<u32> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Uid:") {
            let first = rest.split_whitespace().next()?;
            return first.parse::<u32>().ok();
        }
    }
    None
}

/// Sends a single raw command to a specific Hyprland Unix socket path with a strict timeout.
pub async fn hyprland_request_on_path(
    socket_path: &Path,
    command: &str,
    req_timeout: Duration,
) -> Result<String, String> {
    if command.is_empty()
        || command.contains('\0')
        || command.contains('\n')
        || command.contains('\r')
    {
        return Err("invalid Hyprland IPC command".to_string());
    }

    timeout(req_timeout, async {
        let mut stream = UnixStream::connect(socket_path)
            .await
            .map_err(|e| format!("failed to connect to Hyprland socket: {e}"))?;

        stream
            .write_all(command.as_bytes())
            .await
            .map_err(|e| format!("failed to write to Hyprland socket: {e}"))?;

        // Signal end-of-request on the write half while keeping the read half open.
        let _ = stream.shutdown().await;

        let mut buf = Vec::with_capacity(4096);
        let mut limited = stream.take(MAX_HYPR_RESPONSE_BYTES as u64);
        limited
            .read_to_end(&mut buf)
            .await
            .map_err(|e| format!("failed to read from Hyprland socket: {e}"))?;

        String::from_utf8(buf).map_err(|e| format!("non-UTF-8 Hyprland response: {e}"))
    })
    .await
    .map_err(|_| {
        format!(
            "Hyprland socket request timed out after {}ms",
            req_timeout.as_millis()
        )
    })?
}

/// Sends a raw command to the active Hyprland Unix socket (`$XDG_RUNTIME_DIR/hypr/$SIG/.socket.sock`).
pub async fn hyprland_request(command: &str, req_timeout: Duration) -> Result<String, String> {
    let path = hyprland_socket_path()
        .ok_or_else(|| "HYPRLAND_INSTANCE_SIGNATURE is not set".to_string())?;
    hyprland_request_on_path(&path, command, req_timeout).await
}

/// Translates validated Hyprland dispatchers to Hyprland 0.56+ Lua IPC syntax
/// (`dispatch hl.dsp.<...>`), used on Omarchy 4.5+ Lua-configured Hyprland.
/// Legacy Hyprlang (`dispatch <dispatcher> [arg]`) is tried as fallback if Lua syntax is rejected.
pub fn hyprland_lua_dispatch_expr(dispatcher: &str, arg: Option<&str>) -> Option<String> {
    match (dispatcher, arg) {
        ("submap", Some(name)) if is_valid_submap_name(name) => {
            Some(format!("hl.dsp.submap(\"{name}\")"))
        }
        ("workspace", Some(ws)) if ws.parse::<i64>().is_ok() => {
            Some(format!("hl.dsp.focus({{ workspace = {ws} }})"))
        }
        ("movetoworkspace", Some(ws)) if ws.parse::<i64>().is_ok() => {
            Some(format!("hl.dsp.window.move({{ workspace = {ws} }})"))
        }
        ("killactive", None) => Some("hl.dsp.window.close()".to_string()),
        _ => None,
    }
}

/// Executes a Hyprland dispatcher (e.g. `submap`, `workspace`, `movetoworkspace`, `killactive`)
/// directly over Hyprland's Unix socket, falling back to `hyprctl dispatch` with explicit argv.
/// Supports both Hyprland 0.56+ Lua IPC (`dispatch hl.dsp.<...>`) and legacy Hyprlang syntax.
pub async fn hyprland_dispatch(dispatcher: &str, arg: Option<&str>) -> Result<String, String> {
    if dispatcher.is_empty()
        || !dispatcher
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return Err(format!("invalid Hyprland dispatcher: '{dispatcher}'"));
    }

    if let Some(a) = arg {
        if a.is_empty() || a.chars().any(|c| c.is_control()) {
            return Err("invalid Hyprland dispatch argument".to_string());
        }
    }

    let lua_expr = hyprland_lua_dispatch_expr(dispatcher, arg);
    let legacy_socket_cmd = match arg {
        Some(a) => format!("dispatch {dispatcher} {a}"),
        None => format!("dispatch {dispatcher}"),
    };

    // 1. Try direct Hyprland Unix socket (Lua syntax first on Hyprland 0.56+, then legacy).
    if let Some(ref expr) = lua_expr {
        let lua_socket_cmd = format!("dispatch {expr}");
        if let Ok(resp) = hyprland_request(&lua_socket_cmd, DEFAULT_DISPATCH_TIMEOUT).await {
            if let Ok(ok) = interpret_dispatch_response(&resp) {
                return Ok(ok);
            }
        }
    }

    if let Ok(resp) = hyprland_request(&legacy_socket_cmd, DEFAULT_DISPATCH_TIMEOUT).await {
        return interpret_dispatch_response(&resp);
    }

    // 2. Fallback to `hyprctl` with explicit argv (zero shell interpolation).
    if let Some(ref expr) = lua_expr {
        if let Ok(ok) = run_hyprctl_dispatch_argv(&[expr.as_str()]).await {
            return Ok(ok);
        }
    }

    match arg {
        Some(a) => run_hyprctl_dispatch_argv(&[dispatcher, a]).await,
        None => run_hyprctl_dispatch_argv(&[dispatcher]).await,
    }
}

async fn run_hyprctl_dispatch_argv(args: &[&str]) -> Result<String, String> {
    let mut cmd = crate::proc::tokio_command("hyprctl");
    cmd.arg("--").arg("dispatch").args(args).kill_on_drop(true);

    let output = timeout(DEFAULT_DISPATCH_TIMEOUT, cmd.output())
        .await
        .map_err(|_| "hyprctl dispatch timed out".to_string())?
        .map_err(|e| format!("failed to run hyprctl: {e}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();

    if !output.status.success() {
        let msg = if !stderr.is_empty() {
            stderr
        } else if !stdout.is_empty() {
            stdout
        } else {
            format!("hyprctl exited with status {}", output.status)
        };
        return Err(msg);
    }

    interpret_dispatch_response(&stdout)
}

fn interpret_dispatch_response(resp: &str) -> Result<String, String> {
    let trimmed = resp.trim();
    if trimmed.eq_ignore_ascii_case("ok") || trimmed.is_empty() {
        Ok("ok".to_string())
    } else {
        Err(format!("Hyprland dispatch error: {trimmed}"))
    }
}

/// Validates a Hyprland submap identifier (ASCII alphanumeric, `_`, `-`).
pub fn is_valid_submap_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

/// Never replace another app's submap, even on shutdown or when the
/// dispatcher falls back to legacy syntax. Use the same socket for both
/// requests. The non-JSON submap reply is stable across Hyprland versions.
pub async fn hyprland_escape_submap(name: &str, enter: bool) -> Result<(), String> {
    let path = hyprland_socket_path().ok_or_else(|| "No Hyprland socket".to_owned())?;
    update_escape_submap(&path, name, enter).await
}

async fn update_escape_submap(path: &Path, name: &str, enter: bool) -> Result<(), String> {
    if !is_valid_submap_name(name) || matches!(name, "default" | "reset") {
        return Err("Invalid escape submap name".into());
    }
    let expected = if enter { "default" } else { name };
    let target = if enter { name } else { "reset" };
    let lua = hyprland_lua_dispatch_expr("submap", Some(target))
        .ok_or_else(|| "Invalid escape submap".to_owned())?;
    let mut error = "Submap unavailable".to_string();
    for command in [
        format!("dispatch {lua}"),
        format!("dispatch submap {target}"),
    ] {
        let current = hyprland_request_on_path(path, "submap", Duration::from_millis(110)).await?;
        if current.trim() != expected {
            return Ok(());
        }
        match hyprland_request_on_path(path, &command, Duration::from_millis(145))
            .await
            .and_then(|resp| interpret_dispatch_response(&resp))
        {
            Ok(_) => return Ok(()),
            Err(e) => error = e,
        }
    }
    Err(error)
}

/// Switches Hyprland into a named submap (e.g. `"orca_active"`).
pub async fn hyprland_set_submap(name: &str) -> Result<String, String> {
    let trimmed = name.trim();
    if !is_valid_submap_name(trimmed) {
        return Err(format!("invalid Hyprland submap name: '{name}'"));
    }
    hyprland_dispatch("submap", Some(trimmed)).await
}

/// Resets Hyprland back to the global (`default`) submap.
pub async fn hyprland_reset_submap() -> Result<String, String> {
    hyprland_dispatch("submap", Some("reset")).await
}

/// Reads the current Hyprland desktop snapshot (`active_window_class`, `active_window_title`,
/// `active_workspace`, `open_apps`) with a fast `<100ms` timeout and graceful empty fallback.
pub async fn read_desktop_context() -> DesktopContext {
    read_desktop_context_with_timeout(DEFAULT_CONTEXT_TIMEOUT).await
}

/// Reads the desktop snapshot with a caller-specified total timeout budget.
pub async fn read_desktop_context_with_timeout(total_timeout: Duration) -> DesktopContext {
    match hyprland_socket_path() {
        Some(path) if path.exists() => {
            let ctx = read_desktop_context_from_socket(&path, total_timeout).await;
            if !is_empty_context(&ctx) {
                return ctx;
            }
            debug!("Hyprland socket returned empty context; falling back to hyprctl");
        }
        Some(path) => {
            debug!(
                socket = %path.display(),
                "Hyprland socket not reachable; trying hyprctl fallback"
            );
        }
        None => {
            debug!("HYPRLAND_INSTANCE_SIGNATURE unset; returning empty desktop context");
            return DesktopContext::default();
        }
    }

    read_desktop_context_via_hyprctl(total_timeout).await
}

/// Reads the desktop snapshot directly from a given Hyprland Unix socket path (used in production and tests).
pub async fn read_desktop_context_from_socket(
    socket_path: &Path,
    total_timeout: Duration,
) -> DesktopContext {
    let fut = async {
        let (win_res, ws_res, clients_res) = tokio::join!(
            hyprland_request_on_path(socket_path, "j/activewindow", total_timeout),
            hyprland_request_on_path(socket_path, "j/activeworkspace", total_timeout),
            hyprland_request_on_path(socket_path, "j/clients", total_timeout),
        );

        assemble_context(
            win_res.ok().as_deref(),
            ws_res.ok().as_deref(),
            clients_res.ok().as_deref(),
        )
    };

    timeout(total_timeout, fut).await.unwrap_or_default()
}

async fn read_desktop_context_via_hyprctl(total_timeout: Duration) -> DesktopContext {
    let fut = async {
        let (win_res, ws_res, clients_res) = tokio::join!(
            run_hyprctl_json("activewindow", total_timeout),
            run_hyprctl_json("activeworkspace", total_timeout),
            run_hyprctl_json("clients", total_timeout),
        );

        assemble_context(
            win_res.as_deref(),
            ws_res.as_deref(),
            clients_res.as_deref(),
        )
    };

    timeout(total_timeout, fut).await.unwrap_or_default()
}

async fn run_hyprctl_json(subcmd: &str, cmd_timeout: Duration) -> Option<String> {
    let mut cmd = crate::proc::tokio_command("hyprctl");
    cmd.args(["-j", subcmd]).kill_on_drop(true);

    let output = timeout(cmd_timeout, cmd.output()).await.ok()?.ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout).ok()
}

fn is_empty_context(ctx: &DesktopContext) -> bool {
    ctx.active_window_class.is_none()
        && ctx.active_window_title.is_none()
        && ctx.active_workspace.is_none()
        && ctx.open_apps.is_empty()
}

fn assemble_context(
    active_window_json: Option<&str>,
    active_workspace_json: Option<&str>,
    clients_json: Option<&str>,
) -> DesktopContext {
    let (active_window_class, active_window_title, win_workspace_id) = active_window_json
        .map(parse_active_window_json)
        .unwrap_or((None, None, None));

    let active_workspace = active_workspace_json
        .and_then(parse_active_workspace_json)
        .or(win_workspace_id);

    let open_apps = clients_json
        .map(parse_clients_open_apps_json)
        .unwrap_or_default();

    DesktopContext {
        active_window_class,
        active_window_title,
        active_workspace,
        open_apps,
    }
}

/// Parses `j/activewindow` JSON into `(class, title, workspace_id)`.
pub fn parse_active_window_json(raw: &str) -> (Option<String>, Option<String>, Option<i64>) {
    let Ok(win) = serde_json::from_str::<HyprActiveWindow>(raw) else {
        return (None, None, None);
    };

    let class = non_empty_trimmed(&win.class);
    let title = non_empty_trimmed(&win.title);
    let workspace_id = win.workspace.map(|w| w.id);
    (class, title, workspace_id)
}

/// Parses `j/activeworkspace` JSON into the active workspace ID.
pub fn parse_active_workspace_json(raw: &str) -> Option<i64> {
    serde_json::from_str::<HyprActiveWorkspace>(raw)
        .ok()
        .map(|ws| ws.id)
}

/// Parses `j/clients` JSON into a deduplicated, deterministically sorted list of open app classes.
pub fn parse_clients_open_apps_json(raw: &str) -> Vec<String> {
    let Ok(clients) = serde_json::from_str::<Vec<HyprClient>>(raw) else {
        return Vec::new();
    };

    let mut classes = BTreeSet::new();
    for client in clients {
        if let Some(class) = non_empty_trimmed(&client.class) {
            classes.insert(class);
        }
    }
    classes.into_iter().collect()
}

fn non_empty_trimmed(s: &str) -> Option<String> {
    let t = s.trim();
    if t.is_empty() {
        None
    } else {
        Some(t.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::UnixListener;

    #[test]
    fn parses_active_window_and_empty_object() {
        let json = r#"{
            "address": "0x55a1",
            "class": "Alacritty",
            "title": "orca — nvim",
            "workspace": { "id": 2, "name": "2" }
        }"#;
        let (class, title, ws) = parse_active_window_json(json);
        assert_eq!(class.as_deref(), Some("Alacritty"));
        assert_eq!(title.as_deref(), Some("orca — nvim"));
        assert_eq!(ws, Some(2));

        // Hyprland returns `{}` when no window is focused.
        assert_eq!(parse_active_window_json("{}"), (None, None, None));
        assert_eq!(parse_active_window_json("not json"), (None, None, None));
    }

    #[test]
    fn parses_active_workspace_and_clients() {
        assert_eq!(
            parse_active_workspace_json(r#"{"id": 4, "name": "4", "monitor": "eDP-1"}"#),
            Some(4)
        );
        assert_eq!(parse_active_workspace_json("{}"), None);

        let clients = r#"[
            {"class": "chromium", "title": "Docs"},
            {"class": "Alacritty", "title": "Shell"},
            {"class": "chromium", "title": "Second Tab"},
            {"class": "", "title": "Blank"}
        ]"#;
        assert_eq!(
            parse_clients_open_apps_json(clients),
            vec!["Alacritty".to_string(), "chromium".to_string()]
        );
    }

    #[tokio::test]
    async fn escape_submap_preserves_user_key_modes_and_rechecks_on_fallback() {
        let path = std::env::temp_dir().join(format!("orca-submap-{}.sock", uuid::Uuid::new_v4()));
        let listener = UnixListener::bind(&path).unwrap();
        let cases = [
            ("submap", "resize\n"),  // don't enter
            ("submap", "resize\n"),  // don't reset
            ("submap", "default\n"), // idle cancel
            ("submap", "default\n"),
            (r#"dispatch hl.dsp.submap("orca_active")"#, "ok"),
            ("submap", "orca_active\n"),
            (r#"dispatch hl.dsp.submap("reset")"#, "unknown"),
            ("submap", "user_map\n"), // changed before retry
            ("submap", "orca_active\n"),
            (r#"dispatch hl.dsp.submap("reset")"#, "unknown"),
            ("submap", "orca_active\n"),
            ("dispatch submap reset", "ok"),
        ];
        let server = tokio::spawn(async move {
            for (expected, response) in cases {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut query = String::new();
                stream.read_to_string(&mut query).await.unwrap();
                assert_eq!(query, expected);
                stream.write_all(response.as_bytes()).await.unwrap();
            }
        });
        for name in ["default", "reset", "bad name"] {
            assert!(update_escape_submap(&path, name, true).await.is_err());
        }
        for enter in [true, false, false, true, false, false] {
            update_escape_submap(&path, "orca_active", enter)
                .await
                .unwrap();
        }
        timeout(Duration::from_secs(1), server)
            .await
            .unwrap()
            .unwrap();
        let _ = std::fs::remove_file(path);
    }

    #[tokio::test]
    async fn reads_desktop_context_from_mock_hyprland_socket_under_100ms() {
        let sock_path =
            std::env::temp_dir().join(format!("orca-test-hypr-{}.sock", uuid::Uuid::new_v4()));
        let listener = UnixListener::bind(&sock_path).expect("bind mock hypr socket");

        let server = tokio::spawn(async move {
            for _ in 0..3 {
                let (mut stream, _) = listener.accept().await.expect("accept");
                let mut req = String::new();
                let _ = stream.read_to_string(&mut req).await;
                let resp = match req.as_str() {
                    "j/activewindow" => {
                        r#"{"class":"com.mitchellh.ghostty","title":"fish","workspace":{"id":3}}"#
                    }
                    "j/activeworkspace" => r#"{"id":3,"name":"3"}"#,
                    "j/clients" => {
                        r#"[{"class":"com.mitchellh.ghostty"},{"class":"firefox"},{"class":"firefox"}]"#
                    }
                    _ => "unknown",
                };
                let _ = stream.write_all(resp.as_bytes()).await;
                let _ = stream.shutdown().await;
            }
        });

        let start = std::time::Instant::now();
        let ctx = read_desktop_context_from_socket(&sock_path, DEFAULT_CONTEXT_TIMEOUT).await;
        let elapsed = start.elapsed();

        let _ = server.await;
        let _ = std::fs::remove_file(&sock_path);

        assert!(
            elapsed < Duration::from_millis(100),
            "socket read took {:?}",
            elapsed
        );
        assert_eq!(
            ctx.active_window_class.as_deref(),
            Some("com.mitchellh.ghostty")
        );
        assert_eq!(ctx.active_window_title.as_deref(), Some("fish"));
        assert_eq!(ctx.active_workspace, Some(3));
        assert_eq!(
            ctx.open_apps,
            vec!["com.mitchellh.ghostty".to_string(), "firefox".to_string()]
        );
    }

    #[tokio::test]
    async fn graceful_fallback_when_socket_missing_or_stalled() {
        let missing = std::env::temp_dir().join("orca-nonexistent-hypr.sock");
        let ctx = read_desktop_context_from_socket(&missing, Duration::from_millis(50)).await;
        assert_eq!(ctx, DesktopContext::default());

        // Stalled socket must time out quickly without hanging.
        let sock_path =
            std::env::temp_dir().join(format!("orca-test-stall-{}.sock", uuid::Uuid::new_v4()));
        let listener = UnixListener::bind(&sock_path).expect("bind stalled socket");
        let _hold = tokio::spawn(async move {
            let mut conns = Vec::new();
            for _ in 0..3 {
                if let Ok((stream, _)) = listener.accept().await {
                    conns.push(stream);
                }
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        });

        let start = std::time::Instant::now();
        let ctx = read_desktop_context_from_socket(&sock_path, Duration::from_millis(60)).await;
        let elapsed = start.elapsed();
        let _ = std::fs::remove_file(&sock_path);

        assert_eq!(ctx, DesktopContext::default());
        assert!(elapsed < Duration::from_millis(250));
    }

    #[tokio::test]
    async fn rejects_control_characters_in_hyprland_request() {
        let missing = std::env::temp_dir().join("orca-unused.sock");
        assert!(
            hyprland_request_on_path(&missing, "dispatch exec\nsh", Duration::from_millis(20))
                .await
                .is_err()
        );
        assert!(hyprland_dispatch("workspace;rm", Some("1")).await.is_err());
        assert!(hyprland_dispatch("workspace", Some("1\nexec"))
            .await
            .is_err());
    }

    #[tokio::test]
    async fn validates_submap_names_and_dispatches_submap_over_socket() {
        assert!(is_valid_submap_name("orca_active"));
        assert!(is_valid_submap_name("reset"));
        assert!(is_valid_submap_name("orca-mode"));
        assert!(!is_valid_submap_name(""));
        assert!(!is_valid_submap_name("orca active"));
        assert!(!is_valid_submap_name("orca;reset"));
        assert!(hyprland_set_submap("bad name").await.is_err());

        assert_eq!(
            hyprland_lua_dispatch_expr("submap", Some("orca_active")).as_deref(),
            Some("hl.dsp.submap(\"orca_active\")")
        );
        assert_eq!(
            hyprland_lua_dispatch_expr("submap", Some("reset")).as_deref(),
            Some("hl.dsp.submap(\"reset\")")
        );
        assert_eq!(
            hyprland_lua_dispatch_expr("workspace", Some("2")).as_deref(),
            Some("hl.dsp.focus({ workspace = 2 })")
        );
        assert_eq!(
            hyprland_lua_dispatch_expr("movetoworkspace", Some("3")).as_deref(),
            Some("hl.dsp.window.move({ workspace = 3 })")
        );
        assert_eq!(
            hyprland_lua_dispatch_expr("killactive", None).as_deref(),
            Some("hl.dsp.window.close()")
        );

        let sock_path =
            std::env::temp_dir().join(format!("orca-test-submap-{}.sock", uuid::Uuid::new_v4()));
        let listener = UnixListener::bind(&sock_path).expect("bind mock hypr socket");

        let server = tokio::spawn(async move {
            let mut received = Vec::new();
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().await.expect("accept");
                let mut req = String::new();
                let _ = stream.read_to_string(&mut req).await;
                received.push(req);
                let _ = stream.write_all(b"ok").await;
                let _ = stream.shutdown().await;
            }
            received
        });

        let r1 = hyprland_request_on_path(
            &sock_path,
            "dispatch hl.dsp.submap(\"orca_active\")",
            DEFAULT_DISPATCH_TIMEOUT,
        )
        .await
        .unwrap();
        assert_eq!(interpret_dispatch_response(&r1).unwrap(), "ok");

        let r2 = hyprland_request_on_path(
            &sock_path,
            "dispatch hl.dsp.submap(\"reset\")",
            DEFAULT_DISPATCH_TIMEOUT,
        )
        .await
        .unwrap();
        assert_eq!(interpret_dispatch_response(&r2).unwrap(), "ok");

        let received = server.await.unwrap();
        let _ = std::fs::remove_file(&sock_path);
        assert_eq!(
            received,
            vec![
                "dispatch hl.dsp.submap(\"orca_active\")".to_string(),
                "dispatch hl.dsp.submap(\"reset\")".to_string(),
            ]
        );
    }
}
