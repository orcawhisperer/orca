//! Absolute requests go to a setter. Never retry an ambiguous write by
//! toggling. Read the service back before reporting the new setting.
use super::{
    hyprland_socket_path, run_argv, spawn_detached, ActionOutcome, CancellationToken, Duration,
    Value, CMD_TIMEOUT, DETACHED_STARTUP_CHECK,
};
use crate::tool_policy::setting_state;
use serde_json::json;

const DND_UNKNOWN: &str = "I couldn’t confirm Do Not Disturb. Check notification settings.";
const LIGHT_UNKNOWN: &str = "I couldn’t confirm Night Light. Check hyprsunset.";
const STOPPED: &str = "Stopped before the settings request finished.";

fn enabled(state: &str, before: bool) -> bool {
    match state {
        "on" => true,
        "off" => false,
        "toggle" => !before,
        _ => unreachable!("validated by setting_state"),
    }
}

fn confirmed(label: &str, on: bool, changed: bool) -> (String, Option<Value>) {
    let value = if on { "on" } else { "off" };
    let when = if changed { "now" } else { "already" };
    (
        format!("{label} is {when} {value}."),
        Some(json!({"state":value, "changed":changed})),
    )
}

fn active(cancel: &CancellationToken) -> Result<(), String> {
    if cancel.is_cancelled() {
        Err(STOPPED.into())
    } else {
        Ok(())
    }
}

async fn notifications(command: &[&str]) -> Option<bool> {
    let reply = run_argv("omarchy-shell", command, CMD_TIMEOUT).await.ok()?;
    match (reply.success, reply.stdout.trim()) {
        (true, "on") => Some(true),
        (true, "off") => Some(false),
        _ => None,
    }
}

pub(in crate::actions) async fn exec_dnd_toggle(
    args: &Value,
    cancel: &CancellationToken,
) -> ActionOutcome {
    let request = setting_state(args)?;
    let before = notifications(&["notifications", "isDnd"])
        .await
        .ok_or(DND_UNKNOWN)?;
    let on = enabled(request, before);
    active(cancel)?;
    if on != before {
        let value = if on { "on" } else { "off" };
        if notifications(&["notifications", "setDnd", value]).await != Some(on)
            || notifications(&["notifications", "isDnd"]).await != Some(on)
        {
            return Err(DND_UNKNOWN.into());
        }
        if !cancel.is_cancelled() {
            let _ = run_argv(
                "omarchy-shell",
                &["-q", "omarchy.indicators", "refresh"],
                CMD_TIMEOUT,
            )
            .await;
        }
    }
    Ok(confirmed("Do Not Disturb", on, before != on))
}

async fn temperature() -> Option<u16> {
    let response = run_argv("hyprctl", &["hyprsunset", "temperature"], CMD_TIMEOUT)
        .await
        .ok()?;
    let kelvin = response.stdout.trim().parse::<u16>().ok()?;
    (response.success && kelvin > 0).then_some(kelvin)
}

async fn light_command(command: &[&str], cancel: &CancellationToken) -> Result<(), String> {
    active(cancel)?;
    let reply = run_argv("hyprctl", command, CMD_TIMEOUT)
        .await
        .map_err(|_| LIGHT_UNKNOWN)?;
    if !reply.success || reply.stdout.trim() != "ok" {
        return Err(LIGHT_UNKNOWN.into());
    }
    Ok(())
}

async fn start_light(cancel: &CancellationToken) -> Result<u16, String> {
    // Omarchy normally starts hyprsunset on first use. A present but
    // unresponsive socket must never cause a second launch.
    let path = hyprland_socket_path().ok_or(LIGHT_UNKNOWN)?;
    use std::os::unix::fs::FileTypeExt;
    if !path.metadata().is_ok_and(|m| m.file_type().is_socket())
        || !matches!(
            path.with_file_name(".hyprsunset.sock").try_exists(),
            Ok(false)
        )
    {
        return Err(LIGHT_UNKNOWN.into());
    }
    active(cancel)?;
    spawn_detached(
        "omarchy-launch-app",
        &["--", "hyprsunset", "--identity"],
        DETACHED_STARTUP_CHECK,
    )
    .await
    .map_err(|_| LIGHT_UNKNOWN)?;
    for _ in 0..10 {
        active(cancel)?;
        if let Some(value) = temperature().await {
            return Ok(value);
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    Err(LIGHT_UNKNOWN.into())
}

pub(in crate::actions) async fn exec_nightlight_toggle(
    args: &Value,
    cancel: &CancellationToken,
) -> ActionOutcome {
    let request = setting_state(args)?;
    let (current, started) = match temperature().await {
        Some(value) => (value, false),
        None if request != "off" => (start_light(cancel).await?, true),
        None => return Err(LIGHT_UNKNOWN.into()),
    };
    // Match Omarchy's nightlight indicator, warm preset and neutral reset.
    let before = current < 6000;
    let on = started || enabled(request, before);
    active(cancel)?;
    if on != before {
        let target = if on { "4000" } else { "6500" };
        light_command(&["hyprsunset", "temperature", target], cancel).await?;
        if !on {
            if temperature().await != Some(6500) {
                return Err(LIGHT_UNKNOWN.into());
            }
            light_command(&["hyprsunset", "identity"], cancel).await?;
        }
        if started {
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        if temperature().await != Some(if on { 4000 } else { 6500 }) {
            return Err(LIGHT_UNKNOWN.into());
        }
        if !cancel.is_cancelled() {
            let _ = run_argv(
                "omarchy-shell",
                &["-q", "nightlight", "refresh"],
                CMD_TIMEOUT,
            )
            .await;
        }
    }
    Ok(confirmed("Night Light", on, started || before != on))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_setting_never_inverts_even_if_malformed() {
        for args in [
            json!({"enabled":true}),
            json!({"state":null}),
            json!({"state":false}),
            json!({"state":"yes"}),
            json!({"state":"off","action":"on"}),
        ] {
            assert!(setting_state(&args).is_err(), "{args}");
        }
        for old in [true, false] {
            for (args, want) in [
                (json!({}), !old),
                (json!({"state":"toggle"}), !old),
                (json!({"state":"on"}), true),
                (json!({"state":"off"}), false),
            ] {
                assert_eq!(enabled(setting_state(&args).unwrap(), old), want);
            }
        }
    }
}
