//! Bluetooth device discovery, connection, disconnection, and status via `bluetoothctl`.

use std::collections::HashSet;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::{
    first_non_empty, required_str, run_argv, run_omarchy_checked, sanitize_spoken_label,
    wrap_untrusted_local_content, ActionOutcome, CMD_TIMEOUT, SHORT_CMD_TIMEOUT,
    UNTRUSTED_LOCAL_NOTICE,
};

/// Longer timeout for Bluetooth disconnect operations.
const BT_DISCONNECT_TIMEOUT: Duration = Duration::from_secs(12);

/// Longer timeout for Bluetooth connect (`omarchy-bluetooth-device` uses a 20s connect budget).
const BT_CONNECT_TIMEOUT: Duration = Duration::from_secs(25);

// ============================================================================
// 5. Bluetooth Control (`bluetooth_control`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BluetoothDevice {
    pub mac: String,
    pub name: String,
    pub connected: bool,
}

/// Validates a Bluetooth MAC address strictly matching `^([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}$`.
pub fn is_valid_mac_address(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() != 17 {
        return false;
    }
    for (idx, &b) in bytes.iter().enumerate() {
        if idx % 3 == 2 {
            if b != b':' {
                return false;
            }
        } else if !b.is_ascii_hexdigit() {
            return false;
        }
    }
    true
}

/// Parses `bluetoothctl devices` / `bluetoothctl devices Connected` stdout lines.
pub fn parse_bluetoothctl_devices(stdout: &str, connected: bool) -> Vec<BluetoothDevice> {
    let mut devices = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("Device ") else {
            continue;
        };
        let mut parts = rest.splitn(2, ' ');
        let Some(mac) = parts.next().map(str::trim) else {
            continue;
        };
        if !is_valid_mac_address(mac) {
            continue;
        }
        let name = parts
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(mac)
            .to_string();
        devices.push(BluetoothDevice {
            mac: mac.to_ascii_uppercase(),
            name,
            connected,
        });
    }
    devices
}

/// Matches a user query (device name or MAC address) strictly against **paired** Bluetooth devices.
///
/// - Raw MAC addresses MUST exist in `devices` (unpaired MACs are refused so Orca never silently
///   trusts/connects an unpaired radio device).
/// - Duplicate exact-name, prefix, or substring matches return a clear ambiguity error listing
///   each candidate's MAC address rather than silently picking the first match.
pub fn match_bluetooth_device<'a>(
    devices: &'a [BluetoothDevice],
    query: &str,
) -> Result<&'a BluetoothDevice, String> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Err("Bluetooth device name or MAC address cannot be empty".to_string());
    }
    let q = trimmed.to_ascii_lowercase();

    // 1a. Raw MAC query: MUST match a paired device (never connect arbitrary unpaired MACs).
    if is_valid_mac_address(trimmed) {
        if let Some(found) = devices.iter().find(|d| d.mac.eq_ignore_ascii_case(trimmed)) {
            return Ok(found);
        }
        return Err(format!(
            "Bluetooth device {} is not paired. Please pair it first before connecting.",
            trimmed.to_ascii_uppercase()
        ));
    }

    // 1b. Exact device name match (case-insensitive) — detect duplicate-name ambiguity!
    let exact_matches: Vec<&BluetoothDevice> = devices
        .iter()
        .filter(|d| d.name.eq_ignore_ascii_case(trimmed))
        .collect();
    if exact_matches.len() == 1 {
        return Ok(exact_matches[0]);
    }
    if exact_matches.len() > 1 {
        let choices: Vec<String> = exact_matches
            .iter()
            .map(|d| format!("{} ({})", sanitize_spoken_label(&d.name, 64), d.mac))
            .collect();
        return Err(format!(
            "Multiple paired Bluetooth devices share the name '{}': {}. Specify the MAC address to choose one.",
            sanitize_spoken_label(trimmed, 64),
            choices.join(", ")
        ));
    }

    // 2. Prefix match
    let prefix_matches: Vec<&BluetoothDevice> = devices
        .iter()
        .filter(|d| d.name.to_ascii_lowercase().starts_with(&q))
        .collect();
    if prefix_matches.len() == 1 {
        return Ok(prefix_matches[0]);
    }
    if prefix_matches.len() > 1 {
        let choices: Vec<String> = prefix_matches
            .iter()
            .map(|d| format!("{} ({})", sanitize_spoken_label(&d.name, 64), d.mac))
            .collect();
        return Err(format!(
            "Multiple paired Bluetooth devices match '{}': {}. Specify the MAC address to choose one.",
            sanitize_spoken_label(trimmed, 64),
            choices.join(", ")
        ));
    }

    // 3. Substring match
    let sub_matches: Vec<&BluetoothDevice> = devices
        .iter()
        .filter(|d| d.name.to_ascii_lowercase().contains(&q))
        .collect();
    if sub_matches.len() == 1 {
        return Ok(sub_matches[0]);
    }
    if sub_matches.len() > 1 {
        let choices: Vec<String> = sub_matches
            .iter()
            .map(|d| format!("{} ({})", sanitize_spoken_label(&d.name, 64), d.mac))
            .collect();
        return Err(format!(
            "Multiple paired Bluetooth devices match '{}': {}. Specify the MAC address to choose one.",
            sanitize_spoken_label(trimmed, 64),
            choices.join(", ")
        ));
    }

    if devices.is_empty() {
        Err(format!(
            "No paired Bluetooth devices were found matching '{}'.",
            sanitize_spoken_label(trimmed, 64)
        ))
    } else {
        let names: Vec<String> = devices
            .iter()
            .take(8)
            .map(|d| sanitize_spoken_label(&d.name, 64))
            .collect();
        Err(format!(
            "No paired Bluetooth device matched '{}'. Paired devices: {}.",
            sanitize_spoken_label(trimmed, 64),
            names.join(", ")
        ))
    }
}

/// Serializes a [`BluetoothDevice`] for LLM-visible `data` with its untrusted remote device name
/// wrapped inside `<untrusted_local_content probe="bluetooth_device">...</untrusted_local_content>`.
pub fn bluetooth_device_to_untrusted_json(dev: &BluetoothDevice) -> Value {
    let (wrapped_name, _) = wrap_untrusted_local_content("bluetooth_device", &dev.name, 128);
    json!({
        "mac": dev.mac,
        "name": wrapped_name,
        "connected": dev.connected,
    })
}

/// Formats `bluetooth_control(action="status")` response with a concise, tag-free spoken `summary`
/// and untrusted-wrapped device names + `"taint_untrusted": true` in `data`.
pub fn format_bluetooth_status_response(
    powered: bool,
    connected: &[BluetoothDevice],
) -> (String, Value) {
    if !powered {
        return (
            "Bluetooth is off.".to_string(),
            json!({
                "powered": false,
                "connected": [],
                "taint_untrusted": true,
            }),
        );
    }
    let wrapped_connected: Vec<Value> = connected
        .iter()
        .map(bluetooth_device_to_untrusted_json)
        .collect();
    let summary = if connected.is_empty() {
        "Bluetooth is on with no connected devices.".to_string()
    } else {
        let names: Vec<String> = connected
            .iter()
            .map(|d| {
                let clean = sanitize_spoken_label(&d.name, 48);
                if clean.is_empty() {
                    d.mac.clone()
                } else {
                    clean
                }
            })
            .collect();
        format!("Bluetooth is on, connected to {}.", names.join(", "))
    };
    (
        summary,
        json!({
            "powered": true,
            "connected": wrapped_connected,
            "taint_untrusted": true,
            "security_notice": UNTRUSTED_LOCAL_NOTICE,
        }),
    )
}

/// Formats `bluetooth_control(action="list")` response with a concise, tag-free spoken `summary`
/// and untrusted-wrapped device names + `"taint_untrusted": true` in `data`.
pub fn format_bluetooth_list_response(devices: &[BluetoothDevice]) -> (String, Value) {
    let wrapped_devices: Vec<Value> = devices
        .iter()
        .map(bluetooth_device_to_untrusted_json)
        .collect();
    let summary = if devices.is_empty() {
        "No paired Bluetooth devices found.".to_string()
    } else {
        let labels: Vec<String> = devices
            .iter()
            .take(8)
            .map(|d| {
                let clean = sanitize_spoken_label(&d.name, 48);
                let display = if clean.is_empty() {
                    d.mac.clone()
                } else {
                    clean
                };
                if d.connected {
                    format!("{display} (connected)")
                } else {
                    display
                }
            })
            .collect();
        format!("Paired Bluetooth devices: {}.", labels.join(", "))
    };
    (
        summary,
        json!({
            "count": devices.len(),
            "devices": wrapped_devices,
            "taint_untrusted": true,
            "security_notice": UNTRUSTED_LOCAL_NOTICE,
        }),
    )
}

async fn list_bluetooth_devices_with_state() -> Result<Vec<BluetoothDevice>, String> {
    let (paired_res, conn_res) = tokio::join!(
        run_argv("bluetoothctl", &["devices", "Paired"], SHORT_CMD_TIMEOUT),
        run_argv("bluetoothctl", &["devices", "Connected"], SHORT_CMD_TIMEOUT),
    );
    let paired_out = paired_res?;
    if !paired_out.success {
        let detail = first_non_empty(&[&paired_out.stderr, &paired_out.stdout])
            .unwrap_or("bluetoothctl devices Paired failed");
        return Err(format!("failed to list paired Bluetooth devices: {detail}"));
    }

    let connected_macs: HashSet<String> = conn_res
        .ok()
        .filter(|o| o.success)
        .map(|o| {
            parse_bluetoothctl_devices(&o.stdout, true)
                .into_iter()
                .map(|d| d.mac)
                .collect()
        })
        .unwrap_or_default();

    let mut devices = parse_bluetoothctl_devices(&paired_out.stdout, false);
    for dev in &mut devices {
        if connected_macs.contains(&dev.mac) {
            dev.connected = true;
        }
    }
    Ok(devices)
}

async fn bluetooth_is_powered() -> bool {
    run_argv(
        "omarchy",
        &["bluetooth", "power", "is-on"],
        SHORT_CMD_TIMEOUT,
    )
    .await
    .map(|o| o.success)
    .unwrap_or(false)
}

/// Executes `bluetooth_control` actions (`status`, `power_on`, `power_off`, `power_toggle`,
/// `list`, `connect`, `disconnect`).
pub async fn exec_bluetooth_control(args: &Value) -> ActionOutcome {
    let action = required_str(args, "action")?.to_ascii_lowercase();
    match action.as_str() {
        "status" => {
            let powered = bluetooth_is_powered().await;
            if !powered {
                let (summary, data) = format_bluetooth_status_response(false, &[]);
                return Ok((summary, Some(data)));
            }
            let connected = run_argv("bluetoothctl", &["devices", "Connected"], SHORT_CMD_TIMEOUT)
                .await
                .ok()
                .filter(|o| o.success)
                .map(|o| parse_bluetoothctl_devices(&o.stdout, true))
                .unwrap_or_default();

            let (summary, data) = format_bluetooth_status_response(true, &connected);
            Ok((summary, Some(data)))
        }
        "power_on" => {
            run_omarchy_checked(&["bluetooth", "power", "on"], CMD_TIMEOUT).await?;
            Ok(("Turned Bluetooth on.".to_string(), Some(json!({ "powered": true }))))
        }
        "power_off" => {
            run_omarchy_checked(&["bluetooth", "power", "off"], CMD_TIMEOUT).await?;
            Ok(("Turned Bluetooth off.".to_string(), Some(json!({ "powered": false }))))
        }
        "power_toggle" => {
            run_omarchy_checked(&["bluetooth", "power", "toggle"], CMD_TIMEOUT).await?;
            let powered = bluetooth_is_powered().await;
            let summary = if powered {
                "Turned Bluetooth on."
            } else {
                "Turned Bluetooth off."
            };
            Ok((summary.to_string(), Some(json!({ "powered": powered }))))
        }
        "list" => {
            let devices = list_bluetooth_devices_with_state().await?;
            let (summary, data) = format_bluetooth_list_response(&devices);
            Ok((summary, Some(data)))
        }
        "connect" => {
            let query = required_str(args, "device")?;
            if query.len() > 120 || query.chars().any(|c| c.is_control()) {
                return Err(format!("invalid Bluetooth device query '{query}'"));
            }

            // Always resolve strictly against `bluetoothctl devices Paired` — even for raw MACs —
            // so Orca never silently trusts or connects an unpaired radio device.
            let devices = list_bluetooth_devices_with_state().await?;
            let matched = match_bluetooth_device(&devices, query)?;
            let mac = matched.mac.clone();
            let raw_name = matched.name.clone();
            let spoken_label = {
                let clean = sanitize_spoken_label(&raw_name, 48);
                if clean.is_empty() {
                    mac.clone()
                } else {
                    clean
                }
            };
            if !is_valid_mac_address(&mac) {
                return Err(format!("invalid Bluetooth MAC address '{mac}'"));
            }

            run_omarchy_checked(&["bluetooth", "device", "connect", &mac], BT_CONNECT_TIMEOUT)
                .await?;

            // Verify actual connected state because `omarchy-bluetooth-device` ignores connect exit code.
            let connected_now =
                run_argv("bluetoothctl", &["devices", "Connected"], SHORT_CMD_TIMEOUT)
                    .await
                    .ok()
                    .filter(|o| o.success)
                    .map(|o| {
                        parse_bluetoothctl_devices(&o.stdout, true)
                            .iter()
                            .any(|d| d.mac.eq_ignore_ascii_case(&mac))
                    })
                    .unwrap_or(false);

            if !connected_now {
                return Err(format!(
                    "Could not connect to {spoken_label} ({mac}). Make sure it is powered on and nearby."
                ));
            }

            let (wrapped_name, _) =
                wrap_untrusted_local_content("bluetooth_device", &raw_name, 128);
            Ok((
                format!("Connected to {spoken_label}."),
                Some(json!({
                    "mac": mac,
                    "name": wrapped_name,
                    "connected": true,
                    "security_notice": UNTRUSTED_LOCAL_NOTICE,
                })),
            ))
        }
        "disconnect" => {
            let query = required_str(args, "device")?;
            if query.len() > 120 || query.chars().any(|c| c.is_control()) {
                return Err(format!("invalid Bluetooth device query '{query}'"));
            }

            let devices = list_bluetooth_devices_with_state().await?;
            let connected_only: Vec<BluetoothDevice> =
                devices.iter().filter(|d| d.connected).cloned().collect();
            let matched = if let Ok(m) = match_bluetooth_device(&connected_only, query) {
                m.clone()
            } else {
                match_bluetooth_device(&devices, query)?.clone()
            };
            let mac = matched.mac;
            let raw_name = matched.name;
            let spoken_label = {
                let clean = sanitize_spoken_label(&raw_name, 48);
                if clean.is_empty() {
                    mac.clone()
                } else {
                    clean
                }
            };
            if !is_valid_mac_address(&mac) {
                return Err(format!("invalid Bluetooth MAC address '{mac}'"));
            }

            run_omarchy_checked(
                &["bluetooth", "device", "disconnect", &mac],
                BT_DISCONNECT_TIMEOUT,
            )
            .await?;

            let (wrapped_name, _) =
                wrap_untrusted_local_content("bluetooth_device", &raw_name, 128);
            Ok((
                format!("Disconnected {spoken_label}."),
                Some(json!({
                    "mac": mac,
                    "name": wrapped_name,
                    "connected": false,
                    "security_notice": UNTRUSTED_LOCAL_NOTICE,
                })),
            ))
        }
        other => Err(format!(
            "invalid bluetooth_control action '{other}': expected 'status', 'power_on', 'power_off', 'power_toggle', 'list', 'connect', or 'disconnect'"
        )),
    }
}
