//! grim crops the composited output. Refuse visible overlapping clients and
//! layer surfaces, and recheck before releasing any pixels to the provider.
//! These are point-in-time checks, not an atomic per-surface capture.
use serde_json::Value;

use super::{parse_active_window_geometry, WindowGeometry, HYPR_PROBE_TIMEOUT};
use crate::context::{hyprland_request_on_path, hyprland_socket_path, FocusTarget, FOCUS_CHANGED};

const OBSCURED: &str =
    "I couldn't verify a clear view of just that window. Move other windows and overlays away and try again.";

impl WindowGeometry {
    fn intersects(self, x: i64, y: i64, w: i64, h: i64) -> bool {
        let left = i64::from(self.x);
        let top = i64::from(self.y);
        w > 0
            && h > 0
            && left < x.saturating_add(w)
            && top < y.saturating_add(h)
            && x < left + i64::from(self.width)
            && y < top + i64::from(self.height)
    }
}

fn unobstructed(
    geom: WindowGeometry,
    window: &Value,
    clients: &Value,
    layers: &Value,
) -> Option<bool> {
    clear_region(geom, window, clients, layers, false)
}

// Never exempt a panel for screen capture. A live control marker can ignore
// its own layer during position checks, which never request any pixels.
pub(crate) fn clear_region(
    geom: WindowGeometry,
    window: &Value,
    clients: &Value,
    layers: &Value,
    showing_marker: bool,
) -> Option<bool> {
    let address = window["address"].as_str()?;
    let workspace = window["workspace"]["id"].as_i64()?;
    let mut found = false;
    for other in clients.as_array()? {
        if other["address"].as_str()? == address {
            found = true;
            continue;
        }
        if !other["mapped"].as_bool()? || other["hidden"].as_bool()? {
            continue;
        }
        let other_ws = other["workspace"]["id"].as_i64()?;
        if other_ws != workspace && other_ws > 0 && !other["pinned"].as_bool()? {
            continue;
        }
        if geom.intersects(
            other["at"][0].as_i64()?,
            other["at"][1].as_i64()?,
            other["size"][0].as_i64()?,
            other["size"][1].as_i64()?,
        ) {
            return Some(false);
        }
    }
    let monitors = layers.as_object()?;
    if !found || monitors.is_empty() {
        return None;
    }
    // Top and overlay layers include popovers, notifications and panels.
    for monitor in monitors.values() {
        for level in ["2", "3"] {
            for panel in monitor["levels"][level].as_array()? {
                if showing_marker && panel["namespace"].as_str() == Some("orca-control-guide") {
                    continue;
                }
                if panel["alpha"].as_f64() == Some(0.) {
                    continue;
                }
                if geom.intersects(
                    panel["x"].as_i64()?,
                    panel["y"].as_i64()?,
                    panel["w"].as_i64()?,
                    panel["h"].as_i64()?,
                ) {
                    return Some(false);
                }
            }
        }
    }
    Some(true)
}

pub(super) async fn checked_crop(focus: &FocusTarget) -> Result<WindowGeometry, String> {
    let socket = hyprland_socket_path().ok_or(FOCUS_CHANGED)?;
    let read = |cmd| hyprland_request_on_path(&socket, cmd, HYPR_PROBE_TIMEOUT);
    let (raw, clients, layers) =
        tokio::try_join!(read("j/activewindow"), read("j/clients"), read("j/layers"))
            .map_err(|_| OBSCURED)?;
    if !focus.matches(&socket, &raw) {
        return Err(FOCUS_CHANGED.into());
    }
    let geom = parse_active_window_geometry(&raw).ok_or(OBSCURED)?;
    let parse = |reply: &str| serde_json::from_str::<Value>(reply).map_err(|_| OBSCURED);
    if unobstructed(geom, &parse(&raw)?, &parse(&clients)?, &parse(&layers)?) != Some(true) {
        return Err(OBSCURED.into());
    }
    Ok(geom)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn visible_clients_and_panels_block_the_crop_but_neighbours_do_not() {
        let geom = WindowGeometry {
            x: -300,
            y: 5,
            width: 300,
            height: 100,
        };
        let window = json!({"address":"0xab", "workspace":{"id":1}});
        let mut clients = json!([window, {"address":"0xcd", "workspace":{"id":1},
            "mapped":true, "hidden":false,"at":[0,5],"size":[10,10]}]);
        let mut layers = json!({"DP-1":{"levels":{"2":[],"3":[]}}});
        assert_eq!(unobstructed(geom, &window, &clients, &layers), Some(true));
        clients[1]["at"] = json!([-1, 5]);
        assert_eq!(unobstructed(geom, &window, &clients, &layers), Some(false));
        clients[1]["hidden"] = json!(true);
        assert_eq!(unobstructed(geom, &window, &clients, &layers), Some(true));
        layers["DP-1"]["levels"]["3"] = json!([{"x":-5,"y":4,"w":40,"h":30}]);
        assert_eq!(unobstructed(geom, &window, &clients, &layers), Some(false));
        assert_eq!(unobstructed(geom, &window, &clients, &json!({})), None);
    }
}
