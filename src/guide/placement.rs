//! Join AT-SPI's window-relative logical pixels with the verified desktop
//! geometry. A mismatch, clipped rectangle or ambiguous screen fails closed.
use super::{Bounds, Marker, BLOCKED, UNAVAILABLE};
use crate::context::{hyprland_request_on_path, hyprland_socket_path, FocusTarget, FOCUS_CHANGED};
use crate::vision::{parse_active_window_geometry, visibility::clear_region, WindowGeometry};
use serde_json::Value;
use std::time::Duration;
const PROBE: Duration = Duration::from_millis(250);

pub(super) async fn window(focus: &FocusTarget) -> Result<(u32, String, Bounds), &'static str> {
    let socket = hyprland_socket_path().ok_or(FOCUS_CHANGED)?;
    let raw = hyprland_request_on_path(&socket, "j/activewindow", PROBE)
        .await
        .map_err(|_| FOCUS_CHANGED)?;
    if !focus.matches(&socket, &raw) {
        return Err(FOCUS_CHANGED);
    }
    let geom = parse_active_window_geometry(&raw).ok_or(FOCUS_CHANGED)?;
    let info: Value = serde_json::from_str(&raw).map_err(|_| FOCUS_CHANGED)?;
    let title = info["title"]
        .as_str()
        .filter(|s| !s.trim().is_empty() && s.len() <= 2048)
        .ok_or(UNAVAILABLE)?;
    let pid = info["pid"]
        .as_u64()
        .and_then(|p| u32::try_from(p).ok())
        .filter(|p| *p > 1)
        .ok_or(FOCUS_CHANGED)?;
    Ok((
        pid,
        title.into(),
        (0, 0, geom.width as i32, geom.height as i32),
    ))
}

pub(super) async fn locate(
    focus: &FocusTarget,
    bounds: Bounds,
    tracking: bool,
) -> Result<Marker, &'static str> {
    let socket = hyprland_socket_path().ok_or(FOCUS_CHANGED)?;
    let read = |cmd| hyprland_request_on_path(&socket, cmd, PROBE);
    let (raw, clients, layers, screens) = tokio::try_join!(
        read("j/activewindow"),
        read("j/clients"),
        read("j/layers"),
        read("j/monitors")
    )
    .map_err(|_| FOCUS_CHANGED)?;
    if !focus.matches(&socket, &raw) {
        return Err(FOCUS_CHANGED);
    }
    let geom = parse_active_window_geometry(&raw).ok_or(FOCUS_CHANGED)?;
    let parse = |text: &str| serde_json::from_str::<Value>(text).map_err(|_| FOCUS_CHANGED);
    let info = parse(&raw)?;
    let region = region(geom, bounds).ok_or(BLOCKED)?;
    if clear_region(region, &info, &parse(&clients)?, &parse(&layers)?, tracking) != Some(true) {
        return Err(BLOCKED);
    }
    let monitor = info["monitor"].as_i64().ok_or(FOCUS_CHANGED)?;
    position(region, &parse(&screens)?, monitor).ok_or(BLOCKED)
}

fn region(window: WindowGeometry, (x, y, w, h): Bounds) -> Option<WindowGeometry> {
    if x < 0
        || y < 0
        || w <= 0
        || h <= 0
        || x.checked_add(w)? as u32 > window.width
        || y.checked_add(h)? as u32 > window.height
    {
        return None;
    }
    Some(WindowGeometry {
        x: window.x.checked_add(x)?,
        y: window.y.checked_add(y)?,
        width: w as u32,
        height: h as u32,
    })
}

fn position(bounds: WindowGeometry, screens: &Value, monitor: i64) -> Option<Marker> {
    let mut candidates = screens
        .as_array()?
        .iter()
        .filter(|s| s["id"].as_i64() == Some(monitor) && s["focused"].as_bool() == Some(true));
    let display = candidates.next()?;
    if candidates.next().is_some() {
        return None;
    }
    let name = display["name"].as_str()?;
    if name.is_empty()
        || name.len() > 100
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
    {
        return None;
    }
    let scale = display["scale"].as_f64()?;
    if !(0.25..=8.0).contains(&scale) {
        return None;
    }
    let logical = |key: &str| -> Option<i32> {
        let n = (display[key].as_f64()? / scale).round();
        (1.0..=65536.).contains(&n).then_some(n as i32)
    };
    let (mut sw, mut sh) = (logical("width")?, logical("height")?);
    let transform = display["transform"].as_u64()?;
    if transform > 7 {
        return None;
    }
    if transform % 2 == 1 {
        std::mem::swap(&mut sw, &mut sh);
    }
    let x = bounds
        .x
        .checked_sub(i32::try_from(display["x"].as_i64()?).ok()?)?;
    let y = bounds
        .y
        .checked_sub(i32::try_from(display["y"].as_i64()?).ok()?)?;
    let (width, height) = (bounds.width as i32, bounds.height as i32);
    if x < 0 || y < 0 || x.checked_add(width)? > sw || y.checked_add(height)? > sh {
        return None;
    }
    Some(Marker {
        id: 0,
        screen: name.into(),
        screen_width: sw,
        screen_height: sh,
        x,
        y,
        width,
        height,
        expires_at_ms: 0,
    })
}

pub(super) fn describe((x, y, w, h): Bounds, (_, _, width, height): Bounds) -> &'static str {
    match ((x + w / 2) * 3 / width, (y + h / 2) * 3 / height) {
        (0, 0) => "It’s near the top left of this window.",
        (1, 0) => "It’s near the top center of this window.",
        (2, 0) => "It’s near the top right of this window.",
        (0, 1) => "It’s midway down the left side of this window.",
        (1, 1) => "It’s near the center of this window.",
        (2, 1) => "It’s midway down the right side of this window.",
        (0, 2) => "It’s near the bottom left of this window.",
        (1, 2) => "It’s near the bottom center of this window.",
        _ => "It’s near the bottom right of this window.",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn map_scaled_rotated_negative_screen_and_reject_clipping() {
        let win = WindowGeometry {
            x: -700,
            y: 40,
            width: 420,
            height: 310,
        };
        let displays = serde_json::json!([{"id":6,"focused":true,"name":"DP-1","x":-720,"y":0,"width":1920,"height":1080,"scale":1.5,"transform":1}]);
        let inner = region(win, (12, 15, 100, 20)).unwrap();
        let point = position(inner, &displays, 6).unwrap();
        assert_eq!(
            (point.x, point.y, point.screen_width, point.screen_height),
            (32, 55, 720, 1280)
        );
        assert!(position(inner, &displays, 4).is_none());
        assert!(region(win, (400, 0, 50, 42)).is_none());
        assert!(region(win, (1, i32::MAX, 1, 20)).is_none());
        assert!(region(win, (2, 1, 0, 5)).is_none());
    }
}
