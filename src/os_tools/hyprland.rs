//! Hyprland monitor control and window arrangement (`monitor_control`, `window_arrange`).

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{json, Value};

use crate::context::hyprland_request;
use crate::tool_policy::{
    extract_monitor_selector_arg, is_valid_monitor_connector, normalize_monitor_selector_keyword,
    plan_window_resize, resolve_focus_app_alias, validate_app_name, validate_cardinal_direction,
    validate_hypr_workspace_id, validate_monitor_scale_value, validate_monitor_selector,
    validate_toggle_state, MonitorScaleArg,
};

use super::{
    first_non_empty, format_clean_float, optional_str, required_str, run_argv, run_omarchy_checked,
    ActionOutcome, CMD_TIMEOUT, SHORT_CMD_TIMEOUT,
};

fn interpret_hypr_dispatch_response(resp: &str) -> Result<(), String> {
    let trimmed = resp.trim();
    if trimmed.eq_ignore_ascii_case("ok") || trimmed.is_empty() {
        Ok(())
    } else {
        Err(format!("Hyprland dispatch error: {trimmed}"))
    }
}

/// Dispatches a Hyprland 0.56.2 Lua expression (`hl.dsp.*`) over the Unix socket or `hyprctl`,
/// falling back cleanly to legacy Hyprlang `hyprctl dispatch <legacy_args...>` on older installs.
async fn hypr_dispatch_lua_or_legacy(lua_expr: &str, legacy_args: &[&str]) -> Result<(), String> {
    if lua_expr.is_empty() || lua_expr.chars().any(|c| c.is_control()) {
        return Err("invalid Hyprland Lua dispatch expression".to_string());
    }

    // 1. Direct Hyprland Unix socket (Lua first, then legacy).
    let lua_sock_cmd = format!("dispatch {lua_expr}");
    if let Ok(resp) = hyprland_request(&lua_sock_cmd, SHORT_CMD_TIMEOUT).await {
        if interpret_hypr_dispatch_response(&resp).is_ok() {
            return Ok(());
        }
    }

    // 2. `hyprctl -- dispatch <lua_expr>`
    if let Ok(out) = run_argv("hyprctl", &["--", "dispatch", lua_expr], SHORT_CMD_TIMEOUT).await {
        if out.success && interpret_hypr_dispatch_response(&out.stdout).is_ok() {
            return Ok(());
        }
    }

    // 3. Legacy fallback via socket and `hyprctl -- dispatch <legacy_args...>`.
    if !legacy_args.is_empty() {
        let legacy_sock_cmd = format!("dispatch {}", legacy_args.join(" "));
        if let Ok(resp) = hyprland_request(&legacy_sock_cmd, SHORT_CMD_TIMEOUT).await {
            if interpret_hypr_dispatch_response(&resp).is_ok() {
                return Ok(());
            }
        }

        let mut argv: Vec<&str> = Vec::with_capacity(legacy_args.len() + 2);
        argv.push("--");
        argv.push("dispatch");
        argv.extend_from_slice(legacy_args);
        let out = run_argv("hyprctl", &argv, SHORT_CMD_TIMEOUT).await?;
        if out.success && interpret_hypr_dispatch_response(&out.stdout).is_ok() {
            return Ok(());
        }
        let detail = first_non_empty(&[&out.stderr, &out.stdout]).unwrap_or("dispatch failed");
        return Err(format!("Hyprland dispatch failed: {detail}"));
    }

    Err("Hyprland dispatch failed".to_string())
}

async fn run_hyprctl_eval(lua_expr: &str) -> Result<(), String> {
    if lua_expr.is_empty() || lua_expr.chars().any(|c| c.is_control()) {
        return Err("invalid Hyprland eval expression".to_string());
    }
    let out = run_argv("hyprctl", &["--", "eval", lua_expr], SHORT_CMD_TIMEOUT).await?;
    if !out.success {
        let detail = first_non_empty(&[&out.stderr, &out.stdout]).unwrap_or("hyprctl eval failed");
        return Err(format!("hyprctl eval failed: {detail}"));
    }
    let trimmed = out.stdout.trim();
    if trimmed.to_ascii_lowercase().starts_with("error") {
        return Err(format!("hyprctl eval returned error: {trimmed}"));
    }
    Ok(())
}

async fn read_hyprctl_json(args: &[&str]) -> Result<String, String> {
    let out = run_argv("hyprctl", args, SHORT_CMD_TIMEOUT).await?;
    if !out.success {
        let detail = first_non_empty(&[&out.stderr, &out.stdout]).unwrap_or("hyprctl failed");
        return Err(format!("hyprctl {} failed: {detail}", args.join(" ")));
    }
    Ok(out.stdout)
}

// ============================================================================
// 2. Monitor Control (`monitor_control`)
// ============================================================================

fn default_monitor_scale() -> f64 {
    1.0
}

fn default_active_workspace_id() -> i64 {
    1
}

fn deserialize_active_workspace_id<'de, D>(deserializer: D) -> Result<i64, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum ActiveWorkspaceField {
        Ref(HyprWorkspaceRefInfo),
        Id(i64),
    }

    match Option::<ActiveWorkspaceField>::deserialize(deserializer)? {
        Some(ActiveWorkspaceField::Ref(ws)) => Ok(ws.id),
        Some(ActiveWorkspaceField::Id(id)) => Ok(id),
        None => Ok(default_active_workspace_id()),
    }
}

fn deserialize_mirror_of<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let opt = Option::<String>::deserialize(deserializer)?;
    Ok(opt.and_then(|s| {
        let t = s.trim();
        if t.is_empty() || t.eq_ignore_ascii_case("none") {
            None
        } else {
            Some(t.to_string())
        }
    }))
}

/// Parsed Hyprland monitor entry from `hyprctl monitors -j` / `hyprctl monitors all -j`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct MonitorInfo {
    #[serde(default)]
    pub id: i64,
    pub name: String,
    #[serde(default)]
    pub width: u32,
    #[serde(default)]
    pub height: u32,
    #[serde(default)]
    pub refresh_rate: f64,
    #[serde(default)]
    pub x: i32,
    #[serde(default)]
    pub y: i32,
    #[serde(default = "default_monitor_scale")]
    pub scale: f64,
    #[serde(default)]
    pub transform: u8,
    #[serde(default)]
    pub focused: bool,
    #[serde(default)]
    pub disabled: bool,
    #[serde(default, deserialize_with = "deserialize_mirror_of")]
    pub mirror_of: Option<String>,
    #[serde(
        rename = "activeWorkspace",
        alias = "active_workspace_id",
        alias = "activeWorkspaceId",
        default = "default_active_workspace_id",
        deserialize_with = "deserialize_active_workspace_id"
    )]
    pub active_workspace_id: i64,
}

/// Type alias for [`MonitorInfo`] matching Hyprland monitor terminology.
pub type HyprMonitor = MonitorInfo;

impl MonitorInfo {
    /// Returns the monitor's logical `(width, height)` in compositor coordinates, accounting for
    /// HiDPI `scale` and 90°/270° rotation transforms (`1`, `3`, `5`, `7`).
    pub fn logical_size(&self) -> (i32, i32) {
        let scale = if self.scale.is_finite() && self.scale > 0.0 {
            self.scale
        } else {
            1.0
        };
        let w = (f64::from(self.width) / scale).round().max(1.0) as i32;
        let h = (f64::from(self.height) / scale).round().max(1.0) as i32;
        if matches!(self.transform, 1 | 3 | 5 | 7) {
            (h, w)
        } else {
            (w, h)
        }
    }

    /// Returns `true` for built-in laptop panel connectors (`eDP-*`, `LVDS-*`, `DSI-*`).
    pub fn is_internal(&self) -> bool {
        is_internal_monitor_name(&self.name)
    }
}

/// Returns `true` for standard laptop internal display connector prefixes.
pub fn is_internal_monitor_name(name: &str) -> bool {
    name.starts_with("eDP-") || name.starts_with("LVDS-") || name.starts_with("DSI-")
}

/// Planned absolute position & mode rule for a single monitor.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PlannedMonitorPlacement {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub refresh_rate: f64,
    pub x: i32,
    pub y: i32,
    pub scale: f64,
    pub transform: u8,
}

/// Parses `hyprctl monitors -j` / `hyprctl monitors all -j` JSON output.
pub fn parse_monitors_json(raw: &str) -> Result<Vec<MonitorInfo>, String> {
    serde_json::from_str::<Vec<MonitorInfo>>(raw)
        .map_err(|e| format!("failed to parse hyprctl monitors JSON: {e}"))
}

/// Alias for [`parse_monitors_json`] parsing `hyprctl monitors -j` / `hyprctl monitors all -j`.
pub fn parse_hypr_monitors_json(raw: &str) -> Result<Vec<HyprMonitor>, String> {
    parse_monitors_json(raw)
}

/// Resolves a semantic or connector monitor selector over active (`!disabled`) monitors sorted
/// left-to-right by `(x, y, id)`.
///
/// Supported selectors:
/// - Exact connector name (case-insensitive, e.g. `"DP-3"`, `"eDP-1"`, `"HDMI-A-1"`)
/// - `"external"` | `"secondary"` | `"second"` | `"2nd"`
/// - `"internal"` | `"laptop"` | `"builtin"` | `"built-in"`
/// - `"primary"` | `"main"` | `"first"` | `"1st"`
/// - `"center"` | `"middle"`
/// - `"left"` | `"leftmost"` | `"right"` | `"rightmost"`
/// - `"top"` | `"up"` | `"above"` | `"bottom"` | `"down"` | `"below"`
/// - `"next"` | `"other"` | `"alternate"` | `"prev"` | `"previous"`
pub fn resolve_target_monitor<'a>(
    monitors: &'a [HyprMonitor],
    selector: &str,
    current_monitor: Option<&str>,
) -> Result<&'a HyprMonitor, String> {
    let trimmed = selector.trim();
    if trimmed.is_empty() || trimmed.len() > 64 || trimmed.chars().any(|c| c.is_control()) {
        return Err(format!("invalid monitor selector '{selector}'"));
    }

    let mut active: Vec<&HyprMonitor> = monitors.iter().filter(|m| !m.disabled).collect();
    if active.is_empty() {
        return Err("No active monitors were detected.".to_string());
    }
    active.sort_by(|a, b| {
        a.x.cmp(&b.x)
            .then_with(|| a.y.cmp(&b.y))
            .then_with(|| a.id.cmp(&b.id))
            .then_with(|| a.name.cmp(&b.name))
    });

    // 1. Exact connector match (case-insensitive).
    if let Some(&exact) = active.iter().find(|m| m.name.eq_ignore_ascii_case(trimmed)) {
        return Ok(exact);
    }

    let cur_norm = current_monitor.map(str::trim).filter(|s| !s.is_empty());
    let is_current = |m: &HyprMonitor| cur_norm.is_some_and(|c| m.name.eq_ignore_ascii_case(c));
    let ref_idx = cur_norm
        .and_then(|c| active.iter().position(|m| m.name.eq_ignore_ascii_case(c)))
        .or_else(|| active.iter().position(|m| m.focused));

    let norm = normalize_monitor_selector_keyword(trimmed);
    match norm.as_str() {
        "external" | "secondary" | "second" | "2nd" | "outer" => {
            let externals: Vec<&HyprMonitor> = active
                .iter()
                .copied()
                .filter(|m| !m.is_internal())
                .collect();
            if externals.is_empty() {
                return Err("No external or secondary monitor is currently active.".to_string());
            }
            if externals.len() == active.len() && externals.len() >= 2 && cur_norm.is_none() {
                return Ok(externals
                    .iter()
                    .copied()
                    .find(|m| !m.focused)
                    .or_else(|| externals.iter().copied().find(|m| m.id != 0))
                    .unwrap_or(externals[0]));
            }
            if let Some(other) = externals.iter().copied().find(|m| !is_current(m)) {
                return Ok(other);
            }
            Ok(externals[0])
        }
        "internal" | "laptop" | "builtin" | "built-in" | "built_in" => active
            .iter()
            .copied()
            .find(|m| m.is_internal())
            .ok_or_else(|| "No active internal laptop monitor was found.".to_string()),
        "primary" | "main" | "first" | "1st" => {
            let id_zero_unique = active.iter().filter(|m| m.id == 0).count() == 1;
            let picked = if id_zero_unique {
                active.iter().copied().find(|m| m.id == 0)
            } else {
                None
            };
            Ok(picked
                .or_else(|| active.iter().copied().find(|m| m.is_internal()))
                .unwrap_or(active[0]))
        }
        "focused" | "current" | "active" => Ok(active
            .iter()
            .copied()
            .find(|m| m.focused)
            .unwrap_or(active[0])),
        "center" | "middle" => {
            if active.len() >= 3 {
                Ok(active[active.len() / 2])
            } else if active.len() == 2 {
                let has_internal = active.iter().any(|m| m.is_internal());
                let picked = if has_internal {
                    active
                        .iter()
                        .copied()
                        .find(|m| !m.is_internal())
                        .or_else(|| active.iter().copied().find(|m| !is_current(m)))
                } else {
                    active
                        .iter()
                        .copied()
                        .find(|m| !is_current(m))
                        .or_else(|| active.iter().copied().find(|m| !m.focused))
                };
                Ok(picked.unwrap_or(active[0]))
            } else {
                Ok(active[0])
            }
        }
        "left" | "leftmost" | "l" => Ok(active[0]),
        "right" | "rightmost" | "r" => Ok(active[active.len() - 1]),
        "top" | "up" | "above" | "u" => active
            .iter()
            .copied()
            .min_by_key(|m| (m.y, m.x, m.id))
            .ok_or_else(|| "No active monitors were detected.".to_string()),
        "bottom" | "down" | "below" | "d" => active
            .iter()
            .copied()
            .max_by(|a, b| {
                a.y.cmp(&b.y)
                    .then_with(|| b.x.cmp(&a.x))
                    .then_with(|| b.id.cmp(&a.id))
            })
            .ok_or_else(|| "No active monitors were detected.".to_string()),
        "next" | "other" | "alternate" | "+1" => {
            let idx = ref_idx.unwrap_or(0);
            Ok(active[(idx + 1) % active.len()])
        }
        "prev" | "previous" | "-1" => {
            let idx = ref_idx.unwrap_or(0);
            Ok(active[(idx + active.len() - 1) % active.len()])
        }
        _ => {
            let names: Vec<&str> = active.iter().map(|m| m.name.as_str()).collect();
            Err(format!(
                "Unknown monitor selector '{trimmed}'. Active monitors: {}. Expected a connector name or 'external', 'secondary', 'internal', 'primary', 'center', 'left', 'right', 'top', 'bottom', 'next', 'other', or 'prev'.",
                names.join(", ")
            ))
        }
    }
}

/// Formats a validated Hyprland 0.56.2 Lua `hl.monitor({ ... })` rule matching
/// `/usr/share/omarchy/bin/omarchy-hyprland-monitor-scaling`.
pub fn format_monitor_lua_rule(p: &PlannedMonitorPlacement) -> Result<String, String> {
    if !is_valid_monitor_connector(&p.name) {
        return Err(format!(
            "refusing unsafe monitor connector name '{}'",
            p.name
        ));
    }
    if p.width == 0 || p.height == 0 {
        return Err(format!(
            "invalid resolution {}x{} for monitor '{}'",
            p.width, p.height, p.name
        ));
    }
    if !p.scale.is_finite() || !(0.5..=4.0).contains(&p.scale) {
        return Err(format!(
            "invalid scale {} for monitor '{}'",
            p.scale, p.name
        ));
    }
    if p.transform > 7 {
        return Err(format!(
            "invalid transform {} for monitor '{}' (expected 0..=7)",
            p.transform, p.name
        ));
    }
    let refresh = if p.refresh_rate.is_finite() && p.refresh_rate > 0.0 {
        format_clean_float(p.refresh_rate)
    } else {
        "60".to_string()
    };
    let scale_str = format_clean_float(p.scale);
    let mode = format!("{}x{}@{refresh}", p.width, p.height);
    let pos = format!("{}x{}", p.x, p.y);
    if p.transform != 0 {
        Ok(format!(
            "hl.monitor({{ output = \"{}\", mode = \"{mode}\", position = \"{pos}\", scale = {scale_str}, transform = {} }})",
            p.name, p.transform
        ))
    } else {
        Ok(format!(
            "hl.monitor({{ output = \"{}\", mode = \"{mode}\", position = \"{pos}\", scale = {scale_str} }})",
            p.name
        ))
    }
}

/// Formats a validated legacy Hyprland `hyprctl keyword monitor ...` specification
/// (`<name>,<w>x<h>@<hz>,<x>x<y>,<scale>[,transform,<t>]`) preserving exact mode, position,
/// scale, and transform.
pub fn format_monitor_keyword_rule(p: &PlannedMonitorPlacement) -> Result<String, String> {
    if !is_valid_monitor_connector(&p.name) {
        return Err(format!(
            "refusing unsafe monitor connector name '{}'",
            p.name
        ));
    }
    if p.width == 0 || p.height == 0 {
        return Err(format!(
            "invalid resolution {}x{} for monitor '{}'",
            p.width, p.height, p.name
        ));
    }
    if !p.scale.is_finite() || !(0.5..=4.0).contains(&p.scale) {
        return Err(format!(
            "invalid scale {} for monitor '{}'",
            p.scale, p.name
        ));
    }
    if p.transform > 7 {
        return Err(format!(
            "invalid transform {} for monitor '{}' (expected 0..=7)",
            p.transform, p.name
        ));
    }
    let refresh = if p.refresh_rate.is_finite() && p.refresh_rate > 0.0 {
        format_clean_float(p.refresh_rate)
    } else {
        "60".to_string()
    };
    let scale_str = format_clean_float(p.scale);
    let mode = format!("{}x{}@{refresh}", p.width, p.height);
    let pos = format!("{}x{}", p.x, p.y);
    if p.transform != 0 {
        Ok(format!(
            "{},{mode},{pos},{scale_str},transform,{}",
            p.name, p.transform
        ))
    } else {
        Ok(format!("{},{mode},{pos},{scale_str}", p.name))
    }
}

async fn apply_monitor_placement(p: &PlannedMonitorPlacement) -> Result<String, String> {
    let lua_rule = format_monitor_lua_rule(p)?;
    if run_hyprctl_eval(&lua_rule).await.is_ok() {
        return Ok(lua_rule);
    }
    let kw_rule = format_monitor_keyword_rule(p)?;
    let out = run_argv(
        "hyprctl",
        &["--", "keyword", "monitor", &kw_rule],
        SHORT_CMD_TIMEOUT,
    )
    .await?;
    if !out.success {
        let detail = first_non_empty(&[&out.stderr, &out.stdout])
            .unwrap_or("hyprctl keyword monitor failed");
        return Err(format!("hyprctl keyword monitor failed: {detail}"));
    }
    let trimmed = out.stdout.trim();
    if trimmed.to_ascii_lowercase().starts_with("error") {
        return Err(format!("hyprctl keyword monitor returned error: {trimmed}"));
    }
    Ok(kw_rule)
}

fn clean_hypr_scale_step(scale: f64, width: u32, height: u32) -> f64 {
    if width == 0 || height == 0 || !scale.is_finite() {
        return scale.clamp(0.5, 4.0);
    }
    fn gcd(mut a: u64, mut b: u64) -> u64 {
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a
    }
    let g = gcd(u64::from(width) * 120, u64::from(height) * 120);
    if g == 0 {
        return scale.clamp(0.5, 4.0);
    }
    let mut k = ((scale * 120.0) + 0.5).floor().max(60.0) as u64;
    if k > g {
        k = g;
    }
    while k <= g && !g.is_multiple_of(k) {
        k += 1;
    }
    (k as f64 / 120.0).clamp(0.5, 4.0)
}

/// Computes the next higher or lower Hyprland-clean scale factor for a monitor using Omarchy's
/// standard preset ladder (`1.0, 1.25, 1.6, 2.0, 3.0, 4.0`).
pub fn compute_stepped_monitor_scale(monitor: &MonitorInfo, up: bool) -> f64 {
    const PRESETS: &[f64] = &[1.0, 1.25, 1.6, 2.0, 3.0, 4.0];
    let current = if monitor.scale.is_finite() && monitor.scale > 0.0 {
        monitor.scale
    } else {
        1.0
    };
    let mut steps: Vec<f64> = Vec::with_capacity(PRESETS.len());
    for &preset in PRESETS {
        let eff = clean_hypr_scale_step(preset, monitor.width, monitor.height);
        if steps.last().is_none_or(|&prev| (eff - prev).abs() > 1e-4) {
            steps.push(eff);
        }
    }
    if steps.is_empty() {
        return current.clamp(0.5, 4.0);
    }
    if up {
        steps
            .iter()
            .copied()
            .find(|&s| s > current + 0.01)
            .unwrap_or(*steps.last().unwrap())
    } else {
        steps
            .iter()
            .copied()
            .rev()
            .find(|&s| s < current - 0.01)
            .unwrap_or(steps[0])
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PlannedMonitorScale {
    pub monitor_name: String,
    pub is_focused: bool,
    pub previous_scale: f64,
    pub new_scale: f64,
    pub placement: PlannedMonitorPlacement,
}

/// Pure planner for `monitor_control(action="scale", monitor=..., value=...)`.
///
/// Resolves `selector` via [`resolve_target_monitor`] over active monitors and builds a
/// [`PlannedMonitorPlacement`] preserving the exact target monitor's mode, position, and transform.
pub fn plan_monitor_scale_placement(
    monitors: &[MonitorInfo],
    selector: &str,
    arg: &MonitorScaleArg,
) -> Result<PlannedMonitorScale, String> {
    let target = resolve_target_monitor(monitors, selector, None)?;
    if !is_valid_monitor_connector(&target.name) {
        return Err(format!("unsafe monitor connector name '{}'", target.name));
    }
    let new_scale = match *arg {
        MonitorScaleArg::Up => compute_stepped_monitor_scale(target, true),
        MonitorScaleArg::Down => compute_stepped_monitor_scale(target, false),
        MonitorScaleArg::Numeric(scale) => scale,
    };
    let placement = PlannedMonitorPlacement {
        name: target.name.clone(),
        width: target.width,
        height: target.height,
        refresh_rate: target.refresh_rate,
        x: target.x,
        y: target.y,
        scale: new_scale,
        transform: target.transform,
    };
    Ok(PlannedMonitorScale {
        monitor_name: target.name.clone(),
        is_focused: target.focused,
        previous_scale: target.scale,
        new_scale,
        placement,
    })
}

fn resolve_arrange_monitor_index(
    active: &[&MonitorInfo],
    active_owned: &[MonitorInfo],
    selector: &str,
) -> Result<usize, String> {
    let target = resolve_target_monitor(active_owned, selector, None)?;
    active
        .iter()
        .position(|m| m.name.eq_ignore_ascii_case(&target.name))
        .ok_or_else(|| format!("monitor '{selector}' was not found among active displays"))
}

fn pick_default_target_and_anchor(active: &[&MonitorInfo]) -> (usize, usize) {
    // Prefer external as movable target and internal as anchor when both exist.
    if let (Some(ext), Some(int)) = (
        active.iter().position(|m| !m.is_internal()),
        active.iter().position(|m| m.is_internal()),
    ) {
        return (ext, int);
    }
    // Otherwise use non-focused as target and focused as anchor.
    if let Some(focused) = active.iter().position(|m| m.focused) {
        let other = (0..active.len()).find(|&i| i != focused).unwrap_or(0);
        return (other, focused);
    }
    (1, 0)
}

fn order_with_pair_first(
    active: &[&MonitorInfo],
    first_idx: usize,
    second_idx: usize,
) -> Vec<usize> {
    let mut order = Vec::with_capacity(active.len());
    order.push(first_idx);
    if second_idx != first_idx {
        order.push(second_idx);
    }
    for i in 0..active.len() {
        if !order.contains(&i) {
            order.push(i);
        }
    }
    order
}

/// Pure monitor arrangement planner.
///
/// Supports `direction`:
/// - `"swap"` (or `"swap_sides"`): reverses current left-to-right (or top-to-bottom if stacked
///   vertically) ordering.
/// - `"left_to_right"`: places `[monitor, relative_to, ...]` left-to-right (or `[internal, external]`
///   when selectors are omitted).
/// - `"right_to_left"`: places `[relative_to, monitor, ...]` left-to-right (or `[external, internal]`
///   when selectors are omitted).
/// - `"left"` / `"left_of"`: places `monitor` (defaulting to external) to the left of `relative_to`.
/// - `"right"` / `"right_of"`: places `monitor` (defaulting to external) to the right of `relative_to`.
/// - `"above"` / `"top"`: stacks `monitor` (defaulting to external) above `relative_to`.
/// - `"below"` / `"bottom"`: stacks `monitor` (defaulting to external) below `relative_to`.
pub fn plan_monitor_positions(
    monitors: &[MonitorInfo],
    direction: &str,
    target_monitor: Option<&str>,
    relative_to: Option<&str>,
) -> Result<Vec<PlannedMonitorPlacement>, String> {
    let active: Vec<&MonitorInfo> = monitors
        .iter()
        .filter(|m| !m.disabled && m.mirror_of.is_none())
        .collect();

    if active.len() < 2 {
        return Err(
            "Need at least two active non-mirrored monitors to arrange monitor layout.".to_string(),
        );
    }

    for m in &active {
        if !is_valid_monitor_connector(&m.name) {
            return Err(format!("unsafe monitor connector name '{}'", m.name));
        }
    }

    let dir = direction.trim().to_ascii_lowercase();
    let (default_target, default_anchor) = pick_default_target_and_anchor(&active);
    let active_owned: Vec<MonitorInfo> = active.iter().map(|m| (*m).clone()).collect();

    let resolved_target = match target_monitor.map(str::trim).filter(|s| !s.is_empty()) {
        Some(sel) => Some(resolve_arrange_monitor_index(&active, &active_owned, sel)?),
        None => None,
    };
    let resolved_rel = match relative_to.map(str::trim).filter(|s| !s.is_empty()) {
        Some(sel) => Some(resolve_arrange_monitor_index(&active, &active_owned, sel)?),
        None => None,
    };

    if let (Some(t), Some(r)) = (resolved_target, resolved_rel) {
        if t == r {
            return Err("monitor and relative_to cannot refer to the same display".to_string());
        }
    }

    let (vertical, ordered_indices): (bool, Vec<usize>) = match dir.as_str() {
        "swap" | "swap_sides" | "flip" | "reverse" => {
            let min_x = active.iter().map(|m| m.x).min().unwrap_or(0);
            let max_x = active.iter().map(|m| m.x).max().unwrap_or(0);
            let min_y = active.iter().map(|m| m.y).min().unwrap_or(0);
            let max_y = active.iter().map(|m| m.y).max().unwrap_or(0);
            let is_vertical = (max_y - min_y) > (max_x - min_x);

            let mut idxs: Vec<usize> = (0..active.len()).collect();
            if is_vertical {
                idxs.sort_by(|&a, &b| {
                    active[a]
                        .y
                        .cmp(&active[b].y)
                        .then_with(|| active[a].x.cmp(&active[b].x))
                        .then_with(|| active[a].name.cmp(&active[b].name))
                });
            } else {
                idxs.sort_by(|&a, &b| {
                    active[a]
                        .x
                        .cmp(&active[b].x)
                        .then_with(|| active[a].y.cmp(&active[b].y))
                        .then_with(|| active[a].name.cmp(&active[b].name))
                });
            }
            idxs.reverse();
            (is_vertical, idxs)
        }
        "left_to_right" => {
            let order = match (resolved_target, resolved_rel) {
                (Some(t), Some(r)) => order_with_pair_first(&active, t, r),
                (Some(t), None) => {
                    let other = (0..active.len()).find(|&i| i != t).unwrap_or(0);
                    order_with_pair_first(&active, t, other)
                }
                (None, Some(r)) => {
                    let other = (0..active.len()).find(|&i| i != r).unwrap_or(0);
                    order_with_pair_first(&active, other, r)
                }
                (None, None) => {
                    // Internal on the left, external on the right; otherwise deterministic by name.
                    if let (Some(int), Some(ext)) = (
                        active.iter().position(|m| m.is_internal()),
                        active.iter().position(|m| !m.is_internal()),
                    ) {
                        order_with_pair_first(&active, int, ext)
                    } else {
                        let mut idxs: Vec<usize> = (0..active.len()).collect();
                        idxs.sort_by(|&a, &b| active[a].name.cmp(&active[b].name));
                        idxs
                    }
                }
            };
            (false, order)
        }
        "right_to_left" => {
            let order = match (resolved_target, resolved_rel) {
                (Some(t), Some(r)) => order_with_pair_first(&active, r, t),
                (Some(t), None) => {
                    let other = (0..active.len()).find(|&i| i != t).unwrap_or(0);
                    order_with_pair_first(&active, other, t)
                }
                (None, Some(r)) => {
                    let other = (0..active.len()).find(|&i| i != r).unwrap_or(0);
                    order_with_pair_first(&active, r, other)
                }
                (None, None) => {
                    // External on the left, internal on the right; otherwise reverse name order.
                    if let (Some(ext), Some(int)) = (
                        active.iter().position(|m| !m.is_internal()),
                        active.iter().position(|m| m.is_internal()),
                    ) {
                        order_with_pair_first(&active, ext, int)
                    } else {
                        let mut idxs: Vec<usize> = (0..active.len()).collect();
                        idxs.sort_by(|&a, &b| active[b].name.cmp(&active[a].name));
                        idxs
                    }
                }
            };
            (false, order)
        }
        "left" | "left_of" => {
            let t = resolved_target.unwrap_or(default_target);
            let r = resolved_rel.unwrap_or_else(|| {
                if default_anchor != t {
                    default_anchor
                } else {
                    (0..active.len()).find(|&i| i != t).unwrap_or(0)
                }
            });
            (false, order_with_pair_first(&active, t, r))
        }
        "right" | "right_of" => {
            let t = resolved_target.unwrap_or(default_target);
            let r = resolved_rel.unwrap_or_else(|| {
                if default_anchor != t {
                    default_anchor
                } else {
                    (0..active.len()).find(|&i| i != t).unwrap_or(0)
                }
            });
            (false, order_with_pair_first(&active, r, t))
        }
        "above" | "top" => {
            let t = resolved_target.unwrap_or(default_target);
            let r = resolved_rel.unwrap_or_else(|| {
                if default_anchor != t {
                    default_anchor
                } else {
                    (0..active.len()).find(|&i| i != t).unwrap_or(0)
                }
            });
            (true, order_with_pair_first(&active, t, r))
        }
        "below" | "bottom" => {
            let t = resolved_target.unwrap_or(default_target);
            let r = resolved_rel.unwrap_or_else(|| {
                if default_anchor != t {
                    default_anchor
                } else {
                    (0..active.len()).find(|&i| i != t).unwrap_or(0)
                }
            });
            (true, order_with_pair_first(&active, r, t))
        }
        other => {
            return Err(format!(
                "invalid monitor arrange direction '{other}': expected 'swap', 'left_to_right', 'right_to_left', 'left', 'right', 'above', or 'below'"
            ));
        }
    };

    let mut placements = Vec::with_capacity(ordered_indices.len());
    let mut cursor_x: i32 = 0;
    let mut cursor_y: i32 = 0;

    for idx in ordered_indices {
        let m = active[idx];
        let (logical_w, logical_h) = m.logical_size();
        placements.push(PlannedMonitorPlacement {
            name: m.name.clone(),
            width: m.width,
            height: m.height,
            refresh_rate: m.refresh_rate,
            x: cursor_x,
            y: cursor_y,
            scale: if m.scale.is_finite() && m.scale > 0.0 {
                m.scale
            } else {
                1.0
            },
            transform: m.transform,
        });
        if vertical {
            cursor_y = cursor_y.saturating_add(logical_h);
        } else {
            cursor_x = cursor_x.saturating_add(logical_w);
        }
    }

    Ok(placements)
}

fn hypr_direct_focus_direction(raw: &str) -> Option<(&'static str, &'static str)> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "left" | "l" => Some(("l", "left monitor")),
        "right" | "r" => Some(("r", "right monitor")),
        "up" | "u" | "above" => Some(("u", "upper monitor")),
        "down" | "d" | "below" => Some(("d", "lower monitor")),
        "next" | "+1" => Some(("+1", "next monitor")),
        "previous" | "prev" | "-1" => Some(("-1", "previous monitor")),
        _ => None,
    }
}

/// Formats an honest summary for runtime-only `monitor_control` (`arrange` / `swap_sides`).
///
/// Direct `hl.monitor` / `hyprctl keyword monitor` changes take effect immediately for the
/// current session without modifying `~/.config/hypr/monitors.lua`, so they do not persist
/// across Hyprland config reloads (including subsequent `omarchy hyprland monitor scaling` writes).
pub fn format_monitor_arrange_summary(placements: &[PlannedMonitorPlacement]) -> String {
    let is_vertical = placements.len() >= 2 && placements[1].y > placements[0].y;
    const RUNTIME_SUFFIX: &str =
        "(applied for this session only; not persisted across Hyprland reloads)";
    if placements.len() == 2 {
        if is_vertical {
            format!(
                "Arranged monitors vertically: {} is on top and {} is below {RUNTIME_SUFFIX}.",
                placements[0].name, placements[1].name
            )
        } else {
            format!(
                "Arranged monitors: {} is now on the left and {} is on the right {RUNTIME_SUFFIX}.",
                placements[0].name, placements[1].name
            )
        }
    } else {
        let names: Vec<&str> = placements.iter().map(|p| p.name.as_str()).collect();
        let axis = if is_vertical {
            "top to bottom"
        } else {
            "left to right"
        };
        format!(
            "Arranged monitors ({axis}): {} {RUNTIME_SUFFIX}.",
            names.join(", ")
        )
    }
}

/// Formats a monitor scale summary comparing any requested numeric scale against the actual
/// post-scaling value reported by `hyprctl monitors -j`. Returns `(summary, was_rounded)`.
pub fn format_monitor_scale_summary(
    monitor_name: Option<&str>,
    arg: &MonitorScaleArg,
    actual_scale: Option<f64>,
    runtime_only: bool,
) -> (String, bool) {
    let target = monitor_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("focused monitor");
    let valid_actual = actual_scale.filter(|s| s.is_finite() && *s > 0.0);

    match *arg {
        MonitorScaleArg::Numeric(requested) => {
            let req_s = format_clean_float(requested);
            if let Some(actual) = valid_actual {
                let act_s = format_clean_float(actual);
                let rounded = (actual - requested).abs() > 0.005;
                let summary = match (rounded, runtime_only) {
                    (true, false) => format!(
                        "Set {target} scale to {act_s}x (requested {req_s}x, rounded by Omarchy)."
                    ),
                    (true, true) => format!(
                        "Set {target} scale to {act_s}x (requested {req_s}x, rounded by Hyprland; applied for this session only, not persisted across Hyprland reloads)."
                    ),
                    (false, false) => format!("Set {target} scale to {act_s}x."),
                    (false, true) => format!(
                        "Set {target} scale to {act_s}x (applied for this session only; not persisted across Hyprland reloads)."
                    ),
                };
                (summary, rounded)
            } else if runtime_only {
                (
                    format!(
                        "Set {target} scale to {req_s}x (applied for this session only; not persisted across Hyprland reloads)."
                    ),
                    false,
                )
            } else {
                (format!("Set {target} scale to {req_s}x."), false)
            }
        }
        MonitorScaleArg::Up => {
            let summary = match (valid_actual, runtime_only) {
                (Some(a), false) => {
                    format!("Increased {target} scale to {}x.", format_clean_float(a))
                }
                (Some(a), true) => format!(
                    "Increased {target} scale to {}x (applied for this session only; not persisted across Hyprland reloads).",
                    format_clean_float(a)
                ),
                (None, false) => format!("Increased {target} scale."),
                (None, true) => format!(
                    "Increased {target} scale (applied for this session only; not persisted across Hyprland reloads)."
                ),
            };
            (summary, false)
        }
        MonitorScaleArg::Down => {
            let summary = match (valid_actual, runtime_only) {
                (Some(a), false) => {
                    format!("Decreased {target} scale to {}x.", format_clean_float(a))
                }
                (Some(a), true) => format!(
                    "Decreased {target} scale to {}x (applied for this session only; not persisted across Hyprland reloads).",
                    format_clean_float(a)
                ),
                (None, false) => format!("Decreased {target} scale."),
                (None, true) => format!(
                    "Decreased {target} scale (applied for this session only; not persisted across Hyprland reloads)."
                ),
            };
            (summary, false)
        }
    }
}

async fn query_actual_monitor_scale(target_name: Option<&str>) -> (Option<String>, Option<f64>) {
    let Ok(raw) = read_hyprctl_json(&["monitors", "-j"]).await else {
        return (target_name.map(ToOwned::to_owned), None);
    };
    let Ok(monitors) = parse_monitors_json(&raw) else {
        return (target_name.map(ToOwned::to_owned), None);
    };
    let matched = if let Some(name) = target_name {
        monitors
            .iter()
            .find(|m| m.name.eq_ignore_ascii_case(name))
            .or_else(|| monitors.iter().find(|m| m.focused && !m.disabled))
    } else {
        monitors
            .iter()
            .find(|m| m.focused && !m.disabled)
            .or_else(|| monitors.iter().find(|m| !m.disabled))
    };
    match matched {
        Some(m) => (Some(m.name.clone()), Some(m.scale)),
        None => (target_name.map(ToOwned::to_owned), None),
    }
}

/// Executes `monitor_control` actions (`list`, `swap_sides`, `arrange`, `scale`, `mirror`,
/// `internal`, `focus`) against Hyprland 0.56.2 Lua APIs and Omarchy monitor scripts.
pub async fn exec_monitor_control(args: &Value) -> ActionOutcome {
    let action = required_str(args, "action")?.to_ascii_lowercase();
    match action.as_str() {
        "list" => {
            let raw = read_hyprctl_json(&["monitors", "all", "-j"]).await?;
            let mut monitors = parse_monitors_json(&raw)?;
            monitors.sort_by(|a, b| {
                a.disabled
                    .cmp(&b.disabled)
                    .then_with(|| a.x.cmp(&b.x))
                    .then_with(|| a.y.cmp(&b.y))
                    .then_with(|| a.name.cmp(&b.name))
            });

            let active_count = monitors.iter().filter(|m| !m.disabled).count();
            let descriptions: Vec<String> = monitors
                .iter()
                .map(|m| {
                    let mut tags = Vec::new();
                    if m.disabled {
                        tags.push("disabled");
                    } else if m.mirror_of.is_some() {
                        tags.push("mirrored");
                    } else if m.focused {
                        tags.push("focused");
                    }
                    let scale = format_clean_float(m.scale);
                    if tags.is_empty() {
                        format!("{} ({}x{} at {}x)", m.name, m.width, m.height, scale)
                    } else {
                        format!(
                            "{} ({}x{} at {}x, {})",
                            m.name,
                            m.width,
                            m.height,
                            scale,
                            tags.join(", ")
                        )
                    }
                })
                .collect();

            let summary = if monitors.is_empty() {
                "No monitors detected.".to_string()
            } else if monitors.len() == 1 {
                format!("1 monitor connected: {}.", descriptions[0])
            } else {
                format!(
                    "{} monitors connected ({active_count} active), left to right: {}.",
                    monitors.len(),
                    descriptions.join(", ")
                )
            };

            let items: Vec<Value> = monitors
                .iter()
                .map(|m| {
                    let (lw, lh) = m.logical_size();
                    json!({
                        "id": m.id,
                        "name": m.name,
                        "width": m.width,
                        "height": m.height,
                        "logical_width": lw,
                        "logical_height": lh,
                        "refresh_rate": m.refresh_rate,
                        "x": m.x,
                        "y": m.y,
                        "scale": m.scale,
                        "transform": m.transform,
                        "focused": m.focused,
                        "disabled": m.disabled,
                        "mirror_of": m.mirror_of,
                        "active_workspace_id": m.active_workspace_id,
                        "is_internal": m.is_internal(),
                    })
                })
                .collect();

            Ok((
                summary,
                Some(json!({
                    "count": monitors.len(),
                    "active_count": active_count,
                    "monitors": items
                })),
            ))
        }
        "swap_sides" | "arrange" => {
            let direction = optional_str(args, "direction").unwrap_or("swap");
            let target_monitor = optional_str(args, "monitor");
            let relative_to = optional_str(args, "relative_to");

            let raw = read_hyprctl_json(&["monitors", "all", "-j"]).await?;
            let monitors = parse_monitors_json(&raw)?;
            let placements =
                plan_monitor_positions(&monitors, direction, target_monitor, relative_to)?;

            // Validate and format ALL Lua monitor rules BEFORE mutating any display.
            let _validated_rules: Vec<String> = placements
                .iter()
                .map(format_monitor_lua_rule)
                .collect::<Result<Vec<_>, _>>()?;
            let mut applied_rules = Vec::with_capacity(placements.len());
            for placement in &placements {
                let applied = apply_monitor_placement(placement).await?;
                applied_rules.push(applied);
            }

            let summary = format_monitor_arrange_summary(&placements);

            Ok((
                summary,
                Some(json!({
                    "direction": direction,
                    "placements": placements,
                    "rules": applied_rules,
                    "persisted": false,
                    "runtime_only": true
                })),
            ))
        }
        "scale" => {
            let val = args
                .get("value")
                .ok_or_else(|| "missing required argument 'value' for monitor scale".to_string())?;
            let parsed = validate_monitor_scale_value(val)?;
            if let Some(selector) = optional_str(args, "monitor") {
                validate_monitor_selector(selector)?;
                let raw = read_hyprctl_json(&["monitors", "all", "-j"]).await?;
                let monitors = parse_monitors_json(&raw)?;
                let planned = plan_monitor_scale_placement(&monitors, selector, &parsed)?;
                let mon_name = planned.monitor_name.clone();

                if planned.is_focused {
                    match parsed {
                        MonitorScaleArg::Up => {
                            run_omarchy_checked(
                                &["hyprland", "monitor", "scaling", "up"],
                                CMD_TIMEOUT,
                            )
                            .await?;
                            let (_, actual_scale) = query_actual_monitor_scale(Some(&mon_name)).await;
                            let (summary, rounded) = format_monitor_scale_summary(
                                Some(&mon_name),
                                &parsed,
                                actual_scale,
                                false,
                            );
                            return Ok((
                                summary,
                                Some(json!({
                                    "monitor": mon_name,
                                    "selector": selector,
                                    "value": "up",
                                    "actual_scale": actual_scale,
                                    "rounded": rounded,
                                    "persisted": true,
                                    "runtime_only": false
                                })),
                            ));
                        }
                        MonitorScaleArg::Down => {
                            run_omarchy_checked(
                                &["hyprland", "monitor", "scaling", "down"],
                                CMD_TIMEOUT,
                            )
                            .await?;
                            let (_, actual_scale) = query_actual_monitor_scale(Some(&mon_name)).await;
                            let (summary, rounded) = format_monitor_scale_summary(
                                Some(&mon_name),
                                &parsed,
                                actual_scale,
                                false,
                            );
                            return Ok((
                                summary,
                                Some(json!({
                                    "monitor": mon_name,
                                    "selector": selector,
                                    "value": "down",
                                    "actual_scale": actual_scale,
                                    "rounded": rounded,
                                    "persisted": true,
                                    "runtime_only": false
                                })),
                            ));
                        }
                        MonitorScaleArg::Numeric(scale) if scale >= 1.0 => {
                            let s = format_clean_float(scale);
                            run_omarchy_checked(
                                &["hyprland", "monitor", "scaling", &s],
                                CMD_TIMEOUT,
                            )
                            .await?;
                            let (_, actual_scale) = query_actual_monitor_scale(Some(&mon_name)).await;
                            let (summary, rounded) = format_monitor_scale_summary(
                                Some(&mon_name),
                                &parsed,
                                actual_scale,
                                false,
                            );
                            return Ok((
                                summary,
                                Some(json!({
                                    "monitor": mon_name,
                                    "selector": selector,
                                    "value": actual_scale.unwrap_or(scale),
                                    "requested_scale": scale,
                                    "actual_scale": actual_scale,
                                    "rounded": rounded,
                                    "persisted": true,
                                    "runtime_only": false
                                })),
                            ));
                        }
                        MonitorScaleArg::Numeric(_) => {}
                    }
                }

                // Target is a non-focused display (or sub-1.0 scale): rescale ONLY the
                // requested monitor directly via `hl.monitor` / `hyprctl keyword monitor`
                // preserving its exact current mode, position, and transform (runtime-only).
                let applied_rule = apply_monitor_placement(&planned.placement).await?;
                let (_, actual_scale) = query_actual_monitor_scale(Some(&mon_name)).await;
                let (summary, rounded) = format_monitor_scale_summary(
                    Some(&mon_name),
                    &parsed,
                    actual_scale.or(Some(planned.new_scale)),
                    true,
                );
                return Ok((
                    summary,
                    Some(json!({
                        "monitor": mon_name,
                        "selector": selector,
                        "previous_scale": planned.previous_scale,
                        "value": actual_scale.unwrap_or(planned.new_scale),
                        "requested_scale": planned.new_scale,
                        "actual_scale": actual_scale,
                        "rounded": rounded,
                        "rule": applied_rule,
                        "persisted": false,
                        "runtime_only": true
                    })),
                ));
            }

            match parsed {
                MonitorScaleArg::Up => {
                    run_omarchy_checked(&["hyprland", "monitor", "scaling", "up"], CMD_TIMEOUT)
                        .await?;
                    let (actual_name, actual_scale) = query_actual_monitor_scale(None).await;
                    let (summary, rounded) = format_monitor_scale_summary(
                        actual_name.as_deref(),
                        &parsed,
                        actual_scale,
                        false,
                    );
                    Ok((
                        summary,
                        Some(json!({
                            "monitor": actual_name,
                            "value": "up",
                            "actual_scale": actual_scale,
                            "rounded": rounded,
                            "persisted": true,
                            "runtime_only": false
                        })),
                    ))
                }
                MonitorScaleArg::Down => {
                    run_omarchy_checked(&["hyprland", "monitor", "scaling", "down"], CMD_TIMEOUT)
                        .await?;
                    let (actual_name, actual_scale) = query_actual_monitor_scale(None).await;
                    let (summary, rounded) = format_monitor_scale_summary(
                        actual_name.as_deref(),
                        &parsed,
                        actual_scale,
                        false,
                    );
                    Ok((
                        summary,
                        Some(json!({
                            "monitor": actual_name,
                            "value": "down",
                            "actual_scale": actual_scale,
                            "rounded": rounded,
                            "persisted": true,
                            "runtime_only": false
                        })),
                    ))
                }
                MonitorScaleArg::Numeric(scale) if scale >= 1.0 => {
                    let s = format_clean_float(scale);
                    run_omarchy_checked(&["hyprland", "monitor", "scaling", &s], CMD_TIMEOUT)
                        .await?;
                    let (actual_name, actual_scale) = query_actual_monitor_scale(None).await;
                    let (summary, rounded) = format_monitor_scale_summary(
                        actual_name.as_deref(),
                        &parsed,
                        actual_scale,
                        false,
                    );
                    Ok((
                        summary,
                        Some(json!({
                            "monitor": actual_name,
                            "value": actual_scale.unwrap_or(scale),
                            "requested_scale": scale,
                            "actual_scale": actual_scale,
                            "rounded": rounded,
                            "persisted": true,
                            "runtime_only": false
                        })),
                    ))
                }
                MonitorScaleArg::Numeric(scale) => {
                    // `omarchy-hyprland-monitor-scaling` clamps at 1..=4; handle validated 0.5..1.0
                    // directly via `hl.monitor` eval on the focused monitor (runtime-only).
                    let raw = read_hyprctl_json(&["monitors", "all", "-j"]).await?;
                    let monitors = parse_monitors_json(&raw)?;
                    let focused = monitors
                        .iter()
                        .find(|m| m.focused && !m.disabled)
                        .or_else(|| monitors.iter().find(|m| !m.disabled))
                        .ok_or_else(|| "no active monitor found to scale".to_string())?;
                    let placement = PlannedMonitorPlacement {
                        name: focused.name.clone(),
                        width: focused.width,
                        height: focused.height,
                        refresh_rate: focused.refresh_rate,
                        x: focused.x,
                        y: focused.y,
                        scale,
                        transform: focused.transform,
                    };
                    let rule = apply_monitor_placement(&placement).await?;
                    let (_, actual_scale) = query_actual_monitor_scale(Some(&focused.name)).await;
                    let (summary, rounded) = format_monitor_scale_summary(
                        Some(&focused.name),
                        &parsed,
                        actual_scale.or(Some(scale)),
                        true,
                    );
                    Ok((
                        summary,
                        Some(json!({
                            "monitor": focused.name,
                            "value": actual_scale.unwrap_or(scale),
                            "requested_scale": scale,
                            "actual_scale": actual_scale,
                            "rounded": rounded,
                            "rule": rule,
                            "persisted": false,
                            "runtime_only": true
                        })),
                    ))
                }
            }
        }
        "mirror" => {
            let state = validate_toggle_state(optional_str(args, "state"))?;
            run_omarchy_checked(
                &["hyprland", "monitor", "internal", "mirror", state],
                CMD_TIMEOUT,
            )
            .await?;
            let summary = match state {
                "on" => "Enabled monitor mirroring.",
                "off" => "Disabled monitor mirroring and restored extended displays.",
                _ => "Toggled monitor mirroring.",
            };
            Ok((summary.to_string(), Some(json!({ "state": state }))))
        }
        "internal" => {
            let state = validate_toggle_state(optional_str(args, "state"))?;
            run_omarchy_checked(&["hyprland", "monitor", "internal", state], CMD_TIMEOUT).await?;
            let summary = match state {
                "on" => "Enabled the built-in laptop display.",
                "off" => "Disabled the built-in laptop display.",
                _ => "Toggled the built-in laptop display.",
            };
            Ok((summary.to_string(), Some(json!({ "state": state }))))
        }
        "focus" => {
            let explicit_monitor = optional_str(args, "monitor");
            let direction_arg = optional_str(args, "direction");
            let selector = explicit_monitor.or(direction_arg).ok_or_else(|| {
                "missing required argument 'monitor' or 'direction' for monitor focus".to_string()
            })?;
            validate_monitor_selector(selector)?;

            let direct = if explicit_monitor.is_none() {
                hypr_direct_focus_direction(selector)
            } else {
                None
            };
            if let Some((target, label)) = direct {
                let lua = format!("hl.dsp.focus({{ monitor = \"{target}\" }})");
                hypr_dispatch_lua_or_legacy(&lua, &["focusmonitor", target]).await?;
                return Ok((
                    format!("Focused the {label}."),
                    Some(json!({ "direction": selector, "target": target })),
                ));
            }

            let raw = read_hyprctl_json(&["monitors", "-j"]).await?;
            let monitors = parse_monitors_json(&raw)?;
            let target = resolve_target_monitor(&monitors, selector, None)?;
            if !is_valid_monitor_connector(&target.name) {
                return Err(format!("unsafe monitor connector name '{}'", target.name));
            }
            let lua = format!("hl.dsp.focus({{ monitor = \"{}\" }})", target.name);
            hypr_dispatch_lua_or_legacy(&lua, &["focusmonitor", &target.name]).await?;
            Ok((
                format!("Focused {}.", target.name),
                Some(json!({
                    "selector": selector,
                    "monitor": target.name,
                    "target": target.name,
                    "workspace": target.active_workspace_id,
                    "is_internal": target.is_internal(),
                })),
            ))
        }
        other => Err(format!(
            "invalid monitor_control action '{other}': expected 'list', 'swap_sides', 'arrange', 'scale', 'mirror', 'internal', or 'focus'"
        )),
    }
}

// ============================================================================
// 3. Window Arrangement (`window_arrange`)
// ============================================================================

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct HyprWorkspaceRefInfo {
    #[serde(default)]
    pub id: i64,
    #[serde(default)]
    pub name: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct HyprClientInfo {
    #[serde(default)]
    pub address: String,
    #[serde(default)]
    pub mapped: bool,
    #[serde(default)]
    pub hidden: bool,
    #[serde(default)]
    pub class: String,
    #[serde(default)]
    pub initial_class: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub initial_title: String,
    #[serde(default)]
    pub workspace: HyprWorkspaceRefInfo,
    #[serde(default)]
    pub monitor: Option<i64>,
    #[serde(default)]
    pub floating: bool,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub fullscreen: i64,
    #[serde(default)]
    pub fullscreen_client: i64,
    #[serde(default, rename = "focusHistoryID", alias = "focusHistoryId")]
    pub focus_history_id: i64,
}

/// Validates a Hyprland window hex address strictly matching `^0x[0-9a-fA-F]+$`.
pub fn is_valid_window_address(addr: &str) -> bool {
    let Some(hex) = addr.strip_prefix("0x") else {
        return false;
    };
    !hex.is_empty() && hex.len() <= 32 && hex.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Parses `hyprctl clients -j` JSON output.
pub fn parse_hypr_clients_json(raw: &str) -> Result<Vec<HyprClientInfo>, String> {
    serde_json::from_str::<Vec<HyprClientInfo>>(raw)
        .map_err(|e| format!("failed to parse hyprctl clients JSON: {e}"))
}

/// Parses `hyprctl activewindow -j` JSON output into an active [`HyprClientInfo`].
/// Returns an error if no window is currently focused (empty `{}` or invalid address).
pub fn parse_active_window_json(raw: &str) -> Result<HyprClientInfo, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "{}" || trimmed == "null" {
        return Err("No active window is currently focused.".to_string());
    }
    let client = serde_json::from_str::<HyprClientInfo>(trimmed)
        .map_err(|e| format!("failed to parse hyprctl activewindow JSON: {e}"))?;
    if !is_valid_window_address(&client.address) {
        return Err("No active window is currently focused.".to_string());
    }
    Ok(client)
}

fn expand_app_alias_terms(requested: &str) -> Vec<String> {
    let trimmed = requested.trim();
    let lower = trimmed.to_ascii_lowercase();
    let stripped = lower
        .strip_prefix("my ")
        .or_else(|| lower.strip_prefix("the "))
        .unwrap_or(&lower)
        .trim();

    let extras: &[&str] = match stripped {
        "browser" | "web browser" | "web" => &[
            "brave", "chromium", "firefox", "chrome", "zen", "vivaldi", "arc",
        ],
        "terminal" | "shell" | "console" | "term" => &[
            "ghostty",
            "alacritty",
            "kitty",
            "foot",
            "wezterm",
            "org.omarchy.agent",
        ],
        "files" | "file manager" | "finder" | "nautilus" => &[
            "org.gnome.nautilus",
            "nautilus",
            "thunar",
            "dolphin",
            "flea",
        ],
        "editor" | "code editor" | "text editor" => {
            &["nvim", "neovim", "code", "cursor", "zed", "subl", "helix"]
        }
        "vscode" | "vs code" => &["code", "code-oss", "vscodium"],
        "music" => &["spotify", "rhythmbox", "amberol"],
        _ => &[],
    };

    let mut terms = Vec::new();
    if !stripped.is_empty() {
        terms.push(stripped.to_string());
    }
    for &e in extras {
        if !terms.iter().any(|t| t == e) {
            terms.push(e.to_string());
        }
    }
    terms
}

fn match_client_in_pool<'a>(
    eligible: &[&'a HyprClientInfo],
    requested: &str,
) -> Option<&'a HyprClientInfo> {
    if eligible.is_empty() {
        return None;
    }

    // Leverage shared alias resolver first when open classes match directly.
    let open_classes: Vec<String> = eligible
        .iter()
        .map(|c| c.class.clone())
        .filter(|c| !c.is_empty())
        .collect();
    let (resolved, _) = resolve_focus_app_alias(requested, &open_classes);

    let mut terms = expand_app_alias_terms(requested);
    let resolved_lower = resolved.trim().to_ascii_lowercase();
    if !resolved_lower.is_empty() && !terms.iter().any(|t| t == &resolved_lower) {
        terms.insert(0, resolved_lower);
    }

    // Pass 1: exact class match
    for term in &terms {
        if let Some(&c) = eligible.iter().find(|c| {
            c.class.eq_ignore_ascii_case(term) || c.initial_class.eq_ignore_ascii_case(term)
        }) {
            return Some(c);
        }
    }
    // Pass 2: class / initial_class substring match
    for term in &terms {
        if let Some(&c) = eligible.iter().find(|c| {
            c.class.to_ascii_lowercase().contains(term)
                || c.initial_class.to_ascii_lowercase().contains(term)
        }) {
            return Some(c);
        }
    }
    // Pass 3: org.omarchy.agent initialTitle match (matches `omarchy-hyprland-focus-app`)
    for term in &terms {
        if let Some(&c) = eligible.iter().find(|c| {
            c.initial_class == "org.omarchy.agent"
                && c.initial_title.to_ascii_lowercase().contains(term)
        }) {
            return Some(c);
        }
    }
    // Pass 4: title substring fallback
    for term in &terms {
        if let Some(&c) = eligible
            .iter()
            .find(|c| c.title.to_ascii_lowercase().contains(term))
        {
            return Some(c);
        }
    }

    None
}

/// Resolves an open mapped Hyprland window matching `requested` (app class, alias such as
/// `"browser"` / `"terminal"`, `org.omarchy.agent` `initialTitle`, or title fallback), preferring
/// the most recently focused match (`focus_history_id` ascending).
///
/// Searches normal non-pinned regular-workspace windows first; if none match, falls back to
/// popped-out (`pinned`) windows and minimized (`special:minimized`) windows so callers can
/// unpin/unminimize them when tiling or moving (while still excluding unrelated `special:*`
/// scratchpad workspaces).
pub fn find_client_for_app<'a>(
    clients: &'a [HyprClientInfo],
    requested: &str,
    exclude_address: Option<&str>,
) -> Option<&'a HyprClientInfo> {
    let mut normal: Vec<&HyprClientInfo> = clients
        .iter()
        .filter(|c| {
            c.mapped
                && !c.hidden
                && !c.pinned
                && c.workspace.id > 0
                && !c.workspace.name.starts_with("special:")
                && is_valid_window_address(&c.address)
                && exclude_address.is_none_or(|ex| !c.address.eq_ignore_ascii_case(ex))
        })
        .collect();
    normal.sort_by_key(|c| c.focus_history_id);

    if let Some(found) = match_client_in_pool(&normal, requested) {
        return Some(found);
    }

    // Fallback pass (N6): popped-out pinned windows and `special:minimized` windows.
    let mut fallback: Vec<&HyprClientInfo> = clients
        .iter()
        .filter(|c| {
            let is_minimized = c.workspace.name.eq_ignore_ascii_case("special:minimized");
            let is_pinned_regular =
                c.pinned && c.workspace.id > 0 && !c.workspace.name.starts_with("special:");
            c.mapped
                && (!c.hidden || is_minimized)
                && (is_pinned_regular || is_minimized)
                && is_valid_window_address(&c.address)
                && exclude_address.is_none_or(|ex| !c.address.eq_ignore_ascii_case(ex))
        })
        .collect();
    fallback.sort_by_key(|c| c.focus_history_id);

    match_client_in_pool(&fallback, requested)
}

/// Counts other normal mapped windows already present on `target_ws` (excluding `addr_a`,
/// `addr_b`, hidden windows, pinned overlays, and special workspaces).
pub fn count_other_windows_on_workspace(
    clients: &[HyprClientInfo],
    target_ws: u8,
    addr_a: &str,
    addr_b: &str,
) -> usize {
    let ws_id = i64::from(target_ws);
    clients
        .iter()
        .filter(|c| {
            c.mapped
                && !c.hidden
                && !c.pinned
                && c.workspace.id == ws_id
                && !c.workspace.name.starts_with("special:")
                && !c.address.eq_ignore_ascii_case(addr_a)
                && !c.address.eq_ignore_ascii_case(addr_b)
        })
        .count()
}

/// Formats an accurate spoken summary for `window_arrange(action="tile_pair")`, qualifying
/// whenever other windows remain on `target_ws`.
pub fn format_tile_pair_summary(
    app_a: &str,
    app_b: &str,
    target_ws: u8,
    other_windows: usize,
) -> String {
    match other_windows {
        0 => format!("Tiled {app_a} and {app_b} side by side on workspace {target_ws}."),
        1 => format!(
            "Moved {app_a} and {app_b} to workspace {target_ws} (alongside 1 other window)."
        ),
        n => format!(
            "Moved {app_a} and {app_b} to workspace {target_ws} (alongside {n} other windows)."
        ),
    }
}

/// Validates workspace layout output from `omarchy-hyprland-workspace-layout-current` before
/// calling `omarchy hyprland window minimize` (which silently no-ops on non-floating workspaces).
pub fn check_minimize_workspace_layout(layout_stdout: &str) -> Result<(), String> {
    let layout = layout_stdout.trim().to_ascii_lowercase();
    if layout == "floating" {
        Ok(())
    } else if layout.is_empty() {
        Err("Minimize is only supported on floating workspaces; could not determine this workspace's layout.".to_string())
    } else {
        Err(
            "Minimize is only supported on floating workspaces; this workspace is tiled."
                .to_string(),
        )
    }
}

/// Pure filter returning normal mapped windows eligible for `gather_all` (excluding special
/// workspaces, pinned overlays, hidden windows, and windows already on `target_ws`).
pub fn select_gatherable_clients(
    clients: &[HyprClientInfo],
    target_ws: u8,
) -> Vec<&HyprClientInfo> {
    let target_id = i64::from(target_ws);
    clients
        .iter()
        .filter(|c| {
            c.mapped
                && !c.hidden
                && !c.pinned
                && c.workspace.id > 0
                && !c.workspace.name.starts_with("special:")
                && c.workspace.id != target_id
                && is_valid_window_address(&c.address)
        })
        .collect()
}

async fn current_active_workspace_id() -> Option<u8> {
    let raw = read_hyprctl_json(&["activeworkspace", "-j"]).await.ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    let id = val.get("id").and_then(Value::as_i64)?;
    validate_hypr_workspace_id(id).ok()
}

async fn move_window_to_workspace_silent(addr: &str, ws: i64) -> Result<(), String> {
    if !is_valid_window_address(addr) {
        return Err(format!("invalid window address '{addr}'"));
    }
    let valid_ws = validate_hypr_workspace_id(ws)?;
    let lua = format!(
        "hl.dsp.window.move({{ workspace = \"{valid_ws}\", follow = false, window = \"address:{addr}\" }})"
    );
    let legacy_arg = format!("{valid_ws},address:{addr}");
    hypr_dispatch_lua_or_legacy(&lua, &["movetoworkspacesilent", &legacy_arg]).await
}

fn infer_window_monitor_name(
    monitors: &[MonitorInfo],
    win_monitor_id: Option<i64>,
    win_workspace_id: i64,
) -> Option<&str> {
    if let Some(mon) =
        win_monitor_id.and_then(|id| monitors.iter().find(|m| !m.disabled && m.id == id))
    {
        return Some(mon.name.as_str());
    }
    if win_workspace_id > 0 {
        return monitors
            .iter()
            .find(|m| !m.disabled && m.active_workspace_id == win_workspace_id)
            .map(|m| m.name.as_str());
    }
    None
}

async fn focus_monitor_and_window(monitor_name: &str, win_addr: &str) {
    if is_valid_monitor_connector(monitor_name) {
        let lua_mon = format!("hl.dsp.focus({{ monitor = \"{monitor_name}\" }})");
        let _ = hypr_dispatch_lua_or_legacy(&lua_mon, &["focusmonitor", monitor_name]).await;
    }
    if is_valid_window_address(win_addr) {
        let addr_arg = format!("address:{win_addr}");
        let lua_win = format!("hl.dsp.focus({{ window = \"{addr_arg}\" }})");
        let _ = hypr_dispatch_lua_or_legacy(&lua_win, &["focuswindow", &addr_arg]).await;
    }
}

pub(super) fn safe_active_window_label(win: &HyprClientInfo) -> String {
    for candidate in [win.class.trim(), win.initial_class.trim()] {
        if !candidate.is_empty()
            && !candidate.chars().any(|c| {
                c.is_control()
                    || matches!(
                        c,
                        '\u{202A}'..='\u{202E}'
                            | '\u{2066}'..='\u{2069}'
                            | '\u{200E}'
                            | '\u{200F}'
                    )
            })
        {
            return candidate.chars().take(64).collect();
        }
    }
    "active window".to_string()
}

pub(super) fn resolve_monitor_target_workspace(target_mon: &HyprMonitor) -> Result<i64, String> {
    if target_mon.active_workspace_id <= 0 {
        return Err(format!(
            "Monitor {} is currently on a special or inactive workspace ({}); switch {} to a regular workspace first.",
            target_mon.name, target_mon.active_workspace_id, target_mon.name
        ));
    }
    validate_hypr_workspace_id(target_mon.active_workspace_id).map(i64::from)
}

async fn unpin_window(addr: &str) {
    if is_valid_window_address(addr) {
        let lua_pin = format!("hl.dsp.window.pin({{ window = \"address:{addr}\" }})");
        let _ = hypr_dispatch_lua_or_legacy(&lua_pin, &["pin", &format!("address:{addr}")]).await;
    }
}

async fn exec_move_window_to_monitor(
    monitor_sel: &str,
    app_name: Option<&str>,
    follow: bool,
) -> ActionOutcome {
    validate_monitor_selector(monitor_sel)?;
    let validated_app = match app_name {
        Some(raw) => Some(validate_app_name(raw)?),
        None => None,
    };

    let raw_monitors = read_hyprctl_json(&["monitors", "-j"]).await?;
    let monitors = parse_monitors_json(&raw_monitors)?;

    let (win_addr, label, win_class, win_monitor_id, win_workspace_id, win_pinned, win_minimized) =
        if let Some(app) = validated_app {
            let raw_clients = read_hyprctl_json(&["clients", "-j"]).await?;
            let clients = parse_hypr_clients_json(&raw_clients)?;
            let win = find_client_for_app(&clients, &app, None)
                .ok_or_else(|| format!("I couldn't find an open '{app}' window."))?;
            (
                win.address.clone(),
                app,
                win.class.clone(),
                win.monitor,
                win.workspace.id,
                win.pinned,
                win.workspace.name.eq_ignore_ascii_case("special:minimized"),
            )
        } else {
            let raw_active = read_hyprctl_json(&["activewindow", "-j"]).await?;
            let win = parse_active_window_json(&raw_active)?;
            let label = safe_active_window_label(&win);
            (
                win.address.clone(),
                label,
                win.class.clone(),
                win.monitor,
                win.workspace.id,
                win.pinned,
                win.workspace.name.eq_ignore_ascii_case("special:minimized"),
            )
        };

    let current_mon_name =
        infer_window_monitor_name(&monitors, win_monitor_id, win_workspace_id).map(str::to_owned);
    let target_mon = resolve_target_monitor(&monitors, monitor_sel, current_mon_name.as_deref())?;
    if !is_valid_monitor_connector(&target_mon.name) {
        return Err(format!(
            "unsafe target monitor connector '{}'",
            target_mon.name
        ));
    }
    let target_ws = resolve_monitor_target_workspace(target_mon)?;

    let already_on_target = !win_pinned
        && !win_minimized
        && win_workspace_id == target_ws
        && (win_monitor_id == Some(target_mon.id)
            || (win_monitor_id.is_none()
                && current_mon_name
                    .as_deref()
                    .is_some_and(|n| n.eq_ignore_ascii_case(&target_mon.name))));

    if already_on_target {
        if follow {
            focus_monitor_and_window(&target_mon.name, &win_addr).await;
        }
        let summary = if label == "active window" {
            format!("The active window is already on {}.", target_mon.name)
        } else {
            format!("{label} is already on {}.", target_mon.name)
        };
        return Ok((
            summary,
            Some(json!({
                "window": label,
                "class": win_class,
                "address": win_addr,
                "monitor": target_mon.name,
                "workspace": target_ws,
                "is_internal": target_mon.is_internal(),
                "follow": follow,
                "already_on_monitor": true,
            })),
        ));
    }

    if win_pinned {
        unpin_window(&win_addr).await;
    }
    move_window_to_workspace_silent(&win_addr, target_ws).await?;
    if follow {
        focus_monitor_and_window(&target_mon.name, &win_addr).await;
    }

    let summary = if label == "active window" {
        format!("Moved the active window to {}.", target_mon.name)
    } else {
        format!("Moved {label} to {}.", target_mon.name)
    };
    Ok((
        summary,
        Some(json!({
            "window": label,
            "class": win_class,
            "address": win_addr,
            "monitor": target_mon.name,
            "workspace": target_ws,
            "is_internal": target_mon.is_internal(),
            "follow": follow,
            "unpinned": win_pinned,
            "unminimized": win_minimized,
        })),
    ))
}

async fn prepare_window_for_tiling(win: &HyprClientInfo, target_ws: u8) -> Result<(), String> {
    if !is_valid_window_address(&win.address) {
        return Err(format!("invalid window address '{}'", win.address));
    }
    let addr = &win.address;

    if win.fullscreen != 0 || win.fullscreen_client != 0 {
        let lua_fs = format!(
            "hl.dsp.window.fullscreen({{ mode = \"fullscreen\", action = \"unset\", window = \"address:{addr}\" }})"
        );
        let _ = hypr_dispatch_lua_or_legacy(&lua_fs, &[]).await;
        let lua_max = format!(
            "hl.dsp.window.fullscreen({{ mode = \"maximized\", action = \"unset\", window = \"address:{addr}\" }})"
        );
        let _ = hypr_dispatch_lua_or_legacy(&lua_max, &[]).await;
        let _ = hypr_dispatch_lua_or_legacy(
            &format!("hl.dsp.focus({{ window = \"address:{addr}\" }})"),
            &["focuswindow", &format!("address:{addr}")],
        )
        .await;
        let _ = hypr_dispatch_lua_or_legacy(
            "hl.dsp.window.fullscreen_state({ internal = 0, client = 0 })",
            &["fullscreenstate", "0", "0"],
        )
        .await;
    }

    if win.pinned {
        let lua_pin = format!("hl.dsp.window.pin({{ window = \"address:{addr}\" }})");
        let _ = hypr_dispatch_lua_or_legacy(&lua_pin, &["pin", &format!("address:{addr}")]).await;
    }

    if win.floating {
        let lua_tile =
            format!("hl.dsp.window.float({{ action = \"off\", window = \"address:{addr}\" }})");
        let _ =
            hypr_dispatch_lua_or_legacy(&lua_tile, &["settiled", &format!("address:{addr}")]).await;
    }

    if win.workspace.id != i64::from(target_ws) {
        move_window_to_workspace_silent(addr, i64::from(target_ws)).await?;
    }

    Ok(())
}

/// Pure idempotent state-transition helper for `window_arrange(action="set_floating" | "set_tiled")`.
/// Returns `(should_dispatch_togglefloating, spoken_summary)`.
pub fn plan_window_floating_transition(
    current_floating: bool,
    want_floating: bool,
) -> (bool, &'static str) {
    match (current_floating, want_floating) {
        (false, true) => (true, "Switched the active window to floating mode."),
        (true, true) => (false, "Window is already floating."),
        (true, false) => (true, "Switched the active window to tiling mode."),
        (false, false) => (false, "Window is already tiled."),
    }
}

/// Executes `window_arrange` window management actions on Hyprland 0.56.2.
pub async fn exec_window_arrange(args: &Value) -> ActionOutcome {
    let action = required_str(args, "action")?.to_ascii_lowercase();
    match action.as_str() {
        "tile_pair" => {
            let app_a = validate_app_name(required_str(args, "app_a")?)?;
            let app_b = validate_app_name(required_str(args, "app_b")?)?;
            let explicit_ws = match args.get("workspace").and_then(Value::as_i64) {
                Some(v) => Some(validate_hypr_workspace_id(v)?),
                None => None,
            };

            let raw_clients = read_hyprctl_json(&["clients", "-j"]).await?;
            let clients = parse_hypr_clients_json(&raw_clients)?;

            let win_a = find_client_for_app(&clients, &app_a, None)
                .ok_or_else(|| format!("I couldn't find an open '{app_a}' window."))?;
            let win_b = find_client_for_app(&clients, &app_b, Some(&win_a.address))
                .ok_or_else(|| format!("I couldn't find an open '{app_b}' window."))?;

            let target_ws = match explicit_ws {
                Some(ws) => ws,
                None => current_active_workspace_id()
                    .await
                    .or_else(|| validate_hypr_workspace_id(win_a.workspace.id).ok())
                    .unwrap_or(1),
            };

            let other_windows = count_other_windows_on_workspace(
                &clients,
                target_ws,
                &win_a.address,
                &win_b.address,
            );

            prepare_window_for_tiling(win_a, target_ws).await?;
            prepare_window_for_tiling(win_b, target_ws).await?;

            let ws_str = target_ws.to_string();
            hypr_dispatch_lua_or_legacy(
                &format!("hl.dsp.focus({{ workspace = \"{ws_str}\" }})"),
                &["workspace", &ws_str],
            )
            .await?;
            let _ = hypr_dispatch_lua_or_legacy(
                &format!("hl.dsp.focus({{ window = \"address:{}\" }})", win_a.address),
                &["focuswindow", &format!("address:{}", win_a.address)],
            )
            .await;

            let summary = format_tile_pair_summary(&app_a, &app_b, target_ws, other_windows);

            Ok((
                summary,
                Some(json!({
                    "workspace": target_ws,
                    "other_windows_on_workspace": other_windows,
                    "window_a": { "class": win_a.class, "address": win_a.address },
                    "window_b": { "class": win_b.class, "address": win_b.address }
                })),
            ))
        }
        "gather_all" => {
            let explicit_ws = match args.get("workspace").and_then(Value::as_i64) {
                Some(v) => Some(validate_hypr_workspace_id(v)?),
                None => None,
            };
            let target_ws = match explicit_ws {
                Some(ws) => ws,
                None => current_active_workspace_id().await.unwrap_or(1),
            };

            let raw_clients = read_hyprctl_json(&["clients", "-j"]).await?;
            let clients = parse_hypr_clients_json(&raw_clients)?;
            let gatherable = select_gatherable_clients(&clients, target_ws);

            let mut moved = 0usize;
            for client in &gatherable {
                if move_window_to_workspace_silent(&client.address, i64::from(target_ws))
                    .await
                    .is_ok()
                {
                    moved += 1;
                }
            }

            let ws_str = target_ws.to_string();
            hypr_dispatch_lua_or_legacy(
                &format!("hl.dsp.focus({{ workspace = \"{ws_str}\" }})"),
                &["workspace", &ws_str],
            )
            .await?;

            let summary = if moved == 0 {
                format!("All open windows are already on workspace {target_ws}.")
            } else if moved == 1 {
                format!("Gathered 1 window onto workspace {target_ws}.")
            } else {
                format!("Gathered {moved} windows onto workspace {target_ws}.")
            };

            Ok((
                summary,
                Some(json!({
                    "workspace": target_ws,
                    "moved_count": moved
                })),
            ))
        }
        "move_to_monitor" => {
            let monitor_sel = extract_monitor_selector_arg(args)?;
            let app_name = optional_str(args, "app_name");
            let follow = args.get("follow").and_then(Value::as_bool).unwrap_or(true);
            exec_move_window_to_monitor(monitor_sel, app_name, follow).await
        }
        "move_app" => {
            let app_name = validate_app_name(required_str(args, "app_name")?)?;
            let explicit_ws = args.get("workspace").and_then(Value::as_i64);
            let mon_sel =
                optional_str(args, "monitor").or_else(|| optional_str(args, "target"));
            if let (None, Some(sel)) = (explicit_ws, mon_sel) {
                let follow = args.get("follow").and_then(Value::as_bool).unwrap_or(true);
                return exec_move_window_to_monitor(sel, Some(&app_name), follow).await;
            }
            let ws = validate_hypr_workspace_id(explicit_ws.ok_or_else(|| {
                "missing or invalid integer argument 'workspace' (or string argument 'monitor')"
                    .to_string()
            })?)?;

            let raw_clients = read_hyprctl_json(&["clients", "-j"]).await?;
            let clients = parse_hypr_clients_json(&raw_clients)?;
            let win = find_client_for_app(&clients, &app_name, None)
                .ok_or_else(|| format!("I couldn't find an open '{app_name}' window."))?;

            let was_pinned = win.pinned;
            let was_minimized = win.workspace.name.eq_ignore_ascii_case("special:minimized");
            if was_pinned {
                unpin_window(&win.address).await;
            }
            move_window_to_workspace_silent(&win.address, i64::from(ws)).await?;
            Ok((
                format!("Moved {app_name} to workspace {ws}."),
                Some(json!({
                    "app_name": app_name,
                    "class": win.class,
                    "address": win.address,
                    "workspace": ws,
                    "unpinned": was_pinned,
                    "unminimized": was_minimized
                })),
            ))
        }
        "move_dir" => {
            let (code, label) = validate_cardinal_direction(required_str(args, "direction")?)?;
            let lua = format!("hl.dsp.window.move({{ direction = \"{code}\" }})");
            hypr_dispatch_lua_or_legacy(&lua, &["movewindow", code]).await?;
            Ok((
                format!("Moved the active window {label}."),
                Some(json!({ "direction": label })),
            ))
        }
        "swap_dir" => {
            let (code, label) = validate_cardinal_direction(required_str(args, "direction")?)?;
            let lua = format!("hl.dsp.window.swap({{ direction = \"{code}\" }})");
            hypr_dispatch_lua_or_legacy(&lua, &["swapwindow", code]).await?;
            Ok((
                format!("Swapped the active window {label}."),
                Some(json!({ "direction": label })),
            ))
        }
        "set_floating" | "set_tiled" => {
            let want_floating = action == "set_floating";
            let raw_active = read_hyprctl_json(&["activewindow", "-j"]).await?;
            let active = parse_active_window_json(&raw_active)?;
            let (should_toggle, summary) =
                plan_window_floating_transition(active.floating, want_floating);
            if should_toggle {
                hypr_dispatch_lua_or_legacy(
                    "hl.dsp.window.float({ action = \"toggle\" })",
                    &["togglefloating"],
                )
                .await?;
            }
            Ok((
                summary.to_string(),
                Some(json!({
                    "address": active.address,
                    "class": active.class,
                    "floating": want_floating,
                    "changed": should_toggle
                })),
            ))
        }
        "toggle_floating" => {
            hypr_dispatch_lua_or_legacy(
                "hl.dsp.window.float({ action = \"toggle\" })",
                &["togglefloating"],
            )
            .await?;
            Ok(("Toggled window floating mode.".to_string(), None))
        }
        "pop_out" => {
            run_omarchy_checked(&["hyprland", "window", "pop"], CMD_TIMEOUT).await?;
            Ok(("Toggled popped-out floating window.".to_string(), None))
        }
        "toggle_gaps" => {
            run_omarchy_checked(&["hyprland", "window", "gaps", "toggle"], CMD_TIMEOUT).await?;
            Ok(("Toggled window gaps.".to_string(), None))
        }
        "minimize" => {
            let raw_active = read_hyprctl_json(&["activewindow", "-j"]).await?;
            let active = parse_active_window_json(&raw_active)?;
            let layout_out = if let Ok(ws_id) = validate_hypr_workspace_id(active.workspace.id) {
                let ws_arg = ws_id.to_string();
                match run_argv(
                    "omarchy-hyprland-workspace-layout-current",
                    &[&ws_arg],
                    SHORT_CMD_TIMEOUT,
                )
                .await
                {
                    Ok(out) if out.success => out.stdout,
                    _ => run_omarchy_checked(
                        &["hyprland", "workspace", "layout", "current", &ws_arg],
                        SHORT_CMD_TIMEOUT,
                    )
                    .await
                    .unwrap_or_default(),
                }
            } else {
                match run_argv(
                    "omarchy-hyprland-workspace-layout-current",
                    &[],
                    SHORT_CMD_TIMEOUT,
                )
                .await
                {
                    Ok(out) if out.success => out.stdout,
                    _ => run_omarchy_checked(
                        &["hyprland", "workspace", "layout", "current"],
                        SHORT_CMD_TIMEOUT,
                    )
                    .await
                    .unwrap_or_default(),
                }
            };
            check_minimize_workspace_layout(&layout_out)?;
            run_omarchy_checked(&["hyprland", "window", "minimize"], CMD_TIMEOUT).await?;
            Ok((
                "Minimized the active window.".to_string(),
                Some(json!({
                    "address": active.address,
                    "workspace": active.workspace.id,
                    "minimized": true
                })),
            ))
        }
        "resize" => {
            let dir = required_str(args, "direction")?;
            let pixels = args.get("pixels").and_then(Value::as_i64);
            let (dx, dy, label) = plan_window_resize(dir, pixels)?;
            let lua = format!("hl.dsp.window.resize({{ x = {dx}, y = {dy}, relative = true }})");
            let dx_s = dx.to_string();
            let dy_s = dy.to_string();
            hypr_dispatch_lua_or_legacy(&lua, &["resizeactive", &dx_s, &dy_s]).await?;
            Ok((
                format!("Made the active window {label}."),
                Some(json!({ "direction": label, "dx": dx, "dy": dy })),
            ))
        }
        other => Err(format!(
            "invalid window_arrange action '{other}': expected 'tile_pair', 'gather_all', 'move_to_monitor', 'move_app', 'move_dir', 'swap_dir', 'set_floating', 'set_tiled', 'toggle_floating', 'pop_out', 'toggle_gaps', 'minimize', or 'resize'"
        )),
    }
}
