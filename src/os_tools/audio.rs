//! PipeWire / `wpctl` / `pactl` audio device control and built-in speaker detection.

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::{
    first_non_empty, optional_str, required_str, run_argv_with_env, run_omarchy_checked,
    ActionOutcome, CMD_TIMEOUT, SHORT_CMD_TIMEOUT,
};

/// Fast timeout for audio sink detection queries.
const AUDIO_PROBE_TIMEOUT: Duration = Duration::from_secs(1);

// ============================================================================
// 1. Audio Built-In Speaker Detection
// ============================================================================

fn is_external_or_headphone_sink(raw: &str) -> bool {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    const EXTERNAL_MARKERS: &[&str] = &[
        "headphone",
        "headset",
        "earphone",
        "earbud",
        "airpod",
        "buds",
        "handsfree",
        "bluez_output",
        "bluez.",
        "bluetooth",
        "a2dp",
        "hfp",
        "hsp",
        "usb-",
        "usb_",
        ".usb.",
        "usb.",
        "hdmi",
        "displayport",
        "dp-",
        "dp_",
        "spdif",
        "iec958",
        "optical",
        "lineout",
        "line-out",
        "line_out",
    ];
    EXTERNAL_MARKERS.iter().any(|m| lower.contains(m))
}

fn matches_builtin_speaker_name(raw: &str) -> bool {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    const BUILTIN_MARKERS: &[&str] = &[
        "-convolver",
        "rawspeakers",
        "alsa_output.platform-sound",
        "omarchy_speaker_tuning",
        "analog-output-speaker",
        "speaker",
        "builtin",
        "built-in",
        "built_in",
        "internal",
    ];
    BUILTIN_MARKERS.iter().any(|m| lower.contains(m))
}

/// Pure classifier returning `true` when the active PipeWire output resolves to laptop/MacBook
/// built-in speakers (`*-convolver`, `RawSpeakers`, `alsa_output.platform-sound`, `speaker`,
/// `analog-output-speaker`, `builtin`, `internal`, `omarchy_speaker_tuning`) and `false` for
/// headphones, Bluetooth, USB headsets, HDMI/DisplayPort, AirPods, or other external outputs.
///
/// External/headphone markers on `active_port`, `effective_sink`, `default_sink`, or `description`
/// take strict precedence (for example `alsa_output.platform-sound` with
/// `active_port = "analog-output-headphones"` returns `false`, while standard Intel/AMD
/// `alsa_output.pci-*.analog-stereo` with `active_port = "analog-output-speaker"` returns `true`).
pub fn is_builtin_speaker_sink_detailed(
    default_sink: &str,
    effective_sink: Option<&str>,
    active_port: Option<&str>,
    description: Option<&str>,
) -> bool {
    let def = default_sink.trim();
    let eff = effective_sink.map(str::trim).filter(|s| !s.is_empty());
    let port = active_port.map(str::trim).filter(|s| !s.is_empty());
    let desc = description.map(str::trim).filter(|s| !s.is_empty());

    // Strict precedence: any active headphone/headset/Bluetooth/USB/HDMI/line-out port or sink -> false.
    if port.is_some_and(is_external_or_headphone_sink)
        || eff.is_some_and(is_external_or_headphone_sink)
        || is_external_or_headphone_sink(def)
        || desc.is_some_and(is_external_or_headphone_sink)
    {
        return false;
    }

    port.is_some_and(matches_builtin_speaker_name)
        || matches_builtin_speaker_name(def)
        || eff.is_some_and(matches_builtin_speaker_name)
        || desc.is_some_and(matches_builtin_speaker_name)
}

/// Pure classifier checking `default_sink` and optional resolved `effective_sink`.
pub fn is_builtin_speaker_sink(default_sink: &str, effective_sink: Option<&str>) -> bool {
    is_builtin_speaker_sink_detailed(default_sink, effective_sink, None, None)
}

/// Pure classifier inspecting `LC_ALL=C pactl -f json list sinks` to extract the active sink's
/// `active_port`, active port description, and sink description before classifying built-in
/// speakers vs external headphones/headsets.
pub fn classify_builtin_speaker_from_pactl_json(
    default_sink: &str,
    effective_sink: Option<&str>,
    sinks_json: &str,
) -> bool {
    let Ok(entries) = serde_json::from_str::<Vec<Value>>(sinks_json) else {
        return is_builtin_speaker_sink(default_sink, effective_sink);
    };

    let def = default_sink.trim();
    let eff = effective_sink.map(str::trim).filter(|s| !s.is_empty());

    let find_sink = |target: &str| {
        entries
            .iter()
            .find(|e| e.get("name").and_then(Value::as_str).map(str::trim) == Some(target))
    };

    // Inspect the downstream physical sink first if present (carries real jack/port state),
    // falling back to `default_sink`.
    let matched_entry = eff.and_then(find_sink).or_else(|| find_sink(def));
    let Some(entry) = matched_entry else {
        return is_builtin_speaker_sink(default_sink, effective_sink);
    };

    let active_port_name = entry
        .get("active_port")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let active_port_desc = active_port_name.and_then(|ap| {
        entry
            .get("ports")
            .and_then(Value::as_array)
            .and_then(|arr| {
                arr.iter().find_map(|p| {
                    if p.get("name").and_then(Value::as_str).map(str::trim) == Some(ap) {
                        p.get("description")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                    } else {
                        None
                    }
                })
            })
    });

    let combined_port = match (active_port_name, active_port_desc) {
        (Some(n), Some(d)) => Some(format!("{n} {d}")),
        (Some(n), None) => Some(n.to_string()),
        (None, Some(d)) => Some(d.to_string()),
        (None, None) => None,
    };

    let desc = entry
        .get("description")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            entry
                .get("properties")
                .and_then(|p| p.get("device.description"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
        });

    is_builtin_speaker_sink_detailed(default_sink, effective_sink, combined_port.as_deref(), desc)
}

/// Resolves a configured `playback_target` (sink name, PipeWire `object.id`, or PulseAudio sink
/// `index`) against `LC_ALL=C pactl -f json list sinks` entries.
fn resolve_sink_name_in_pactl_json(target: &str, entries: &[Value]) -> Option<String> {
    let t = target.trim();
    if t.is_empty() {
        return None;
    }
    for entry in entries {
        let Some(name) = entry
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        if name == t {
            return Some(name.to_string());
        }
        if t.bytes().all(|b| b.is_ascii_digit()) {
            let obj_id = entry
                .get("properties")
                .and_then(|p| p.get("object.id"))
                .and_then(Value::as_str)
                .map(str::trim);
            let idx_match = entry
                .get("index")
                .and_then(Value::as_u64)
                .is_some_and(|idx| idx.to_string() == t);
            if obj_id == Some(t) || idx_match {
                return Some(name.to_string());
            }
        }
    }
    None
}

fn normalize_configured_playback_target(playback_target: Option<&str>) -> Option<&str> {
    let t = playback_target.map(str::trim).filter(|s| !s.is_empty())?;
    if t.eq_ignore_ascii_case("@default_sink@") || t.eq_ignore_ascii_case("@default_audio_sink@") {
        return None;
    }
    Some(t)
}

/// Pure classifier for [`detect_builtin_speaker_output_for_target`]: inspects the configured
/// `playback_target` sink when set (resolving by sink name, `object.id`, or `index` inside
/// `sinks_json`), falling back to `default_sink` when `playback_target` is `None`, empty,
/// `@DEFAULT_SINK@`, or absent from `sinks_json`.
pub fn classify_builtin_speaker_for_target_from_pactl_json(
    playback_target: Option<&str>,
    default_sink: Option<&str>,
    effective_sink: Option<&str>,
    sinks_json: &str,
) -> bool {
    let target = normalize_configured_playback_target(playback_target);
    let def = default_sink.map(str::trim).filter(|s| !s.is_empty());

    let Ok(entries) = serde_json::from_str::<Vec<Value>>(sinks_json) else {
        let active = target.or(def).unwrap_or("");
        if active.is_empty() {
            return true;
        }
        return is_builtin_speaker_sink(active, effective_sink);
    };

    if let Some(cfg_target) = target {
        if let Some(resolved_name) = resolve_sink_name_in_pactl_json(cfg_target, &entries) {
            return classify_builtin_speaker_from_pactl_json(
                &resolved_name,
                effective_sink,
                sinks_json,
            );
        }
        // Configured target is not present in live PipeWire sinks (e.g. unplugged headset);
        // PipeWire falls back to the default sink, so classify default sink (fail closed if unknown).
        if let Some(d) = def {
            return classify_builtin_speaker_from_pactl_json(d, effective_sink, sinks_json);
        }
        return !is_external_or_headphone_sink(cfg_target);
    }

    let Some(d) = def else {
        return true;
    };
    classify_builtin_speaker_from_pactl_json(d, effective_sink, sinks_json)
}

/// Queries PipeWire to determine whether Orca's playback audio is routed to built-in speakers,
/// inspecting the configured `playback_target` sink when set and falling back to the desktop
/// default sink when `playback_target` is `None`, empty, or `@DEFAULT_SINK@`.
///
/// Fails **closed** (`true` = assume built-in speakers) if `pactl` fails, times out, or returns
/// empty, so headset-only speaking-time barge-in protection never arms blindly on probe failure.
pub async fn detect_builtin_speaker_output_for_target(playback_target: Option<&str>) -> bool {
    let configured = normalize_configured_playback_target(playback_target);
    if let Some(t) = configured {
        if !is_safe_pipewire_name(t) {
            return true;
        }
    }

    let (def_res, list_res) = tokio::join!(
        run_argv_with_env(
            "pactl",
            &["get-default-sink"],
            &[("LC_ALL", "C")],
            AUDIO_PROBE_TIMEOUT,
        ),
        run_argv_with_env(
            "pactl",
            &["-f", "json", "list", "sinks"],
            &[("LC_ALL", "C")],
            AUDIO_PROBE_TIMEOUT,
        ),
    );

    let default_sink = def_res
        .ok()
        .filter(|out| out.success)
        .map(|out| out.stdout.trim().to_string())
        .filter(|s| !s.is_empty());

    let sinks_json = list_res
        .ok()
        .filter(|out| out.success && !out.stdout.trim().is_empty())
        .map(|out| out.stdout);

    // Resolve the actual sink name we are going to inspect downstream with `omarchy-audio-output-sink`.
    let resolved_target_name: Option<String> = match (configured, sinks_json.as_deref()) {
        (Some(t), Some(raw_json)) => {
            if let Ok(entries) = serde_json::from_str::<Vec<Value>>(raw_json) {
                resolve_sink_name_in_pactl_json(t, &entries).or_else(|| default_sink.clone())
            } else {
                Some(t.to_string())
            }
        }
        (Some(t), None) => Some(t.to_string()),
        (None, _) => default_sink.clone(),
    };

    let Some(active_sink) = resolved_target_name.filter(|s| !s.is_empty()) else {
        return true;
    };

    let eff_args = [active_sink.as_str()];
    let effective_sink = run_argv_with_env(
        "omarchy-audio-output-sink",
        &eff_args,
        &[("LC_ALL", "C")],
        AUDIO_PROBE_TIMEOUT,
    )
    .await
    .ok()
    .filter(|out| out.success)
    .map(|out| out.stdout.trim().to_string())
    .filter(|s| !s.is_empty());

    if let Some(ref raw_json) = sinks_json {
        return classify_builtin_speaker_for_target_from_pactl_json(
            configured,
            default_sink.as_deref(),
            effective_sink.as_deref(),
            raw_json,
        );
    }

    // If `pactl list sinks` failed/timed out, only trust clear external/headphone markers;
    // fail closed (`true`) for ambiguous PCI analog-stereo sinks whose jack port is unknown.
    if is_external_or_headphone_sink(&active_sink)
        || effective_sink
            .as_deref()
            .is_some_and(is_external_or_headphone_sink)
    {
        return false;
    }
    if is_builtin_speaker_sink(&active_sink, effective_sink.as_deref()) {
        return true;
    }
    active_sink.to_ascii_lowercase().contains("analog-stereo")
}

/// Queries PipeWire (`pactl get-default-sink` + `omarchy-audio-output-sink` +
/// `pactl -f json list sinks`, bounded to 1s) to determine whether desktop audio is currently
/// routed to built-in speakers.
///
/// Fails **closed** (`true` = assume built-in speakers) if `pactl` fails, times out, or returns
/// empty, so headset-only speaking-time barge-in protection never arms blindly on probe failure.
pub async fn detect_builtin_speaker_output() -> bool {
    detect_builtin_speaker_output_for_target(None).await
}

// ============================================================================
// 4. Audio Device Control (`audio_device`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AudioSinkInfo {
    pub index: u32,
    pub node_id: String,
    pub name: String,
    pub description: String,
    pub active_port_description: Option<String>,
    pub is_default: bool,
}

pub fn is_safe_pipewire_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 256
        && !name.starts_with('-')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | ':' | '@' | '/'))
}

/// Parses `LC_ALL=C pactl -f json list sinks` while strictly excluding unavailable ports,
/// any `fronted_sink` returned by `omarchy-audio-tuning fronted-sink`, and raw Asahi `RawSpeakers`
/// hardware sinks whenever `j316-convolver` is present.
pub fn parse_available_audio_sinks(
    raw_json: &str,
    fronted_sink: Option<&str>,
    default_sink: Option<&str>,
) -> Result<Vec<AudioSinkInfo>, String> {
    let entries: Vec<Value> = serde_json::from_str(raw_json)
        .map_err(|e| format!("failed to parse pactl sinks JSON: {e}"))?;

    let fronted = fronted_sink.map(str::trim).filter(|s| !s.is_empty());

    let mut out = Vec::new();
    for entry in &entries {
        let Some(name) = entry.get("name").and_then(Value::as_str).map(str::trim) else {
            continue;
        };
        if !is_safe_pipewire_name(name) {
            continue;
        }
        if fronted.is_some_and(|f| f == name) {
            continue;
        }
        // Unconditionally exclude raw Asahi speaker hardware sinks so speaker-protection DSP
        // (`*-convolver`) is never bypassed on any Apple Silicon Mac model.
        if name.to_ascii_lowercase().contains("rawspeakers") {
            continue;
        }

        // Availability filter matching `omarchy-audio-output-switch`:
        // keep if `ports` is empty or at least one port is not `"not available"`.
        let ports = entry.get("ports").and_then(Value::as_array);
        let available = match ports {
            None => true,
            Some(arr) if arr.is_empty() => true,
            Some(arr) => arr.iter().any(|p| {
                p.get("availability")
                    .and_then(Value::as_str)
                    .map(|a| !a.eq_ignore_ascii_case("not available"))
                    .unwrap_or(true)
            }),
        };
        if !available {
            continue;
        }

        let index = entry.get("index").and_then(Value::as_u64).unwrap_or(0) as u32;
        let props = entry.get("properties");
        let node_id = props
            .and_then(|p| p.get("object.id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| index.to_string());

        let description = entry
            .get("description")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                props
                    .and_then(|p| p.get("device.description"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or(name)
            .to_string();

        let active_port_name = entry.get("active_port").and_then(Value::as_str);
        let active_port_description = active_port_name.and_then(|ap| {
            ports.and_then(|arr| {
                arr.iter().find_map(|p| {
                    if p.get("name").and_then(Value::as_str) == Some(ap) {
                        p.get("description")
                            .and_then(Value::as_str)
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                    } else {
                        None
                    }
                })
            })
        });

        let is_default = default_sink.is_some_and(|d| d.trim() == name);

        out.push(AudioSinkInfo {
            index,
            node_id,
            name: name.to_string(),
            description,
            active_port_description,
            is_default,
        });
    }

    Ok(out)
}

fn is_headset_or_external_mic(name_lower: &str, desc_lower: &str, port_lower: &str) -> bool {
    const EXTERNAL_MIC_MARKERS: &[&str] = &[
        "headset",
        "headphone",
        "earphone",
        "earbud",
        "airpod",
        "buds",
        "bluez_input",
        "bluez.",
        "bluetooth",
        "usb-",
        "usb_",
        ".usb.",
        "usb.",
        "line-in",
        "line_in",
        "linein",
        "jack",
        "hdmi",
        "displayport",
    ];
    EXTERNAL_MIC_MARKERS
        .iter()
        .any(|m| name_lower.contains(m) || desc_lower.contains(m) || port_lower.contains(m))
}

fn asahi_builtin_mic_rank(name_lower: &str, desc_lower: &str, port_lower: &str) -> Option<u8> {
    if is_headset_or_external_mic(name_lower, desc_lower, port_lower) {
        return None;
    }
    if name_lower == "omarchy_asahi_mic" || name_lower.starts_with("omarchy_asahi_mic.") {
        return Some(3);
    }
    if (name_lower.starts_with("effect_output.") || name_lower.starts_with("audio_effect."))
        && name_lower.ends_with("-mic")
    {
        return Some(2);
    }
    if name_lower.starts_with("alsa_input.platform-sound") {
        return Some(1);
    }
    None
}

/// Parses available non-monitor PulseAudio/PipeWire capture sources from `pactl -f json list sources`,
/// excluding internal virtual AEC/loopback nodes, raw Asahi `RawMics` hardware arrays, and
/// collapsing physical microphone alias nodes (such as `effect_output.j316-mic` + `omarchy_asahi_mic`)
/// into a single canonical selectable source while preserving distinct external/USB/Bluetooth mics.
pub fn parse_available_audio_sources(
    raw_json: &str,
    default_source: Option<&str>,
) -> Result<Vec<AudioSinkInfo>, String> {
    let entries: Vec<Value> = serde_json::from_str(raw_json)
        .map_err(|e| format!("failed to parse pactl sources JSON: {e}"))?;

    struct CandidateSource {
        info: AudioSinkInfo,
        name_lower: String,
        norm_desc: String,
        asahi_rank: Option<u8>,
        device_key: Option<String>,
        target_object: Option<String>,
        is_virtual: bool,
    }

    let mut candidates: Vec<CandidateSource> = Vec::new();
    for entry in &entries {
        let Some(name) = entry.get("name").and_then(Value::as_str).map(str::trim) else {
            continue;
        };
        if !is_safe_pipewire_name(name) || name.ends_with(".monitor") {
            continue;
        }
        if entry
            .get("monitor_source_of")
            .or_else(|| entry.get("monitor_of_sink"))
            .is_some_and(|v| !v.is_null() && v.as_str() != Some(""))
        {
            continue;
        }
        let name_lower = name.to_ascii_lowercase();
        // Skip internal virtual AEC/filter capture nodes and raw uncalibrated Asahi mic arrays
        // so cycling picks usable microphones.
        if name_lower.contains("orca_aec")
            || name_lower.contains("loopback")
            || name_lower.contains("rawmics")
        {
            continue;
        }

        let ports = entry.get("ports").and_then(Value::as_array);
        let available = match ports {
            None => true,
            Some(arr) if arr.is_empty() => true,
            Some(arr) => arr.iter().any(|p| {
                p.get("availability")
                    .and_then(Value::as_str)
                    .map(|a| !a.eq_ignore_ascii_case("not available"))
                    .unwrap_or(true)
            }),
        };
        if !available {
            continue;
        }

        let index = entry.get("index").and_then(Value::as_u64).unwrap_or(0) as u32;
        let props = entry.get("properties");
        let node_id = props
            .and_then(|p| p.get("object.id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| index.to_string());

        let description = entry
            .get("description")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                props
                    .and_then(|p| p.get("device.description"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or(name)
            .to_string();

        let active_port_name = entry
            .get("active_port")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let active_port_description = active_port_name.and_then(|ap| {
            ports.and_then(|arr| {
                arr.iter().find_map(|p| {
                    if p.get("name").and_then(Value::as_str) == Some(ap) {
                        p.get("description")
                            .and_then(Value::as_str)
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                    } else {
                        None
                    }
                })
            })
        });

        let desc_lower = description.to_ascii_lowercase();
        let port_lower = format!(
            "{} {}",
            active_port_name.unwrap_or("").to_ascii_lowercase(),
            active_port_description
                .as_deref()
                .unwrap_or("")
                .to_ascii_lowercase()
        );
        let asahi_rank = asahi_builtin_mic_rank(&name_lower, &desc_lower, &port_lower);

        let media_class = props
            .and_then(|p| p.get("media.class"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let target_object = props
            .and_then(|p| p.get("target.object").or_else(|| p.get("node.target")))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase());
        let is_virtual = name_lower.starts_with("effect_output.")
            || name_lower.starts_with("audio_effect.")
            || name_lower.starts_with("omarchy_")
            || name_lower.starts_with("easyeffects_")
            || media_class.to_ascii_lowercase().contains("virtual")
            || target_object.is_some();

        let raw_dev_id = props
            .and_then(|p| {
                p.get("device.id")
                    .or_else(|| p.get("alsa.card"))
                    .or_else(|| p.get("api.alsa.card"))
            })
            .and_then(|v| {
                v.as_str()
                    .map(|s| s.trim().to_string())
                    .or_else(|| v.as_u64().map(|n| n.to_string()))
            })
            .filter(|s| !s.is_empty());
        let device_key = raw_dev_id.map(|dev_id| {
            format!(
                "dev:{dev_id}:{}",
                active_port_name.unwrap_or("").to_ascii_lowercase()
            )
        });

        let is_default = default_source.is_some_and(|d| d.trim() == name);
        candidates.push(CandidateSource {
            info: AudioSinkInfo {
                index,
                node_id,
                name: name.to_string(),
                description,
                active_port_description,
                is_default,
            },
            name_lower,
            norm_desc: desc_lower,
            asahi_rank,
            device_key,
            target_object,
            is_virtual,
        });
    }

    let present_names: HashSet<String> = candidates.iter().map(|c| c.name_lower.clone()).collect();
    let targeted_names: HashSet<String> = candidates
        .iter()
        .filter_map(|c| c.target_object.as_ref())
        .filter(|t| present_names.contains(*t))
        .cloned()
        .collect();

    // Pass 1: Collapse nodes sharing the same physical/alias group key (`builtin:asahi_mic`,
    // explicit `target.object` fronting another present source, or identical hardware card+port),
    // preferring the highest-priority canonical wrapper and propagating `is_default`.
    let mut group_slot: HashMap<String, usize> = HashMap::new();
    let mut collapsed: Vec<(CandidateSource, u8)> = Vec::new();

    for cand in candidates {
        let (group_key, priority): (String, u8) = if let Some(rank) = cand.asahi_rank {
            ("builtin:asahi_mic".to_string(), rank)
        } else if let Some(ref target) = cand.target_object {
            if present_names.contains(target) {
                (format!("target:{target}"), 2)
            } else if let Some(ref dk) = cand.device_key {
                (dk.clone(), if cand.is_virtual { 2 } else { 1 })
            } else {
                (
                    format!("name:{}", cand.name_lower),
                    if cand.is_virtual { 2 } else { 1 },
                )
            }
        } else if targeted_names.contains(&cand.name_lower) {
            (format!("target:{}", cand.name_lower), 1)
        } else if let Some(ref dk) = cand.device_key {
            (dk.clone(), if cand.is_virtual { 2 } else { 1 })
        } else {
            (
                format!("name:{}", cand.name_lower),
                if cand.is_virtual { 2 } else { 1 },
            )
        };

        if let Some(&idx) = group_slot.get(&group_key) {
            let existing_default = collapsed[idx].0.info.is_default;
            let new_default = cand.info.is_default;
            if priority > collapsed[idx].1 {
                let mut replacement = cand;
                replacement.info.is_default = existing_default || new_default;
                collapsed[idx] = (replacement, priority);
            } else {
                collapsed[idx].0.info.is_default = existing_default || new_default;
            }
        } else {
            let idx = collapsed.len();
            group_slot.insert(group_key, idx);
            collapsed.push((cand, priority));
        }
    }

    // Pass 2: Collapse remaining virtual/effect alias nodes that have the exact same normalized
    // description as another candidate (never collapsing two distinct non-virtual physical mics).
    let mut final_sources: Vec<(CandidateSource, u8)> = Vec::with_capacity(collapsed.len());
    for (cand, prio) in collapsed {
        if !cand.norm_desc.is_empty() {
            if let Some(existing) = final_sources.iter_mut().find(|(other, _)| {
                other.norm_desc == cand.norm_desc && (other.is_virtual || cand.is_virtual)
            }) {
                let merged_default = existing.0.info.is_default || cand.info.is_default;
                if prio > existing.1 {
                    let mut replacement = cand;
                    replacement.info.is_default = merged_default;
                    *existing = (replacement, prio);
                } else {
                    existing.0.info.is_default = merged_default;
                }
                continue;
            }
        }
        final_sources.push((cand, prio));
    }

    Ok(final_sources.into_iter().map(|(c, _)| c.info).collect())
}

/// Extracts `(index, name)` of the active `orca_aec_source` node (if present) from
/// `LC_ALL=C pactl -f json list sources` output.
pub fn find_aec_source_in_pactl_json(raw_json: &str) -> Option<(u32, String)> {
    let entries: Vec<Value> = serde_json::from_str(raw_json).ok()?;
    let mut fallback: Option<(u32, String)> = None;
    for entry in &entries {
        let Some(name) = entry.get("name").and_then(Value::as_str).map(str::trim) else {
            continue;
        };
        if !is_safe_pipewire_name(name) || name.ends_with(".monitor") {
            continue;
        }
        let index = entry.get("index").and_then(Value::as_u64).unwrap_or(0) as u32;
        if name.eq_ignore_ascii_case("orca_aec_source") {
            return Some((index, name.to_string()));
        }
        if fallback.is_none() && name.to_ascii_lowercase().contains("orca_aec") {
            fallback = Some((index, name.to_string()));
        }
    }
    fallback
}

/// Parses `LC_ALL=C pactl list source-outputs` text and returns the numeric source-output IDs
/// belonging to Orca's `pw-record` wake/capture stream(s) that were moved off `orca_aec_source`
/// (strictly ignoring internal filter streams carrying `node.link-group` and non-Orca apps).
pub fn find_orca_pw_record_source_outputs_to_repin(
    source_outputs_text: &str,
    aec_source_index: Option<u32>,
    aec_source_name: &str,
) -> Vec<String> {
    #[derive(Default)]
    struct SourceOutputBlock {
        id: String,
        source_idx: Option<u32>,
        sample_spec: String,
        is_filter: bool,
        is_pw_record: bool,
        targets_aec: bool,
        is_comm_role: bool,
    }

    fn flush(block: &SourceOutputBlock, aec_source_index: Option<u32>, out: &mut Vec<String>) {
        if block.id.is_empty() || !block.id.bytes().all(|b| b.is_ascii_digit()) || block.is_filter {
            return;
        }
        if aec_source_index.is_some() && block.source_idx == aec_source_index {
            return;
        }
        let is_orca_stream = block.is_pw_record
            && (block.targets_aec || block.is_comm_role || block.sample_spec.contains("16000Hz"));
        if is_orca_stream {
            out.push(block.id.clone());
        }
    }

    let aec_lower = aec_source_name.trim().to_ascii_lowercase();
    let mut out = Vec::new();
    let mut cur: Option<SourceOutputBlock> = None;

    for raw_line in source_outputs_text.lines() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("Source Output #") {
            if let Some(prev) = cur.take() {
                flush(&prev, aec_source_index, &mut out);
            }
            let id: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            cur = Some(SourceOutputBlock {
                id,
                ..Default::default()
            });
            continue;
        }
        let Some(block) = cur.as_mut() else {
            continue;
        };
        if let Some(src_val) = line.strip_prefix("Source:") {
            block.source_idx = src_val.trim().parse::<u32>().ok();
        } else if let Some(spec) = line.strip_prefix("Sample Specification:") {
            block.sample_spec = spec.trim().to_string();
        } else if let Some((k, v)) = line.split_once('=') {
            let key = k.trim();
            let val = v.trim().trim_matches('"').trim();
            let val_lower = val.to_ascii_lowercase();
            match key {
                "node.link-group" if !val.is_empty() => {
                    block.is_filter = true;
                }
                "application.process.binary" | "application.name" | "node.name" | "media.name"
                    if val_lower == "pw-record" || val_lower.contains("orca") =>
                {
                    block.is_pw_record = true;
                }
                "target.object" | "node.target"
                    if (!aec_lower.is_empty() && val_lower == aec_lower)
                        || val_lower.contains("orca_aec") =>
                {
                    block.targets_aec = true;
                }
                "media.role" if val_lower == "communication" => {
                    block.is_comm_role = true;
                }
                _ => {}
            }
        }
    }

    if let Some(last) = cur {
        flush(&last, aec_source_index, &mut out);
    }

    out
}

async fn repin_orca_pw_record_to_aec(aec_source: Option<&(u32, String)>) -> usize {
    let Some((aec_idx, aec_name)) = aec_source else {
        return 0;
    };
    if !is_safe_pipewire_name(aec_name) {
        return 0;
    }
    let Ok(so_out) = run_argv_with_env(
        "pactl",
        &["list", "source-outputs"],
        &[("LC_ALL", "C")],
        SHORT_CMD_TIMEOUT,
    )
    .await
    else {
        return 0;
    };
    if !so_out.success {
        return 0;
    }
    let ids = find_orca_pw_record_source_outputs_to_repin(&so_out.stdout, Some(*aec_idx), aec_name);
    let mut repinned = 0usize;
    for id in ids {
        if let Ok(move_out) = run_argv_with_env(
            "pactl",
            &["move-source-output", &id, aec_name],
            &[("LC_ALL", "C")],
            SHORT_CMD_TIMEOUT,
        )
        .await
        {
            if move_out.success {
                repinned += 1;
            }
        }
    }
    repinned
}

/// Matches a user spoken device query (`"airpods"`, `"headphones"`, `"speakers"`, `"hdmi"`, etc.)
/// against available audio sinks.
pub fn match_audio_sink<'a>(
    sinks: &'a [AudioSinkInfo],
    query: &str,
) -> Result<&'a AudioSinkInfo, String> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Err("audio device query cannot be empty".to_string());
    }
    if sinks.is_empty() {
        return Err("No available audio output devices were found.".to_string());
    }

    let q = trimmed.to_ascii_lowercase();
    let haystack = |s: &AudioSinkInfo| -> String {
        format!(
            "{} {} {}",
            s.description.to_ascii_lowercase(),
            s.name.to_ascii_lowercase(),
            s.active_port_description
                .as_deref()
                .unwrap_or("")
                .to_ascii_lowercase()
        )
    };

    // 1. Exact description or sink name match
    if let Some(found) = sinks.iter().find(|s| {
        s.description.eq_ignore_ascii_case(trimmed) || s.name.eq_ignore_ascii_case(trimmed)
    }) {
        return Ok(found);
    }

    // 2. Direct substring match on description / name / active port
    if let Some(found) = sinks.iter().find(|s| haystack(s).contains(&q)) {
        return Ok(found);
    }

    // 3. Semantic alias fallback
    let alias_keywords: &[&str] = match q.as_str() {
        "speaker" | "speakers" | "built-in" | "builtin" | "internal" | "laptop" | "macbook" => &[
            "-convolver",
            "omarchy_speaker_tuning",
            "speaker",
            "internal",
            "built-in",
        ],
        "headphone" | "headphones" | "headset" | "earbuds" | "earphones" => {
            &["headphone", "headset", "airpod", "buds", "bluez", "usb"]
        }
        "airpods" | "airpod" => &["airpod", "bluez"],
        "bluetooth" | "bt" => &["bluez", "bluetooth"],
        "hdmi" | "monitor" | "tv" | "displayport" => &["hdmi", "displayport", "dp"],
        "usb" | "dac" => &["usb"],
        _ => &[],
    };

    for &kw in alias_keywords {
        if let Some(found) = sinks.iter().find(|s| {
            let h = haystack(s);
            if kw == "speaker" && is_external_or_headphone_sink(&s.name) {
                return false;
            }
            h.contains(kw)
        }) {
            return Ok(found);
        }
    }

    let names: Vec<&str> = sinks.iter().map(|s| s.description.as_str()).collect();
    Err(format!(
        "No available audio device matched '{trimmed}'. Available outputs: {}.",
        names.join(", ")
    ))
}

async fn query_fronted_sink() -> Option<String> {
    let out = run_argv_with_env(
        "omarchy-audio-tuning",
        &["fronted-sink"],
        &[("LC_ALL", "C")],
        SHORT_CMD_TIMEOUT,
    )
    .await
    .ok()?;
    if !out.success {
        return None;
    }
    let trimmed = out.stdout.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

async fn query_available_sinks() -> Result<Vec<AudioSinkInfo>, String> {
    let (fronted, default_res, list_res) = tokio::join!(
        query_fronted_sink(),
        run_argv_with_env(
            "pactl",
            &["get-default-sink"],
            &[("LC_ALL", "C")],
            SHORT_CMD_TIMEOUT,
        ),
        run_argv_with_env(
            "pactl",
            &["-f", "json", "list", "sinks"],
            &[("LC_ALL", "C")],
            SHORT_CMD_TIMEOUT,
        ),
    );
    let list_out = list_res?;
    if !list_out.success {
        let detail = first_non_empty(&[&list_out.stderr, &list_out.stdout])
            .unwrap_or("pactl list sinks failed");
        return Err(format!("failed to query audio outputs: {detail}"));
    }
    let default_sink = default_res
        .ok()
        .filter(|o| o.success)
        .map(|o| o.stdout.trim().to_string())
        .filter(|s| !s.is_empty());

    parse_available_audio_sinks(
        &list_out.stdout,
        fronted.as_deref(),
        default_sink.as_deref(),
    )
}

/// Executes `audio_device` actions (`list`, `switch_next`, `set_output`, `switch_input`).
pub async fn exec_audio_device(args: &Value) -> ActionOutcome {
    let action = required_str(args, "action")?.to_ascii_lowercase();
    match action.as_str() {
        "list" => {
            let sinks = query_available_sinks().await?;
            if sinks.is_empty() {
                return Ok((
                    "No available audio output devices found.".to_string(),
                    Some(json!({ "outputs": [] })),
                ));
            }
            let labels: Vec<String> = sinks
                .iter()
                .map(|s| {
                    if s.is_default {
                        format!("{} (active)", s.description)
                    } else {
                        s.description.clone()
                    }
                })
                .collect();
            let summary = format!("Available audio outputs: {}.", labels.join(", "));
            Ok((
                summary,
                Some(json!({
                    "count": sinks.len(),
                    "outputs": sinks
                })),
            ))
        }
        "switch_next" => {
            run_omarchy_checked(&["audio", "output", "switch"], CMD_TIMEOUT).await?;
            let active_label = query_available_sinks()
                .await
                .ok()
                .and_then(|sinks| sinks.into_iter().find(|s| s.is_default))
                .map(|s| s.description);
            let summary = match &active_label {
                Some(desc) => format!("Switched audio output to {desc}."),
                None => "Switched to the next audio output.".to_string(),
            };
            Ok((summary, Some(json!({ "active_output": active_label }))))
        }
        "set_output" => {
            let device = required_str(args, "device")?;
            if device.len() > 120 || device.chars().any(|c| c.is_control()) {
                return Err(format!("invalid audio device query '{device}'"));
            }
            let sinks = query_available_sinks().await?;
            let matched = match_audio_sink(&sinks, device)?.clone();

            run_omarchy_checked(
                &[
                    "audio",
                    "output",
                    "set",
                    "default",
                    &matched.node_id,
                    &matched.name,
                ],
                CMD_TIMEOUT,
            )
            .await?;

            Ok((
                format!("Switched audio output to {}.", matched.description),
                Some(json!({
                    "node_id": matched.node_id,
                    "sink_name": matched.name,
                    "description": matched.description
                })),
            ))
        }
        "switch_input" => {
            let query = optional_str(args, "device");
            let (def_res, list_res) = tokio::join!(
                run_argv_with_env(
                    "pactl",
                    &["get-default-source"],
                    &[("LC_ALL", "C")],
                    SHORT_CMD_TIMEOUT,
                ),
                run_argv_with_env(
                    "pactl",
                    &["-f", "json", "list", "sources"],
                    &[("LC_ALL", "C")],
                    SHORT_CMD_TIMEOUT,
                ),
            );

            if let Ok(list_out) = list_res {
                if list_out.success {
                    let aec_source = find_aec_source_in_pactl_json(&list_out.stdout);
                    let default_src = def_res
                        .ok()
                        .filter(|o| o.success)
                        .map(|o| o.stdout.trim().to_string())
                        .filter(|s| !s.is_empty());
                    if let Ok(sources) =
                        parse_available_audio_sources(&list_out.stdout, default_src.as_deref())
                    {
                        if let Some(dev_query) = query {
                            let target = match_audio_sink(&sources, dev_query)?.clone();
                            run_omarchy_checked(
                                &[
                                    "audio",
                                    "input",
                                    "set",
                                    "default",
                                    &target.node_id,
                                    &target.name,
                                ],
                                CMD_TIMEOUT,
                            )
                            .await?;
                            let repinned = repin_orca_pw_record_to_aec(aec_source.as_ref()).await;
                            return Ok((
                                format!("Switched microphone input to {}.", target.description),
                                Some(json!({
                                    "node_id": target.node_id,
                                    "source_name": target.name,
                                    "description": target.description,
                                    "repinned_aec_outputs": repinned
                                })),
                            ));
                        }
                        if sources.len() >= 2 {
                            let cur_idx = sources.iter().position(|s| s.is_default).unwrap_or(0);
                            let next = &sources[(cur_idx + 1) % sources.len()];
                            run_omarchy_checked(
                                &[
                                    "audio",
                                    "input",
                                    "set",
                                    "default",
                                    &next.node_id,
                                    &next.name,
                                ],
                                CMD_TIMEOUT,
                            )
                            .await?;
                            let repinned = repin_orca_pw_record_to_aec(aec_source.as_ref()).await;
                            return Ok((
                                format!("Switched microphone input to {}.", next.description),
                                Some(json!({
                                    "node_id": next.node_id,
                                    "source_name": next.name,
                                    "description": next.description,
                                    "repinned_aec_outputs": repinned
                                })),
                            ));
                        } else if sources.len() == 1 {
                            return Ok((
                                format!(
                                    "Only one audio input is available: {}.",
                                    sources[0].description
                                ),
                                Some(json!({
                                    "source_name": sources[0].name,
                                    "description": sources[0].description
                                })),
                            ));
                        }
                    }
                }
            }

            Err("No switchable microphone inputs found.".to_string())
        }
        other => Err(format!(
            "invalid audio_device action '{other}': expected 'list', 'switch_next', 'set_output', or 'switch_input'"
        )),
    }
}
