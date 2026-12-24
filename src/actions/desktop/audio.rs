//! Apply one explicit change to a named device. Re-resolving a default at
//! dispatch can touch an unrelated output. Omarchy's relative volume helper
//! also unmutes the sink, even for "quieter".
use std::time::Duration;

use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use super::{run_argv, ActionOutcome};
use crate::tool_policy::{
    required_nonempty_str, required_str, validate_mute_action, validate_volume_delta, MuteAction,
    VolumeDelta,
};

const TIMEOUT: Duration = Duration::from_secs(2);
const VOLUME_NORM: u64 = 65_536;
const NO_OUTPUT: &str = "I couldn't identify the audio output.";
const VOLUME_UNKNOWN: &str = "I couldn't confirm the output volume.";

fn named_device(raw: &str) -> Option<String> {
    let name = raw.trim();
    // Neither a pactl magic default nor a transient numeric index is a name.
    (!name.starts_with('-')
        && name.len() <= 255
        && name.bytes().any(|c| c.is_ascii_alphabetic())
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-:".contains(&c)))
    .then(|| name.to_owned())
}

async fn query(program: &str, args: &[&str]) -> Option<String> {
    let output = run_argv(program, args, TIMEOUT).await.ok()?;
    output.success.then_some(output.stdout)
}

/// Keep Omarchy's DSP-aware selection of the actual volume control.
pub async fn current_output_sink() -> Option<String> {
    named_device(&query("omarchy", &["audio", "output", "sink"]).await?)
}

async fn current_microphone() -> Option<String> {
    let source = query("pactl", &["get-default-source"]).await?;
    named_device(&source).filter(|s| !s.ends_with(".monitor"))
}

async fn write(args: &[&str], cancel: &CancellationToken, unknown: &str) -> Result<(), String> {
    tokio::select! {
        biased;
        _ = cancel.cancelled() => Err("Cancelled.".into()),
        out = query("pactl", args) => out.map(|_| ()).ok_or_else(|| unknown.to_string()),
    }
}

// The channel order matters when writing raw levels. pactl's JSON volume
// object has no ordering guarantee, so read the C-locale channel list.
fn channels(raw: &str) -> Option<Vec<u32>> {
    let values = raw.lines().next()?.strip_prefix("Volume:")?.split(',');
    let levels = values
        .map(|channel| {
            let (name, value) = channel.split_once(':')?;
            if name.trim().is_empty() {
                return None;
            }
            let (level, _) = value.split_once('/')?;
            level.trim().parse::<u32>().ok()
        })
        .collect::<Option<Vec<_>>>()?;
    (1..=31).contains(&levels.len()).then_some(levels)
}

async fn volume(sink: &str) -> Option<Vec<u32>> {
    channels(&query("pactl", &["get-sink-volume", sink]).await?)
}

fn percent(levels: &[u32]) -> u64 {
    let peak = u64::from(levels.iter().copied().max().unwrap_or_default());
    (peak * 100 + VOLUME_NORM / 2) / VOLUME_NORM
}

fn target(delta: VolumeDelta, current: u64) -> u64 {
    match delta {
        VolumeDelta::Raise => target(VolumeDelta::RelativePlus(5), current),
        VolumeDelta::Lower => target(VolumeDelta::RelativeMinus(5), current),
        VolumeDelta::RelativePlus(n) => (current + u64::from(n)).min(100).max(current),
        VolumeDelta::RelativeMinus(n) => current.saturating_sub(u64::from(n)),
        VolumeDelta::AbsolutePercent(n) => u64::from(n),
    }
}

fn scale(levels: &[u32], next: u64) -> Vec<String> {
    let peak = u64::from(levels.iter().copied().max().unwrap_or_default());
    let value = next * VOLUME_NORM / 100;
    levels
        .iter()
        .map(|raw| {
            // At total silence there is no channel ratio to preserve.
            (u64::from(*raw) * value + peak / 2)
                .checked_div(peak)
                .unwrap_or(value)
                .to_string()
        })
        .collect()
}

pub(in crate::actions) async fn exec_volume_adjust(
    args: &Value,
    expected_output: Option<&str>,
    cancel: &CancellationToken,
) -> ActionOutcome {
    let requested = required_str(args, "delta")?;
    let delta = validate_volume_delta(requested)?;
    let sink = current_output_sink().await.ok_or(NO_OUTPUT)?;
    if expected_output.is_some_and(|expected| expected != sink) {
        return Err("The audio output changed. Please specify the volume again.".into());
    }
    let levels = volume(&sink).await.ok_or(VOLUME_UNKNOWN)?;
    if current_output_sink().await.as_ref() != Some(&sink) {
        return Err("The audio output changed. Please specify the volume again.".into());
    }
    let current = percent(&levels);
    let next = target(delta, current);
    let changed = current != next;
    let (summary, actual) = if changed {
        let values = scale(&levels, next);
        let mut command = vec!["set-sink-volume", &sink];
        command.extend(values.iter().map(String::as_str));
        write(&command, cancel, VOLUME_UNKNOWN).await?;
        let observed = volume(&sink).await.ok_or(VOLUME_UNKNOWN)?;
        let actual = percent(&observed);
        if current_output_sink().await.as_ref() != Some(&sink) || actual != next {
            return Err(VOLUME_UNKNOWN.into());
        }
        if !cancel.is_cancelled() {
            // Keep the desktop indicator without asking it to mutate audio.
            let icon = if actual == 0 || muted(false, &sink).await == Some(true) {
                "volume-muted"
            } else {
                "volume-high"
            };
            if !cancel.is_cancelled() {
                let _ = query(
                    "omarchy",
                    &[
                        "osd",
                        "-i",
                        icon,
                        "-p",
                        &actual.to_string(),
                        "--audio-sink",
                        &sink,
                    ],
                )
                .await;
            }
        }
        (format!("Set volume to {actual} percent."), actual)
    } else {
        (format!("Volume is already at {current} percent."), current)
    };
    Ok((
        summary,
        Some(json!({"delta":requested, "volume_percent":actual, "changed":changed})),
    ))
}

async fn muted(mic: bool, device: &str) -> Option<bool> {
    let command = if mic {
        "get-source-mute"
    } else {
        "get-sink-mute"
    };
    match query("pactl", &[command, device]).await?.trim() {
        "Mute: yes" => Some(true),
        "Mute: no" => Some(false),
        _ => None,
    }
}

async fn default_device(mic: bool) -> Option<String> {
    if mic {
        current_microphone().await
    } else {
        current_output_sink().await
    }
}

pub(in crate::actions) async fn exec_mute(
    args: &Value,
    mic: bool,
    cancel: &CancellationToken,
) -> ActionOutcome {
    let verb = if !mic && args.get("action").is_none() {
        "toggle"
    } else {
        required_nonempty_str(args, "action")?
    };
    let action = validate_mute_action(Some(verb))?;
    let (name, set, unknown) = if mic {
        (
            "Microphone",
            "set-source-mute",
            "I couldn't confirm the microphone mute state.",
        )
    } else {
        (
            "Audio",
            "set-sink-mute",
            "I couldn't confirm the speaker mute state.",
        )
    };
    let device = default_device(mic).await.ok_or(unknown)?;
    let before = muted(mic, &device).await.ok_or(unknown)?;
    if default_device(mic).await.as_ref() != Some(&device) {
        return Err("The audio device changed. Please ask again.".into());
    }
    let desired = match action {
        MuteAction::Toggle => !before,
        MuteAction::Mute => true,
        MuteAction::Unmute => false,
    };
    let changed = desired != before;
    let state = if desired { "muted" } else { "unmuted" };
    let summary = if changed {
        write(
            &[set, &device, if desired { "1" } else { "0" }],
            cancel,
            unknown,
        )
        .await?;
        if muted(mic, &device).await != Some(desired)
            || default_device(mic).await.as_ref() != Some(&device)
        {
            return Err(unknown.into());
        }
        if mic && !cancel.is_cancelled() {
            let _ = query(
                "omarchy",
                &[
                    "brightness",
                    "keyboard",
                    "mute",
                    if desired { "on" } else { "off" },
                ],
            )
            .await;
        }
        format!("{name} {state}.")
    } else {
        format!("{name} is already {state}.")
    };
    Ok((
        summary,
        Some(json!({"action":verb, "muted":desired,"changed":changed})),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volume_tracks_loudest_channel_without_flattening_balance() {
        let data = "Volume: front-left: 19661 / 30% / -31.37 dB, front-right: 32768 / 50% / -18.06 dB\n balance 0.40";
        let levels = channels(data).unwrap();
        assert_eq!(percent(&levels), 50);
        assert_eq!(scale(&levels, 25), ["9831", "16384"]);
        assert_eq!(scale(&[0, 0], 50), ["32768", "32768"]);
        assert_eq!(scale(&[1, 0], 100), ["65536", "0"]);
        assert_eq!(target(VolumeDelta::Raise, 112), 112);
        assert_eq!(target(VolumeDelta::RelativePlus(10), 95), 100);
        assert_eq!(target(VolumeDelta::RelativeMinus(6), 2), 0);
        assert_eq!(target(VolumeDelta::AbsolutePercent(60), 2), 60);
    }

    #[test]
    fn malformed_levels_and_ambiguous_devices_are_unusable() {
        for raw in [
            "Volume: ",
            "Volume: front-left: 42 / 2%,bad",
            "front-left: 232 / 12%",
            "Volume: A: -1 / -1%",
        ] {
            assert!(channels(raw).is_none());
        }
        for name in [
            "",
            "123",
            "-a",
            "one\ntwo",
            "@DEFAULT_SOURCE@",
            "@DEFAULT_SINK@",
        ] {
            assert!(named_device(name).is_none());
        }
        assert!(named_device("bluez_output.12_34_56.1\n").is_some());
    }
}
