//! Omarchy can drop a concurrent brightness keypress with a successful
//! exit, and an OSD failure can follow an effective change. The measured
//! value on the original connector is the receipt in both cases.
use super::{
    required_str, run_argv, validate_brightness_value, ActionOutcome, CancellationToken,
    FocusTarget, Value, CMD_TIMEOUT,
};
use serde_json::json;

const DISPLAY_UNKNOWN: &str =
    "I couldn’t verify the original display. Focus that screen and ask again.";
const BRIGHTNESS_UNKNOWN: &str =
    "I couldn’t verify the brightness. Check the display before trying again.";

fn target(current: u8, valid: &str) -> Option<u8> {
    if let Some(increase) = valid.strip_prefix('+') {
        let increment = increase.strip_suffix('%')?.parse::<u8>().ok()?;
        Some(current.saturating_add(increment).min(100))
    } else if let Some(decrease) = valid.strip_suffix("%-") {
        // Keep a lit display visible, as Omarchy does at its bottom step.
        Some(
            current
                .saturating_sub(decrease.parse().ok()?)
                .max(current.min(1)),
        )
    } else {
        valid.strip_suffix('%')?.parse().ok()
    }
}

async fn read(monitor: &str) -> Result<u8, String> {
    let result = run_argv(
        "omarchy",
        &["brightness", "display", "--monitor", monitor],
        CMD_TIMEOUT,
    )
    .await
    .map_err(|_| BRIGHTNESS_UNKNOWN)?;
    let value = result.stdout.trim();
    let value = value.strip_suffix('%').unwrap_or(value);
    value
        .parse::<u8>()
        .ok()
        .filter(|n| result.success && *n <= 100)
        .ok_or_else(|| BRIGHTNESS_UNKNOWN.into())
}

pub(in crate::actions) async fn exec_brightness_adjust(
    args: &Value,
    focus: Option<&FocusTarget>,
    cancel: &CancellationToken,
) -> ActionOutcome {
    let value = validate_brightness_value(required_str(args, "value")?)?;
    let captured;
    let focus = match focus {
        Some(f) => f,
        None => {
            captured = FocusTarget::capture().await;
            &captured
        }
    };
    let display = focus.workspace().await.ok_or(DISPLAY_UNKNOWN)?;
    let before = read(&display.monitor).await?;
    let desired = target(before, &value).ok_or(BRIGHTNESS_UNKNOWN)?;
    if focus.workspace().await.as_ref() != Some(&display) {
        return Err(DISPLAY_UNKNOWN.into());
    }
    if cancel.is_cancelled() {
        return Err("Brightness request cancelled.".into());
    }
    if before != desired {
        let percent = format!("{desired}%");
        // One absolute request. Replaying a relative request after a lost
        // reply could change brightness twice.
        let _ = run_argv(
            "omarchy",
            &[
                "brightness",
                "display",
                "--monitor",
                &display.monitor,
                &percent,
            ],
            CMD_TIMEOUT,
        )
        .await;
        let observed = read(&display.monitor).await?;
        if observed != desired {
            return Err(format!(
                "The display reports {observed}% brightness. I couldn’t confirm {desired}%."
            ));
        }
    }
    let when = if before == desired { "already" } else { "now" };
    Ok((
        format!("Brightness is {when} {desired}%."),
        Some(json!({"value":format!("{desired}%"), "changed":before != desired})),
    ))
}

#[cfg(test)]
mod tests {
    use super::target;

    #[test]
    fn brightness_respects_the_limits_of_the_display() {
        assert_eq!(target(0, "10%-"), Some(0));
        assert_eq!(target(4, "10%-"), Some(1));
        assert_eq!(target(1, "10%-"), Some(1));
        assert_eq!(target(49, "+10%"), Some(59));
        assert_eq!(target(93, "+15%"), Some(100));
        assert_eq!(target(100, "+10%"), Some(100));
        assert_eq!(target(100, "51%"), Some(51));
    }
}
