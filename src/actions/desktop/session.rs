//! Changes that depend on what the Omarchy shell and compositor report.
//! A successful launcher exit alone cannot confirm a workspace change or lock.

use super::{
    run_argv, run_omarchy_checked, ActionOutcome, CancellationToken, Duration, FocusTarget,
    CMD_TIMEOUT, FOCUS_CHANGED,
};
use serde_json::{json, Value};

const PROBE: Duration = Duration::from_millis(550);
const UNVERIFIED_LOCK: &str =
    "I couldn’t confirm that the screen is locked. Check it before stepping away.";
const UNVERIFIED_LAYOUT: &str = "I couldn’t confirm the layout change. Check this workspace.";

async fn lock_status() -> Option<Value> {
    let out = run_argv("omarchy-shell", &["lock", "status"], PROBE)
        .await
        .ok()?;
    if !out.success {
        return None;
    }
    serde_json::from_str(&out.stdout).ok()
}

pub(in crate::actions) async fn exec_system_lock(cancel: &CancellationToken) -> ActionOutcome {
    // In Tiny, 'omarchy system lock' logs out and can lose work. The
    // request to lock grants no permission to end a session.
    if std::env::var_os("OMARCHY_TINY").is_some_and(|s| s == "1") {
        return Err("Omarchy Tiny would sign you out. I left the session open.".into());
    }
    if let Some(state) = lock_status().await {
        if state["secure"] == true {
            return Ok(("The screen is already locked.".into(), None));
        }
        if state["passwordPam"] == false {
            return Err(
                "The screen is unlocked. Configure password authentication in Omarchy first."
                    .into(),
            );
        }
    }
    if cancel.is_cancelled() {
        return Err("Screen lock cancelled.".into());
    }
    // The helper can exit successfully even when the shell rejected it.
    // Check the secure flag, not merely locked, requested or pending.
    let _ = run_argv("omarchy", &["system", "lock"], CMD_TIMEOUT).await;
    for attempt in 0..7 {
        let state = lock_status().await.ok_or(UNVERIFIED_LOCK)?;
        if state["secure"] == true {
            return Ok(("Locked the screen.".into(), Some(json!({"secure": true}))));
        }
        if cancel.is_cancelled() || attempt == 6 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(90)).await;
    }
    Err(UNVERIFIED_LOCK.into())
}

async fn layout(workspace: &str) -> Result<String, String> {
    let result = run_omarchy_checked(
        &["hyprland", "workspace", "layout", "current", workspace],
        CMD_TIMEOUT,
    )
    .await
    .map_err(|_| UNVERIFIED_LAYOUT)?;
    Ok(result.trim().to_owned())
}

pub(in crate::actions) async fn exec_workspace_layout_toggle(
    focus: Option<&FocusTarget>,
    cancel: &CancellationToken,
) -> ActionOutcome {
    let captured;
    let focus = match focus {
        Some(target) => target,
        None => {
            captured = FocusTarget::capture().await;
            &captured
        }
    };
    let workspace = focus
        .workspace()
        .await
        .filter(|ws| ws.id > 0)
        .ok_or(FOCUS_CHANGED)?;
    let id = workspace.id.to_string();
    let target = match layout(&id).await?.as_str() {
        "dwindle" => "floating",
        "floating" => "scrolling",
        "scrolling" => "dwindle",
        _ => return Err("I couldn’t identify the current workspace layout.".into()),
    };
    // The setter operates on the active workspace. Revalidate after the
    // lookup and never retry a write. Query the original ID explicitly.
    if focus.workspace().await.as_ref() != Some(&workspace) {
        return Err(FOCUS_CHANGED.into());
    }
    if cancel.is_cancelled() {
        return Err("Layout change cancelled.".into());
    }
    let _ = run_omarchy_checked(
        &["hyprland", "workspace", "layout", "toggle", target],
        CMD_TIMEOUT,
    )
    .await;
    if layout(&id).await? != target || focus.workspace().await.as_ref() != Some(&workspace) {
        return Err(UNVERIFIED_LAYOUT.into());
    }
    let label = if target == "dwindle" {
        "tiling"
    } else {
        target
    };
    Ok((
        format!("Workspace {id} now uses the {label} layout."),
        Some(json!({"workspace": workspace.id, "layout": target})),
    ))
}
