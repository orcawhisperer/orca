//! Target a single MPRIS owner. Never retry a lost reply or substitute
//! another player after selection. Read transport state independently.
use super::{
    required_str, validate_media_action, validate_media_player, ActionOutcome, CancellationToken,
    Duration, MediaAction, Value, MPRIS_PLAYER_PROBE_TIMEOUT, MPRIS_TIMEOUT,
};
use serde_json::json;
use tokio::time::timeout;
use zbus::{fdo::DBusProxy, Connection};

const ROOT: &str = "org.mpris.MediaPlayer2";
const PLAYER: &str = "org.mpris.MediaPlayer2.Player";
const PATH: &str = "/org/mpris/MediaPlayer2";
const AMBIGUOUS: &str = "More than one player matches. Please name one player.";
const MISSING: &str = "I couldn’t find the requested media player.";
const UNVERIFIED: &str = "I couldn’t confirm playback. Check the player before trying again.";
const NO_CONTROL: &str = "That player can’t confirm that control is available.";

/// Discovered MPRIS D-Bus player metadata used for deterministic target selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MprisPlayerInfo {
    pub bus_name: String,
    pub identity: Option<String>,
    pub desktop_entry: Option<String>,
    pub playback_status: Option<String>,
}

impl MprisPlayerInfo {
    /// Human-readable short player name derived from D-Bus `Identity`, `DesktopEntry`, or bus suffix.
    pub fn display_name(&self) -> String {
        if let Some(id) = self
            .identity
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return id.to_string();
        }
        if let Some(de) = self
            .desktop_entry
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return de.to_string();
        }
        let suffix = self
            .bus_name
            .strip_prefix("org.mpris.MediaPlayer2.")
            .unwrap_or(&self.bus_name);
        suffix
            .split(".instance")
            .next()
            .unwrap_or(suffix)
            .to_string()
    }

    fn matches_filter(&self, filter_lower: &str) -> bool {
        let suffix = self
            .bus_name
            .strip_prefix("org.mpris.MediaPlayer2.")
            .unwrap_or(&self.bus_name)
            .to_ascii_lowercase();
        let base = suffix
            .split_once(".instance")
            .map_or(suffix.as_str(), |(name, _)| name);
        filter_lower == suffix
            || filter_lower == base
            || [&self.identity, &self.desktop_entry]
                .into_iter()
                .flatten()
                .any(|s| s.trim().eq_ignore_ascii_case(filter_lower))
    }

    fn playback_priority(&self) -> u8 {
        match self.playback_status.as_deref() {
            Some("Playing") => 3,
            Some("Paused") => 2,
            _ => 1,
        }
    }
}

/// Deterministically selects the target MPRIS player from `players`.
///
/// When `requested_player` is `Some(name)`:
/// - Matches ONLY players whose bus name, D-Bus `Identity`, or `DesktopEntry` matches `name`
///   (case-insensitive).
/// - If NO player matches, fails closed with an honest error listing active players and guiding
///   web-app players (e.g. Spotify in browser) to `browser_switch_tab` / `browser_act` — NEVER
///   silently hijacking an unrelated player such as Brave/YouTube!
pub fn select_mpris_player(
    players: &[MprisPlayerInfo],
    requested_player: Option<&str>,
) -> Result<MprisPlayerInfo, String> {
    let filter = requested_player.map(str::trim).filter(|s| !s.is_empty());

    if players.is_empty() {
        return match filter {
            Some(req) => Err(format!(
                "No active MPRIS media player matched '{req}' (active players: none). If {req} is open as a web app in your browser, use browser_switch_tab or browser_act instead."
            )),
            None => Err("No active media player found.".to_string()),
        };
    }

    let eligible: Vec<&MprisPlayerInfo> = if let Some(req) = filter {
        let req_lower = req.to_ascii_lowercase();
        let matched: Vec<&MprisPlayerInfo> = players
            .iter()
            .filter(|p| p.matches_filter(&req_lower))
            .collect();
        if matched.is_empty() {
            let active_list: Vec<String> =
                players.iter().map(MprisPlayerInfo::display_name).collect();
            return Err(format!(
                "No active MPRIS media player matched '{req}' (active players: {}). If {req} is open as a web app in your browser, use browser_switch_tab or browser_act instead.",
                active_list.join(", ")
            ));
        }
        matched
    } else {
        players.iter().collect()
    };

    // An unavailable status could belong to the player the user hears.
    // A known paused player is not a safe substitute.
    if eligible.len() > 1 && eligible.iter().any(|p| p.playback_status.is_none()) {
        return Err(AMBIGUOUS.into());
    }
    let priority = eligible
        .iter()
        .map(|p| p.playback_priority())
        .max()
        .ok_or(MISSING)?;
    let mut best = eligible
        .into_iter()
        .filter(|p| p.playback_priority() == priority);
    let target = best.next().ok_or(MISSING)?;
    if best.next().is_some() {
        return Err(AMBIGUOUS.into());
    }
    Ok(target.clone())
}

async fn owner(bus: &DBusProxy<'_>, name: &str) -> Option<String> {
    bus.get_name_owner(name.try_into().ok()?)
        .await
        .ok()
        .map(|v| v.to_string())
}

// Fetch a single, current property from the selected instance. Do not
// cache playback state or read unrelated track metadata and media URLs.
async fn property(
    conn: &Connection,
    target: &str,
    interface: &str,
    key: &str,
) -> Option<zbus::zvariant::OwnedValue> {
    let proxy = zbus::Proxy::new(conn, target, PATH, "org.freedesktop.DBus.Properties")
        .await
        .ok()?;
    proxy.call("Get", &(interface, key)).await.ok()
}

async fn status(conn: &Connection, target: &str) -> Option<String> {
    let value = property(conn, target, PLAYER, "PlaybackStatus").await?;
    String::try_from(value)
        .ok()
        .filter(|s| matches!(s.as_str(), "Playing" | "Paused" | "Stopped"))
}

async fn available(conn: &Connection, target: &str, key: &str) -> bool {
    property(conn, target, PLAYER, key)
        .await
        .and_then(|v| bool::try_from(v).ok())
        == Some(true)
}

async fn probe(
    conn: &Connection,
    bus: &DBusProxy<'_>,
    name: &str,
) -> Option<(MprisPlayerInfo, String)> {
    let target = owner(bus, name).await?;
    let (identity, desktop, playback_status) = tokio::join!(
        property(conn, &target, ROOT, "Identity"),
        property(conn, &target, ROOT, "DesktopEntry"),
        status(conn, &target)
    );
    Some((
        MprisPlayerInfo {
            bus_name: name.to_owned(),
            identity: identity.and_then(|v| String::try_from(v).ok()),
            desktop_entry: desktop.and_then(|v| String::try_from(v).ok()),
            playback_status,
        },
        target,
    ))
}

pub(in crate::actions) async fn exec_media_control(
    args: &Value,
    cancel: &CancellationToken,
) -> ActionOutcome {
    let action = validate_media_action(required_str(args, "action")?)?;
    let filter = validate_media_player(args.get("player").and_then(Value::as_str))?;
    timeout(MPRIS_TIMEOUT, control(action, filter.as_deref(), cancel))
        .await
        .map_err(|_| UNVERIFIED)?
}

async fn control(
    action: MediaAction,
    filter: Option<&str>,
    cancel: &CancellationToken,
) -> ActionOutcome {
    let conn = Connection::session().await.map_err(|_| MISSING)?;
    let bus = DBusProxy::new(&conn).await.map_err(|_| MISSING)?;
    let names = bus.list_names().await.map_err(|_| MISSING)?;
    let candidates = names
        .iter()
        .map(|n| n.as_str())
        .filter(|n| n.starts_with("org.mpris.MediaPlayer2."));
    let probes =
        candidates.map(|name| timeout(MPRIS_PLAYER_PROBE_TIMEOUT, probe(&conn, &bus, name)));
    let results = futures_util::future::join_all(probes).await;
    let (players, owners): (Vec<_>, Vec<_>) = results
        .into_iter()
        .map(|r| r.ok().flatten())
        .collect::<Option<Vec<_>>>()
        .ok_or(UNVERIFIED)?
        .into_iter()
        .unzip();
    let selected = select_mpris_player(&players, filter).map_err(|reason| {
        if reason == AMBIGUOUS {
            AMBIGUOUS
        } else {
            MISSING
        }
    })?;
    let index = players
        .iter()
        .position(|p| p.bus_name == selected.bus_name)
        .ok_or(MISSING)?;
    let instance = owners[index].as_str();
    let before = status(&conn, instance).await.ok_or(UNVERIFIED)?;
    if selected.playback_status.as_deref() != Some(&before)
        || owner(&bus, &selected.bus_name).await.as_deref() != Some(instance)
    {
        return Err(UNVERIFIED.into());
    }
    let method = match action {
        MediaAction::PlayPause if before == "Playing" => MediaAction::Pause,
        MediaAction::PlayPause => MediaAction::Play,
        other => other,
    };
    let (capability, expected) = match method {
        MediaAction::Play => ("CanPlay", Some("Playing")),
        MediaAction::Pause => ("CanPause", Some("Paused")),
        MediaAction::Next => ("CanGoNext", None),
        MediaAction::Previous => ("CanGoPrevious", None),
        MediaAction::PlayPause => unreachable!("toggle resolved to a setter"),
    };
    if expected == Some(before.as_str()) || (method == MediaAction::Pause && before == "Stopped") {
        let word = before.to_ascii_lowercase();
        return Ok((
            format!("Playback is already {word}."),
            Some(json!({"action":method.dbus_method(), "changed":false})),
        ));
    }
    let (can_control, permitted) = tokio::join!(
        available(&conn, instance, "CanControl"),
        available(&conn, instance, capability)
    );
    if !can_control || !permitted {
        return Err(NO_CONTROL.into());
    }
    // Recheck after the potentially slow capability probes. In particular
    // do not toggle from an outdated state if the user paused manually.
    if status(&conn, instance).await.as_deref() != Some(before.as_str()) {
        return Err(UNVERIFIED.into());
    }
    let proxy = zbus::Proxy::new(&conn, instance, PATH, PLAYER)
        .await
        .map_err(|_| MISSING)?;
    if owner(&bus, &selected.bus_name).await.as_deref() != Some(instance) || cancel.is_cancelled() {
        return Err("The player changed or the request was cancelled.".into());
    }
    let accepted = proxy
        .call::<_, _, ()>(method.dbus_method(), &())
        .await
        .is_ok();
    let mut receipt = json!({"action":method.dbus_method()});
    if let Some(expected) = expected {
        // A player may apply the change even when the reply is lost.
        // Poll only the state and never send the command a second time.
        for attempt in 0..6 {
            if status(&conn, instance).await.as_deref() == Some(expected)
                && owner(&bus, &selected.bus_name).await.as_deref() == Some(instance)
            {
                receipt["changed"] = json!(true);
                return Ok((method.spoken_summary().to_owned(), Some(receipt)));
            }
            if cancel.is_cancelled() || attempt == 5 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(60)).await;
        }
        return Err(UNVERIFIED.into());
    }
    // MPRIS Next and Previous may legitimately be no-ops at the boundary.
    if !accepted {
        return Err(UNVERIFIED.into());
    }
    Ok((method.spoken_summary().to_owned(), Some(receipt)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn player(name: &str, state: Option<&str>) -> MprisPlayerInfo {
        MprisPlayerInfo {
            bus_name: format!("org.mpris.MediaPlayer2.{name}"),
            identity: None,
            desktop_entry: None,
            playback_status: state.map(str::to_owned),
        }
    }

    #[test]
    fn choose_exact_app_or_instance_and_never_an_arbitrary_tie() {
        let chrome = player("chromium.instance1234", Some("Playing"));
        let other = player("NotSpotify", Some("Playing"));
        let mut both = vec![chrome.clone(), other.clone()];
        assert_eq!(select_mpris_player(&both, None).unwrap_err(), AMBIGUOUS);
        assert!(select_mpris_player(&both, Some("spotify")).is_err());
        for s in ["Chromium", "chromium.instance1234"] {
            assert_eq!(select_mpris_player(&both, Some(s)), Ok(chrome.clone()));
        }
        both[1].playback_status = None;
        assert_eq!(select_mpris_player(&both, None).unwrap_err(), AMBIGUOUS);
        assert_eq!(
            select_mpris_player(&both, Some("Chromium")),
            Ok(chrome.clone())
        );
        both[1] = player("chromium.instance5678", Some("Playing"));
        assert_eq!(
            select_mpris_player(&both, Some("chromium")).unwrap_err(),
            AMBIGUOUS
        );
        assert_eq!(
            select_mpris_player(&both, Some("chromium.instance1234")),
            Ok(chrome)
        );
    }
}
