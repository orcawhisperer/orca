//! Read only the process which owns the focused window. AT-SPI registration
//! tells us a bus name, not the process identity. Verify that separately.
//! No Action, Text, Value or EditableText calls and no accessibility settings.
use super::{Bounds, BLOCKED, MISSING, MULTIPLE, UNAVAILABLE};
use std::collections::HashSet;
use zbus::{
    address::{Address, Transport},
    connection::Builder,
    fdo::DBusProxy,
    zvariant::{OwnedObjectPath, OwnedValue},
    Connection,
};

type Reply<T> = Result<T, &'static str>;
type Object = (String, OwnedObjectPath);
const ROOT: &str = "/org/a11y/atspi/accessible/root";
const ACCESSIBLE: &str = "org.a11y.atspi.Accessible";
const MAX_NODES: usize = 320;

// AT-SPI StateType indices. GetState returns a little-endian array of bit fields.
const ENABLED: u32 = 1 << 8;
const SENSITIVE: u32 = 1 << 24;
const SHOWING: u32 = 1 << 25;
const VISIBLE: u32 = 1 << 30;
const DEFUNCT: u32 = 1 << 6;

fn visible(flags: u32) -> bool {
    flags & (VISIBLE | SHOWING | DEFUNCT) == (VISIBLE | SHOWING)
}

// ATSPI_ROLE values from atspi-constants.h. Never accept password entries,
// generic containers, document text or unknown custom widgets.
fn role_matches(role: u32, expected: Option<&str>) -> bool {
    let kind = match role {
        7 => "checkbox",
        8 | 35 | 45 => "menuitem",
        11 => "combobox",
        33 => "menu",
        37 => "tab",
        43 | 129 => "button",
        44 => "radio",
        62 | 130 => "switch",
        79 => "textbox",
        88 => "link",
        _ => return false,
    };
    expected.is_none_or(|want| want == kind)
}

// Neither session discovery nor the accessibility address may open a
// network connection or launch an address-supplied helper.
fn local_bus(address: Address) -> Reply<Address> {
    match address.transport() {
        Transport::Unix(socket) => match socket.path() {
            zbus::address::transport::UnixSocket::File(path) if path.is_absolute() => Ok(address),
            #[cfg(target_os = "linux")]
            zbus::address::transport::UnixSocket::Abstract(name) if !name.is_empty() => Ok(address),
            _ => Err(UNAVAILABLE),
        },
        _ => Err(UNAVAILABLE),
    }
}

async fn connect() -> Reply<Connection> {
    let address = local_bus(Address::session().map_err(|_| UNAVAILABLE)?)?;
    let session = Builder::address(address)
        .map_err(|_| UNAVAILABLE)?
        .build()
        .await
        .map_err(|_| UNAVAILABLE)?;
    let reply = session
        .call_method(
            Some("org.a11y.Bus"),
            "/org/a11y/bus",
            Some("org.a11y.Bus"),
            "GetAddress",
            &(),
        )
        .await
        .map_err(|_| UNAVAILABLE)?;
    if reply.body().len() > 2048 {
        return Err(UNAVAILABLE);
    }
    let address: String = reply.body().deserialize().map_err(|_| UNAVAILABLE)?;
    if address.len() > 1024
        || address.contains(';')
        || !(address.starts_with("unix:path=") || address.starts_with("unix:abstract="))
    {
        return Err(UNAVAILABLE);
    }
    Builder::address(local_bus(address.parse().map_err(|_| UNAVAILABLE)?)?)
        .map_err(|_| UNAVAILABLE)?
        .build()
        .await
        .map_err(|_| UNAVAILABLE)
}

async fn children(bus: &Connection, owner: &str, path: &str) -> Reply<Vec<Object>> {
    let reply = bus
        .call_method(Some(owner), path, Some(ACCESSIBLE), "GetChildren", &())
        .await
        .map_err(|_| UNAVAILABLE)?;
    if reply.body().len() > 128 * 1024 {
        return Err(UNAVAILABLE);
    }
    reply.body().deserialize().map_err(|_| UNAVAILABLE)
}

struct App {
    bus: Connection,
    owner: String,
}

impl App {
    async fn for_process(pid: u32) -> Reply<Self> {
        let bus = connect().await?;
        let applications = children(&bus, "org.a11y.atspi.Registry", ROOT).await?;
        if applications.len() > 128 {
            return Err(UNAVAILABLE);
        }
        let registry = DBusProxy::new(&bus).await.map_err(|_| UNAVAILABLE)?;
        let mut matched = None;
        for (host, path) in applications {
            if path.as_str() != ROOT || !host.starts_with(':') {
                continue;
            }
            let Ok(name) = host.as_str().try_into() else {
                continue;
            };
            if registry.get_connection_unix_process_id(name).await.ok() == Some(pid)
                && matched.replace(host).is_some()
            {
                return Err(UNAVAILABLE);
            }
        }
        drop(registry);
        Ok(Self {
            bus,
            owner: matched.ok_or(UNAVAILABLE)?,
        })
    }

    async fn children(&self, path: &str) -> Reply<Vec<OwnedObjectPath>> {
        children(&self.bus, &self.owner, path)
            .await?
            .into_iter()
            .map(|(owner, path)| {
                if owner == self.owner {
                    Ok(path)
                } else {
                    Err(UNAVAILABLE)
                }
            })
            .collect()
    }

    async fn name(&self, path: &str) -> Reply<String> {
        let reply = self
            .bus
            .call_method(
                Some(self.owner.as_str()),
                path,
                Some("org.freedesktop.DBus.Properties"),
                "Get",
                &(ACCESSIBLE, "Name"),
            )
            .await
            .map_err(|_| UNAVAILABLE)?;
        if reply.body().len() > 8192 {
            return Err(UNAVAILABLE);
        }
        let val: OwnedValue = reply.body().deserialize().map_err(|_| UNAVAILABLE)?;
        String::try_from(val).map_err(|_| UNAVAILABLE)
    }

    async fn state(&self, path: &str) -> Reply<u32> {
        let reply = self
            .bus
            .call_method(
                Some(self.owner.as_str()),
                path,
                Some(ACCESSIBLE),
                "GetState",
                &(),
            )
            .await
            .map_err(|_| UNAVAILABLE)?;
        let flags: Vec<u32> = reply.body().deserialize().map_err(|_| UNAVAILABLE)?;
        flags.first().copied().ok_or(UNAVAILABLE)
    }

    async fn role(&self, path: &str) -> Reply<u32> {
        let reply = self
            .bus
            .call_method(
                Some(self.owner.as_str()),
                path,
                Some(ACCESSIBLE),
                "GetRole",
                &(),
            )
            .await
            .map_err(|_| UNAVAILABLE)?;
        reply.body().deserialize().map_err(|_| UNAVAILABLE)
    }

    async fn bounds(&self, path: &str) -> Reply<Bounds> {
        // ATSPI_COORD_TYPE_WINDOW. Wayland clients need not know the global
        // origin, so never infer one from a screen-relative accessibility box.
        let reply = self
            .bus
            .call_method(
                Some(self.owner.as_str()),
                path,
                Some("org.a11y.atspi.Component"),
                "GetExtents",
                &(1u32,),
            )
            .await
            .map_err(|_| UNAVAILABLE)?;
        reply.body().deserialize().map_err(|_| UNAVAILABLE)
    }

    async fn frame(&self, title: &str, size: Bounds) -> Reply<OwnedObjectPath> {
        let windows = self.children(ROOT).await?;
        if windows.len() > 32 {
            return Err(UNAVAILABLE);
        }
        let mut selected = None;
        for frame in windows {
            if !visible(self.state(&frame).await?) || self.name(&frame).await? != title {
                continue;
            }
            if !matches!(self.role(&frame).await?, 16 | 23 | 69)
                || self.bounds(&frame).await? != size
            {
                continue;
            }
            if selected.replace(frame).is_some() {
                return Err(MULTIPLE);
            }
        }
        selected.ok_or(UNAVAILABLE)
    }
}

pub(super) struct Target {
    app: App,
    window: OwnedObjectPath,
    title: String,
    size: Bounds,
    path: OwnedObjectPath,
    role: u32,
    name: String,
    pub bounds: Bounds,
}

impl Target {
    pub async fn find(
        pid: u32,
        title: String,
        size: Bounds,
        label: &str,
        kind: Option<&str>,
    ) -> Reply<Self> {
        let app = App::for_process(pid).await?;
        let window = app.frame(&title, size).await?;
        let mut pending = app.children(&window).await?;
        let mut seen = HashSet::new();
        let mut found = None;
        while let Some(path) = pending.pop() {
            if !seen.insert(path.clone()) || seen.len() + pending.len() > MAX_NODES {
                return Err(UNAVAILABLE);
            }
            let role = app.role(&path).await?;
            if role_matches(role, kind) {
                let flags = app.state(&path).await?;
                if !visible(flags) {
                    continue;
                }
                let name = app.name(&path).await?;
                if name
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .replace('’', "'")
                    .to_lowercase()
                    == label
                    && found.replace((path.clone(), role, name)).is_some()
                {
                    return Err(MULTIPLE);
                }
            }
            // Password fields and document bodies are never traversed.
            if !matches!(role, 40 | 82 | 92 | 93 | 94 | 95 | 96) {
                pending.extend(app.children(&path).await?);
            }
        }
        let (path, role, name) = found.ok_or(MISSING)?;
        let bounds = app.bounds(&path).await?;
        let item = Self {
            app,
            window,
            title,
            size,
            path,
            role,
            name,
            bounds,
        };
        if !item.current().await {
            return Err(BLOCKED);
        }
        Ok(item)
    }

    /// A still-visible node might have moved to a different window or be
    /// behind another widget. Follow the current window's reported hit path
    /// down to this exact object. Never request names or text on this walk.
    async fn hit_test(&self) -> Reply<()> {
        let (x, y, width, height) = self.bounds;
        if width <= 0 || height <= 0 {
            return Err(BLOCKED);
        }
        let x = x.checked_add(width / 2).ok_or(BLOCKED)?;
        let y = y.checked_add(height / 2).ok_or(BLOCKED)?;
        let mut current = self.window.clone();
        for _ in 0..24 {
            let reply = self
                .app
                .bus
                .call_method(
                    Some(self.app.owner.as_str()),
                    current.as_str(),
                    Some("org.a11y.atspi.Component"),
                    "GetAccessibleAtPoint",
                    &(x, y, 1u32), // ATSPI_COORD_TYPE_WINDOW
                )
                .await
                .map_err(|_| BLOCKED)?;
            if reply.body().len() > 4096 {
                return Err(BLOCKED);
            }
            let (owner, next): Object = reply.body().deserialize().map_err(|_| BLOCKED)?;
            if owner != self.app.owner || current == next {
                return Err(BLOCKED);
            }
            if next == self.path {
                return Ok(());
            }
            current = next;
        }
        Err(BLOCKED)
    }

    pub async fn current(&self) -> bool {
        let fields = tokio::try_join!(
            self.app.state(&self.path),
            self.app.name(&self.path),
            self.app.role(&self.path),
            self.app.bounds(&self.path),
            self.app.name(&self.window),
            self.app.bounds(&self.window),
            self.app.state(&self.window),
            self.hit_test()
        );
        let Ok((state, name, role, bounds, title, size, showing, ())) = fields else {
            return false;
        };
        visible(state)
            && visible(showing)
            && state & (SENSITIVE | ENABLED) == (SENSITIVE | ENABLED)
            && name == self.name
            && role == self.role
            && bounds == self.bounds
            && title == self.title
            && size == self.size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn discovery_uses_local_sockets_only() {
        for (address, allowed) in [
            ("unix:path=/tmp/dbus-fixture", true),
            ("unix:path=relative", false),
            ("tcp:host=localhost,port=1234", false),
        ] {
            assert_eq!(
                local_bus(address.parse().unwrap()).is_ok(),
                allowed,
                "{address}"
            );
        }
    }

    #[test]
    fn accessible_names_are_only_read_for_relevant_controls() {
        assert!(role_matches(43, Some("button")));
        assert!(!role_matches(43, Some("switch")));
        for role in [40, 29, 61, 0, u32::MAX] {
            assert!(!role_matches(role, None));
        }
        assert!(visible(VISIBLE | SHOWING));
        assert!(!visible(VISIBLE | SHOWING | DEFUNCT));
        assert!(!visible(VISIBLE));
    }
}
