//! A local reference to the surface the user addressed. Never serialize this
//! into a model request, an action argument or the turn ledger.
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use super::{hyprland_request_on_path, hyprland_socket_path, DEFAULT_CONTEXT_TIMEOUT};
use crate::os_tools::is_valid_window_address;

pub const BROWSER_CHANGED: &str =
    "I couldn't verify the original browser window. Focus the intended tab and ask again.";
pub const FOCUS_CHANGED: &str =
    "I couldn't verify the original window. Focus the intended window and ask again.";

#[derive(Clone)]
pub struct FocusTarget {
    window: Option<Window>,
    // The workspace and its display are still addressable on an empty
    // desktop. A missing window is never a match for a window command.
    empty: Option<WorkspaceTarget>,
    check_window: bool,
    browser: bool,
    started_ms: i64,
}

impl Default for FocusTarget {
    fn default() -> Self {
        Self {
            window: None,
            empty: None,
            check_window: false,
            browser: false,
            started_ms: chrono::Utc::now().timestamp_millis(),
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
struct Window {
    socket: PathBuf,
    device: u64,
    inode: u64,
    identity: Identity,
}

#[derive(Clone, PartialEq, Eq, Deserialize)]
struct Workspace {
    id: i64,
}

#[derive(Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Identity {
    address: String,
    mapped: bool,
    #[serde(default)]
    hidden: bool,
    #[serde(default)]
    pid: Option<i64>,
    class: String,
    #[serde(default)]
    initial_class: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    monitor: Option<i64>,
    #[serde(default)]
    workspace: Option<Workspace>,
    #[serde(default)]
    at: Option<[i64; 2]>,
    #[serde(default)]
    size: Option<[i64; 2]>,
}

#[derive(Clone, PartialEq, Eq, Deserialize)]
pub(crate) struct WorkspaceTarget {
    pub(crate) id: i64,
    #[serde(rename = "monitorID")]
    monitor_id: i64,
    pub(crate) monitor: String,
    #[serde(skip)]
    socket_key: (u64, u64),
}

impl WorkspaceTarget {
    async fn current(socket: &Path) -> Option<Self> {
        let raw = hyprland_request_on_path(socket, "j/activeworkspace", DEFAULT_CONTEXT_TIMEOUT)
            .await
            .ok()?;
        let mut target: Self = serde_json::from_str(&raw).ok()?;
        if target.monitor_id < 0
            || target.monitor.is_empty()
            || target.monitor.len() > 128
            || !target
                .monitor
                .bytes()
                .all(|ch| ch.is_ascii_alphanumeric() || b"._-".contains(&ch))
        {
            return None;
        }
        let meta = std::fs::symlink_metadata(socket).ok()?;
        target.socket_key = (meta.dev(), meta.ino());
        Some(target)
    }
}

impl FocusTarget {
    fn from_reply(socket: &Path, raw: &str) -> Option<Window> {
        let identity: Identity = serde_json::from_str(raw).ok()?;
        if !identity.mapped
            || identity.hidden
            || !is_valid_window_address(&identity.address)
            || identity.address[2..].bytes().all(|c| c == b'0')
        {
            return None;
        }
        let metadata = std::fs::symlink_metadata(socket).ok()?;
        Some(Window {
            socket: socket.to_owned(),
            device: metadata.dev(),
            inode: metadata.ino(),
            identity,
        })
    }

    pub async fn capture() -> Self {
        Self::default().capture_window().await
    }

    /// Attach a window without losing the timestamp at IPC acceptance.
    pub async fn capture_window(mut self) -> Self {
        let Some(socket) = hyprland_socket_path() else {
            return self;
        };
        self.check_window = true;
        let reply =
            hyprland_request_on_path(&socket, "j/activewindow", DEFAULT_CONTEXT_TIMEOUT).await;
        self.empty = if reply.as_ref().is_ok_and(|raw| raw.trim() == "{}") {
            WorkspaceTarget::current(&socket).await
        } else {
            None
        };
        self.window = reply.ok().and_then(|raw| Self::from_reply(&socket, &raw));
        self.browser = self
            .window
            .as_ref()
            .is_some_and(|w| crate::router_t0::is_bridged_browser_window_class(&w.identity.class));
        self
    }

    /// The extension compares this local timestamp with its own focus events.
    /// This does not require a page lookup when recording starts.
    pub fn started_ms(&self) -> i64 {
        self.started_ms
    }

    /// Reject different windows at the ends of capture. Preserve the earlier
    /// timestamp for the independent check of intervening tab changes.
    pub fn through(mut self, end: Self) -> Self {
        self.check_window |= end.check_window;
        if self.window != end.window || self.empty != end.empty {
            self.window = None;
            self.empty = None;
        }
        self
    }

    pub(crate) fn matches(&self, socket: &Path, raw: &str) -> bool {
        self.window.is_some() && Self::from_reply(socket, raw) == self.window
    }

    pub(crate) async fn workspace(&self) -> Option<WorkspaceTarget> {
        let socket = hyprland_socket_path()?;
        let active = WorkspaceTarget::current(&socket).await?;
        let matches = if let Some(original) = &self.window {
            original.socket == socket
                && (original.device, original.inode) == active.socket_key
                && original.identity.monitor == Some(active.monitor_id)
                && original.identity.workspace.as_ref()?.id == active.id
        } else {
            self.empty.as_ref() == Some(&active)
        };
        matches.then_some(active)
    }

    pub(crate) fn monitor(&self) -> Option<i64> {
        self.window.as_ref()?.identity.monitor
    }

    pub fn began_in_browser(&self) -> bool {
        self.browser
    }

    /// Commands from a known desktop must still address that same browser.
    /// With no compositor socket, only the extension can check continuity.
    pub async fn browser_current(&self) -> bool {
        !self.check_window || (self.browser && self.current().await)
    }

    pub(crate) async fn current(&self) -> bool {
        self.window.is_some() && self.window == Self::capture().await.window
    }
}
