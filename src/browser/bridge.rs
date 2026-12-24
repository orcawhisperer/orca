//! Unix domain socket server (`browser.sock`), `SO_PEERCRED` peer UID verification,
//! bounded NDJSON framing, and request/response RPC correlation for `BrowserManager`.

use std::collections::HashMap;
use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{mpsc, oneshot};
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use crate::config::ensure_private_dir;

use super::protocol::{
    is_expected_extension_id, BrowserError, BrowserHello, IncomingBridgeMessage,
    OutgoingRpcEnvelope, RpcErrorPayload, RpcRequestPayload, MAX_SOCKET_LINE_BYTES,
    ORCA_EXPECTED_EXTENSION_ID, PROTOCOL_VERSION,
};
use super::BrowserManager;

/// Timeout for the initial `hello` frame on a newly accepted browser bridge connection.
pub(super) const HELLO_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);

pub(super) struct ActiveBridgeConn {
    connected_ms: i64,
    pub(super) conn_id: u64,
    pub(super) outbound_tx: mpsc::Sender<String>,
    pub(super) hello: Option<BrowserHello>,
}

pub(super) struct PendingRpc {
    pub(super) conn_id: u64,
    pub(super) tx: oneshot::Sender<Result<Value, BrowserError>>,
}

pub(super) struct BrowserStateInner {
    pub(super) active_conn: Option<ActiveBridgeConn>,
    pub(super) pending: HashMap<String, PendingRpc>,
    pub(super) cached_badges_count: usize,
}

pub(super) type StatusCallback = Arc<dyn Fn(bool) + Send + Sync>;
pub type ActivityCallback = Arc<dyn Fn(Option<String>) + Send + Sync>;

/// Unix domain socket listener (`$XDG_RUNTIME_DIR/orca/browser.sock`) enforcing
/// `0700` parent directory, `0600` socket permissions, and strict `SO_PEERCRED` UID matching.
pub struct BrowserBridgeServer {
    listener: UnixListener,
    socket_path: PathBuf,
    expected_uid: u32,
}

impl BrowserBridgeServer {
    /// Binds the browser bridge Unix socket at `socket_path` with `0700` parent dir and `0600` socket.
    pub async fn bind(socket_path: &Path) -> Result<Self, BrowserError> {
        if let Some(parent) = socket_path.parent() {
            if !parent.as_os_str().is_empty() {
                if parent == Path::new("/tmp") || parent == Path::new("/var/tmp") {
                    fs::create_dir_all(parent)?;
                } else {
                    ensure_private_dir(parent)?;
                }
            }
        }

        if socket_path.exists() {
            match UnixStream::connect(socket_path).await {
                Ok(_) => return Err(BrowserError::AlreadyBound(socket_path.to_path_buf())),
                Err(_) => {
                    let _ = fs::remove_file(socket_path);
                }
            }
        }

        let listener = UnixListener::bind(socket_path)?;
        fs::set_permissions(socket_path, fs::Permissions::from_mode(0o600))?;
        let expected_uid = fs::metadata(socket_path)?.uid();

        Ok(Self {
            listener,
            socket_path: socket_path.to_path_buf(),
            expected_uid,
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Runs the accept loop forwarding bridge connections into `manager` until `shutdown` cancels.
    pub async fn serve(self, manager: BrowserManager, shutdown: CancellationToken) {
        let expected_uid = self.expected_uid;
        info!(
            socket = %self.socket_path.display(),
            uid = expected_uid,
            "Browser bridge Unix socket listening"
        );

        loop {
            tokio::select! {
                _ = shutdown.cancelled() => {
                    debug!(socket = %self.socket_path.display(), "Browser bridge server shutting down");
                    break;
                }
                accept_res = self.listener.accept() => {
                    match accept_res {
                        Ok((stream, _addr)) => {
                            let peer = match stream.peer_cred() {
                                Ok(p) => p,
                                Err(err) => {
                                    warn!(error = %err, "Failed to read SO_PEERCRED on browser socket");
                                    continue;
                                }
                            };
                            if peer.uid() != expected_uid {
                                warn!(
                                    peer_uid = peer.uid(),
                                    expected_uid,
                                    "Rejected browser bridge connection with mismatched SO_PEERCRED UID"
                                );
                                continue;
                            }
                            let mgr = manager.clone();
                            let conn_shutdown = shutdown.child_token();
                            tokio::spawn(async move {
                                mgr.handle_bridge_stream(stream, conn_shutdown).await;
                            });
                        }
                        Err(err) => {
                            warn!(error = %err, "Browser bridge accept error");
                        }
                    }
                }
            }
        }

        let _ = fs::remove_file(&self.socket_path);
    }
}

impl Drop for BrowserBridgeServer {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.socket_path);
    }
}

/// RAII drop guard ensuring an inserted `pending` RPC waiter is ALWAYS cleaned up even if
/// `send_rpc`'s future is dropped or aborted mid-await (e.g. `tokio::select!` barge-in).
pub(super) struct PendingRpcDropGuard {
    pub(super) inner: Arc<Mutex<BrowserStateInner>>,
    pub(super) id: String,
    pub(super) armed: bool,
}

impl PendingRpcDropGuard {
    pub(super) fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PendingRpcDropGuard {
    fn drop(&mut self) {
        if self.armed {
            self.inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pending
                .remove(&self.id);
        }
    }
}

pub(super) async fn read_bounded_socket_line<R: AsyncBufReadExt + Unpin>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<String>, BrowserError> {
    let mut buf = Vec::with_capacity(256);
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            if buf.len() + pos > max_bytes {
                return Err(BrowserError::FrameTooLarge);
            }
            buf.extend_from_slice(&available[..pos]);
            reader.consume(pos + 1);
            break;
        } else {
            if buf.len() + available.len() > max_bytes {
                return Err(BrowserError::FrameTooLarge);
            }
            buf.extend_from_slice(available);
            let len = available.len();
            reader.consume(len);
        }
    }
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
    String::from_utf8(buf)
        .map(Some)
        .map_err(|e| BrowserError::Io(std::io::Error::new(std::io::ErrorKind::InvalidData, e)))
}

impl BrowserManager {
    pub(super) fn sync_connection_status(&self) {
        let Some(ref cb) = self.on_status_change else {
            return;
        };
        let _notify_guard = self
            .status_notify_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let connected = self.is_connected();
        cb(connected);
    }

    pub(super) async fn handle_bridge_stream(
        &self,
        stream: UnixStream,
        shutdown: CancellationToken,
    ) {
        let (read_half, mut write_half) = stream.into_split();
        let mut reader = BufReader::new(read_half);

        // Require a valid initial `hello` frame BEFORE promoting this connection to
        // `active_conn`, so bare connect-and-close probes or malformed clients never evict
        // an active browser bridge or flap `browser_connected`.
        let handshake_deadline = tokio::time::Instant::now() + HELLO_HANDSHAKE_TIMEOUT;
        let hello_msg = loop {
            let line_res = tokio::select! {
                biased;
                _ = shutdown.cancelled() => return,
                res = tokio::time::timeout_at(
                    handshake_deadline,
                    read_bounded_socket_line(&mut reader, MAX_SOCKET_LINE_BYTES),
                ) => res,
            };
            match line_res {
                Ok(Ok(Some(line))) if line.trim().is_empty() => continue,
                Ok(Ok(Some(line))) => {
                    match serde_json::from_str::<IncomingBridgeMessage>(&line) {
                        Ok(IncomingBridgeMessage::Hello {
                            v,
                            extension_id,
                            extension_version,
                            browser_user_agent,
                            capabilities,
                        }) => {
                            if !is_expected_extension_id(&extension_id) {
                                warn!(
                                    extension_id = %extension_id,
                                    expected = ORCA_EXPECTED_EXTENSION_ID,
                                    "Rejected browser bridge connection with unexpected extension_id"
                                );
                                return;
                            }
                            if v != PROTOCOL_VERSION {
                                warn!(
                                    v,
                                    expected = PROTOCOL_VERSION,
                                    "Browser bridge protocol version mismatch"
                                );
                            }
                            break BrowserHello {
                                extension_id,
                                extension_version,
                                browser_user_agent,
                                capabilities,
                            };
                        }
                        Ok(_) => {
                            warn!("Rejected browser bridge connection whose first message was not hello");
                            return;
                        }
                        Err(err) => {
                            warn!(error = %err, "Rejected browser bridge connection with invalid hello JSON");
                            return;
                        }
                    }
                }
                Ok(Ok(None)) => {
                    debug!("Ignored bare browser socket probe (EOF before hello)");
                    return;
                }
                Ok(Err(err)) => {
                    warn!(error = %err, "Browser bridge handshake read error");
                    return;
                }
                Err(_) => {
                    warn!("Timed out waiting for browser bridge hello handshake");
                    return;
                }
            }
        };

        let conn_id = self.next_conn_id.fetch_add(1, Ordering::Relaxed);
        let (outbound_tx, mut outbound_rx) = mpsc::channel::<String>(64);

        info!(
            conn_id,
            extension_id = %hello_msg.extension_id,
            version = %hello_msg.extension_version,
            capabilities = ?hello_msg.capabilities,
            "Browser extension bridge authenticated via hello"
        );

        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(old) = guard.active_conn.replace(ActiveBridgeConn {
                connected_ms: chrono::Utc::now().timestamp_millis(),
                conn_id,
                outbound_tx,
                hello: Some(hello_msg),
            }) {
                let stale_ids: Vec<String> = guard
                    .pending
                    .iter()
                    .filter(|(_, p)| p.conn_id == old.conn_id)
                    .map(|(k, _)| k.clone())
                    .collect();
                for id in stale_ids {
                    if let Some(p) = guard.pending.remove(&id) {
                        let _ = p.tx.send(Err(BrowserError::Disconnected));
                    }
                }
            }
            guard.cached_badges_count = 0;
        }
        self.sync_connection_status();

        let writer_shutdown = shutdown.child_token();
        let writer_task = tokio::spawn(async move {
            loop {
                tokio::select! {
                    biased;
                    _ = writer_shutdown.cancelled() => break,
                    maybe_line = outbound_rx.recv() => {
                        let Some(mut line) = maybe_line else {
                            break;
                        };
                        if !line.ends_with('\n') {
                            line.push('\n');
                        }
                        if let Err(err) = write_half.write_all(line.as_bytes()).await {
                            debug!(conn_id, error = %err, "Browser bridge write failed");
                            break;
                        }
                        if let Err(err) = write_half.flush().await {
                            debug!(conn_id, error = %err, "Browser bridge flush failed");
                            break;
                        }
                    }
                }
            }
        });

        loop {
            let line_res = tokio::select! {
                biased;
                _ = shutdown.cancelled() => break,
                res = read_bounded_socket_line(&mut reader, MAX_SOCKET_LINE_BYTES) => res,
            };

            match line_res {
                Ok(Some(line)) => {
                    if line.trim().is_empty() {
                        continue;
                    }
                    self.dispatch_incoming_line(conn_id, &line);
                }
                Ok(None) => {
                    debug!(conn_id, "Browser bridge EOF");
                    break;
                }
                Err(err) => {
                    warn!(conn_id, error = %err, "Browser bridge read error");
                    break;
                }
            }
        }

        writer_task.abort();
        let became_disconnected = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut disconnected = false;
            if guard
                .active_conn
                .as_ref()
                .is_some_and(|c| c.conn_id == conn_id)
            {
                guard.active_conn = None;
                guard.cached_badges_count = 0;
                disconnected = true;
            }
            let drop_ids: Vec<String> = guard
                .pending
                .iter()
                .filter(|(_, p)| p.conn_id == conn_id)
                .map(|(k, _)| k.clone())
                .collect();
            for id in drop_ids {
                if let Some(p) = guard.pending.remove(&id) {
                    let _ = p.tx.send(Err(BrowserError::Disconnected));
                }
            }
            disconnected
        };

        if became_disconnected {
            info!(conn_id, "Browser extension bridge disconnected");
            self.emit_activity(None);
            self.sync_connection_status();
        }
    }

    fn dispatch_incoming_line(&self, conn_id: u64, line: &str) {
        let msg: IncomingBridgeMessage = match serde_json::from_str(line) {
            Ok(m) => m,
            Err(err) => {
                warn!(conn_id, error = %err, "Ignoring invalid JSON from browser bridge");
                return;
            }
        };

        match msg {
            IncomingBridgeMessage::Hello {
                v,
                extension_id,
                extension_version,
                browser_user_agent,
                capabilities,
            } => {
                if !is_expected_extension_id(&extension_id) {
                    warn!(
                        conn_id,
                        extension_id = %extension_id,
                        expected = ORCA_EXPECTED_EXTENSION_ID,
                        "Rejected subsequent browser bridge hello with unexpected extension_id"
                    );
                    return;
                }
                if v != PROTOCOL_VERSION {
                    warn!(
                        v,
                        expected = PROTOCOL_VERSION,
                        "Browser bridge protocol version mismatch"
                    );
                }
                info!(
                    conn_id,
                    extension_id = %extension_id,
                    version = %extension_version,
                    capabilities = ?capabilities,
                    "Received browser bridge hello"
                );
                let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(ref mut active) = guard.active_conn {
                    if active.conn_id == conn_id {
                        active.hello = Some(BrowserHello {
                            extension_id,
                            extension_version,
                            browser_user_agent,
                            capabilities,
                        });
                    }
                }
            }
            IncomingBridgeMessage::Pong { id, ts_ms, .. } => {
                let waiter = {
                    let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.pending.get(&id).is_some_and(|p| p.conn_id == conn_id) {
                        guard.pending.remove(&id)
                    } else {
                        None
                    }
                };
                if let Some(p) = waiter {
                    let _ = p.tx.send(Ok(json!({ "ts_ms": ts_ms })));
                }
            }
            IncomingBridgeMessage::Response {
                id,
                ok,
                result,
                error,
                ..
            } => {
                let waiter = {
                    let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.pending.get(&id).is_some_and(|p| p.conn_id == conn_id) {
                        guard.pending.remove(&id)
                    } else {
                        None
                    }
                };
                if let Some(p) = waiter {
                    if ok {
                        let _ = p.tx.send(Ok(result.unwrap_or(Value::Null)));
                    } else {
                        let err_payload = error.unwrap_or(RpcErrorPayload {
                            code: "internal_error".to_string(),
                            message: "extension returned ok=false without error payload"
                                .to_string(),
                            stale: false,
                        });
                        let mapped = if err_payload.code == "restricted_url" {
                            BrowserError::RestrictedUrl(err_payload.message)
                        } else {
                            BrowserError::Rpc {
                                code: err_payload.code,
                                message: err_payload.message,
                                stale: err_payload.stale,
                            }
                        };
                        let _ = p.tx.send(Err(mapped));
                    }
                }
            }
        }
    }

    /// Sends a correlated JSON RPC request to the connected extension and awaits its response.
    pub async fn send_rpc(
        &self,
        payload: RpcRequestPayload,
        cancel: &CancellationToken,
    ) -> Result<Value, BrowserError> {
        self.send_rpc_with_timeout(payload, self.config.rpc_timeout_ms.max(200), cancel)
            .await
    }

    /// Sends a correlated JSON RPC request with an explicit timeout override (used for
    /// best-effort short-timeout visual indicator RPCs).
    pub async fn send_rpc_with_timeout(
        &self,
        payload: RpcRequestPayload,
        rpc_timeout_ms: u64,
        cancel: &CancellationToken,
    ) -> Result<Value, BrowserError> {
        if !self.config.enabled {
            return Err(BrowserError::Disabled);
        }
        if cancel.is_cancelled() {
            return Err(BrowserError::Cancelled);
        }

        let req_seq = self.next_req_id.fetch_add(1, Ordering::Relaxed);
        let id = format!("req-{}-{req_seq}", self.req_prefix);
        // A takeover is terminal. Never turn it into a fresh snapshot,
        // navigation fallback or a retry against a different surface.
        let anchor = self.active_input.as_ref().filter(|_| {
            !matches!(
                &payload,
                RpcRequestPayload::Ping { .. }
                    | RpcRequestPayload::ListTabs { .. }
                    | RpcRequestPayload::ClearGuide { .. }
                    | RpcRequestPayload::SetIndicator { active: false, .. }
            )
        });
        let may_navigate = matches!(
            &payload,
            RpcRequestPayload::Navigate { .. } | RpcRequestPayload::Act { .. }
        );
        let envelope = OutgoingRpcEnvelope {
            v: PROTOCOL_VERSION,
            active_since_ms: anchor.map(|a| a.started_ms),
            page_since_ms: anchor.map(|a| a.page_since_ms.load(Ordering::Acquire)),
            id: id.clone(),
            payload,
        };
        let wire = serde_json::to_string(&envelope)?;

        let (tx, rx) = oneshot::channel();
        let outbound_tx = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let Some(ref conn) = guard.active_conn else {
                return Err(BrowserError::NotConnected);
            };
            if let Some(anchor) = anchor {
                let supported = conn
                    .hello
                    .as_ref()
                    .is_some_and(|h| h.capabilities.iter().any(|c| c == "active_input"));
                if !supported || conn.connected_ms >= anchor.started_ms {
                    return Err(BrowserError::Rpc {
                        code: "user_takeover".into(),
                        message: if supported {
                            "The browser reconnected. Focus the intended tab and ask again."
                        } else {
                            "Update and reload the Orca browser extension to verify the active tab."
                        }
                        .into(),
                        stale: false,
                    });
                }
            }
            let conn_id = conn.conn_id;
            let outbound = conn.outbound_tx.clone();
            guard.pending.insert(id.clone(), PendingRpc { conn_id, tx });
            outbound
        };

        let mut pending_guard = PendingRpcDropGuard {
            inner: Arc::clone(&self.inner),
            id: id.clone(),
            armed: true,
        };

        tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(BrowserError::Cancelled),
            res = outbound_tx.send(wire) => res.map_err(|_| BrowserError::Disconnected)?,
        }

        let rpc_timeout_ms = rpc_timeout_ms.max(100);
        let outcome = tokio::select! {
            biased;
            _ = cancel.cancelled() => Err(BrowserError::Cancelled),
            res = timeout(Duration::from_millis(rpc_timeout_ms), rx) => {
                match res {
                    Ok(Ok(inner)) => {
                        pending_guard.disarm();
                        inner
                    }
                    Ok(Err(_)) => Err(BrowserError::Disconnected),
                    Err(_) => Err(BrowserError::Timeout(rpc_timeout_ms)),
                }
            }
        };

        // A confirmed action can navigate in place. Only advance the page
        // boundary, never the tab activation boundary.
        if may_navigate && outcome.is_ok() {
            if let Some(anchor) = anchor {
                anchor
                    .page_since_ms
                    .fetch_max(chrono::Utc::now().timestamp_millis(), Ordering::Release);
            }
        }
        outcome
    }
}
