//! Chrome/Brave Native Messaging Host binary (`orca-browser-host`).
//!
//! Bridges Chrome Native Messaging stdio (4-byte native-endian `u32` byte length + UTF-8 JSON,
//! strictly capped at 512 KiB) to `orcad`'s dedicated browser Unix domain socket
//! (`$XDG_RUNTIME_DIR/orca/browser.sock`, fallback `/tmp/orca-<uid>/browser.sock`) using
//! newline-delimited JSON (NDJSON, max 4 MiB) with `SO_PEERCRED` UID verification and
//! bounded exponential reconnect backoff (`100ms..2s`) if `orcad` restarts.
//!
//! CRITICAL: `stdout` is exclusively binary Native Messaging frames. All diagnostics go to `stderr`.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use serde_json::Value;
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::mpsc;
use tracing::{debug, error, info, warn};
use tracing_subscriber::EnvFilter;

use orca_tcb::socket_paths::{current_effective_uid, default_browser_socket_path};

/// Strict maximum Native Messaging stdio frame size (512 KiB).
pub const MAX_NMH_FRAME_BYTES: usize = 512 * 1024;

/// Strict maximum NDJSON line size over `browser.sock` (4 MiB).
pub const MAX_NDJSON_LINE_BYTES: usize = 4 * 1024 * 1024;

const BACKOFF_INITIAL: Duration = Duration::from_millis(100);
const BACKOFF_MAX: Duration = Duration::from_secs(2);

#[derive(Debug, Error)]
pub enum NmhError {
    #[error("Native Messaging frame is empty (0 bytes)")]
    EmptyFrame,
    #[error("Native Messaging frame size {len} exceeds maximum {max} bytes")]
    FrameTooLarge { len: usize, max: usize },
    #[error("Native Messaging frame is not valid UTF-8 JSON: {0}")]
    InvalidJson(String),
    #[error("Unexpected EOF while reading Native Messaging frame")]
    UnexpectedEof,
    #[error("NDJSON line exceeded maximum {max} bytes")]
    LineTooLarge { max: usize },
    #[error("Peer UID mismatch on browser socket (peer={peer_uid}, expected={expected_uid})")]
    PeerUidMismatch { peer_uid: u32, expected_uid: u32 },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Resolves the target `orcad` browser Unix socket path:
/// `ORCA_BROWSER_SOCKET` -> `$XDG_RUNTIME_DIR/orca/browser.sock` -> `/tmp/orca-<uid>/browser.sock`.
pub fn resolve_browser_socket_path() -> PathBuf {
    if let Ok(override_path) = std::env::var("ORCA_BROWSER_SOCKET") {
        let trimmed = override_path.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    default_browser_socket_path()
}

/// Reads a single Chrome Native Messaging 4-byte native-endian length-prefixed JSON frame.
/// Returns `Ok(None)` on clean EOF at the start of a frame, or compact single-line JSON bytes.
pub async fn read_nmh_frame<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> Result<Option<Vec<u8>>, NmhError> {
    let mut header = [0u8; 4];
    let mut read_so_far = 0usize;
    while read_so_far < 4 {
        let n = reader.read(&mut header[read_so_far..]).await?;
        if n == 0 {
            if read_so_far == 0 {
                return Ok(None);
            }
            return Err(NmhError::UnexpectedEof);
        }
        read_so_far += n;
    }

    let len = u32::from_ne_bytes(header) as usize;
    if len == 0 {
        return Err(NmhError::EmptyFrame);
    }
    if len > MAX_NMH_FRAME_BYTES {
        return Err(NmhError::FrameTooLarge {
            len,
            max: MAX_NMH_FRAME_BYTES,
        });
    }

    let mut payload = vec![0u8; len];
    reader.read_exact(&mut payload).await.map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            NmhError::UnexpectedEof
        } else {
            NmhError::Io(e)
        }
    })?;

    // Validate UTF-8 JSON and normalize to compact single-line JSON so no raw '\n' splits NDJSON.
    let parsed: Value =
        serde_json::from_slice(&payload).map_err(|e| NmhError::InvalidJson(e.to_string()))?;
    let compact = serde_json::to_vec(&parsed).map_err(|e| NmhError::InvalidJson(e.to_string()))?;
    if compact.len() > MAX_NMH_FRAME_BYTES {
        return Err(NmhError::FrameTooLarge {
            len: compact.len(),
            max: MAX_NMH_FRAME_BYTES,
        });
    }
    Ok(Some(compact))
}

/// Writes a single Chrome Native Messaging 4-byte native-endian length-prefixed JSON frame.
pub async fn write_nmh_frame<W: AsyncWrite + Unpin>(
    writer: &mut W,
    payload: &[u8],
) -> Result<(), NmhError> {
    if payload.is_empty() {
        return Err(NmhError::EmptyFrame);
    }
    if payload.len() > MAX_NMH_FRAME_BYTES {
        return Err(NmhError::FrameTooLarge {
            len: payload.len(),
            max: MAX_NMH_FRAME_BYTES,
        });
    }
    let header = (payload.len() as u32).to_ne_bytes();
    writer.write_all(&header).await?;
    writer.write_all(payload).await?;
    writer.flush().await?;
    Ok(())
}

/// Reads one newline-delimited JSON line bounded strictly to `max_bytes`.
/// Returns `Ok(None)` on clean EOF.
pub async fn read_ndjson_line<R: AsyncBufReadExt + Unpin>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<Vec<u8>>, NmhError> {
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
                return Err(NmhError::LineTooLarge { max: max_bytes });
            }
            buf.extend_from_slice(&available[..pos]);
            reader.consume(pos + 1);
            break;
        } else {
            if buf.len() + available.len() > max_bytes {
                return Err(NmhError::LineTooLarge { max: max_bytes });
            }
            buf.extend_from_slice(available);
            let len = available.len();
            reader.consume(len);
        }
    }
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
    Ok(Some(buf))
}

fn is_hello_frame(compact_json: &[u8]) -> bool {
    serde_json::from_slice::<Value>(compact_json)
        .ok()
        .and_then(|v| v.get("type").and_then(Value::as_str).map(|t| t == "hello"))
        .unwrap_or(false)
}

fn build_oversized_request_error_line(
    raw_daemon_line: &[u8],
    len: usize,
    max: usize,
) -> Option<Vec<u8>> {
    let req_id = serde_json::from_slice::<Value>(raw_daemon_line)
        .ok()
        .and_then(|v| v.get("id").and_then(Value::as_str).map(ToOwned::to_owned))?;
    let payload = serde_json::json!({
        "v": 1,
        "type": "response",
        "id": req_id,
        "ok": false,
        "error": {
            "code": "invalid_request",
            "message": format!("Daemon request size ({len} bytes) exceeded Native Messaging {max}-byte limit"),
            "stale": false
        }
    });
    let mut bytes = serde_json::to_vec(&payload).ok()?;
    bytes.push(b'\n');
    Some(bytes)
}

async fn connect_verified_socket(
    socket_path: &std::path::Path,
    expected_uid: u32,
) -> Result<UnixStream, NmhError> {
    let stream = UnixStream::connect(socket_path).await?;
    let peer = stream.peer_cred()?;
    if peer.uid() != expected_uid {
        return Err(NmhError::PeerUidMismatch {
            peer_uid: peer.uid(),
            expected_uid,
        });
    }
    Ok(stream)
}

/// Runs the bidirectional Native Messaging stdio <-> `browser.sock` NDJSON bridge until
/// `stdin` reaches clean EOF (or encounters a fatal stdio framing error).
pub async fn run_bridge<R, W>(
    mut stdin: R,
    mut stdout: W,
    socket_path: PathBuf,
    expected_uid: u32,
) -> Result<(), NmhError>
where
    R: AsyncRead + Unpin + Send + 'static,
    W: AsyncWrite + Unpin + Send,
{
    let (ext_tx, mut ext_rx) = mpsc::channel::<Result<Vec<u8>, NmhError>>(64);

    // Continuously read stdin frames in a dedicated task so clean browser EOF shuts us down
    // immediately even while waiting to reconnect to a restarted `orcad`.
    let stdin_task = tokio::spawn(async move {
        loop {
            match read_nmh_frame(&mut stdin).await {
                Ok(Some(frame)) => {
                    if ext_tx.send(Ok(frame)).await.is_err() {
                        break;
                    }
                }
                Ok(None) => {
                    // Clean EOF from browser.
                    break;
                }
                Err(err) => {
                    let _ = ext_tx.send(Err(err)).await;
                    break;
                }
            }
        }
    });

    let mut cached_hello: Option<Vec<u8>> = None;
    let mut backoff = BACKOFF_INITIAL;

    let result: Result<(), NmhError> = loop {
        // Attempt to connect to orcad's browser.sock with SO_PEERCRED UID verification.
        let stream = match connect_verified_socket(&socket_path, expected_uid).await {
            Ok(s) => {
                info!(socket = %socket_path.display(), "Connected to orcad browser bridge");
                backoff = BACKOFF_INITIAL;
                s
            }
            Err(NmhError::PeerUidMismatch {
                peer_uid,
                expected_uid,
            }) => {
                error!(
                    peer_uid,
                    expected_uid,
                    socket = %socket_path.display(),
                    "Refused browser socket connection with mismatched peer UID"
                );
                // Wait bounded backoff before retrying (still reacting immediately to stdin EOF).
                let sleep = tokio::time::sleep(backoff);
                tokio::pin!(sleep);
                let mut eof = false;
                let mut fatal_err = None;
                loop {
                    tokio::select! {
                        biased;
                        maybe_msg = ext_rx.recv() => match maybe_msg {
                            Some(Ok(frame)) => {
                                if is_hello_frame(&frame) {
                                    cached_hello = Some(frame);
                                }
                            }
                            Some(Err(err)) => { fatal_err = Some(err); break; }
                            None => { eof = true; break; }
                        },
                        _ = &mut sleep => break,
                    }
                }
                if let Some(err) = fatal_err {
                    break Err(err);
                }
                if eof {
                    break Ok(());
                }
                backoff = (backoff * 2).min(BACKOFF_MAX);
                continue;
            }
            Err(err) => {
                debug!(
                    error = %err,
                    socket = %socket_path.display(),
                    retry_ms = backoff.as_millis() as u64,
                    "orcad browser socket unavailable; waiting to reconnect"
                );
                let sleep = tokio::time::sleep(backoff);
                tokio::pin!(sleep);
                let mut eof = false;
                let mut fatal_err = None;
                loop {
                    tokio::select! {
                        biased;
                        maybe_msg = ext_rx.recv() => match maybe_msg {
                            Some(Ok(frame)) => {
                                // Only retain `hello`; NEVER buffer/replay stale non-hello
                                // RPC responses across an `orcad` restart!
                                if is_hello_frame(&frame) {
                                    cached_hello = Some(frame);
                                } else {
                                    debug!("Dropping non-hello extension frame while disconnected from orcad");
                                }
                            }
                            Some(Err(err)) => { fatal_err = Some(err); break; }
                            None => { eof = true; break; }
                        },
                        _ = &mut sleep => break,
                    }
                }
                if let Some(err) = fatal_err {
                    break Err(err);
                }
                if eof {
                    break Ok(());
                }
                backoff = (backoff * 2).min(BACKOFF_MAX);
                continue;
            }
        };

        let (read_half, mut write_half) = stream.into_split();
        let mut sock_reader = BufReader::new(read_half);

        // Replay cached extension `hello` on reconnect so a restarted `orcad` immediately sees
        // browser_connected=true and capabilities without restarting Brave/Chromium.
        let mut socket_alive = true;
        if let Some(ref hello) = cached_hello {
            let mut line = hello.clone();
            line.push(b'\n');
            if let Err(err) = write_half.write_all(&line).await {
                warn!(error = %err, "Failed to replay hello to orcad browser socket");
                socket_alive = false;
            } else {
                let _ = write_half.flush().await;
            }
        }

        if socket_alive {
            loop {
                tokio::select! {
                    biased;
                    maybe_ext = ext_rx.recv() => {
                        match maybe_ext {
                            Some(Ok(frame)) => {
                                if is_hello_frame(&frame) {
                                    cached_hello = Some(frame.clone());
                                }
                                let mut line = frame;
                                line.push(b'\n');
                                if let Err(err) = write_half.write_all(&line).await {
                                    warn!(error = %err, "browser.sock write failed; reconnecting");
                                    break;
                                }
                                if let Err(err) = write_half.flush().await {
                                    warn!(error = %err, "browser.sock flush failed; reconnecting");
                                    break;
                                }
                            }
                            Some(Err(err)) => {
                                stdin_task.abort();
                                return Err(err);
                            }
                            None => {
                                // Clean EOF from Chrome/Brave stdin -> exit cleanly.
                                debug!("stdin EOF received; shutting down orca-browser-host");
                                let _ = write_half.shutdown().await;
                                stdin_task.abort();
                                return Ok(());
                            }
                        }
                    }
                    sock_res = read_ndjson_line(&mut sock_reader, MAX_NDJSON_LINE_BYTES) => {
                        match sock_res {
                            Ok(Some(line)) => {
                                if line.is_empty() {
                                    continue;
                                }
                                match write_nmh_frame(&mut stdout, &line).await {
                                    Ok(()) => {}
                                    Err(NmhError::FrameTooLarge { len, max }) => {
                                        warn!(len, max, "Daemon->extension frame exceeded 512 KiB; returning invalid_request error");
                                        if let Some(err_line) = build_oversized_request_error_line(&line, len, max) {
                                            if write_half.write_all(&err_line).await.is_err()
                                                || write_half.flush().await.is_err()
                                            {
                                                break;
                                            }
                                        }
                                    }
                                    Err(err) => {
                                        stdin_task.abort();
                                        return Err(err);
                                    }
                                }
                            }
                            Ok(None) => {
                                debug!("orcad browser socket closed; will reconnect");
                                break;
                            }
                            Err(err) => {
                                warn!(error = %err, "orcad browser socket read error; will reconnect");
                                break;
                            }
                        }
                    }
                }
            }
        }

        // Pause briefly before reconnecting after an unexpected socket drop.
        let sleep = tokio::time::sleep(backoff);
        tokio::pin!(sleep);
        let mut eof = false;
        let mut fatal_err = None;
        loop {
            tokio::select! {
                biased;
                maybe_msg = ext_rx.recv() => match maybe_msg {
                    Some(Ok(frame)) => {
                        if is_hello_frame(&frame) {
                            cached_hello = Some(frame);
                        }
                    }
                    Some(Err(err)) => { fatal_err = Some(err); break; }
                    None => { eof = true; break; }
                },
                _ = &mut sleep => break,
            }
        }
        if let Some(err) = fatal_err {
            break Err(err);
        }
        if eof {
            break Ok(());
        }
        backoff = (backoff * 2).min(BACKOFF_MAX);
    };

    stdin_task.abort();
    result
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> ExitCode {
    // CRITICAL: Always log to stderr — stdout carries binary Chrome Native Messaging frames!
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("orca_browser_host=info")),
        )
        .with_target(false)
        .compact()
        .init();

    let socket_path = resolve_browser_socket_path();
    let expected_uid = current_effective_uid();
    let stdin = tokio::io::stdin();
    let stdout = tokio::io::stdout();

    match run_bridge(stdin, stdout, socket_path, expected_uid).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            error!(error = %err, "orca-browser-host terminated with error");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use tokio::net::UnixListener;

    #[tokio::test]
    async fn nmh_framing_round_trip_native_endian_and_clean_eof() {
        let mut wire = Vec::new();
        let msg1 = br#"{"v":1,"type":"hello","extension_id":"impkpchfibifmcehmadlbcgchiaccean"}"#;
        let msg2 = br#"{"v":1,"type":"pong","id":"req-1","ts_ms":1730000000000}"#;

        write_nmh_frame(&mut wire, msg1).await.unwrap();
        write_nmh_frame(&mut wire, msg2).await.unwrap();

        // Verify exact 4-byte native-endian length prefix on the wire.
        let first_len = u32::from_ne_bytes([wire[0], wire[1], wire[2], wire[3]]) as usize;
        assert_eq!(first_len, msg1.len());

        let mut cursor = Cursor::new(wire);
        let read1 = read_nmh_frame(&mut cursor).await.unwrap().expect("msg1");
        assert_eq!(
            serde_json::from_slice::<Value>(&read1).unwrap(),
            serde_json::from_slice::<Value>(msg1).unwrap()
        );
        let read2 = read_nmh_frame(&mut cursor).await.unwrap().expect("msg2");
        assert_eq!(
            serde_json::from_slice::<Value>(&read2).unwrap(),
            serde_json::from_slice::<Value>(msg2).unwrap()
        );
        // Clean EOF returns None.
        assert_eq!(read_nmh_frame(&mut cursor).await.unwrap(), None);
    }

    #[tokio::test]
    async fn nmh_rejects_oversized_empty_and_invalid_frames() {
        // 1. Oversized frame (> 512 KiB) rejected BEFORE reading payload.
        let mut oversized_hdr = ((MAX_NMH_FRAME_BYTES + 1) as u32).to_ne_bytes().to_vec();
        oversized_hdr.extend_from_slice(b"{}");
        let mut c1 = Cursor::new(oversized_hdr);
        assert!(matches!(
            read_nmh_frame(&mut c1).await,
            Err(NmhError::FrameTooLarge { .. })
        ));

        // 2. Empty (0-byte) frame rejected.
        let zero_hdr = 0u32.to_ne_bytes().to_vec();
        let mut c2 = Cursor::new(zero_hdr);
        assert!(matches!(
            read_nmh_frame(&mut c2).await,
            Err(NmhError::EmptyFrame)
        ));

        // 3. Invalid JSON rejected.
        let bad = b"not-json";
        let mut bad_frame = (bad.len() as u32).to_ne_bytes().to_vec();
        bad_frame.extend_from_slice(bad);
        let mut c3 = Cursor::new(bad_frame);
        assert!(matches!(
            read_nmh_frame(&mut c3).await,
            Err(NmhError::InvalidJson(_))
        ));

        // 4. Write rejects > 512 KiB.
        let big = vec![b'a'; MAX_NMH_FRAME_BYTES + 1];
        let mut out = Vec::new();
        assert!(matches!(
            write_nmh_frame(&mut out, &big).await,
            Err(NmhError::FrameTooLarge { .. })
        ));
    }

    #[tokio::test]
    async fn mock_unix_socket_round_trip_and_reconnect_replays_hello() {
        let dir = std::env::temp_dir().join(format!(
            "orca-nmh-test-{}",
            orca_tcb::fs_safe::unique_nonce_hex()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let sock_path = dir.join("browser.sock");
        let expected_uid = current_effective_uid();

        let (mut ext_write_to_host, host_stdin) = tokio::io::duplex(64 * 1024);
        let (host_stdout, mut ext_read_from_host) = tokio::io::duplex(64 * 1024);

        let sock_for_bridge = sock_path.clone();
        let bridge_handle = tokio::spawn(async move {
            run_bridge(host_stdin, host_stdout, sock_for_bridge, expected_uid).await
        });

        // Start mock orcad #1 AFTER bridge starts (exercises initial reconnect backoff too!).
        tokio::time::sleep(Duration::from_millis(50)).await;
        let listener1 = UnixListener::bind(&sock_path).unwrap();

        // Extension sends `hello` frame.
        let hello = br#"{"v":1,"type":"hello","extension_id":"impkpchfibifmcehmadlbcgchiaccean","extension_version":"0.1.0","capabilities":["tabs","snapshot","act"]}"#;
        write_nmh_frame(&mut ext_write_to_host, hello)
            .await
            .unwrap();

        let (stream1, _) = tokio::time::timeout(Duration::from_secs(2), listener1.accept())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(stream1.peer_cred().unwrap().uid(), expected_uid);
        let (r1, mut w1) = stream1.into_split();
        let mut br1 = BufReader::new(r1);

        let line1 = read_ndjson_line(&mut br1, MAX_NDJSON_LINE_BYTES)
            .await
            .unwrap()
            .expect("hello line");
        let v1: Value = serde_json::from_slice(&line1).unwrap();
        assert_eq!(v1["type"], "hello");

        // Daemon #1 sends ping -> arrives on host stdout as 4-byte length-prefixed frame.
        w1.write_all(b"{\"v\":1,\"id\":\"p1\",\"type\":\"ping\",\"ts_ms\":123}\n")
            .await
            .unwrap();
        w1.flush().await.unwrap();

        let ping_frame = tokio::time::timeout(
            Duration::from_secs(2),
            read_nmh_frame(&mut ext_read_from_host),
        )
        .await
        .unwrap()
        .unwrap()
        .expect("ping frame");
        let ping_val: Value = serde_json::from_slice(&ping_frame).unwrap();
        assert_eq!(ping_val["type"], "ping");
        assert_eq!(ping_val["id"], "p1");

        // Extension replies pong -> arrives at Daemon #1.
        write_nmh_frame(
            &mut ext_write_to_host,
            br#"{"v":1,"type":"pong","id":"p1","ts_ms":124}"#,
        )
        .await
        .unwrap();
        let pong_line = read_ndjson_line(&mut br1, MAX_NDJSON_LINE_BYTES)
            .await
            .unwrap()
            .expect("pong line");
        assert_eq!(
            serde_json::from_slice::<Value>(&pong_line).unwrap()["type"],
            "pong"
        );

        // Simulate orcad restart: close stream1 + drop listener1, rebind listener2!
        drop(br1);
        drop(w1);
        drop(listener1);
        let _ = std::fs::remove_file(&sock_path);
        let listener2 = UnixListener::bind(&sock_path).unwrap();

        let (stream2, _) = tokio::time::timeout(Duration::from_secs(3), listener2.accept())
            .await
            .unwrap()
            .unwrap();
        let (r2, mut w2) = stream2.into_split();
        let mut br2 = BufReader::new(r2);

        // Reconnected bridge MUST automatically replay cached `hello`!
        let replayed = tokio::time::timeout(
            Duration::from_secs(2),
            read_ndjson_line(&mut br2, MAX_NDJSON_LINE_BYTES),
        )
        .await
        .unwrap()
        .unwrap()
        .expect("replayed hello");
        assert_eq!(
            serde_json::from_slice::<Value>(&replayed).unwrap()["type"],
            "hello"
        );

        // M7: Oversized daemon->extension frame (>512 KiB) MUST immediately return an
        // `invalid_request` JSON error response to daemon instead of silently dropping!
        let huge_payload = serde_json::json!({
            "v": 1,
            "id": "req-oversized-1",
            "type": "act",
            "text": "x".repeat(MAX_NMH_FRAME_BYTES + 1024)
        })
        .to_string();
        w2.write_all(format!("{huge_payload}\n").as_bytes())
            .await
            .unwrap();
        w2.flush().await.unwrap();

        let err_reply = tokio::time::timeout(
            Duration::from_secs(2),
            read_ndjson_line(&mut br2, MAX_NDJSON_LINE_BYTES),
        )
        .await
        .unwrap()
        .unwrap()
        .expect("oversized error reply");
        let err_val: Value = serde_json::from_slice(&err_reply).unwrap();
        assert_eq!(err_val["type"], "response");
        assert_eq!(err_val["id"], "req-oversized-1");
        assert_eq!(err_val["ok"], false);
        assert_eq!(err_val["error"]["code"], "invalid_request");

        // Close extension stdin -> bridge exits cleanly with Ok(()).
        drop(ext_write_to_host);
        let bridge_res = tokio::time::timeout(Duration::from_secs(2), bridge_handle)
            .await
            .unwrap()
            .unwrap();
        assert!(
            bridge_res.is_ok(),
            "bridge exited with error: {bridge_res:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn m7_drops_stale_non_hello_frames_across_daemon_restart() {
        let dir = std::env::temp_dir().join(format!(
            "orca-nmh-m7-{}",
            orca_tcb::fs_safe::unique_nonce_hex()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let sock_path = dir.join("browser.sock");
        let expected_uid = current_effective_uid();

        let (mut ext_to_host, host_stdin) = tokio::io::duplex(64 * 1024);
        let (host_stdout, _ext_from_host) = tokio::io::duplex(64 * 1024);

        let sock_for_bridge = sock_path.clone();
        let bridge_handle = tokio::spawn(async move {
            run_bridge(host_stdin, host_stdout, sock_for_bridge, expected_uid).await
        });

        // While disconnected (no listener yet), extension sends `hello` AND a stale RPC response.
        write_nmh_frame(
            &mut ext_to_host,
            br#"{"v":1,"type":"hello","extension_id":"impkpchfibifmcehmadlbcgchiaccean"}"#,
        )
        .await
        .unwrap();
        write_nmh_frame(
            &mut ext_to_host,
            br#"{"v":1,"type":"response","id":"req-1","ok":true,"result":{"stale":true}}"#,
        )
        .await
        .unwrap();
        tokio::time::sleep(Duration::from_millis(60)).await;

        // Now start a fresh daemon listener: it MUST receive `hello`, and MUST NOT receive the
        // stale `req-1` response!
        let listener = UnixListener::bind(&sock_path).unwrap();
        let (stream, _) = tokio::time::timeout(Duration::from_secs(3), listener.accept())
            .await
            .unwrap()
            .unwrap();
        let (r, _w) = stream.into_split();
        let mut br = BufReader::new(r);

        let first = tokio::time::timeout(
            Duration::from_secs(2),
            read_ndjson_line(&mut br, MAX_NDJSON_LINE_BYTES),
        )
        .await
        .unwrap()
        .unwrap()
        .expect("hello");
        assert_eq!(
            serde_json::from_slice::<Value>(&first).unwrap()["type"],
            "hello"
        );

        // Send a fresh pong after connect -> next line MUST be pong, NOT stale req-1!
        write_nmh_frame(
            &mut ext_to_host,
            br#"{"v":1,"type":"pong","id":"fresh-pong","ts_ms":999}"#,
        )
        .await
        .unwrap();
        let second = tokio::time::timeout(
            Duration::from_secs(2),
            read_ndjson_line(&mut br, MAX_NDJSON_LINE_BYTES),
        )
        .await
        .unwrap()
        .unwrap()
        .expect("fresh pong");
        let second_val: Value = serde_json::from_slice(&second).unwrap();
        assert_eq!(second_val["type"], "pong");
        assert_eq!(second_val["id"], "fresh-pong");

        drop(ext_to_host);
        let _ = tokio::time::timeout(Duration::from_secs(2), bridge_handle).await;
        let _ = std::fs::remove_dir_all(&dir);
    }
}
