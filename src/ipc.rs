use std::future::Future;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use crate::types::{IpcRequest, IpcResponse};

/// Maximum single IPC frame size (4 MiB) to defend against unbounded reads.
const MAX_LINE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum IpcError {
    #[error("orcad is already listening on {0}")]
    AlreadyRunning(PathBuf),
    #[error("failed to connect to orcad at {path}: {source}")]
    Connect {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("IPC timed out after {0:?}")]
    Timeout(Duration),
    #[error("IPC connection closed before response")]
    Closed,
    #[error("IPC message exceeded maximum frame size")]
    FrameTooLarge,
    #[error("IPC JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("IPC I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Sends a single newline-delimited JSON request to `orcad` over its Unix domain socket.
pub async fn send_request(
    socket_path: &Path,
    req: &IpcRequest,
    io_timeout: Duration,
) -> Result<IpcResponse, IpcError> {
    let mut stream = timeout(Duration::from_secs(2), UnixStream::connect(socket_path))
        .await
        .map_err(|_| IpcError::Timeout(Duration::from_secs(2)))?
        .map_err(|source| IpcError::Connect {
            path: socket_path.to_path_buf(),
            source,
        })?;

    let mut payload = serde_json::to_vec(req)?;
    payload.push(b'\n');

    timeout(io_timeout, async {
        stream.write_all(&payload).await?;
        stream.flush().await?;

        let mut reader = BufReader::new(stream);
        let line = read_bounded_line(&mut reader, MAX_LINE_BYTES).await?;
        let resp: IpcResponse = serde_json::from_str(&line)?;
        Ok(resp)
    })
    .await
    .map_err(|_| IpcError::Timeout(io_timeout))?
}

/// Unix domain socket IPC server for `orcad`.
pub struct IpcServer {
    listener: UnixListener,
    socket_path: PathBuf,
    owner_uid: u32,
}

impl IpcServer {
    /// Binds a Unix domain socket at `socket_path` with `0600` owner-only permissions.
    /// Safely removes a stale socket file if no daemon is listening on it.
    pub async fn bind(socket_path: &Path) -> Result<Self, IpcError> {
        if let Some(parent) = socket_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }

        if socket_path.exists() {
            match UnixStream::connect(socket_path).await {
                Ok(_) => return Err(IpcError::AlreadyRunning(socket_path.to_path_buf())),
                Err(_) => {
                    let _ = std::fs::remove_file(socket_path);
                }
            }
        }

        let listener = UnixListener::bind(socket_path)?;
        std::fs::set_permissions(socket_path, std::fs::Permissions::from_mode(0o600))?;
        let owner_uid = std::fs::metadata(socket_path)?.uid();

        Ok(Self {
            listener,
            socket_path: socket_path.to_path_buf(),
            owner_uid,
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Runs the accept loop until `shutdown` is cancelled, dispatching each client request
    /// concurrently via `handler`.
    pub async fn serve<F, Fut>(
        self,
        shutdown: CancellationToken,
        handler: F,
    ) -> Result<(), IpcError>
    where
        F: Fn(IpcRequest) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = IpcResponse> + Send + 'static,
    {
        let handler = Arc::new(handler);
        let expected_uid = self.owner_uid;

        loop {
            tokio::select! {
                _ = shutdown.cancelled() => {
                    debug!(socket = %self.socket_path.display(), "IPC server shutting down");
                    break;
                }
                accept_res = self.listener.accept() => {
                    match accept_res {
                        Ok((stream, _addr)) => {
                            let h = Arc::clone(&handler);
                            tokio::spawn(async move {
                                if let Err(err) = handle_connection(stream, expected_uid, h).await {
                                    warn!(error = %err, "IPC client connection failed");
                                }
                            });
                        }
                        Err(err) => {
                            warn!(error = %err, "IPC accept error");
                        }
                    }
                }
            }
        }

        let _ = std::fs::remove_file(&self.socket_path);
        Ok(())
    }
}

impl Drop for IpcServer {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

async fn handle_connection<F, Fut>(
    mut stream: UnixStream,
    expected_uid: u32,
    handler: Arc<F>,
) -> Result<(), IpcError>
where
    F: Fn(IpcRequest) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = IpcResponse> + Send + 'static,
{
    let peer = stream.peer_cred()?;
    if peer.uid() != expected_uid {
        warn!(
            peer_uid = peer.uid(),
            expected_uid,
            "Rejected IPC client with mismatched SO_PEERCRED UID"
        );
        return Ok(());
    }
    let (read_half, mut write_half) = stream.split();
    let mut reader = BufReader::new(read_half);

    let line = match read_bounded_line(&mut reader, MAX_LINE_BYTES).await {
        Ok(line) => line,
        Err(IpcError::Closed) => return Ok(()),
        Err(err) => return Err(err),
    };

    let response = match serde_json::from_str::<IpcRequest>(&line) {
        Ok(req) => handler(req).await,
        Err(err) => IpcResponse::Error {
            message: format!("invalid IPC request: {err}"),
        },
    };

    let mut out = serde_json::to_vec(&response)?;
    out.push(b'\n');
    write_half.write_all(&out).await?;
    write_half.flush().await?;
    Ok(())
}

async fn read_bounded_line<R: AsyncBufReadExt + Unpin>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<String, IpcError> {
    let mut buf = Vec::with_capacity(256);
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            if buf.is_empty() {
                return Err(IpcError::Closed);
            }
            break;
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            if buf.len() + pos > max_bytes {
                return Err(IpcError::FrameTooLarge);
            }
            buf.extend_from_slice(&available[..pos]);
            reader.consume(pos + 1);
            break;
        } else {
            if buf.len() + available.len() > max_bytes {
                return Err(IpcError::FrameTooLarge);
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
        .map_err(|e| IpcError::Io(std::io::Error::new(std::io::ErrorKind::InvalidData, e)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{JobEffort, JobMode, WakeAction};
    use std::time::Instant;

    #[tokio::test]
    async fn round_trip_ipc_and_permissions() {
        let dir = std::env::temp_dir().join(format!("orca-ipc-{}", uuid::Uuid::new_v4()));
        let sock = dir.join("orca.sock");

        let server = IpcServer::bind(&sock).await.unwrap();
        let mode = std::fs::metadata(&sock).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        let shutdown = CancellationToken::new();
        let shutdown_srv = shutdown.clone();
        let task = tokio::spawn(async move {
            server
                .serve(shutdown_srv, |req| async move {
                    match req {
                        IpcRequest::PttStart => IpcResponse::Ok {
                            message: "recording".to_string(),
                        },
                        IpcRequest::PttToggle => IpcResponse::Ok {
                            message: "toggled".to_string(),
                        },
                        IpcRequest::Wake { action } => IpcResponse::Ok {
                            message: format!("wake:{action:?}"),
                        },
                        IpcRequest::JobList { .. } => IpcResponse::Jobs {
                            active: Vec::new(),
                            recent: Vec::new(),
                        },
                        IpcRequest::JobRun {
                            goal, mode, effort, ..
                        } => IpcResponse::Ok {
                            message: format!("job:{}:{}:{}", mode.as_str(), effort.as_str(), goal),
                        },
                        IpcRequest::UiAction {
                            surface_id,
                            action_id,
                            nonce,
                        } => IpcResponse::Ok {
                            message: format!("ui:{surface_id}:{action_id}:{}", nonce.len()),
                        },
                        IpcRequest::JobApply { job_id } => IpcResponse::Ok {
                            message: format!("apply:{}", job_id.unwrap_or_default()),
                        },
                        IpcRequest::JobDiscard { job_id } => IpcResponse::Ok {
                            message: format!("discard:{}", job_id.unwrap_or_default()),
                        },
                        IpcRequest::NotifyCrash {
                            pid, comm, signal, ..
                        } => IpcResponse::Ok {
                            message: format!("crash:{pid}:{comm}:{signal}"),
                        },
                        IpcRequest::ResetThread => IpcResponse::Ok {
                            message: "thread-reset".to_string(),
                        },
                        IpcRequest::SetConversationMode { enabled } => {
                            IpcResponse::ConversationMode {
                                conversation_mode: enabled.unwrap_or(true),
                                duplex_barge_in_armed: true,
                                aec_active: true,
                                vad_loaded: true,
                                builtin_speaker_active: false,
                                barge_in_paused_builtin_speaker: false,
                            }
                        }
                        IpcRequest::DuplexStatus => IpcResponse::ConversationMode {
                            conversation_mode: false,
                            duplex_barge_in_armed: false,
                            aec_active: false,
                            vad_loaded: true,
                            builtin_speaker_active: true,
                            barge_in_paused_builtin_speaker: true,
                        },
                        IpcRequest::Usage {
                            window_days,
                            publish_card,
                        } => IpcResponse::Ok {
                            message: format!("usage:{window_days:?}:{publish_card}"),
                        },
                        IpcRequest::MemoryList { query, limit } => IpcResponse::Ok {
                            message: format!("memlist:{query:?}:{limit}"),
                        },
                        IpcRequest::MemoryAdd {
                            content,
                            category,
                            pinned,
                        } => IpcResponse::Ok {
                            message: format!("memadd:{category:?}:{pinned}:{content}"),
                        },
                        IpcRequest::MemoryForget { id_or_query } => IpcResponse::Ok {
                            message: format!("memforget:{id_or_query}"),
                        },
                        IpcRequest::RoutineList => IpcResponse::Routines {
                            routines: Vec::new(),
                        },
                        IpcRequest::RoutineRun { name } => IpcResponse::Ok {
                            message: format!("routinerun:{name}"),
                        },
                        IpcRequest::TimerList => IpcResponse::Timers { timers: Vec::new() },
                        IpcRequest::TimerCancel { target } => IpcResponse::Ok {
                            message: format!("timercancel:{target:?}"),
                        },
                        _ => IpcResponse::Error {
                            message: "unhandled".to_string(),
                        },
                    }
                })
                .await
                .unwrap();
        });

        let start = Instant::now();
        let resp = send_request(&sock, &IpcRequest::PttStart, Duration::from_secs(2))
            .await
            .unwrap();
        let elapsed = start.elapsed();
        assert!(
            matches!(resp, IpcResponse::Ok { ref message } if message == "recording"),
            "unexpected resp: {resp:?}"
        );
        assert!(
            elapsed < Duration::from_millis(500),
            "IPC too slow: {elapsed:?}"
        );

        let resp2 = send_request(
            &sock,
            &IpcRequest::Wake {
                action: WakeAction::Toggle,
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(resp2, IpcResponse::Ok { ref message } if message == "wake:Toggle"));

        let resp3 = send_request(&sock, &IpcRequest::PttToggle, Duration::from_secs(2))
            .await
            .unwrap();
        assert!(matches!(resp3, IpcResponse::Ok { ref message } if message == "toggled"));

        let resp4 = send_request(
            &sock,
            &IpcRequest::JobRun {
                goal: "count rs files".to_string(),
                workdir: None,
                mode: JobMode::Plan,
                effort: JobEffort::Low,
                harness: None,
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(
            matches!(resp4, IpcResponse::Ok { ref message } if message == "job:plan:low:count rs files")
        );

        let resp5 = send_request(&sock, &IpcRequest::JobList { limit: 10 }, Duration::from_secs(2))
            .await
            .unwrap();
        assert!(matches!(resp5, IpcResponse::Jobs { ref active, ref recent } if active.is_empty() && recent.is_empty()));

        let resp6 = send_request(
            &sock,
            &IpcRequest::UiAction {
                surface_id: "approval_0123456789ab".to_string(),
                action_id: "deny".to_string(),
                nonce: "a".repeat(32),
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(
            matches!(resp6, IpcResponse::Ok { ref message } if message == "ui:approval_0123456789ab:deny:32")
        );

        let resp7 = send_request(
            &sock,
            &IpcRequest::JobApply {
                job_id: Some("job-1".to_string()),
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(resp7, IpcResponse::Ok { ref message } if message == "apply:job-1"));

        let resp8 = send_request(
            &sock,
            &IpcRequest::JobDiscard { job_id: None },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(resp8, IpcResponse::Ok { ref message } if message == "discard:"));

        let resp9 = send_request(
            &sock,
            &IpcRequest::NotifyCrash {
                pid: 4242,
                comm: "demo-app".to_string(),
                exe: "/usr/bin/demo-app".to_string(),
                signal: "SIGSEGV".to_string(),
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(
            matches!(resp9, IpcResponse::Ok { ref message } if message == "crash:4242:demo-app:SIGSEGV")
        );

        let resp10 = send_request(&sock, &IpcRequest::ResetThread, Duration::from_secs(2))
            .await
            .unwrap();
        assert!(matches!(resp10, IpcResponse::Ok { ref message } if message == "thread-reset"));

        let resp11 = send_request(
            &sock,
            &IpcRequest::SetConversationMode { enabled: None },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(
            resp11,
            IpcResponse::ConversationMode {
                conversation_mode: true,
                duplex_barge_in_armed: true,
                aec_active: true,
                vad_loaded: true,
                builtin_speaker_active: false,
                barge_in_paused_builtin_speaker: false,
            }
        ));

        let resp12 = send_request(&sock, &IpcRequest::DuplexStatus, Duration::from_secs(2))
            .await
            .unwrap();
        assert!(matches!(
            resp12,
            IpcResponse::ConversationMode {
                conversation_mode: false,
                duplex_barge_in_armed: false,
                aec_active: false,
                vad_loaded: true,
                builtin_speaker_active: true,
                barge_in_paused_builtin_speaker: true,
            }
        ));

        let resp_usage = send_request(
            &sock,
            &IpcRequest::Usage {
                window_days: Some(7),
                publish_card: true,
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(
            matches!(resp_usage, IpcResponse::Ok { ref message } if message == "usage:Some(7):true")
        );

        let resp_mem_add = send_request(
            &sock,
            &IpcRequest::MemoryAdd {
                content: "Prefer Rust over Python".to_string(),
                category: Some("preference".to_string()),
                pinned: true,
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(
            resp_mem_add,
            IpcResponse::Ok { ref message } if message == "memadd:Some(\"preference\"):true:Prefer Rust over Python"
        ));

        let resp_mem_list = send_request(
            &sock,
            &IpcRequest::MemoryList {
                query: Some("Rust".to_string()),
                limit: 20,
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(
            resp_mem_list,
            IpcResponse::Ok { ref message } if message == "memlist:Some(\"Rust\"):20"
        ));

        let resp_mem_forget = send_request(
            &sock,
            &IpcRequest::MemoryForget {
                id_or_query: "Rust".to_string(),
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(
            resp_mem_forget,
            IpcResponse::Ok { ref message } if message == "memforget:Rust"
        ));

        let resp_routines = send_request(&sock, &IpcRequest::RoutineList, Duration::from_secs(2))
            .await
            .unwrap();
        assert!(matches!(resp_routines, IpcResponse::Routines { ref routines } if routines.is_empty()));

        let resp_routine_run = send_request(
            &sock,
            &IpcRequest::RoutineRun {
                name: "focus_mode".to_string(),
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(
            resp_routine_run,
            IpcResponse::Ok { ref message } if message == "routinerun:focus_mode"
        ));

        let resp_timers = send_request(&sock, &IpcRequest::TimerList, Duration::from_secs(2))
            .await
            .unwrap();
        assert!(matches!(resp_timers, IpcResponse::Timers { ref timers } if timers.is_empty()));

        let resp_timer_cancel = send_request(
            &sock,
            &IpcRequest::TimerCancel {
                target: Some("all".to_string()),
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(
            resp_timer_cancel,
            IpcResponse::Ok { ref message } if message == "timercancel:Some(\"all\")"
        ));

        let dup = IpcServer::bind(&sock).await;
        assert!(matches!(dup, Err(IpcError::AlreadyRunning(_))));

        shutdown.cancel();
        task.await.unwrap();
        assert!(!sock.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
