//! Persistent Piper TTS fallback backend (~30–50 ms TTFA, 22.05 kHz raw S16_LE PCM via a warm
//! long-lived `piper --model <path> --output-raw` subprocess) plus a safe zero-dependency
//! `NoopTtsEngine` fallback when no local TTS models are installed yet.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use async_trait::async_trait;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout};
use tokio::sync::Mutex as AsyncMutex;
use tracing::{debug, info, warn};

use crate::audio::le_bytes_to_i16_vec;
use crate::types::{TtsAudio, TtsConfig, TtsEngine, TtsError};

/// Default Piper output sample rate (22.05 kHz mono S16_LE for `en_US-lessac-medium`).
pub const PIPER_DEFAULT_SAMPLE_RATE_HZ: u32 = 22_050;
/// Maximum wait for Piper to emit the first PCM byte of a sentence (covers initial model load).
const DEFAULT_FIRST_BYTE_TIMEOUT: Duration = Duration::from_secs(15);
/// Idle window after the final stdout PCM chunk that marks sentence completion on a persistent
/// `--output-raw` stream (Piper synthesizes and flushes each sentence in a single burst).
const DEFAULT_IDLE_DRAIN_TIMEOUT: Duration = Duration::from_millis(60);

/// Persistent long-lived `piper --model <onnx> --output-raw` worker subprocess.
///
/// Dropping a `PiperWorker` (including when an in-flight `synthesize` future is cancelled on
/// barge-in) immediately kills the underlying child process so no stale unread PCM bytes can ever
/// bleed into the next turn; the next sentence cleanly spawns a fresh warm worker.
struct PiperWorker {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
    pid: Option<u32>,
    stderr_tail: Arc<StdMutex<VecDeque<String>>>,
}

impl PiperWorker {
    fn spawn(piper_bin: &Path, model_path: &Path) -> Result<Self, TtsError> {
        let mut child = crate::proc::tokio_command(piper_bin)
            .arg("--model")
            .arg(model_path)
            .arg("--output-raw")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()?;

        let pid = child.id();
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| TtsError::SynthesisFailed("piper stdin unavailable".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| TtsError::SynthesisFailed("piper stdout unavailable".into()))?;

        // Drain stderr continuously in a lightweight background task so a long-lived persistent
        // Piper process can never stall on a full 64 KB stderr pipe buffer.
        let stderr_tail = Arc::new(StdMutex::new(VecDeque::with_capacity(16)));
        if let Some(stderr) = child.stderr.take() {
            let tail = Arc::clone(&stderr_tail);
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    if let Ok(mut guard) = tail.lock() {
                        if guard.len() >= 16 {
                            guard.pop_front();
                        }
                        guard.push_back(line);
                    }
                }
            });
        }

        debug!(
            pid,
            bin = %piper_bin.display(),
            model = %model_path.display(),
            "spawned persistent warm Piper worker"
        );
        Ok(Self {
            child,
            stdin,
            stdout,
            pid,
            stderr_tail,
        })
    }

    fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    fn recent_stderr(&self) -> String {
        self.stderr_tail
            .lock()
            .ok()
            .map(|guard| guard.iter().cloned().collect::<Vec<_>>().join(" | "))
            .unwrap_or_default()
    }
}

impl Drop for PiperWorker {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
    }
}

/// Persistent Piper CLI TTS backend (`piper --model <onnx> --output-raw`) kept warm across
/// sentences to avoid reloading the ONNX voice model on every sentence.
#[derive(Clone)]
pub struct PiperEngine {
    piper_bin: PathBuf,
    model_path: PathBuf,
    sample_rate_hz: u32,
    first_byte_timeout: Duration,
    idle_drain_timeout: Duration,
    worker: Arc<AsyncMutex<Option<PiperWorker>>>,
}

impl std::fmt::Debug for PiperEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PiperEngine")
            .field("piper_bin", &self.piper_bin)
            .field("model_path", &self.model_path)
            .field("sample_rate_hz", &self.sample_rate_hz)
            .finish()
    }
}

impl PiperEngine {
    /// Verifies that both the `piper` binary and the configured `.onnx` voice model exist.
    /// The persistent `piper` worker starts lazily on the first sentence (or on `warm_up`) and
    /// stays alive across subsequent sentences and turns.
    pub fn load(config: &TtsConfig) -> Result<Self, TtsError> {
        let piper_bin = find_executable(&config.piper_bin).ok_or_else(|| {
            TtsError::Unavailable(format!(
                "piper binary '{}' not found in PATH",
                config.piper_bin
            ))
        })?;
        let model_path = config.models_dir.join(&config.piper_model);
        if !model_path.is_file() {
            return Err(TtsError::Unavailable(format!(
                "missing Piper model at {}",
                model_path.display()
            )));
        }

        let sample_rate_hz =
            read_piper_sample_rate(&model_path).unwrap_or(PIPER_DEFAULT_SAMPLE_RATE_HZ);
        info!(
            bin = %piper_bin.display(),
            model = %model_path.display(),
            sample_rate_hz,
            "Piper persistent TTS fallback engine loaded"
        );

        Ok(Self {
            piper_bin,
            model_path,
            sample_rate_hz,
            first_byte_timeout: DEFAULT_FIRST_BYTE_TIMEOUT,
            idle_drain_timeout: DEFAULT_IDLE_DRAIN_TIMEOUT,
            worker: Arc::new(AsyncMutex::new(None)),
        })
    }

    #[cfg(test)]
    fn with_timeouts(
        piper_bin: PathBuf,
        model_path: PathBuf,
        sample_rate_hz: u32,
        first_byte_timeout: Duration,
        idle_drain_timeout: Duration,
    ) -> Self {
        Self {
            piper_bin,
            model_path,
            sample_rate_hz,
            first_byte_timeout,
            idle_drain_timeout,
            worker: Arc::new(AsyncMutex::new(None)),
        }
    }

    /// Returns the OS PID of the currently warm persistent `piper` subprocess, if running.
    pub async fn active_worker_pid(&self) -> Option<u32> {
        let mut guard = self.worker.lock().await;
        if let Some(worker) = guard.as_mut() {
            if worker.is_alive() {
                return worker.pid;
            }
            *guard = None;
        }
        None
    }

    /// Terminates any warm persistent `piper` subprocess immediately (e.g. on shutdown or reset).
    pub async fn reset_worker(&self) {
        let mut guard = self.worker.lock().await;
        if let Some(mut worker) = guard.take() {
            let _ = worker.child.start_kill();
            let _ = tokio::time::timeout(Duration::from_millis(50), worker.child.wait()).await;
        }
    }
}

/// Normalizes text into a single newline-free line for persistent stdin-line Piper synthesis.
pub fn normalize_piper_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[async_trait]
impl TtsEngine for PiperEngine {
    fn name(&self) -> &'static str {
        "piper"
    }

    fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    async fn synthesize(&self, text: &str) -> Result<TtsAudio, TtsError> {
        let line = normalize_piper_line(text);
        if line.is_empty() {
            return Ok(TtsAudio {
                pcm_i16: Vec::new(),
                sample_rate_hz: self.sample_rate_hz,
            });
        }

        let mut slot = self.worker.lock().await;

        // Take ownership of the worker for the duration of this synthesis call.
        // CANCEL SAFETY: If this future is dropped mid-synthesis (e.g., barge-in via `select!`),
        // `worker` is dropped immediately (`Drop` calls `start_kill()`), leaving `*slot = None`
        // so the next turn respawns a clean process with zero stale PCM bytes in the pipe!
        let mut worker = match slot.take() {
            Some(mut existing) => {
                if existing.is_alive() {
                    existing
                } else {
                    drop(existing);
                    PiperWorker::spawn(&self.piper_bin, &self.model_path)?
                }
            }
            None => PiperWorker::spawn(&self.piper_bin, &self.model_path)?,
        };

        // Write single line + newline + flush. If the cached worker died between calls (broken
        // pipe), transparently respawn once and retry.
        let payload = format!("{line}\n");
        if let Err(write_err) = write_and_flush(&mut worker.stdin, payload.as_bytes()).await {
            warn!(error = %write_err, "warm Piper worker stdin failed; respawning");
            drop(worker);
            worker = PiperWorker::spawn(&self.piper_bin, &self.model_path)?;
            write_and_flush(&mut worker.stdin, payload.as_bytes()).await?;
        }

        let mut raw_bytes = Vec::with_capacity(16_384);
        let mut chunk = [0u8; 8192];
        let mut worker_exited = false;

        loop {
            let wait = if raw_bytes.is_empty() {
                self.first_byte_timeout
            } else {
                self.idle_drain_timeout
            };

            match tokio::time::timeout(wait, worker.stdout.read(&mut chunk)).await {
                Ok(Ok(0)) => {
                    worker_exited = true;
                    break;
                }
                Ok(Ok(n)) => {
                    raw_bytes.extend_from_slice(&chunk[..n]);
                }
                Ok(Err(io_err)) => {
                    return Err(TtsError::Io(io_err));
                }
                Err(_) => {
                    if raw_bytes.is_empty() {
                        return Err(TtsError::SynthesisFailed(format!(
                            "piper synthesis timed out after {}s",
                            self.first_byte_timeout.as_secs()
                        )));
                    }
                    // If an odd byte landed on a read boundary, wait briefly for its pair so
                    // S16_LE alignment is preserved for this and all subsequent sentences.
                    if raw_bytes.len() % 2 == 1 {
                        if let Ok(Ok(n)) = tokio::time::timeout(
                            Duration::from_millis(20),
                            worker.stdout.read(&mut chunk[..1]),
                        )
                        .await
                        {
                            if n > 0 {
                                raw_bytes.extend_from_slice(&chunk[..n]);
                            }
                        }
                    }
                    break;
                }
            }
        }

        if worker_exited {
            let status = tokio::time::timeout(Duration::from_millis(100), worker.child.wait())
                .await
                .ok()
                .and_then(|r| r.ok());
            let stderr = worker.recent_stderr();
            if raw_bytes.is_empty() || status.is_some_and(|s| !s.success()) {
                return Err(TtsError::SynthesisFailed(format!(
                    "piper exited unexpectedly ({:?}): {}",
                    status.and_then(|s| s.code()),
                    stderr.trim()
                )));
            }
            // Worker exited cleanly after producing PCM; leave slot empty so next call respawns.
        } else {
            // Return the warm worker to the slot for zero-reload reuse on the next sentence.
            *slot = Some(worker);
        }

        let pcm_i16 = le_bytes_to_i16_vec(&raw_bytes);
        debug!(
            samples = pcm_i16.len(),
            sample_rate_hz = self.sample_rate_hz,
            reused = !worker_exited,
            "Piper synthesized raw PCM"
        );
        Ok(TtsAudio {
            pcm_i16,
            sample_rate_hz: self.sample_rate_hz,
        })
    }
}

async fn write_and_flush(stdin: &mut ChildStdin, bytes: &[u8]) -> Result<(), std::io::Error> {
    stdin.write_all(bytes).await?;
    stdin.flush().await
}

/// Safe no-op / log-only TTS engine used when no local neural TTS model is downloaded yet.
/// Ensures `orcad` and `orca-ctl ask` stay completely functional out of the box.
#[derive(Debug, Default, Clone)]
pub struct NoopTtsEngine;

impl NoopTtsEngine {
    pub fn new() -> Self {
        Self
    }
}

#[async_trait]
impl TtsEngine for NoopTtsEngine {
    fn name(&self) -> &'static str {
        "noop"
    }

    fn sample_rate_hz(&self) -> u32 {
        PIPER_DEFAULT_SAMPLE_RATE_HZ
    }

    async fn synthesize(&self, text: &str) -> Result<TtsAudio, TtsError> {
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            info!(reply = %trimmed, "TTS [noop]: spoken reply logged");
        }
        Ok(TtsAudio {
            pcm_i16: Vec::new(),
            sample_rate_hz: PIPER_DEFAULT_SAMPLE_RATE_HZ,
        })
    }
}

/// Parses `audio.sample_rate` from a Piper `.onnx.json` sidecar config file.
pub fn parse_piper_config_sample_rate(json_str: &str) -> Option<u32> {
    let val: serde_json::Value = serde_json::from_str(json_str).ok()?;
    val.get("audio")
        .and_then(|a| a.get("sample_rate"))
        .and_then(|sr| sr.as_u64())
        .and_then(|sr| u32::try_from(sr).ok())
        .filter(|&sr| sr >= 8_000)
}

fn read_piper_sample_rate(model_path: &Path) -> Option<u32> {
    let mut json_name = model_path.as_os_str().to_os_string();
    json_name.push(".json");
    let json_path = PathBuf::from(json_name);
    let content = std::fs::read_to_string(json_path).ok()?;
    parse_piper_config_sample_rate(&content)
}

fn find_executable(binary: &str) -> Option<PathBuf> {
    let direct = PathBuf::from(binary);
    if direct.is_file() {
        return Some(direct);
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(binary);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn make_mock_piper(dir: &Path, script: &str) -> (PathBuf, PathBuf) {
        std::fs::create_dir_all(dir).unwrap();
        let bin = dir.join("mock-piper");
        std::fs::write(&bin, script).unwrap();
        let mut perms = std::fs::metadata(&bin).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&bin, perms).unwrap();
        let model = dir.join("en_US-lessac-medium.onnx");
        std::fs::write(&model, b"fake-onnx").unwrap();
        (bin, model)
    }

    #[test]
    fn parses_piper_sidecar_sample_rate() {
        let json = r#"{"audio": {"sample_rate": 22050, "quality": "medium"}}"#;
        assert_eq!(parse_piper_config_sample_rate(json), Some(22_050));

        let json_16k = r#"{"audio": {"sample_rate": 16000}}"#;
        assert_eq!(parse_piper_config_sample_rate(json_16k), Some(16_000));

        assert_eq!(parse_piper_config_sample_rate("{}"), None);
        assert_eq!(parse_piper_config_sample_rate("invalid"), None);
    }

    #[test]
    fn normalize_piper_line_collapses_newlines() {
        assert_eq!(
            normalize_piper_line("Hello\nworld!\r\n  Next  clause."),
            "Hello world! Next clause."
        );
    }

    #[tokio::test]
    async fn noop_engine_succeeds_cleanly() {
        let engine = NoopTtsEngine::new();
        assert_eq!(engine.name(), "noop");
        let audio = engine.synthesize("Hello from Orca.").await.unwrap();
        assert!(audio.pcm_i16.is_empty());
        assert_eq!(audio.sample_rate_hz, PIPER_DEFAULT_SAMPLE_RATE_HZ);
    }

    #[tokio::test]
    async fn persistent_piper_reuses_same_worker_pid_across_sentences() {
        let tmp = std::env::temp_dir().join(format!("orca-piper-persist-{}", uuid::Uuid::new_v4()));
        // Python persistent mock reading lines from stdin and flushing 4 S16_LE samples:
        // [pid_low16, seq, len(line), 0x1234] per sentence while staying alive across lines.
        let script = r#"#!/usr/bin/env python3
import os, struct, sys
pid16 = os.getpid() & 0x7fff
seq = 0
for line in sys.stdin:
    seq += 1
    s = line.strip()
    sys.stdout.buffer.write(struct.pack('<hhhh', pid16, seq, len(s), 1234))
    sys.stdout.buffer.flush()
"#;
        let (bin, model) = make_mock_piper(&tmp, script);
        let engine = PiperEngine::with_timeouts(
            bin,
            model,
            PIPER_DEFAULT_SAMPLE_RATE_HZ,
            Duration::from_secs(5),
            Duration::from_millis(25),
        );

        let a1 = engine.synthesize("First sentence.").await.unwrap();
        let pid1 = engine
            .active_worker_pid()
            .await
            .expect("worker should stay warm");

        let a2 = engine.synthesize("Second sentence here.").await.unwrap();
        let pid2 = engine
            .active_worker_pid()
            .await
            .expect("worker should stay warm");

        let a3 = engine.synthesize("Third!").await.unwrap();
        let pid3 = engine
            .active_worker_pid()
            .await
            .expect("worker should stay warm");

        assert_eq!(
            pid1, pid2,
            "Piper must reuse the same warm PID for sentence 2"
        );
        assert_eq!(
            pid2, pid3,
            "Piper must reuse the same warm PID for sentence 3"
        );
        assert_eq!(a1.pcm_i16, vec![(pid1 & 0x7fff) as i16, 1, 15, 1234]);
        assert_eq!(a2.pcm_i16, vec![(pid1 & 0x7fff) as i16, 2, 21, 1234]);
        assert_eq!(a3.pcm_i16, vec![(pid1 & 0x7fff) as i16, 3, 6, 1234]);

        engine.reset_worker().await;
        assert!(engine.active_worker_pid().await.is_none());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn persistent_piper_kills_and_respawns_cleanly_after_barge_in_cancel() {
        let tmp = std::env::temp_dir().join(format!("orca-piper-barge-{}", uuid::Uuid::new_v4()));
        // If line contains "SLOW", sleep 5s before writing; otherwise emit immediately.
        let script = r#"#!/usr/bin/env python3
import os, struct, sys, time
pid16 = os.getpid() & 0x7fff
seq = 0
for line in sys.stdin:
    seq += 1
    s = line.strip()
    if "SLOW" in s:
        time.sleep(5.0)
    sys.stdout.buffer.write(struct.pack('<hh', pid16, seq))
    sys.stdout.buffer.flush()
"#;
        let (bin, model) = make_mock_piper(&tmp, script);
        let engine = PiperEngine::with_timeouts(
            bin,
            model,
            PIPER_DEFAULT_SAMPLE_RATE_HZ,
            Duration::from_secs(5),
            Duration::from_millis(25),
        );

        let a1 = engine.synthesize("Warm up sentence.").await.unwrap();
        let pid1 = engine.active_worker_pid().await.unwrap();
        assert_eq!(a1.pcm_i16, vec![(pid1 & 0x7fff) as i16, 1]);

        // Simulate barge-in cancelling `synthesize` mid-flight by dropping its future.
        let cancelled = tokio::time::timeout(
            Duration::from_millis(30),
            engine.synthesize("SLOW sentence interrupted"),
        )
        .await;
        assert!(
            cancelled.is_err(),
            "SLOW synthesis should be interrupted by timeout/cancel"
        );

        // Next turn must cleanly respawn a fresh worker with seq=1 and zero stale bytes.
        let a2 = engine.synthesize("Fresh turn after cancel.").await.unwrap();
        let pid2 = engine.active_worker_pid().await.unwrap();
        assert_ne!(pid1, pid2, "interrupted worker must be killed and replaced");
        assert_eq!(a2.pcm_i16, vec![(pid2 & 0x7fff) as i16, 1]);

        engine.reset_worker().await;
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn persistent_piper_recovers_after_worker_crash() {
        let tmp = std::env::temp_dir().join(format!("orca-piper-crash-{}", uuid::Uuid::new_v4()));
        // Exits right after handling one line, simulating an unexpected worker crash/exit.
        let script = r#"#!/usr/bin/env python3
import os, struct, sys
line = sys.stdin.readline()
if line:
    sys.stdout.buffer.write(struct.pack('<hh', os.getpid() & 0x7fff, len(line.strip())))
    sys.stdout.buffer.flush()
"#;
        let (bin, model) = make_mock_piper(&tmp, script);
        let engine = PiperEngine::with_timeouts(
            bin,
            model,
            PIPER_DEFAULT_SAMPLE_RATE_HZ,
            Duration::from_secs(5),
            Duration::from_millis(25),
        );

        let a1 = engine.synthesize("First").await.unwrap();
        assert_eq!(a1.pcm_i16[1], 5);

        let a2 = engine.synthesize("Second line").await.unwrap();
        assert_eq!(a2.pcm_i16[1], 11);

        engine.reset_worker().await;
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
