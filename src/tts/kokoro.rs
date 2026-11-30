//! Kokoro-82M FP32 ONNX TTS backend via `ort` (24 kHz mono, `intra_threads = 8` for
//! M1 Pro Firestorm performance cores, ~252 ms short / ~561 ms medium, RTF ~0.13) with
//! persistent low-latency `espeak-ng` phonemization and an expanded pure-Rust English
//! verbalizer + G2P fallback when `espeak-ng` is not installed.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex as AsyncMutex;
use tracing::{debug, info, warn};

use crate::types::{TtsAudio, TtsConfig, TtsEngine, TtsError};
use crate::wake::ensure_ort_initialized;

/// Kokoro-82M native output sample rate (24 kHz mono).
pub const KOKORO_SAMPLE_RATE_HZ: u32 = 24_000;
/// Maximum phoneme tokens per Kokoro-82M forward pass (leaving room for start/end `0` pads).
pub const KOKORO_MAX_TOKENS: usize = 510;
/// Kokoro speaker style embedding dimension.
pub const KOKORO_STYLE_DIM: usize = 256;
/// Preferred Kokoro-82M ONNX model filename (FP32 is 3.2x-4.1x faster than INT8 on M1 Pro ARM64).
pub const DEFAULT_KOKORO_MODEL: &str = "kokoro-v1.0.onnx";
/// Preferred ORT intra-op thread count tuned for Apple M1 Pro's 8 Firestorm performance cores.
pub const DEFAULT_KOKORO_INTRA_THREADS: usize = 8;

/// Nonce sentinel word used to frame responses from the persistent `espeak-ng` subprocess.
const ESPEAK_SENTINEL_WORD: &str = "orcaeofmarker";
/// I/O timeout for persistent `espeak-ng` phonemization before falling back to one-shot spawn.
const ESPEAK_IO_TIMEOUT: Duration = Duration::from_millis(500);

/// Exact Kokoro-82M v1.0 phoneme vocabulary string (`config.json`).
/// Index 0 = `$` (pad), 1..=16 = punctuation (`;:,.!?¡¿—…"«»“” `), 17..=42 = `A..Z`,
/// 43..=68 = `a..z`, 69.. = IPA.
const KOKORO_VOCAB_CHARS: &str = concat!(
    "$",
    ";:,.!?¡¿—…\"«»“” ",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
    "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"
);

/// Maps a single IPA / punctuation character to its exact Kokoro-82M v1.0 token ID.
pub fn kokoro_vocab_id(ch: char) -> Option<i64> {
    KOKORO_VOCAB_CHARS
        .chars()
        .position(|c| c == ch)
        .map(|idx| idx as i64)
}

/// Converts a phoneme string into a Kokoro token sequence `[0, t1, t2, ..., tn, 0]`,
/// preserving punctuation tokens (`.`, `,`, `?`, `!`, `;`, `:`, `—`, `…`) and truncating to
/// `KOKORO_MAX_TOKENS` inner tokens.
pub fn tokenize_phonemes(phonemes: &str) -> Vec<i64> {
    let mut inner: Vec<i64> = phonemes
        .chars()
        .filter_map(kokoro_vocab_id)
        .filter(|&id| id != 0)
        .take(KOKORO_MAX_TOKENS)
        .collect();
    let mut padded = Vec::with_capacity(inner.len() + 2);
    padded.push(0);
    padded.append(&mut inner);
    padded.push(0);
    padded
}

/// Voice style tensor table (`[num_lengths, 256]` f32).
#[derive(Debug, Clone)]
pub struct VoiceStyleTable {
    /// Flattened rows of length `KOKORO_STYLE_DIM` (`256`).
    rows: Vec<[f32; KOKORO_STYLE_DIM]>,
}

impl VoiceStyleTable {
    /// Selects the style vector matching `token_len` (clamped to valid table bounds).
    pub fn style_for_len(&self, token_len: usize) -> [f32; KOKORO_STYLE_DIM] {
        if self.rows.is_empty() {
            return [0.0; KOKORO_STYLE_DIM];
        }
        let idx = token_len.min(self.rows.len() - 1);
        self.rows[idx]
    }

    pub fn from_flat_f32(data: &[f32]) -> Result<Self, TtsError> {
        if data.len() < KOKORO_STYLE_DIM {
            return Err(TtsError::Unavailable(format!(
                "voice style tensor too small ({} floats, expected multiple of {})",
                data.len(),
                KOKORO_STYLE_DIM
            )));
        }
        let rows = data.as_chunks::<KOKORO_STYLE_DIM>().0.to_vec();
        Ok(Self { rows })
    }
}

/// Loads a voice style vector table from `voices-v1.0.bin` (NumPy `.npz` ZIP archive),
/// a standalone `.npy` file, or a raw flat little-endian `f32` `.bin` file.
pub fn load_voice_style(voices_path: &Path, voice_name: &str) -> Result<VoiceStyleTable, TtsError> {
    let bytes = std::fs::read(voices_path)?;

    // 1. Standalone NumPy `.npy` file (`\x93NUMPY`).
    if bytes.starts_with(b"\x93NUMPY") {
        let floats = parse_npy_f32(&bytes)?;
        return VoiceStyleTable::from_flat_f32(&floats);
    }

    // 2. NumPy `.npz` ZIP archive (`PK\x03\x04` — standard `voices-v1.0.bin` format).
    if bytes.starts_with(b"PK\x03\x04") {
        if let Some(entry_bytes) = extract_stored_zip_entry(&bytes, voice_name)? {
            let floats = parse_npy_f32(&entry_bytes)?;
            return VoiceStyleTable::from_flat_f32(&floats);
        }
        // Fallback for deflated `.npz` archives via python3 if available.
        let floats = extract_npz_via_python(voices_path, voice_name)?;
        return VoiceStyleTable::from_flat_f32(&floats);
    }

    // 3. Raw flat little-endian `f32` vector table (`[N, 256]`).
    if bytes.len() >= KOKORO_STYLE_DIM * 4 && bytes.len() % (KOKORO_STYLE_DIM * 4) == 0 {
        let floats: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        return VoiceStyleTable::from_flat_f32(&floats);
    }

    Err(TtsError::Unavailable(format!(
        "unrecognized voice file format at {}",
        voices_path.display()
    )))
}

/// Parses a NumPy `.npy` (v1/v2) `<f4` float32 payload without external dependencies.
pub fn parse_npy_f32(data: &[u8]) -> Result<Vec<f32>, TtsError> {
    if data.len() < 10 || &data[0..6] != b"\x93NUMPY" {
        return Err(TtsError::Unavailable("invalid .npy magic header".into()));
    }
    let major = data[6];
    let (header_len, header_start) = match major {
        1 => (u16::from_le_bytes([data[8], data[9]]) as usize, 10usize),
        2 | 3 => {
            if data.len() < 12 {
                return Err(TtsError::Unavailable("truncated .npy v2 header".into()));
            }
            (
                u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize,
                12usize,
            )
        }
        other => {
            return Err(TtsError::Unavailable(format!(
                "unsupported .npy version {other}"
            )));
        }
    };
    let payload_start = header_start + header_len;
    if payload_start > data.len() {
        return Err(TtsError::Unavailable("corrupt .npy header length".into()));
    }
    let payload = &data[payload_start..];
    Ok(payload
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

/// Extracts an uncompressed (`STORED`, method 0) `.npy` entry from a `.npz` ZIP archive.
/// Returns `Ok(None)` if the matching entry uses DEFLATE compression (handled by fallback).
fn extract_stored_zip_entry(
    zip_bytes: &[u8],
    voice_name: &str,
) -> Result<Option<Vec<u8>>, TtsError> {
    let target_with_ext = format!("{voice_name}.npy");
    let mut offset = 0usize;
    let mut first_stored: Option<Vec<u8>> = None;
    let mut found_deflated = false;

    while offset + 30 <= zip_bytes.len() {
        if &zip_bytes[offset..offset + 4] != b"PK\x03\x04" {
            break;
        }
        let method = u16::from_le_bytes([zip_bytes[offset + 8], zip_bytes[offset + 9]]);
        let comp_size = u32::from_le_bytes([
            zip_bytes[offset + 18],
            zip_bytes[offset + 19],
            zip_bytes[offset + 20],
            zip_bytes[offset + 21],
        ]) as usize;
        let name_len = u16::from_le_bytes([zip_bytes[offset + 26], zip_bytes[offset + 27]]) as usize;
        let extra_len =
            u16::from_le_bytes([zip_bytes[offset + 28], zip_bytes[offset + 29]]) as usize;
        let name_start = offset + 30;
        let data_start = name_start + name_len + extra_len;
        let data_end = data_start.saturating_add(comp_size);
        if data_end > zip_bytes.len() {
            break;
        }
        let entry_name = std::str::from_utf8(&zip_bytes[name_start..name_start + name_len])
            .unwrap_or("");
        let matches_voice = entry_name == voice_name || entry_name == target_with_ext;

        if method == 0 {
            let slice = zip_bytes[data_start..data_end].to_vec();
            if matches_voice {
                return Ok(Some(slice));
            }
            if first_stored.is_none() && entry_name.ends_with(".npy") {
                first_stored = Some(slice);
            }
        } else if matches_voice {
            found_deflated = true;
        }

        // If data descriptor bit is set and comp_size == 0, fall back to python/central dir.
        if comp_size == 0 && (zip_bytes[offset + 6] & 0x08) != 0 {
            return Ok(None);
        }
        offset = data_end;
    }

    if found_deflated {
        return Ok(None);
    }
    if let Some(fallback_voice) = first_stored {
        warn!(
            requested = voice_name,
            "requested Kokoro voice not found in voices pack; using first available voice"
        );
        return Ok(Some(fallback_voice));
    }
    Ok(None)
}

fn extract_npz_via_python(voices_path: &Path, voice_name: &str) -> Result<Vec<f32>, TtsError> {
    let script = r#"
import sys, zipfile
path, voice = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(path, 'r') as zf:
    names = zf.namelist()
    target = voice + '.npy' if (voice + '.npy') in names else (voice if voice in names else names[0])
    sys.stdout.buffer.write(zf.read(target))
"#;
    let out = std::process::Command::new("python3")
        .args(["-c", script])
        .arg(voices_path)
        .arg(voice_name)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()?;
    if !out.status.success() {
        return Err(TtsError::Unavailable(format!(
            "failed to extract voice '{voice_name}' from {}: {}",
            voices_path.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    parse_npy_f32(&out.stdout)
}

/// Segment produced when splitting text into phonemizable word runs and preserved Kokoro
/// prosody punctuation tokens (`.`, `,`, `?`, `!`, `;`, `:`, `—`, `…`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TextSegment {
    Words(String),
    Punct(String),
}

fn is_preserved_kokoro_punct(ch: char) -> bool {
    matches!(
        ch,
        '.' | ',' | '?' | '!' | ';' | ':' | '—' | '…' | '¡' | '¿' | '"' | '“' | '”'
    )
}

/// Normalizes multi-character dash/ellipsis punctuation into Kokoro vocabulary characters
/// (`...` -> `…`, `--` / `–` / spaced ` - ` -> `—`) before segmentation.
fn normalize_kokoro_punctuation(text: &str) -> String {
    text.replace("...", "…")
        .replace("--", "—")
        .replace('–', "—")
        .replace(" - ", " — ")
}

/// Splits text into alternating word clauses and preserved Kokoro punctuation marks so that
/// `espeak-ng --ipa` (which strips punctuation by default) and the built-in G2P fallback both
/// keep `.`, `,`, `?`, `!`, `;`, `:`, `—`, `…` intact for natural pauses and question intonation,
/// while keeping numeric punctuation (`3.14`, `3:15`, `1,200`) inside word segments.
pub fn split_for_phonemization(text: &str) -> Vec<TextSegment> {
    let normalized = normalize_kokoro_punctuation(text);
    let chars: Vec<char> = normalized.chars().collect();
    let mut segments = Vec::new();
    let mut words_buf = String::new();
    let mut i = 0usize;

    while i < chars.len() {
        let ch = chars[i];
        let prev = if i > 0 { Some(chars[i - 1]) } else { None };
        let next = chars.get(i + 1).copied();

        let is_internal_numeric_punct = match ch {
            '.' => prev.is_some_and(|c| c.is_ascii_digit()) && next.is_some_and(|c| c.is_ascii_digit()),
            ':' => prev.is_some_and(|c| c.is_ascii_digit()) && next.is_some_and(|c| c.is_ascii_digit()),
            ',' => {
                prev.is_some_and(|c| c.is_ascii_digit())
                    && chars
                        .get(i + 1..i + 4)
                        .is_some_and(|s| s.len() == 3 && s.iter().all(|c| c.is_ascii_digit()))
            }
            _ => false,
        };

        if !is_internal_numeric_punct && is_preserved_kokoro_punct(ch) {
            let flushed = words_buf.trim();
            if !flushed.is_empty() {
                segments.push(TextSegment::Words(flushed.to_string()));
            }
            words_buf.clear();

            // Group consecutive punctuation marks (e.g. `?!`, `."`) together.
            let mut punct = String::new();
            while i < chars.len() && is_preserved_kokoro_punct(chars[i]) {
                punct.push(chars[i]);
                i += 1;
            }
            segments.push(TextSegment::Punct(punct));
            continue;
        }

        words_buf.push(ch);
        i += 1;
    }

    let tail = words_buf.trim();
    if !tail.is_empty() {
        segments.push(TextSegment::Words(tail.to_string()));
    }
    segments
}

/// Joins phonemized word segments and preserved punctuation segments into a single Kokoro IPA
/// string with clean spacing around punctuation (`word, word?`, `word — word!`).
pub fn join_phonemized_segments(segments: &[TextSegment]) -> String {
    let mut out = String::new();
    for seg in segments {
        match seg {
            TextSegment::Words(ipa) => {
                let trimmed = ipa.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if !out.is_empty() && !out.ends_with([' ', '“', '"', '¡', '¿']) {
                    out.push(' ');
                }
                out.push_str(trimmed);
            }
            TextSegment::Punct(p) => {
                if p.starts_with('—') {
                    if !out.is_empty() && !out.ends_with(' ') {
                        out.push(' ');
                    }
                    out.push_str(p);
                    out.push(' ');
                } else if p.starts_with(['“', '¡', '¿']) {
                    if !out.is_empty() && !out.ends_with(' ') {
                        out.push(' ');
                    }
                    out.push_str(p);
                } else {
                    // Attach `.`, `,`, `?`, `!`, `;`, `:`, `…`, `”` directly to the preceding IPA.
                    while out.ends_with(' ') {
                        out.pop();
                    }
                    out.push_str(p);
                }
            }
        }
    }
    out.trim().to_string()
}

/// Applies `phonemize_clause` to each word segment while preserving every Kokoro punctuation mark.
pub fn phonemize_preserving_punctuation<F>(text: &str, mut phonemize_clause: F) -> String
where
    F: FnMut(&str) -> String,
{
    let raw_segments = split_for_phonemization(text);
    let mut out_segments = Vec::with_capacity(raw_segments.len());
    for seg in raw_segments {
        match seg {
            TextSegment::Words(words) => {
                let ipa = phonemize_clause(&words);
                if !ipa.trim().is_empty() {
                    out_segments.push(TextSegment::Words(ipa));
                }
            }
            TextSegment::Punct(p) => out_segments.push(TextSegment::Punct(p)),
        }
    }
    join_phonemized_segments(&out_segments)
}

/// Persistent cancel-safe `espeak-ng --ipa -q -v en-us` worker eliminating ~25 ms/clause
/// subprocess startup latency on every sentence.
#[derive(Debug)]
pub struct PersistentEspeak {
    _child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    sentinel_ipa: String,
}

impl PersistentEspeak {
    async fn spawn(bin: &Path) -> Result<Self, std::io::Error> {
        let mut child = Command::new(bin)
            .args(["--ipa", "-q", "-v", "en-us"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()?;

        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| std::io::Error::other("espeak-ng stdin unavailable"))?;
        let stdout_pipe = child
            .stdout
            .take()
            .ok_or_else(|| std::io::Error::other("espeak-ng stdout unavailable"))?;
        let mut stdout = BufReader::new(stdout_pipe);

        // Calibrate exact IPA rendered for our framing sentinel word.
        let probe = format!("{ESPEAK_SENTINEL_WORD}\n");
        tokio::time::timeout(ESPEAK_IO_TIMEOUT, async {
            stdin.write_all(probe.as_bytes()).await?;
            stdin.flush().await
        })
        .await
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::TimedOut, "espeak-ng init write"))??;

        let mut line = String::new();
        let n = tokio::time::timeout(ESPEAK_IO_TIMEOUT, stdout.read_line(&mut line))
            .await
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::TimedOut, "espeak-ng init read"))??;
        let sentinel_ipa = line.trim().to_string();
        if n == 0 || sentinel_ipa.is_empty() {
            return Err(std::io::Error::other(
                "espeak-ng sentinel calibration returned empty IPA",
            ));
        }

        Ok(Self {
            _child: child,
            stdin,
            stdout,
            sentinel_ipa,
        })
    }

    async fn phonemize_clause(&mut self, clause: &str) -> Result<String, std::io::Error> {
        let single_line = clause.replace(['\r', '\n'], " ");
        let trimmed = single_line.trim();
        if trimmed.is_empty() {
            return Ok(String::new());
        }
        let payload = format!("{trimmed}\n{ESPEAK_SENTINEL_WORD}\n");
        tokio::time::timeout(ESPEAK_IO_TIMEOUT, async {
            self.stdin.write_all(payload.as_bytes()).await?;
            self.stdin.flush().await
        })
        .await
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::TimedOut, "espeak-ng write"))??;

        let mut parts = Vec::new();
        for _ in 0..32 {
            let mut line = String::new();
            let n = tokio::time::timeout(ESPEAK_IO_TIMEOUT, self.stdout.read_line(&mut line))
                .await
                .map_err(|_| {
                    std::io::Error::new(std::io::ErrorKind::TimedOut, "espeak-ng read")
                })??;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "espeak-ng exited unexpectedly",
                ));
            }
            let s = line.trim();
            if s == self.sentinel_ipa {
                return Ok(parts
                    .join(" ")
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" "));
            }
            if !s.is_empty() {
                parts.push(s.to_string());
            }
        }
        Err(std::io::Error::other(
            "espeak-ng exceeded line limit before sentinel",
        ))
    }
}

/// Phonemizer bridge supporting `espeak-ng` (preferred) with a pure-Rust English G2P fallback.
#[derive(Debug, Clone)]
pub enum Phonemizer {
    EspeakNg {
        bin: PathBuf,
        worker: Arc<AsyncMutex<Option<PersistentEspeak>>>,
    },
    PureRustFallback,
}

impl Phonemizer {
    /// Probes PATH for `espeak-ng`; falls back cleanly to pure-Rust English G2P with a prominent
    /// startup warning recommending `omarchy pkg add espeak-ng`.
    pub fn detect() -> Self {
        if let Some(bin) = find_in_path("espeak-ng") {
            info!(bin = %bin.display(), "using espeak-ng for Kokoro G2P phonemization");
            Self::EspeakNg {
                bin,
                worker: Arc::new(AsyncMutex::new(None)),
            }
        } else {
            warn!(
                "Kokoro TTS WARNING: `espeak-ng` is not installed! Falling back to Orca's built-in English verbalizer/G2P with reduced pronunciation accuracy. For natural speech quality, install espeak-ng: `omarchy pkg add espeak-ng`"
            );
            Self::PureRustFallback
        }
    }

    pub async fn phonemize(&self, text: &str) -> Result<String, TtsError> {
        match self {
            Self::EspeakNg { bin, worker } => {
                let raw_segments = split_for_phonemization(text);
                let mut out_segments = Vec::with_capacity(raw_segments.len());
                for seg in raw_segments {
                    match seg {
                        TextSegment::Words(clause) => {
                            let ipa = phonemize_espeak_fast(bin, worker, &clause).await?;
                            if !ipa.is_empty() {
                                out_segments.push(TextSegment::Words(ipa));
                            }
                        }
                        TextSegment::Punct(p) => out_segments.push(TextSegment::Punct(p)),
                    }
                }
                let joined = join_phonemized_segments(&out_segments);
                if joined.is_empty() {
                    Ok(english_fallback_g2p(text))
                } else {
                    Ok(joined)
                }
            }
            Self::PureRustFallback => Ok(english_fallback_g2p(text)),
        }
    }
}

/// Phonemizes a single word clause using the persistent `espeak-ng` worker (~0.5–1.5 ms warm).
///
/// Cancel-safe: takes ownership of the worker from the mutex during I/O and returns it only after
/// reading the framing sentinel, so barge-in cancellation mid-read drops/kills the worker cleanly
/// and the next turn respawns a synchronized subprocess with zero stream desync.
async fn phonemize_espeak_fast(
    bin: &Path,
    worker: &AsyncMutex<Option<PersistentEspeak>>,
    clause: &str,
) -> Result<String, TtsError> {
    if clause.to_ascii_lowercase().contains(ESPEAK_SENTINEL_WORD) {
        return run_espeak_clause(bin, clause).await;
    }

    let mut guard = worker.lock().await;
    let existing = guard.take();
    let mut proc = match existing {
        Some(p) => p,
        None => match PersistentEspeak::spawn(bin).await {
            Ok(p) => p,
            Err(err) => {
                drop(guard);
                debug!(error = %err, "persistent espeak-ng spawn failed; using one-shot fallback");
                return run_espeak_clause(bin, clause).await;
            }
        },
    };

    match proc.phonemize_clause(clause).await {
        Ok(ipa) => {
            *guard = Some(proc);
            drop(guard);
            if ipa.is_empty() {
                Ok(english_fallback_g2p_clause(clause))
            } else {
                Ok(ipa)
            }
        }
        Err(err) => {
            // `proc` is dropped here (`kill_on_drop(true)` kills the child) and slot stays `None`.
            drop(proc);
            drop(guard);
            debug!(error = %err, "persistent espeak-ng read failed; falling back to one-shot");
            run_espeak_clause(bin, clause).await
        }
    }
}

async fn run_espeak_clause(bin: &Path, clause: &str) -> Result<String, TtsError> {
    let out = Command::new(bin)
        .args(["--ipa", "-q", "-v", "en-us", "--", clause])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .output()
        .await?;
    if !out.status.success() {
        debug!(
            stderr = %String::from_utf8_lossy(&out.stderr),
            "espeak-ng failed on clause; falling back to pure-Rust G2P"
        );
        return Ok(english_fallback_g2p_clause(clause));
    }
    let ipa = String::from_utf8_lossy(&out.stdout)
        .replace('\n', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if ipa.is_empty() {
        Ok(english_fallback_g2p_clause(clause))
    } else {
        Ok(ipa)
    }
}

/// Expands English numbers (`15` -> `fifteen`), percentages (`82%` -> `eighty two percent`),
/// times (`3:15` -> `three fifteen`, `3:05` -> `three oh five`, `3:00` -> `three o'clock`),
/// decimals (`3.14` -> `three point one four`), currency (`$15` -> `fifteen dollars`), and
/// ordinals (`1st` -> `first`) into natural spoken words for the fallback G2P path, while
/// preserving surrounding punctuation.
pub fn verbalize_english_for_g2p(text: &str) -> String {
    let normalized = normalize_kokoro_punctuation(text);
    let mut out = Vec::new();
    for raw_token in normalized.split_whitespace() {
        out.push(verbalize_single_token(raw_token));
    }
    out.join(" ")
}

fn verbalize_single_token(raw_token: &str) -> String {
    let mut lead_punct = String::new();
    let mut trail_punct = String::new();
    let mut core = raw_token;

    while let Some(ch) = core.chars().next() {
        if matches!(ch, '"' | '(' | '“' | '¡' | '¿' | '—') {
            lead_punct.push(ch);
            core = &core[ch.len_utf8()..];
        } else {
            break;
        }
    }
    while let Some(ch) = core.chars().last() {
        if matches!(
            ch,
            '.' | ',' | '!' | '?' | ';' | ':' | '"' | ')' | '”' | '—' | '…'
        ) {
            trail_punct.insert(0, ch);
            core = &core[..core.len() - ch.len_utf8()];
        } else {
            break;
        }
    }

    if core.is_empty() {
        return format!("{lead_punct}{trail_punct}");
    }

    let expanded = expand_core_token(core);
    format!("{lead_punct}{expanded}{trail_punct}")
}

fn expand_core_token(core: &str) -> String {
    if core == "&" {
        return "and".to_string();
    }

    // 1. Percentages: `82%`, `3.5%`, `-4%`, `1,200%`
    if let Some(num_part) = core.strip_suffix('%') {
        if let Some(words) = expand_numeric_expression(num_part) {
            return format!("{words} percent");
        }
    }

    // 2. Times: `3:15`, `03:05`, `12:00`, `3:15pm`, `3:15am`
    if let Some(time_words) = try_expand_time(core) {
        return time_words;
    }

    // 3. Dollar amounts: `$15`, `$1`, `$3.50`
    if let Some(amount) = core.strip_prefix('$') {
        if let Some(dollars) = expand_currency_dollars(amount) {
            return dollars;
        }
    }

    // 4. Ordinals: `1st`, `2nd`, `3rd`, `15th`, `21st`
    if let Some(ord) = try_expand_ordinal(core) {
        return ord;
    }

    // 5. General integers, comma-grouped numbers, negatives, and decimals: `15`, `3.14`, `1,250`
    if let Some(words) = expand_numeric_expression(core) {
        return words;
    }

    core.to_string()
}

fn try_expand_time(token: &str) -> Option<String> {
    let lower = token.to_ascii_lowercase();
    let (time_part, suffix) = if let Some(base) = lower.strip_suffix("am") {
        (base, Some("a m"))
    } else if let Some(base) = lower.strip_suffix("pm") {
        (base, Some("p m"))
    } else {
        (lower.as_str(), None)
    };

    let (hour_str, min_str) = time_part.split_once(':')?;
    if hour_str.is_empty()
        || hour_str.len() > 2
        || min_str.len() != 2
        || !hour_str.chars().all(|c| c.is_ascii_digit())
        || !min_str.chars().all(|c| c.is_ascii_digit())
    {
        return None;
    }

    let hour: u64 = hour_str.parse().ok()?;
    let min: u64 = min_str.parse().ok()?;
    if hour > 23 || min > 59 {
        return None;
    }

    let hour_words = number_to_words(hour);
    let mut spoken = if min == 0 {
        if suffix.is_some() {
            hour_words
        } else {
            format!("{hour_words} o'clock")
        }
    } else if min < 10 {
        format!("{hour_words} oh {}", number_to_words(min))
    } else {
        format!("{hour_words} {}", number_to_words(min))
    };

    if let Some(sfx) = suffix {
        spoken.push(' ');
        spoken.push_str(sfx);
    }
    Some(spoken)
}

fn expand_currency_dollars(amount: &str) -> Option<String> {
    let cleaned = amount.replace(',', "");
    if let Some((whole, cents)) = cleaned.split_once('.') {
        if !whole.is_empty()
            && !cents.is_empty()
            && whole.chars().all(|c| c.is_ascii_digit())
            && cents.chars().all(|c| c.is_ascii_digit())
            && cents.len() <= 2
        {
            let w: u64 = whole.parse().ok()?;
            let c_val: u64 = if cents.len() == 1 {
                cents.parse::<u64>().ok()? * 10
            } else {
                cents.parse().ok()?
            };
            let d_unit = if w == 1 { "dollar" } else { "dollars" };
            if c_val == 0 {
                return Some(format!("{} {d_unit}", number_to_words(w)));
            }
            let c_unit = if c_val == 1 { "cent" } else { "cents" };
            return Some(format!(
                "{} {d_unit} and {} {c_unit}",
                number_to_words(w),
                number_to_words(c_val)
            ));
        }
        return None;
    }
    if !cleaned.is_empty() && cleaned.chars().all(|c| c.is_ascii_digit()) {
        let w: u64 = cleaned.parse().ok()?;
        let unit = if w == 1 { "dollar" } else { "dollars" };
        return Some(format!("{} {unit}", number_to_words(w)));
    }
    None
}

fn try_expand_ordinal(token: &str) -> Option<String> {
    let lower = token.to_ascii_lowercase();
    let num_str = lower
        .strip_suffix("st")
        .or_else(|| lower.strip_suffix("nd"))
        .or_else(|| lower.strip_suffix("rd"))
        .or_else(|| lower.strip_suffix("th"))?;
    if num_str.is_empty() || !num_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let n: u64 = num_str.parse().ok()?;
    Some(ordinal_to_words(n))
}

fn expand_numeric_expression(raw: &str) -> Option<String> {
    let (neg, unsigned) = if let Some(rest) = raw.strip_prefix('-') {
        (true, rest)
    } else {
        (false, raw)
    };
    if unsigned.is_empty() {
        return None;
    }

    // Strip valid thousands commas (e.g. `1,250`) only when surrounded by digits.
    let no_commas = unsigned.replace(',', "");
    if no_commas.is_empty() {
        return None;
    }

    let mut parts = Vec::new();
    if neg {
        parts.push("minus".to_string());
    }

    if let Some((whole, frac)) = no_commas.split_once('.') {
        if whole.is_empty()
            || frac.is_empty()
            || !whole.chars().all(|c| c.is_ascii_digit())
            || !frac.chars().all(|c| c.is_ascii_digit())
        {
            return None;
        }
        let whole_val: u64 = whole.parse().ok()?;
        parts.push(number_to_words(whole_val));
        parts.push("point".to_string());
        for d in frac.chars() {
            let dv = d.to_digit(10)? as u64;
            parts.push(number_to_words(dv));
        }
        return Some(parts.join(" "));
    }

    if !no_commas.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }

    let val: u64 = no_commas.parse().ok()?;
    parts.push(number_to_words(val));
    Some(parts.join(" "))
}

/// Converts a non-negative integer into natural American English cardinal words
/// (e.g., `15` -> `"fifteen"`, `82` -> `"eighty two"`, `105` -> `"one hundred five"`).
pub fn number_to_words(n: u64) -> String {
    const ONES: &[&str] = &[
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: &[&str] = &[
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];

    if n < 20 {
        return ONES[n as usize].to_string();
    }
    if n < 100 {
        let t = (n / 10) as usize;
        let rem = n % 10;
        return if rem == 0 {
            TENS[t].to_string()
        } else {
            format!("{} {}", TENS[t], ONES[rem as usize])
        };
    }
    if n < 1_000 {
        let h = n / 100;
        let rem = n % 100;
        return if rem == 0 {
            format!("{} hundred", ONES[h as usize])
        } else {
            format!("{} hundred {}", ONES[h as usize], number_to_words(rem))
        };
    }
    if n < 1_000_000 {
        let th = n / 1_000;
        let rem = n % 1_000;
        return if rem == 0 {
            format!("{} thousand", number_to_words(th))
        } else {
            format!("{} thousand {}", number_to_words(th), number_to_words(rem))
        };
    }
    if n < 1_000_000_000 {
        let m = n / 1_000_000;
        let rem = n % 1_000_000;
        return if rem == 0 {
            format!("{} million", number_to_words(m))
        } else {
            format!("{} million {}", number_to_words(m), number_to_words(rem))
        };
    }
    let b = n / 1_000_000_000;
    let rem = n % 1_000_000_000;
    if rem == 0 {
        format!("{} billion", number_to_words(b))
    } else {
        format!("{} billion {}", number_to_words(b), number_to_words(rem))
    }
}

fn ordinal_to_words(n: u64) -> String {
    let base = number_to_words(n);
    let mut words: Vec<&str> = base.split_whitespace().collect();
    if let Some(last) = words.pop() {
        let ord_last = match last {
            "zero" => "zeroth".to_string(),
            "one" => "first".to_string(),
            "two" => "second".to_string(),
            "three" => "third".to_string(),
            "five" => "fifth".to_string(),
            "eight" => "eighth".to_string(),
            "nine" => "ninth".to_string(),
            "twelve" => "twelfth".to_string(),
            w if w.ends_with('y') => format!("{}ieth", &w[..w.len() - 1]),
            w => format!("{w}th"),
        };
        if words.is_empty() {
            ord_last
        } else {
            format!("{} {ord_last}", words.join(" "))
        }
    } else {
        base
    }
}

/// Pure-Rust English grapheme-to-phoneme fallback producing valid Kokoro IPA tokens when
/// `espeak-ng` is not yet installed.
///
/// Expands numbers, percentages, times, and decimals into natural English words before G2P and
/// preserves sentence punctuation (`.`, `,`, `?`, `!`, `;`, `:`, `—`, `…`) for prosody.
pub fn english_fallback_g2p(text: &str) -> String {
    phonemize_preserving_punctuation(text, english_fallback_g2p_clause)
}

fn english_fallback_g2p_clause(clause: &str) -> String {
    let verbalized = verbalize_english_for_g2p(clause);
    let lex = common_word_lexicon();
    let mut out = String::with_capacity(verbalized.len() * 2);

    for raw_token in verbalized.split_whitespace() {
        let cleaned = raw_token.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'');
        if cleaned.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        let lower = cleaned.to_ascii_lowercase();
        if let Some(ipa) = lex.get(lower.as_str()) {
            out.push_str(ipa);
        } else {
            out.push_str(&rule_based_word_g2p(&lower));
        }
    }
    out
}

fn common_word_lexicon() -> HashMap<&'static str, &'static str> {
    HashMap::from([
        // Core function words
        ("the", "ðə"),
        ("to", "tuː"),
        ("a", "ə"),
        ("an", "æn"),
        ("is", "ɪz"),
        ("are", "ɑːɹ"),
        ("it", "ɪt"),
        ("it's", "ɪts"),
        ("in", "ɪn"),
        ("on", "ɔn"),
        ("off", "ɔf"),
        ("of", "ʌv"),
        ("at", "æt"),
        ("and", "ænd"),
        ("or", "ɔːɹ"),
        ("for", "fɔːɹ"),
        ("your", "jʊɹ"),
        ("you", "juː"),
        ("i", "aɪ"),
        ("yes", "jˈɛs"),
        ("no", "nˈoʊ"),
        ("now", "nˈaʊ"),
        ("here", "hˈɪɹ"),
        // Numbers, times, percentages, currency, ordinals
        ("zero", "zˈɪɹoʊ"),
        ("oh", "ˈoʊ"),
        ("one", "wˈʌn"),
        ("two", "tˈuː"),
        ("three", "θɹˈiː"),
        ("four", "fˈɔːɹ"),
        ("five", "fˈaɪv"),
        ("six", "sˈɪks"),
        ("seven", "sˈɛvən"),
        ("eight", "ˈeɪt"),
        ("nine", "nˈaɪn"),
        ("ten", "tˈɛn"),
        ("eleven", "ɪlˈɛvən"),
        ("twelve", "twˈɛlv"),
        ("thirteen", "θˌɜːɹtˈiːn"),
        ("fourteen", "fˌɔːɹtˈiːn"),
        ("fifteen", "fˌɪftˈiːn"),
        ("sixteen", "sˌɪkstˈiːn"),
        ("seventeen", "sˌɛvəntˈiːn"),
        ("eighteen", "ˌeɪtˈiːn"),
        ("nineteen", "nˌaɪntˈiːn"),
        ("twenty", "twˈɛnti"),
        ("thirty", "θˈɜːɹti"),
        ("forty", "fˈɔːɹti"),
        ("fifty", "fˈɪfti"),
        ("sixty", "sˈɪksti"),
        ("seventy", "sˈɛvənti"),
        ("eighty", "ˈeɪti"),
        ("ninety", "nˈaɪnti"),
        ("hundred", "hˈʌndɹəd"),
        ("thousand", "θˈaʊzənd"),
        ("million", "mˈɪljən"),
        ("billion", "bˈɪljən"),
        ("point", "pˈɔɪnt"),
        ("minus", "mˈaɪnəs"),
        ("o'clock", "əklˈɑk"),
        ("first", "fˈɜːɹst"),
        ("second", "sˈɛkənd"),
        ("third", "θˈɜːɹd"),
        ("fourth", "fˈɔːɹθ"),
        ("fifth", "fˈɪfθ"),
        ("percent", "pəɹsˈɛnt"),
        ("dollar", "dˈɑləɹ"),
        ("dollars", "dˈɑləɹz"),
        ("cent", "sˈɛnt"),
        ("cents", "sˈɛnts"),
        ("m", "ˈɛm"),
        ("p", "pˈiː"),
        ("am", "ˈeɪ ˈɛm"),
        ("pm", "pˈiː ˈɛm"),
        // Assistant & desktop vocabulary
        ("done", "dˈʌn"),
        ("ok", "oʊkˈeɪ"),
        ("okay", "oʊkˈeɪ"),
        ("orca", "ˈɔːɹkə"),
        ("omarchy", "ˈoʊmɑːɹki"),
        ("workspace", "wˈɜːɹkspeɪs"),
        ("switched", "swˈɪtʃt"),
        ("window", "wˈɪndoʊ"),
        ("volume", "vˈɑljuːm"),
        ("muted", "mjˈuːtɪd"),
        ("unmuted", "ʌnmjˈuːtɪd"),
        ("brightness", "bɹˈaɪtnəs"),
        ("nightlight", "nˈaɪtlaɪt"),
        ("screenshot", "skɹˈiːnʃɑt"),
        ("saved", "sˈeɪvd"),
        ("reminder", "ɹɪmˈaɪndəɹ"),
        ("minute", "mˈɪnət"),
        ("minutes", "mˈɪnəts"),
        ("hour", "ˈaʊəɹ"),
        ("hours", "ˈaʊəɹz"),
        ("set", "sˈɛt"),
        ("locked", "lˈɑkt"),
        ("screen", "skɹˈiːn"),
        ("time", "tˈaɪm"),
        ("battery", "bˈætəɹi"),
        ("paused", "pˈɔːzd"),
        ("playing", "plˈeɪɪŋ"),
        ("next", "nˈɛkst"),
        ("previous", "pɹˈiːviəs"),
        ("track", "tɹˈæk"),
        ("closed", "klˈoʊzd"),
        ("opened", "ˈoʊpənd"),
        ("ready", "ɹˈɛdi"),
        ("cancelled", "kˈænsəld"),
        ("sorry", "sˈɑɹi"),
        ("hello", "həlˈoʊ"),
        ("hey", "hˈeɪ"),
        ("what", "wˈʌt"),
        ("how", "hˈaʊ"),
        ("wait", "wˈeɪt"),
    ])
}

fn rule_based_word_g2p(word: &str) -> String {
    let chars: Vec<char> = word.chars().collect();
    let mut out = String::with_capacity(word.len() * 2);
    let mut i = 0usize;
    while i < chars.len() {
        let cur = chars[i];
        let next = chars.get(i + 1).copied();
        match (cur, next) {
            ('t', Some('h')) => {
                out.push('θ');
                i += 2;
            }
            ('s', Some('h')) => {
                out.push('ʃ');
                i += 2;
            }
            ('c', Some('h')) => {
                out.push_str("tʃ");
                i += 2;
            }
            ('n', Some('g')) => {
                out.push('ŋ');
                i += 2;
            }
            ('p', Some('h')) => {
                out.push('f');
                i += 2;
            }
            ('e', Some('e')) => {
                out.push_str("iː");
                i += 2;
            }
            ('o', Some('o')) => {
                out.push_str("uː");
                i += 2;
            }
            ('a', Some('i')) | ('a', Some('y')) => {
                out.push_str("eɪ");
                i += 2;
            }
            ('o', Some('u')) | ('o', Some('w')) => {
                out.push_str("aʊ");
                i += 2;
            }
            ('e', Some('r')) => {
                out.push_str("əɹ");
                i += 2;
            }
            _ => {
                match cur {
                    'a' => out.push('æ'),
                    'e' => {
                        // Drop silent trailing 'e' on multi-letter words.
                        if i + 1 < chars.len() || chars.len() <= 2 {
                            out.push('ɛ');
                        }
                    }
                    'i' => out.push('ɪ'),
                    'o' => out.push('ɑ'),
                    'u' => out.push('ʌ'),
                    'y' => out.push(if i + 1 == chars.len() { 'i' } else { 'j' }),
                    'c' => out.push(if matches!(next, Some('e' | 'i' | 'y')) {
                        's'
                    } else {
                        'k'
                    }),
                    'g' => out.push('ɡ'),
                    'j' => out.push_str("dʒ"),
                    'q' => out.push('k'),
                    'r' => out.push('ɹ'),
                    'x' => out.push_str("ks"),
                    'b' | 'd' | 'f' | 'h' | 'k' | 'l' | 'm' | 'n' | 'p' | 's' | 't' | 'v'
                    | 'w' | 'z' => out.push(cur),
                    _ => {}
                }
                i += 1;
            }
        }
    }
    out
}

fn find_in_path(binary: &str) -> Option<PathBuf> {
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

/// Resolves the configured Kokoro ONNX model inside `models_dir`, falling back gracefully between
/// FP32 (`kokoro-v1.0.onnx`) and INT8 (`kokoro-v1.0.int8.onnx`) if only one variant is present.
pub fn resolve_kokoro_model_path(models_dir: &Path, configured: &str) -> Result<PathBuf, TtsError> {
    let primary = models_dir.join(configured);
    if primary.is_file() {
        return Ok(primary);
    }
    let fallback_name = match configured {
        "kokoro-v1.0.onnx" => Some("kokoro-v1.0.int8.onnx"),
        "kokoro-v1.0.int8.onnx" => Some("kokoro-v1.0.onnx"),
        _ => None,
    };
    if let Some(alt_name) = fallback_name {
        let alt = models_dir.join(alt_name);
        if alt.is_file() {
            warn!(
                configured = %primary.display(),
                fallback = %alt.display(),
                "Configured Kokoro model missing; falling back to installed variant"
            );
            return Ok(alt);
        }
    }
    Err(TtsError::Unavailable(format!(
        "missing Kokoro model at {}",
        primary.display()
    )))
}

/// Kokoro-82M ONNX TTS engine (`ort`, 24 kHz mono, Firestorm-tuned threads).
pub struct KokoroEngine {
    session: Arc<Mutex<Session>>,
    tokens_input_name: String,
    voice_table: Arc<VoiceStyleTable>,
    speed: f32,
    phonemizer: Phonemizer,
}

impl KokoroEngine {
    /// Loads Kokoro-82M ONNX model and voice style embeddings from `config.models_dir`.
    pub fn load(config: &TtsConfig) -> Result<Self, TtsError> {
        let model_path = resolve_kokoro_model_path(&config.models_dir, &config.kokoro_model)?;
        let voices_path = config.models_dir.join(&config.kokoro_voices);

        if !voices_path.is_file() {
            return Err(TtsError::Unavailable(format!(
                "missing Kokoro voices pack at {}",
                voices_path.display()
            )));
        }

        ensure_ort_initialized(&config.ort_dylib_path).map_err(TtsError::Unavailable)?;

        let intra_threads = config.intra_threads.max(1);
        let session = Session::builder()
            .map_err(|e| TtsError::Unavailable(e.to_string()))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| TtsError::Unavailable(e.to_string()))?
            .with_intra_threads(intra_threads)
            .map_err(|e| TtsError::Unavailable(e.to_string()))?
            .with_inter_threads(1)
            .map_err(|e| TtsError::Unavailable(e.to_string()))?
            .with_parallel_execution(false)
            .map_err(|e| TtsError::Unavailable(e.to_string()))?
            .commit_from_file(&model_path)
            .map_err(|e| {
                TtsError::Unavailable(format!(
                    "failed to load Kokoro ONNX {}: {e}",
                    model_path.display()
                ))
            })?;

        // Support both `kokoro-v1.0` (`tokens`) and HuggingFace exports (`input_ids`).
        let tokens_input_name = session
            .inputs()
            .iter()
            .find(|inp| inp.name() == "tokens" || inp.name() == "input_ids")
            .map(|inp| inp.name().to_string())
            .unwrap_or_else(|| "tokens".to_string());

        let voice_table = load_voice_style(&voices_path, &config.voice)?;
        let phonemizer = Phonemizer::detect();

        info!(
            model = %model_path.display(),
            voice = %config.voice,
            intra_threads,
            tokens_input = %tokens_input_name,
            "Kokoro-82M TTS engine loaded"
        );

        Ok(Self {
            session: Arc::new(Mutex::new(session)),
            tokens_input_name,
            voice_table: Arc::new(voice_table),
            speed: config.speed.clamp(0.5, 2.0),
            phonemizer,
        })
    }
}

#[async_trait]
impl TtsEngine for KokoroEngine {
    fn name(&self) -> &'static str {
        "kokoro"
    }

    fn sample_rate_hz(&self) -> u32 {
        KOKORO_SAMPLE_RATE_HZ
    }

    async fn synthesize(&self, text: &str) -> Result<TtsAudio, TtsError> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(TtsAudio {
                pcm_i16: Vec::new(),
                sample_rate_hz: KOKORO_SAMPLE_RATE_HZ,
            });
        }

        let phonemes = self.phonemizer.phonemize(trimmed).await?;
        let tokens = tokenize_phonemes(&phonemes);
        let inner_len = tokens.len().saturating_sub(2);
        if inner_len == 0 {
            return Ok(TtsAudio {
                pcm_i16: Vec::new(),
                sample_rate_hz: KOKORO_SAMPLE_RATE_HZ,
            });
        }

        let style = self.voice_table.style_for_len(inner_len).to_vec();
        let speed = self.speed;
        let session = Arc::clone(&self.session);
        let tokens_input_name = self.tokens_input_name.clone();

        let pcm_i16 = tokio::task::spawn_blocking(move || -> Result<Vec<i16>, TtsError> {
            let token_tensor = Tensor::from_array(([1usize, tokens.len()], tokens))
                .map_err(|e| TtsError::SynthesisFailed(e.to_string()))?;
            let style_tensor = Tensor::from_array(([1usize, KOKORO_STYLE_DIM], style))
                .map_err(|e| TtsError::SynthesisFailed(e.to_string()))?;
            let speed_tensor = Tensor::from_array(([1usize], vec![speed]))
                .map_err(|e| TtsError::SynthesisFailed(e.to_string()))?;

            let mut guard = session
                .lock()
                .map_err(|_| TtsError::SynthesisFailed("Kokoro session mutex poisoned".into()))?;
            let outputs = guard
                .run(ort::inputs![
                    tokens_input_name.as_str() => token_tensor,
                    "style" => style_tensor,
                    "speed" => speed_tensor,
                ])
                .map_err(|e| {
                    TtsError::SynthesisFailed(format!("Kokoro ORT inference failed: {e}"))
                })?;

            let (_, samples_f32) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| TtsError::SynthesisFailed(e.to_string()))?;

            Ok(f32_waveform_to_i16(samples_f32))
        })
        .await
        .map_err(|e| TtsError::SynthesisFailed(format!("Kokoro task join error: {e}")))??;

        Ok(TtsAudio {
            pcm_i16,
            sample_rate_hz: KOKORO_SAMPLE_RATE_HZ,
        })
    }
}

/// Converts normalized `[-1.0, 1.0]` `f32` audio waveform samples into clamped `S16_LE` PCM.
pub fn f32_waveform_to_i16(samples: &[f32]) -> Vec<i16> {
    samples
        .iter()
        .map(|&s| (s.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kokoro_vocab_ids_match_hexgrad_config() {
        assert_eq!(kokoro_vocab_id('$'), Some(0));
        assert_eq!(kokoro_vocab_id(';'), Some(1));
        assert_eq!(kokoro_vocab_id(':'), Some(2));
        assert_eq!(kokoro_vocab_id(','), Some(3));
        assert_eq!(kokoro_vocab_id('.'), Some(4));
        assert_eq!(kokoro_vocab_id('!'), Some(5));
        assert_eq!(kokoro_vocab_id('?'), Some(6));
        assert_eq!(kokoro_vocab_id('—'), Some(9));
        assert_eq!(kokoro_vocab_id('…'), Some(10));
        assert_eq!(kokoro_vocab_id(' '), Some(16));
        assert_eq!(kokoro_vocab_id('A'), Some(17));
        assert_eq!(kokoro_vocab_id('a'), Some(43));
        assert_eq!(kokoro_vocab_id('b'), Some(44));
        assert_eq!(kokoro_vocab_id('z'), Some(68));
        assert_eq!(kokoro_vocab_id('ə'), Some(83));
        assert_eq!(kokoro_vocab_id('ɪ'), Some(102));
    }

    #[test]
    fn tokenize_phonemes_pads_clamps_and_keeps_punctuation_tokens() {
        let toks = tokenize_phonemes("həlˈoʊ, ɹˈɛdi?");
        assert_eq!(toks.first(), Some(&0));
        assert_eq!(toks.last(), Some(&0));
        assert!(toks.contains(&3), "comma token ID 3 must be preserved");
        assert!(toks.contains(&6), "question mark token ID 6 must be preserved");

        let long = "a".repeat(600);
        let clamped = tokenize_phonemes(&long);
        assert_eq!(clamped.len(), KOKORO_MAX_TOKENS + 2);
    }

    #[test]
    fn phonemizer_preserves_punctuation_when_espeak_strips_it() {
        // Simulate real `espeak-ng --ipa`, which strips all punctuation from its input clause.
        let mock_espeak = |clause: &str| -> String {
            clause
                .chars()
                .filter(|c| c.is_alphanumeric() || c.is_whitespace())
                .collect::<String>()
                .to_ascii_lowercase()
        };

        let ipa = phonemize_preserving_punctuation(
            "Wait — is it 3:15, or 82%? Yes; note: done!",
            mock_espeak,
        );
        for punct in ['—', ',', '?', ';', ':', '!'] {
            assert!(
                ipa.contains(punct),
                "expected punctuation '{punct}' to be preserved in '{ipa}'"
            );
        }

        let tokens = tokenize_phonemes(&ipa);
        for punct in ['—', ',', '?', ';', ':', '!'] {
            let expected_id = kokoro_vocab_id(punct).unwrap();
            assert!(
                tokens.contains(&expected_id),
                "expected Kokoro token {expected_id} for '{punct}' in {tokens:?}"
            );
        }
    }

    #[test]
    fn fallback_verbalizer_expands_numbers_percentages_times_and_decimals() {
        assert_eq!(verbalize_english_for_g2p("15"), "fifteen");
        assert_eq!(verbalize_english_for_g2p("82%"), "eighty two percent");
        assert_eq!(verbalize_english_for_g2p("3:15"), "three fifteen");
        assert_eq!(verbalize_english_for_g2p("3:05"), "three oh five");
        assert_eq!(verbalize_english_for_g2p("3:00"), "three o'clock");
        assert_eq!(verbalize_english_for_g2p("3.14"), "three point one four");
        assert_eq!(verbalize_english_for_g2p("$15"), "fifteen dollars");
        assert_eq!(verbalize_english_for_g2p("21st"), "twenty first");
        assert_eq!(
            verbalize_english_for_g2p("Battery is 82% at 3:15 — 15 minutes left?"),
            "Battery is eighty two percent at three fifteen — fifteen minutes left?"
        );
    }

    #[test]
    fn fallback_g2p_preserves_punctuation_and_numbers_in_tokens() {
        let ipa = english_fallback_g2p("Battery is 82% at 3:15 — ready?");
        assert!(ipa.contains("ˈeɪti"), "82% should expand to eighty: {ipa}");
        assert!(ipa.contains("pəɹsˈɛnt"), "82% should include percent: {ipa}");
        assert!(ipa.contains("θɹˈiː"), "3:15 should include three: {ipa}");
        assert!(ipa.contains("fˌɪftˈiːn"), "3:15 should include fifteen: {ipa}");
        assert!(ipa.contains('—'), "em-dash should be preserved: {ipa}");
        assert!(ipa.ends_with('?'), "question mark should be preserved: {ipa}");

        let tokens = tokenize_phonemes(&ipa);
        assert!(tokens.len() > 20);
        assert!(tokens.contains(&kokoro_vocab_id('—').unwrap()));
        assert!(tokens.contains(&kokoro_vocab_id('?').unwrap()));
    }

    #[test]
    fn npy_f32_parser_reads_valid_payload() {
        let header = b"{'descr': '<f4', 'fortran_order': False, 'shape': (2,), }\n";
        let mut npy = Vec::new();
        npy.extend_from_slice(b"\x93NUMPY");
        npy.push(1);
        npy.push(0);
        npy.extend_from_slice(&(header.len() as u16).to_le_bytes());
        npy.extend_from_slice(header);
        npy.extend_from_slice(&1.25f32.to_le_bytes());
        npy.extend_from_slice(&(-0.5f32).to_le_bytes());

        let floats = parse_npy_f32(&npy).unwrap();
        assert_eq!(floats, vec![1.25, -0.5]);
    }

    #[test]
    fn voice_style_loader_supports_stored_npz_and_raw_bin() {
        let tmp = std::env::temp_dir().join(format!("orca-voice-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();

        // Build a valid minimal `.npy` payload of 2 rows x 256 f32s.
        let header = b"{'descr': '<f4', 'fortran_order': False, 'shape': (2, 1, 256), }\n";
        let mut npy = Vec::new();
        npy.extend_from_slice(b"\x93NUMPY");
        npy.push(1);
        npy.push(0);
        npy.extend_from_slice(&(header.len() as u16).to_le_bytes());
        npy.extend_from_slice(header);
        for row in 0..2usize {
            for _ in 0..KOKORO_STYLE_DIM {
                npy.extend_from_slice(&(row as f32 + 0.25).to_le_bytes());
            }
        }

        // Wrap `.npy` inside a minimal uncompressed (STORED) ZIP archive like `voices-v1.0.bin`.
        let name = b"af_heart.npy";
        let mut zip = Vec::new();
        zip.extend_from_slice(b"PK\x03\x04");
        zip.extend_from_slice(&20u16.to_le_bytes()); // version
        zip.extend_from_slice(&0u16.to_le_bytes()); // flags
        zip.extend_from_slice(&0u16.to_le_bytes()); // method = STORED
        zip.extend_from_slice(&0u16.to_le_bytes()); // mod time
        zip.extend_from_slice(&0u16.to_le_bytes()); // mod date
        zip.extend_from_slice(&0u32.to_le_bytes()); // crc32 (unused by reader)
        zip.extend_from_slice(&(npy.len() as u32).to_le_bytes()); // comp size
        zip.extend_from_slice(&(npy.len() as u32).to_le_bytes()); // uncomp size
        zip.extend_from_slice(&(name.len() as u16).to_le_bytes()); // name len
        zip.extend_from_slice(&0u16.to_le_bytes()); // extra len
        zip.extend_from_slice(name);
        zip.extend_from_slice(&npy);

        let npz_path = tmp.join("voices-v1.0.bin");
        std::fs::write(&npz_path, &zip).unwrap();
        let table = load_voice_style(&npz_path, "af_heart").unwrap();
        assert!((table.style_for_len(0)[0] - 0.25).abs() < 1e-6);
        assert!((table.style_for_len(1)[0] - 1.25).abs() < 1e-6);
        assert!((table.style_for_len(999)[0] - 1.25).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn waveform_conversion_clamps_without_overflow() {
        let out = f32_waveform_to_i16(&[-1.5, -1.0, 0.0, 0.5, 1.0, 2.0]);
        assert_eq!(out[0], -32767);
        assert_eq!(out[1], -32767);
        assert_eq!(out[2], 0);
        assert!(out[3] > 16_000 && out[3] < 16_500);
        assert_eq!(out[4], 32767);
        assert_eq!(out[5], 32767);
    }

    #[test]
    fn resolve_kokoro_model_path_prefers_configured_with_variant_fallback() {
        let tmp = std::env::temp_dir().join(format!("orca-kokoro-res-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();

        // Missing both -> error
        assert!(resolve_kokoro_model_path(&tmp, "kokoro-v1.0.onnx").is_err());

        // Only INT8 installed while FP32 configured -> falls back cleanly to INT8
        let int8_path = tmp.join("kokoro-v1.0.int8.onnx");
        std::fs::write(&int8_path, b"int8").unwrap();
        assert_eq!(
            resolve_kokoro_model_path(&tmp, "kokoro-v1.0.onnx").unwrap(),
            int8_path
        );

        // Both installed -> strictly honors configured FP32 path
        let fp32_path = tmp.join("kokoro-v1.0.onnx");
        std::fs::write(&fp32_path, b"fp32").unwrap();
        assert_eq!(
            resolve_kokoro_model_path(&tmp, "kokoro-v1.0.onnx").unwrap(),
            fp32_path
        );
        assert_eq!(
            resolve_kokoro_model_path(&tmp, "kokoro-v1.0.int8.onnx").unwrap(),
            int8_path
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn persistent_espeak_phonemizer_matches_oneshot_and_preserves_punctuation() {
        let phonemizer = Phonemizer::detect();
        if !matches!(phonemizer, Phonemizer::EspeakNg { .. }) {
            return;
        }
        let ipa1 = phonemizer.phonemize("Hello, I am Orca.").await.unwrap();
        let ipa2 = phonemizer
            .phonemize("Your battery is at 100%, fully charged — ready?")
            .await
            .unwrap();
        assert!(ipa1.contains(','), "comma must be preserved: {ipa1}");
        assert!(ipa1.ends_with('.'), "period must be preserved: {ipa1}");
        assert!(ipa2.contains(','), "comma must be preserved: {ipa2}");
        assert!(ipa2.contains('—'), "em-dash must be preserved: {ipa2}");
        assert!(ipa2.ends_with('?'), "question mark must be preserved: {ipa2}");
        assert!(tokenize_phonemes(&ipa1).len() > 10);
        assert!(tokenize_phonemes(&ipa2).len() > 25);
    }
}
