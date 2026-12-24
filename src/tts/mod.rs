//! Local neural TTS abstraction, sentence-boundary stream chunker, instant barge-in
//! streaming playback pipeline, and engine factory (`Kokoro-82M` -> `Piper` -> `eSpeak NG` -> `Noop`).

mod espeak;
pub mod kokoro;
pub mod piper;
mod preview;
pub use preview::SpeechPreview;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use crate::audio::{AudioError, AudioManager, StreamingPlayer};
use crate::types::TtsConfig;
pub use crate::types::{TtsAudio, TtsEngine, TtsError};
pub use crate::wake::ModelDownloadSpec;

pub use kokoro::KokoroEngine;
pub use piper::{NoopTtsEngine, PiperEngine};

/// Estimated PipeWire + DSP output latency (ms) subtracted from wall-clock playback elapsed
/// time when determining which queued sentences actually reached the speakers before barge-in.
pub const TTS_OUTPUT_LATENCY_MS: u64 = 120;

/// Returns ONLY the queued sentences whose audio actually finished playing at the speakers
/// before interruption, accounting for `output_latency_ms` (PipeWire + convolver delay).
///
/// Each tuple in `queued` is `(clean_sentence, end_offset_ms)`, where `end_offset_ms` is the
/// cumulative audio end timestamp in milliseconds from the first PCM chunk written to the sink.
pub fn compute_heard_sentences(
    queued: &[(String, u64)],
    elapsed_ms: u64,
    output_latency_ms: u64,
) -> Vec<String> {
    let audible_cutoff_ms = elapsed_ms.saturating_sub(output_latency_ms);
    queued
        .iter()
        .filter(|(_, end_offset_ms)| *end_offset_ms <= audible_cutoff_ms)
        .map(|(text, _)| text.clone())
        .collect()
}

struct QueuedSentence {
    text: String,
    end_offset_ms: u64,
}

/// Telemetry returned after speaking a stream or full reply.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpeakOutcome {
    /// Time to the first successful playback write, measured at its start.
    /// This excludes the unknown delay through the physical output device.
    pub latency_ttfa_ms: Option<i64>,
    /// Number of sentences synthesized and played.
    pub sentences_spoken: usize,
    /// Cleaned sentences whose audio was actually played (never includes prefetched
    /// or unsent sentences cut off by barge-in).
    pub spoken_sentences: Vec<String>,
    /// True if playback was cut short by barge-in cancellation.
    pub interrupted: bool,
}

/// Internal cancellable PCM playback sink abstraction allowing `speak_stream`'s exact
/// producer/consumer/barge-in concurrency machinery to be tested deterministically without PipeWire.
#[async_trait]
trait PlaybackSink: Send {
    async fn write_pcm(&mut self, pcm_i16: &[i16]) -> Result<bool, AudioError>;
    async fn finish(self: Box<Self>) -> Result<bool, AudioError>;
    async fn kill_now(&mut self);
}

#[async_trait]
impl PlaybackSink for StreamingPlayer {
    async fn write_pcm(&mut self, pcm_i16: &[i16]) -> Result<bool, AudioError> {
        StreamingPlayer::write_pcm(self, pcm_i16).await
    }

    async fn finish(self: Box<Self>) -> Result<bool, AudioError> {
        StreamingPlayer::finish(*self).await
    }

    async fn kill_now(&mut self) {
        StreamingPlayer::kill_now(self).await
    }
}

/// Returns download specifications for Kokoro-82M (primary) and Piper (fallback) TTS models.
pub fn tts_model_specs() -> Vec<ModelDownloadSpec> {
    vec![
        ModelDownloadSpec {
            filename: "kokoro-v1.0.onnx",
            bytes: 325_532_387,
            sha256: "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
            url: "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
            description: "Kokoro-82M FP32 ONNX model (~310 MB, ~250ms short / ~560ms med on M1 Pro ARM64)",
        },
        ModelDownloadSpec {
            filename: "voices-v1.0.bin",
            bytes: 28_214_398,
            sha256: "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
            url: "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
            description: "Kokoro v1.0 voice embeddings pack (~28 MB)",
        },
        ModelDownloadSpec {
            filename: "en_US-lessac-medium.onnx",
            bytes: 63_201_294,
            sha256: "5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f",
            url: "https://huggingface.co/rhasspy/piper-voices/resolve/97f2183611472245675bc257b5849a85ad0e853e/en/en_US/lessac/medium/en_US-lessac-medium.onnx",
            description: "Piper US English Lessac medium ONNX fallback (~63 MB, ~30-50ms TTFA)",
        },
        ModelDownloadSpec {
            filename: "en_US-lessac-medium.onnx.json",
            bytes: 4_885,
            sha256: "efe19c417bed055f2d69908248c6ba650fa135bc868b0e6abb3da181dab690a0",
            url: "https://huggingface.co/rhasspy/piper-voices/resolve/97f2183611472245675bc257b5849a85ad0e853e/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
            description: "Piper US English Lessac config JSON",
        },
    ]
}

/// Downloads missing TTS models (`kokoro` + `piper` or filtered subset) into `models_dir`
/// on explicit user command.
pub async fn download_models(
    models_dir: &Path,
    only_engine: Option<&str>,
) -> Result<Vec<PathBuf>, TtsError> {
    let specs: Vec<ModelDownloadSpec> = tts_model_specs()
        .into_iter()
        .filter(|s| match only_engine {
            Some("kokoro") => s.filename.starts_with("kokoro") || s.filename.starts_with("voices"),
            Some("piper") => s.filename.contains("lessac"),
            _ => true,
        })
        .collect();

    Ok(crate::ort_runtime::download::install(models_dir, &specs).await?)
}

/// Spawns a non-blocking background warmup (`"Ready."`) so ORT thread pools, memory arenas,
/// and the persistent `espeak-ng` worker are hot before the user's first voice turn without
/// delaying `orcad` IPC startup.
///
/// Returns `None` for the `noop` engine or when called outside an active Tokio runtime.
pub fn spawn_warmup(engine: Arc<dyn TtsEngine>) -> Option<tokio::task::JoinHandle<()>> {
    if engine.name() == "noop" {
        return None;
    }
    let handle = tokio::runtime::Handle::try_current().ok()?;
    Some(handle.spawn(async move {
        let started = Instant::now();
        match engine.synthesize("Ready.").await {
            Ok(audio) => {
                info!(
                    engine = engine.name(),
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    samples = audio.pcm_i16.len(),
                    "TTS background warmup complete"
                );
            }
            Err(err) => {
                warn!(
                    engine = engine.name(),
                    error = %err,
                    "TTS background warmup failed"
                );
            }
        }
    }))
}

/// Instantiates the configured TTS engine with automatic graceful degradation:
/// `kokoro` -> `piper` -> `espeak-ng` -> `noop` (never crashes `orcad` when models aren't downloaded yet).
///
/// In non-test builds running under Tokio, automatically triggers [`spawn_warmup`] in the
/// background when Kokoro loads with `idle_unload_secs == 0` (always-resident mode) so the first
/// spoken turn skips cold-start ORT/espeak overhead. When `idle_unload_secs > 0` (default `300`),
/// Kokoro starts lazy (`~8.4 MiB`) and pre-warms asynchronously on the first voice turn.
pub fn create_tts_engine(config: &TtsConfig) -> (Arc<dyn TtsEngine>, Option<String>) {
    let preferred = config.engine.trim().to_ascii_lowercase();
    match preferred.as_str() {
        "noop" | "none" | "disabled" => (Arc::new(NoopTtsEngine::new()), None),
        "espeak-ng" => basic_voice(None),
        "piper" => match PiperEngine::load(config) {
            Ok(engine) => (Arc::new(engine), None),
            Err(err) => basic_voice(Some(format!("Piper unavailable: {err}"))),
        },
        _ => match KokoroEngine::load(config) {
            Ok(engine) => {
                let engine: Arc<dyn TtsEngine> = Arc::new(engine);
                #[cfg(not(test))]
                if config.idle_unload_secs == 0 {
                    let _ = spawn_warmup(Arc::clone(&engine));
                }
                (engine, None)
            }
            Err(kokoro_err) => {
                debug!(error = %kokoro_err, "Kokoro TTS unavailable; trying Piper fallback");
                match PiperEngine::load(config) {
                    Ok(engine) => {
                        let note =
                            format!("Using Piper fallback (Kokoro unavailable: {kokoro_err})");
                        info!("{note}");
                        (Arc::new(engine), Some(note))
                    }
                    Err(piper_err) => basic_voice(Some(format!(
                        "Kokoro unavailable: {kokoro_err}. Piper unavailable: {piper_err}"
                    ))),
                }
            }
        },
    }
}

fn basic_voice(reason: Option<String>) -> (Arc<dyn TtsEngine>, Option<String>) {
    if let Some(engine) = espeak::Espeak::find() {
        let note = reason.map(|r| format!("Using basic eSpeak NG voice. {r}"));
        if let Some(message) = &note {
            info!("{message}");
        }
        (Arc::new(engine), note)
    } else {
        let reason = reason.unwrap_or_default();
        let note = format!(
            "Speech output unavailable. Install espeak-ng or download voice models. {reason}"
        );
        warn!("{note}");
        (Arc::new(NoopTtsEngine::new()), Some(note))
    }
}

/// Incremental sentence/clause splitter for streaming LLM tokens and non-streamed text into
/// immediate TTS calls.
///
/// For the **first emitted chunk**, also splits on the first clause boundary (`,`, `;`, `:`, `—`,
/// `–`, or spaced ` - `) once `>= 20` characters have accumulated (without splitting inside
/// numbers like `3,000`, decimals like `3.14`, times like `8:49`, or URLs like `https://...`)
/// so Kokoro begins speaking within a short first clip; subsequent chunks use normal sentence
/// boundaries (`.`, `?`, `!`, `:`, `;`, and newlines).
#[derive(Debug, Clone)]
pub struct SentenceChunker {
    buf: String,
    min_clause_chars: usize,
    min_first_clause_chars: usize,
    first_chunk_emitted: bool,
}

impl Default for SentenceChunker {
    fn default() -> Self {
        Self::new()
    }
}

impl SentenceChunker {
    pub fn new() -> Self {
        Self {
            buf: String::new(),
            min_clause_chars: 18,
            min_first_clause_chars: 20,
            first_chunk_emitted: false,
        }
    }

    /// Feeds the next streamed text delta and returns zero or more complete spoken chunks.
    pub fn push(&mut self, delta: &str) -> Vec<String> {
        self.buf.push_str(delta);
        self.drain_ready()
    }

    /// Flushes any remaining buffered text at the end of a stream.
    pub fn flush(&mut self) -> Option<String> {
        let cleaned = sanitize_for_speech(&self.buf);
        self.buf.clear();
        if cleaned.is_empty() {
            None
        } else {
            self.first_chunk_emitted = true;
            Some(cleaned)
        }
    }

    fn drain_ready(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        while let Some(split_byte_idx) = self.find_boundary() {
            let head = self.buf[..split_byte_idx].to_string();
            self.buf.drain(..split_byte_idx);
            let cleaned = sanitize_for_speech(&head);
            if !cleaned.is_empty() {
                self.first_chunk_emitted = true;
                out.push(cleaned);
            }
        }
        out
    }

    fn find_boundary(&self) -> Option<usize> {
        let bytes = self.buf.as_bytes();
        let chars: Vec<(usize, char)> = self.buf.char_indices().collect();

        for idx in 0..chars.len() {
            let (byte_pos, ch) = chars[idx];
            let next_byte = byte_pos + ch.len_utf8();

            if ch == '\n' {
                let before = self.buf[..byte_pos].trim();
                if !before.is_empty() {
                    return Some(next_byte);
                }
                continue;
            }

            let is_strong = matches!(ch, '.' | '?' | '!');
            let is_colon_semi = matches!(ch, ':' | ';');
            let is_first_comma = !self.first_chunk_emitted && ch == ',';
            let is_first_dash = !self.first_chunk_emitted && matches!(ch, '—' | '–');
            let is_first_spaced_hyphen = !self.first_chunk_emitted
                && ch == '-'
                && idx > 0
                && chars[idx - 1].1.is_whitespace()
                && idx + 1 < chars.len()
                && chars[idx + 1].1.is_whitespace();

            if !is_strong
                && !is_colon_semi
                && !is_first_comma
                && !is_first_dash
                && !is_first_spaced_hyphen
            {
                continue;
            }

            // Em-dash / en-dash may appear spaced ("ready — go") or unspaced ("ready—go").
            if is_first_dash {
                let mut end_idx = idx + 1;
                while end_idx < chars.len() && matches!(chars[end_idx].1, '"' | '\'' | ')' | '”')
                {
                    end_idx += 1;
                }
                if end_idx >= chars.len() {
                    continue;
                }
                let candidate_len = self.buf[..chars[end_idx].0].trim().chars().count();
                if candidate_len < self.min_first_clause_chars {
                    continue;
                }
                let split_at = if chars[end_idx].1.is_whitespace() {
                    chars[end_idx].0 + chars[end_idx].1.len_utf8()
                } else {
                    chars[end_idx].0
                };
                return Some(split_at);
            }

            if is_first_spaced_hyphen {
                let candidate_len = self.buf[..byte_pos].trim().chars().count();
                if candidate_len >= self.min_first_clause_chars {
                    return Some(chars[idx + 1].0 + chars[idx + 1].1.len_utf8());
                }
                continue;
            }

            // Require trailing whitespace (or closing quote + whitespace) so streaming tokens
            // like "3.14", "3,000", "8:49", or "https://example.com" don't split mid-token.
            let mut end_idx = idx + 1;
            while end_idx < chars.len() && matches!(chars[end_idx].1, '"' | '\'' | ')' | '”') {
                end_idx += 1;
            }
            if end_idx >= chars.len() || !chars[end_idx].1.is_whitespace() {
                continue;
            }

            if ch == '.' && self.is_non_terminal_period(byte_pos, bytes) {
                continue;
            }

            if ch == ',' {
                // Never split inside comma-grouped numbers like "3,000".
                let prev_digit = byte_pos > 0 && bytes[byte_pos - 1].is_ascii_digit();
                let next_digit = next_byte < bytes.len() && bytes[next_byte].is_ascii_digit();
                if prev_digit && next_digit {
                    continue;
                }
            }

            if ch == ':' {
                // Skip URLs ("https://") and times ("8:49", "12:30").
                let after_colon = &self.buf[next_byte..];
                if after_colon.starts_with("//") {
                    continue;
                }
                let prev_digit = byte_pos > 0 && bytes[byte_pos - 1].is_ascii_digit();
                let next_digit = next_byte < bytes.len() && bytes[next_byte].is_ascii_digit();
                if prev_digit && next_digit {
                    continue;
                }
            }

            let candidate_len = self.buf[..chars[end_idx].0].trim().chars().count();
            if is_first_comma {
                if candidate_len < self.min_first_clause_chars {
                    continue;
                }
            } else if is_colon_semi {
                let min_len = if !self.first_chunk_emitted {
                    self.min_first_clause_chars
                } else {
                    self.min_clause_chars
                };
                if candidate_len < min_len {
                    continue;
                }
            }
            if candidate_len > 0 {
                return Some(chars[end_idx].0 + chars[end_idx].1.len_utf8());
            }
        }
        None
    }

    fn is_non_terminal_period(&self, period_byte: usize, bytes: &[u8]) -> bool {
        // Decimal number (e.g. 3.14)
        let prev_is_digit = period_byte > 0 && bytes[period_byte - 1].is_ascii_digit();
        let next_is_digit =
            period_byte + 1 < bytes.len() && bytes[period_byte + 1].is_ascii_digit();
        if prev_is_digit && next_is_digit {
            return true;
        }
        // Ellipsis ("...") — wait for final dot.
        if period_byte + 1 < bytes.len() && bytes[period_byte + 1] == b'.' {
            return true;
        }

        // Common English abbreviations.
        let prefix = &self.buf[..period_byte];
        let token = prefix
            .rsplit(|c: char| c.is_whitespace() || c == '(' || c == '"')
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        matches!(
            token.as_str(),
            "mr" | "mrs"
                | "ms"
                | "dr"
                | "prof"
                | "sr"
                | "jr"
                | "st"
                | "vs"
                | "etc"
                | "e.g"
                | "i.e"
                | "u.s"
                | "a.m"
                | "p.m"
                | "v0"
                | "v1"
        )
    }
}

/// Splits a complete response string into speech-friendly sentences.
pub fn split_sentences(text: &str) -> Vec<String> {
    let mut chunker = SentenceChunker::new();
    let mut parts = chunker.push(text);
    if let Some(tail) = chunker.flush() {
        parts.push(tail);
    }
    parts
}

/// Strips light markdown formatting (`**`, `` ` ``, leading bullet markers) for natural speech.
pub fn sanitize_for_speech(text: &str) -> String {
    let mut cleaned = text.replace("**", "").replace("__", "").replace('`', "");
    // Strip leading bullet markers ("- ", "* ", "• ").
    let trimmed = cleaned.trim();
    if let Some(rest) = trimmed
        .strip_prefix("- ")
        .or_else(|| trimmed.strip_prefix("* "))
        .or_else(|| trimmed.strip_prefix("• "))
    {
        cleaned = rest.to_string();
    }
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Streams sentences from `sentence_rx`, synthesizes each immediately with 1-sentence prefetch
/// pipelining, and plays audio via `audio` (`pw-play`) with `<2ms` barge-in cancellation.
pub async fn speak_stream(
    engine: Arc<dyn TtsEngine>,
    audio: Arc<AudioManager>,
    sentence_rx: mpsc::Receiver<String>,
    cancel: CancellationToken,
) -> Result<SpeakOutcome, TtsError> {
    let audio_for_sink = Arc::clone(&audio);
    speak_stream_with_sink_factory(engine, audio, sentence_rx, cancel, move |sr, token| {
        audio_for_sink
            .spawn_player_with_token(sr, token)
            .map(|p| Box::new(p) as Box<dyn PlaybackSink>)
    })
    .await
}

/// Kokoro can prepend a quarter second of near-silence. Keep at least
/// 40 ms before the first sample above 12 / 32768, never touch the body
/// of a reply, and never remove more than 250 ms. No copy or second player.
fn playback_samples<'a>(engine: &str, first: bool, rate: u32, samples: &'a [i16]) -> &'a [i16] {
    if !first || engine != "kokoro" || rate != 24_000 {
        return samples;
    }
    const KEEP: usize = 40 * 24;
    const MAX_CUT: usize = 250 * 24;
    let Some(onset) = samples.iter().position(|s| s.unsigned_abs() > 12) else {
        return samples;
    };
    &samples[onset.saturating_sub(KEEP).min(MAX_CUT)..]
}

async fn speak_stream_with_sink_factory<F>(
    engine: Arc<dyn TtsEngine>,
    audio: Arc<AudioManager>,
    sentence_rx: mpsc::Receiver<String>,
    cancel: CancellationToken,
    make_sink: F,
) -> Result<SpeakOutcome, TtsError>
where
    F: FnMut(u32, CancellationToken) -> Result<Box<dyn PlaybackSink>, AudioError>,
{
    let origin = Instant::now();
    speak_stream_with_sink_factory_and_clock(
        engine,
        audio,
        sentence_rx,
        cancel,
        make_sink,
        move || origin.elapsed().as_millis() as u64,
    )
    .await
}

async fn speak_stream_with_sink_factory_and_clock<F, C>(
    engine: Arc<dyn TtsEngine>,
    audio: Arc<AudioManager>,
    mut sentence_rx: mpsc::Receiver<String>,
    cancel: CancellationToken,
    mut make_sink: F,
    mut now_ms: C,
) -> Result<SpeakOutcome, TtsError>
where
    F: FnMut(u32, CancellationToken) -> Result<Box<dyn PlaybackSink>, AudioError>,
    C: FnMut() -> u64,
{
    let started_ms = now_ms();
    let playback_token = audio.begin_playback_token(&cancel);
    if playback_token.is_cancelled() {
        return Ok(SpeakOutcome {
            latency_ttfa_ms: None,
            sentences_spoken: 0,
            spoken_sentences: Vec::new(),
            interrupted: true,
        });
    }

    let sample_rate = engine.sample_rate_hz();

    // Synthesize into a bounded channel of size 2 so sentence N+1 synthesizes while N plays.
    // Every `recv` and `send` is guarded by `playback_token.cancelled()` so interrupting a long
    // reply can NEVER deadlock a full channel behind `synth_task.await`.
    let (pcm_tx, mut pcm_rx) = mpsc::channel::<(String, Result<TtsAudio, TtsError>)>(2);
    let synth_engine = Arc::clone(&engine);
    let synth_cancel = playback_token.clone();

    let mut preview = SpeechPreview::take();
    let mut synth_task = tokio::spawn(async move {
        while !synth_cancel.is_cancelled() {
            let maybe_sentence = tokio::select! {
                biased;
                _ = synth_cancel.cancelled() => None,
                s = sentence_rx.recv() => s,
            };
            let Some(sentence) = maybe_sentence else {
                break;
            };
            let clean = sanitize_for_speech(&sentence);
            if clean.is_empty() {
                continue;
            }
            let res = tokio::select! {
                biased;
                _ = synth_cancel.cancelled() => break,
                r = preview::synthesize(preview.take(), &synth_engine, &clean) => r,
            };
            let is_err = res.is_err();
            let sent = tokio::select! {
                biased;
                _ = synth_cancel.cancelled() => false,
                send_res = pcm_tx.send((clean, res)) => send_res.is_ok(),
            };
            if !sent || is_err {
                break;
            }
        }
    });

    let mut outcome = SpeakOutcome::default();
    let mut player: Option<Box<dyn PlaybackSink>> = None;
    let mut fatal_err: Option<TtsError> = None;
    let mut playback_started_ms: Option<u64> = None;
    let mut interrupted_ms: Option<u64> = None;
    let mut cumulative_audio_ms: u64 = 0;
    let mut queued: Vec<QueuedSentence> = Vec::new();

    loop {
        let next_audio = tokio::select! {
            biased;
            _ = playback_token.cancelled() => {
                interrupted_ms.get_or_insert_with(&mut now_ms);
                outcome.interrupted = true;
                break;
            }
            item = pcm_rx.recv() => item,
        };

        let Some((clean_sentence, item)) = next_audio else {
            break;
        };

        let audio_chunk = match item {
            Ok(a) => a,
            Err(TtsError::Cancelled) => {
                interrupted_ms.get_or_insert_with(&mut now_ms);
                outcome.interrupted = true;
                break;
            }
            Err(err) => {
                fatal_err = Some(err);
                break;
            }
        };

        if audio_chunk.pcm_i16.is_empty() || audio_chunk.pcm_i16.iter().all(|s| *s == 0) {
            // A disabled engine can still return the written answer. It
            // must not become a spoken sentence in interruption history.
            continue;
        }
        let chunk_sr = if audio_chunk.sample_rate_hz > 0 {
            audio_chunk.sample_rate_hz
        } else {
            sample_rate
        };

        let samples = playback_samples(
            engine.name(),
            player.is_none(),
            chunk_sr,
            &audio_chunk.pcm_i16,
        );
        if player.is_none() {
            match make_sink(chunk_sr, playback_token.clone()) {
                Ok(sink) => player = Some(sink),
                Err(e) => {
                    if playback_token.is_cancelled() {
                        interrupted_ms.get_or_insert_with(&mut now_ms);
                        outcome.interrupted = true;
                    } else {
                        fatal_err = Some(TtsError::SynthesisFailed(format!(
                            "pw-play spawn failed: {e}"
                        )));
                    }
                    break;
                }
            }
        }

        if let Some(p) = player.as_mut() {
            let now = now_ms();
            let start_ms = *playback_started_ms.get_or_insert(now);
            let write_start_ms = now.saturating_sub(start_ms);
            match p.write_pcm(samples).await {
                Ok(true) => {
                    outcome
                        .latency_ttfa_ms
                        .get_or_insert(now.saturating_sub(started_ms) as i64);
                    let sentence_ms = (samples.len() as u64 * 1000) / u64::from(chunk_sr.max(1));
                    cumulative_audio_ms = cumulative_audio_ms
                        .max(write_start_ms)
                        .saturating_add(sentence_ms.max(1));
                    outcome.sentences_spoken += 1;
                    queued.push(QueuedSentence {
                        text: clean_sentence,
                        end_offset_ms: cumulative_audio_ms,
                    });
                }
                Ok(false) => {
                    interrupted_ms.get_or_insert_with(&mut now_ms);
                    outcome.interrupted = true;
                    break;
                }
                Err(err) => {
                    warn!(error = %err, "pw-play write failed during TTS stream");
                    outcome.interrupted = playback_token.is_cancelled();
                    if outcome.interrupted {
                        interrupted_ms.get_or_insert_with(&mut now_ms);
                    } else {
                        fatal_err = Some(TtsError::SynthesisFailed(format!(
                            "audio write failed: {err}"
                        )));
                    }
                    break;
                }
            }
        }
    }

    // Signal producer to exit immediately on any early termination AND drop `pcm_rx` BEFORE
    // awaiting `synth_task` so a producer parked on a full bounded channel wakes instantaneously.
    if fatal_err.is_some() || outcome.interrupted || playback_token.is_cancelled() {
        playback_token.cancel();
    }
    drop(pcm_rx);

    if let Some(mut p) = player.take() {
        if fatal_err.is_some() || outcome.interrupted || playback_token.is_cancelled() {
            interrupted_ms.get_or_insert_with(&mut now_ms);
            p.kill_now().await;
            if fatal_err.is_none() {
                outcome.interrupted = true;
            }
        } else {
            match p.finish().await {
                Ok(true) => {}
                Ok(false) => {
                    interrupted_ms.get_or_insert_with(&mut now_ms);
                    outcome.interrupted = true;
                    playback_token.cancel();
                }
                Err(err) => {
                    fatal_err = Some(TtsError::SynthesisFailed(format!(
                        "audio playback failed: {err}"
                    )))
                }
            }
        }
    }

    // Account for real speaker playback time on interruption rather than Linux pipe buffering:
    // `write_pcm` returning `Ok(true)` only confirms copying into `pw-play`'s ~64 KiB pipe.
    if !outcome.interrupted {
        outcome.spoken_sentences = queued.into_iter().map(|q| q.text).collect();
    } else {
        let end_ms = interrupted_ms.unwrap_or_else(&mut now_ms);
        let elapsed_ms = playback_started_ms
            .map(|start| end_ms.saturating_sub(start))
            .unwrap_or(0);
        let audible_queued: Vec<(String, u64)> = queued
            .into_iter()
            .map(|q| (q.text, q.end_offset_ms))
            .collect();
        outcome.spoken_sentences =
            compute_heard_sentences(&audible_queued, elapsed_ms, TTS_OUTPUT_LATENCY_MS);
    }

    // Ensure the spawned synthesizer task always terminates cleanly before returning so nothing
    // leaks across turns (aborting if a stubborn engine doesn't exit within 50ms of cancel).
    if tokio::time::timeout(Duration::from_millis(50), &mut synth_task)
        .await
        .is_err()
    {
        synth_task.abort();
        let _ = synth_task.await;
    }

    if let Some(err) = fatal_err {
        return Err(err);
    }
    Ok(outcome)
}

/// Convenience helper that splits `text` into sentences and speaks them via `speak_stream`.
pub async fn speak_text(
    engine: Arc<dyn TtsEngine>,
    audio: Arc<AudioManager>,
    text: &str,
    cancel: CancellationToken,
) -> Result<SpeakOutcome, TtsError> {
    if cancel.is_cancelled() {
        return Ok(SpeakOutcome {
            latency_ttfa_ms: None,
            sentences_spoken: 0,
            spoken_sentences: Vec::new(),
            interrupted: true,
        });
    }
    let sentences = split_sentences(text);
    let (tx, rx) = mpsc::channel(sentences.len().max(1));
    for sentence in sentences {
        let sent = tokio::select! {
            biased;
            _ = cancel.cancelled() => false,
            res = tx.send(sentence) => res.is_ok(),
        };
        if !sent {
            break;
        }
    }
    drop(tx);
    speak_stream(engine, audio, rx, cancel).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::AudioConfig;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::Notify;

    struct MockFastTtsEngine {
        synthesized: Arc<AtomicUsize>,
        reached_four: Arc<Notify>,
        delay: Duration,
    }

    #[async_trait]
    impl TtsEngine for MockFastTtsEngine {
        fn name(&self) -> &'static str {
            "mock-fast"
        }

        fn sample_rate_hz(&self) -> u32 {
            24_000
        }

        async fn synthesize(&self, _text: &str) -> Result<TtsAudio, TtsError> {
            if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            let count = self.synthesized.fetch_add(1, Ordering::SeqCst) + 1;
            if count >= 4 {
                self.reached_four.notify_waiters();
            }
            Ok(TtsAudio {
                pcm_i16: vec![123i16; 480],
                sample_rate_hz: 24_000,
            })
        }
    }

    struct MockCancellableSink {
        cancel: CancellationToken,
        started_first: Arc<Notify>,
        block_on_first: bool,
        writes: usize,
        killed: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl PlaybackSink for MockCancellableSink {
        async fn write_pcm(&mut self, _pcm_i16: &[i16]) -> Result<bool, AudioError> {
            self.writes += 1;
            if self.writes == 1 {
                self.started_first.notify_waiters();
                if self.block_on_first {
                    return tokio::select! {
                        biased;
                        _ = self.cancel.cancelled() => Ok(false),
                        _ = tokio::time::sleep(Duration::from_secs(10)) => Ok(true),
                    };
                }
            }
            Ok(!self.cancel.is_cancelled())
        }

        async fn finish(self: Box<Self>) -> Result<bool, AudioError> {
            Ok(!self.cancel.is_cancelled())
        }

        async fn kill_now(&mut self) {
            self.killed.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[tokio::test]
    async fn playback_failures_do_not_report_a_spoken_answer() {
        struct FailingPlayer(bool);
        #[async_trait]
        impl PlaybackSink for FailingPlayer {
            async fn write_pcm(&mut self, _: &[i16]) -> Result<bool, AudioError> {
                if self.0 {
                    Err(AudioError::ProcessFailed("write".into()))
                } else {
                    Ok(true)
                }
            }
            async fn finish(self: Box<Self>) -> Result<bool, AudioError> {
                Err(AudioError::ProcessFailed("drain".into()))
            }
            async fn kill_now(&mut self) {}
        }
        for fail_write in [true, false] {
            let (tx, rx) = mpsc::channel(1);
            tx.send("Test.".to_string()).await.unwrap();
            drop(tx);
            let engine = Arc::new(MockFastTtsEngine {
                synthesized: Arc::default(),
                reached_four: Arc::default(),
                delay: Duration::ZERO,
            });
            let result = speak_stream_with_sink_factory(
                engine,
                Arc::new(AudioManager::new(AudioConfig::default())),
                rx,
                CancellationToken::new(),
                move |_, _| Ok(Box::new(FailingPlayer(fail_write))),
            )
            .await;
            assert!(matches!(result, Err(TtsError::SynthesisFailed(_))));
        }
    }

    #[test]
    fn sentence_chunker_splits_streaming_deltas_and_preserves_decimals_and_abbrevs() {
        let mut chunker = SentenceChunker::new();
        let mut out = Vec::new();

        for token in [
            "Dr. ",
            "Smith ",
            "set volume ",
            "to 3.14 ",
            "percent. ",
            "Done! ",
            "Check https://example.com: ",
            "it is 12:30 now.",
        ] {
            out.extend(chunker.push(token));
        }
        if let Some(tail) = chunker.flush() {
            out.push(tail);
        }

        assert_eq!(
            out,
            vec![
                "Dr. Smith set volume to 3.14 percent.",
                "Done!",
                "Check https://example.com:",
                "it is 12:30 now.",
            ]
        );
    }

    #[test]
    fn sanitize_strips_markdown_for_speech() {
        assert_eq!(
            sanitize_for_speech("- **Switched** to `workspace 2`"),
            "Switched to workspace 2"
        );
    }

    #[test]
    fn quiet_prefix_is_bounded_preserves_soft_speech_and_leaves_later_audio_intact() {
        let mut samples = vec![12; 24 * 400];
        for onset in [0, 1, 24 * 20, 24 * 40, 24 * 41, 24 * 220, 24 * 330] {
            samples[onset] = i16::MIN;
            let played = playback_samples("kokoro", true, 24_000, &samples);
            let cut = onset.saturating_sub(40 * 24).min(250 * 24);
            assert_eq!(played, &samples[cut..]);
            assert_eq!(played[onset - cut], i16::MIN);
            assert_eq!(playback_samples("kokoro", false, 24_000, &samples), samples);
            assert_eq!(playback_samples("piper", true, 24_000, &samples), samples);
            assert_eq!(playback_samples("kokoro", true, 16_000, &samples), samples);
            samples[onset] = 12;
        }
        assert_eq!(playback_samples("kokoro", true, 24_000, &samples), samples);
        samples[5] = -13;
        assert_eq!(playback_samples("kokoro", true, 24_000, &samples), samples);
    }

    #[tokio::test]
    async fn speak_stream_works_with_noop_and_respects_cancel() {
        let engine: Arc<dyn TtsEngine> = Arc::new(NoopTtsEngine::new());
        let audio = Arc::new(AudioManager::new(AudioConfig::default()));
        let cancel = CancellationToken::new();

        let outcome = speak_text(
            Arc::clone(&engine),
            Arc::clone(&audio),
            "Switched to workspace 2. Ready for your next command.",
            cancel,
        )
        .await
        .unwrap();
        assert_eq!(outcome.sentences_spoken, 0);
        assert!(outcome.spoken_sentences.is_empty());
        assert!(outcome.latency_ttfa_ms.is_none());
        assert!(!outcome.interrupted);

        // Pre-cancelled token exits immediately without speaking.
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        let outcome2 = speak_text(engine, audio, "Should not speak.", cancelled)
            .await
            .unwrap();
        assert!(outcome2.interrupted);
        assert_eq!(outcome2.sentences_spoken, 0);
        assert!(outcome2.spoken_sentences.is_empty());
    }

    #[tokio::test]
    async fn barge_in_cancels_10_sentence_stream_without_deadlock() {
        let audio = Arc::new(AudioManager::new(AudioConfig::default()));
        let synthesized = Arc::new(AtomicUsize::new(0));
        let reached_four = Arc::new(Notify::new());
        let started_first = Arc::new(Notify::new());
        let killed = Arc::new(AtomicUsize::new(0));

        let engine: Arc<dyn TtsEngine> = Arc::new(MockFastTtsEngine {
            synthesized: Arc::clone(&synthesized),
            reached_four: Arc::clone(&reached_four),
            delay: Duration::ZERO,
        });

        let (tx, rx) = mpsc::channel::<String>(16);
        for i in 1..=10 {
            tx.send(format!("Sentence number {i} for barge-in stress test."))
                .await
                .unwrap();
        }
        drop(tx);

        let cancel1 = CancellationToken::new();
        let cancel1_for_task = cancel1.clone();
        let engine1 = Arc::clone(&engine);
        let audio1 = Arc::clone(&audio);
        let started_first_sink = Arc::clone(&started_first);
        let killed_sink = Arc::clone(&killed);

        // Subscribe to notifications before spawning so we never miss a fast notification.
        let wait_first = started_first.notified();
        let wait_four = reached_four.notified();
        tokio::pin!(wait_first);
        tokio::pin!(wait_four);
        wait_first.as_mut().enable();
        wait_four.as_mut().enable();

        let turn1 = tokio::spawn(async move {
            speak_stream_with_sink_factory(
                engine1,
                audio1,
                rx,
                cancel1_for_task,
                move |_sr, tok| {
                    Ok(Box::new(MockCancellableSink {
                        cancel: tok,
                        started_first: Arc::clone(&started_first_sink),
                        block_on_first: true,
                        writes: 0,
                        killed: Arc::clone(&killed_sink),
                    }))
                },
            )
            .await
        });

        // Deterministically wait until sentence 1 is actively playing AND the producer has
        // synthesized >= 4 sentences (filling the bounded channel of size 2 and parking on send!).
        tokio::time::timeout(Duration::from_secs(1), wait_first)
            .await
            .expect("sentence 1 should start playing");
        if synthesized.load(Ordering::SeqCst) < 4 {
            tokio::time::timeout(Duration::from_secs(1), wait_four)
                .await
                .expect("producer should reach sentence 4 and fill bounded channel");
        }
        // Yield once so producer actually enters `pcm_tx.send(sentence_4)`.
        tokio::task::yield_now().await;

        let cancel_started = Instant::now();
        cancel1.cancel();

        let outcome1 = tokio::time::timeout(Duration::from_millis(100), turn1)
            .await
            .expect("barge-in on 10-sentence reply must return in <100ms without deadlock")
            .expect("turn 1 task should not panic")
            .expect("turn 1 should return Ok");
        let cancel_elapsed = cancel_started.elapsed();
        assert!(
            cancel_elapsed < Duration::from_millis(100),
            "cancel teardown took {cancel_elapsed:?}"
        );
        assert!(outcome1.interrupted);
        assert!(outcome1.sentences_spoken < 10);
        assert!(killed.load(Ordering::SeqCst) >= 1);

        // Immediately run a second turn to prove zero lingering deadlock or leaked task state.
        let (tx2, rx2) = mpsc::channel::<String>(4);
        for i in 1..=3 {
            tx2.send(format!("Follow-up sentence {i}.")).await.unwrap();
        }
        drop(tx2);

        let cancel2 = CancellationToken::new();
        let started_second = Arc::new(Notify::new());
        let killed2 = Arc::new(AtomicUsize::new(0));
        let outcome2 = tokio::time::timeout(
            Duration::from_millis(200),
            speak_stream_with_sink_factory(engine, audio, rx2, cancel2, move |_sr, tok| {
                Ok(Box::new(MockCancellableSink {
                    cancel: tok,
                    started_first: Arc::clone(&started_second),
                    block_on_first: false,
                    writes: 0,
                    killed: Arc::clone(&killed2),
                }))
            }),
        )
        .await
        .expect("second turn after barge-in must complete cleanly without deadlock")
        .expect("second turn should return Ok");

        assert!(!outcome2.interrupted);
        assert_eq!(outcome2.sentences_spoken, 3);
    }

    #[tokio::test]
    async fn barge_in_cancels_slow_synthesizer_promptly() {
        let audio = Arc::new(AudioManager::new(AudioConfig::default()));
        let engine: Arc<dyn TtsEngine> = Arc::new(MockFastTtsEngine {
            synthesized: Arc::new(AtomicUsize::new(0)),
            reached_four: Arc::new(Notify::new()),
            delay: Duration::from_secs(10),
        });

        let (tx, rx) = mpsc::channel::<String>(4);
        tx.send("Very slow synthesis sentence.".into())
            .await
            .unwrap();
        drop(tx);

        let cancel = CancellationToken::new();
        let cancel_clone = cancel.clone();
        let handle = tokio::spawn(async move {
            let dummy_notify = Arc::new(Notify::new());
            let dummy_killed = Arc::new(AtomicUsize::new(0));
            speak_stream_with_sink_factory(engine, audio, rx, cancel_clone, move |_sr, tok| {
                Ok(Box::new(MockCancellableSink {
                    cancel: tok,
                    started_first: Arc::clone(&dummy_notify),
                    block_on_first: false,
                    writes: 0,
                    killed: Arc::clone(&dummy_killed),
                }))
            })
            .await
        });

        tokio::time::sleep(Duration::from_millis(15)).await;
        let started = Instant::now();
        cancel.cancel();

        let outcome = tokio::time::timeout(Duration::from_millis(100), handle)
            .await
            .expect("cancelling slow synthesis must return in <100ms")
            .unwrap()
            .unwrap();
        assert!(outcome.interrupted);
        assert_eq!(outcome.sentences_spoken, 0);
        assert!(started.elapsed() < Duration::from_millis(100));
    }

    #[test]
    fn sentence_chunker_breaks_first_chunk_on_clause_but_not_numbers_or_times() {
        // First chunk splits at comma once >= 20 chars; subsequent commas stay together.
        let parts = split_sentences(
            "Your battery is at one hundred percent, fully charged, and plugged in.",
        );
        assert_eq!(
            parts,
            vec![
                "Your battery is at one hundred percent,",
                "fully charged, and plugged in.",
            ]
        );

        // Short comma opener (< 20 chars) does not over-fragment.
        assert_eq!(
            split_sentences("Hello, I am Orca, ready to help."),
            vec!["Hello, I am Orca, ready to help."]
        );

        // Protects comma-grouped numbers (3,000) and times (8:49), including across stream deltas.
        let mut chunker = SentenceChunker::new();
        let mut streamed = Vec::new();
        for tok in [
            "You have 3,",
            "000 messages at 8:",
            "49 today, ",
            "and your inbox is clear, ",
            "no action needed.",
        ] {
            streamed.extend(chunker.push(tok));
        }
        if let Some(tail) = chunker.flush() {
            streamed.push(tail);
        }
        assert_eq!(
            streamed,
            vec![
                "You have 3,000 messages at 8:49 today,",
                "and your inbox is clear, no action needed.",
            ]
        );

        // Em-dash, semicolon, and colon first-chunk clause breaks (>= 20 chars).
        assert_eq!(
            split_sentences("I checked your calendar — nothing left today, so you are free."),
            vec![
                "I checked your calendar —",
                "nothing left today, so you are free.",
            ]
        );
        assert_eq!(
            split_sentences("Your system is ready—starting playback now, all set."),
            vec!["Your system is ready—", "starting playback now, all set.",]
        );
        assert_eq!(
            split_sentences("Here is your summary; everything looks healthy, and tests passed."),
            vec![
                "Here is your summary;",
                "everything looks healthy, and tests passed.",
            ]
        );
        assert_eq!(
            split_sentences("Here is what I found: the build succeeded, and checks are green."),
            vec![
                "Here is what I found:",
                "the build succeeded, and checks are green.",
            ]
        );
    }

    #[tokio::test]
    async fn spawn_warmup_runs_in_background_without_blocking() {
        struct RecordingTtsEngine {
            seen: Arc<std::sync::Mutex<Vec<String>>>,
            done: Arc<Notify>,
        }

        #[async_trait]
        impl TtsEngine for RecordingTtsEngine {
            fn name(&self) -> &'static str {
                "mock-warmup"
            }

            fn sample_rate_hz(&self) -> u32 {
                24_000
            }

            async fn synthesize(&self, text: &str) -> Result<TtsAudio, TtsError> {
                tokio::time::sleep(Duration::from_millis(25)).await;
                self.seen.lock().unwrap().push(text.to_string());
                self.done.notify_waiters();
                Ok(TtsAudio {
                    pcm_i16: vec![1i16; 240],
                    sample_rate_hz: 24_000,
                })
            }
        }

        // Noop skips warmup cleanly.
        assert!(spawn_warmup(Arc::new(NoopTtsEngine::new())).is_none());

        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let done = Arc::new(Notify::new());
        let engine: Arc<dyn TtsEngine> = Arc::new(RecordingTtsEngine {
            seen: Arc::clone(&seen),
            done: Arc::clone(&done),
        });

        let wait = done.notified();
        tokio::pin!(wait);
        wait.as_mut().enable();

        let started = Instant::now();
        let handle = spawn_warmup(engine).expect("warmup should spawn on active Tokio runtime");
        assert!(
            started.elapsed() < Duration::from_millis(15),
            "spawn_warmup must return immediately without blocking startup"
        );

        tokio::time::timeout(Duration::from_secs(1), wait)
            .await
            .expect("background warmup should finish");
        handle.await.unwrap();
        assert_eq!(*seen.lock().unwrap(), vec!["Ready.".to_string()]);
    }

    #[test]
    fn factory_uses_installed_basic_voice_unless_disabled() {
        let tmp = std::env::temp_dir().join(format!("orca-tts-missing-{}", uuid::Uuid::new_v4()));
        let cfg = TtsConfig {
            engine: "kokoro".into(),
            models_dir: tmp,
            ..TtsConfig::default()
        };
        let (engine, note) = create_tts_engine(&cfg);
        let expected = if espeak::Espeak::find().is_some() {
            "espeak-ng"
        } else {
            "noop"
        };
        assert_eq!(engine.name(), expected);
        assert!(note.is_some());
        let (disabled, note) = create_tts_engine(&TtsConfig {
            engine: "noop".into(),
            ..cfg
        });
        assert_eq!(disabled.name(), "noop");
        assert!(note.is_none());
    }

    #[test]
    fn compute_heard_sentences_accounts_for_pipe_buffering_and_output_latency() {
        // (a) Written into pipe (elapsed = 50ms) with 600ms sentences -> 0 heard!
        let queued_a = vec![
            ("First buffered sentence.".to_string(), 600),
            ("Second buffered sentence.".to_string(), 1200),
        ];
        assert!(
            compute_heard_sentences(&queued_a, 50, TTS_OUTPUT_LATENCY_MS).is_empty(),
            "sentences merely copied into pw-play's pipe within 50ms must count as 0 heard"
        );

        // (b) Elapsed 900ms, output latency 120ms -> audible cutoff 780ms:
        //     sentence ending at 500ms heard; sentence ending at 1400ms NOT heard.
        let queued_b = vec![
            ("First audible sentence.".to_string(), 500),
            ("Second cut-off sentence.".to_string(), 1400),
        ];
        assert_eq!(
            compute_heard_sentences(&queued_b, 900, 120),
            vec!["First audible sentence."]
        );

        // Exact boundary checks (end_offset_ms <= elapsed_ms - latency).
        assert_eq!(
            compute_heard_sentences(&queued_b, 620, 120),
            vec!["First audible sentence."]
        );
        assert!(compute_heard_sentences(&queued_b, 619, 120).is_empty());
    }

    #[tokio::test]
    async fn speak_outcome_tracks_only_heard_sentences_across_full_partial_and_zero_barge_in() {
        struct SizedMockTtsEngine {
            samples_per_sentence: usize,
        }

        #[async_trait]
        impl TtsEngine for SizedMockTtsEngine {
            fn name(&self) -> &'static str {
                "mock-sized"
            }

            fn sample_rate_hz(&self) -> u32 {
                24_000
            }

            async fn synthesize(&self, _text: &str) -> Result<TtsAudio, TtsError> {
                Ok(TtsAudio {
                    pcm_i16: vec![123i16; self.samples_per_sentence],
                    sample_rate_hz: 24_000,
                })
            }
        }

        struct StepBlockingSink {
            cancel: CancellationToken,
            block_on_write_idx: usize,
            entered_blocked_write: Arc<Notify>,
            writes: usize,
        }

        #[async_trait]
        impl PlaybackSink for StepBlockingSink {
            async fn write_pcm(&mut self, _pcm_i16: &[i16]) -> Result<bool, AudioError> {
                self.writes += 1;
                if self.writes == self.block_on_write_idx {
                    self.entered_blocked_write.notify_waiters();
                    return tokio::select! {
                        biased;
                        _ = self.cancel.cancelled() => Ok(false),
                        _ = tokio::time::sleep(Duration::from_secs(10)) => Ok(true),
                    };
                }
                Ok(!self.cancel.is_cancelled())
            }

            async fn finish(self: Box<Self>) -> Result<bool, AudioError> {
                Ok(!self.cancel.is_cancelled())
            }

            async fn kill_now(&mut self) {}
        }

        let audio = Arc::new(AudioManager::new(AudioConfig::default()));
        // 480 samples at 24 kHz = 20 ms per sentence (short audio for fast post-latency test).
        let short_engine: Arc<dyn TtsEngine> = Arc::new(SizedMockTtsEngine {
            samples_per_sentence: 480,
        });
        // 14_400 samples at 24 kHz = 600 ms per sentence (realistic sentence buffered into pipe).
        let long_engine: Arc<dyn TtsEngine> = Arc::new(SizedMockTtsEngine {
            samples_per_sentence: 14_400,
        });

        // 1. Clean un-interrupted stream: ALL cleaned sentences are recorded in exact order.
        let (tx_full, rx_full) = mpsc::channel::<String>(8);
        tx_full.send("**First** sentence.".into()).await.unwrap();
        tx_full.send("Second sentence.".into()).await.unwrap();
        tx_full.send("Third sentence.".into()).await.unwrap();
        drop(tx_full);

        let full = speak_stream_with_sink_factory(
            Arc::clone(&long_engine),
            Arc::clone(&audio),
            rx_full,
            CancellationToken::new(),
            move |_sr, tok| {
                Ok(Box::new(StepBlockingSink {
                    cancel: tok,
                    block_on_write_idx: usize::MAX,
                    entered_blocked_write: Arc::new(Notify::new()),
                    writes: 0,
                }))
            },
        )
        .await
        .unwrap();
        assert!(!full.interrupted);
        assert_eq!(full.sentences_spoken, 3);
        assert_eq!(
            full.spoken_sentences,
            vec!["First sentence.", "Second sentence.", "Third sentence."]
        );

        // 2. Pipe-buffered interrupt: 600ms sentence 1 returned Ok(true) from write_pcm
        //    immediately, then cancelled ~5ms later while writing sentence 2 -> 0 heard!
        let (tx_buf, rx_buf) = mpsc::channel::<String>(8);
        tx_buf
            .send("Buffered but unheard sentence.".into())
            .await
            .unwrap();
        tx_buf
            .send("Second unheard sentence.".into())
            .await
            .unwrap();
        drop(tx_buf);

        let cancel_buf = CancellationToken::new();
        let cancel_buf_task = cancel_buf.clone();
        let entered_buf_second = Arc::new(Notify::new());
        let entered_buf_second_sink = Arc::clone(&entered_buf_second);
        let wait_buf_second = entered_buf_second.notified();
        tokio::pin!(wait_buf_second);
        wait_buf_second.as_mut().enable();

        let eng_buf = Arc::clone(&long_engine);
        let aud_buf = Arc::clone(&audio);
        let h_buf = tokio::spawn(async move {
            speak_stream_with_sink_factory(
                eng_buf,
                aud_buf,
                rx_buf,
                cancel_buf_task,
                move |_sr, tok| {
                    Ok(Box::new(StepBlockingSink {
                        cancel: tok,
                        block_on_write_idx: 2,
                        entered_blocked_write: Arc::clone(&entered_buf_second_sink),
                        writes: 0,
                    }))
                },
            )
            .await
        });

        tokio::time::timeout(Duration::from_secs(1), wait_buf_second)
            .await
            .expect("should finish buffering sentence 1 and enter sentence 2 write");
        cancel_buf.cancel();
        let buf_outcome = h_buf.await.unwrap().unwrap();
        assert!(buf_outcome.interrupted);
        assert_eq!(buf_outcome.sentences_spoken, 1);
        assert!(
            buf_outcome.spoken_sentences.is_empty(),
            "600ms sentence cancelled immediately after pipe write must NOT be counted as heard"
        );

        // 3. Interrupted AFTER 1st sentence actually finished playing past output latency:
        //    20ms sentence 1 + 120ms latency = 140ms; wait 180ms before cancelling sentence 2.
        let (tx_after1, rx_after1) = mpsc::channel::<String>(8);
        tx_after1
            .send("First heard sentence.".into())
            .await
            .unwrap();
        tx_after1
            .send("Second interrupted sentence.".into())
            .await
            .unwrap();
        tx_after1
            .send("Third unheard sentence.".into())
            .await
            .unwrap();
        drop(tx_after1);

        let cancel_after1 = CancellationToken::new();
        let cancel_after1_task = cancel_after1.clone();
        let entered_second = Arc::new(Notify::new());
        let entered_second_sink = Arc::clone(&entered_second);
        let wait_second = entered_second.notified();
        tokio::pin!(wait_second);
        wait_second.as_mut().enable();

        let eng_after1 = Arc::clone(&short_engine);
        let aud_after1 = Arc::clone(&audio);
        let h_after1 = tokio::spawn(async move {
            speak_stream_with_sink_factory(
                eng_after1,
                aud_after1,
                rx_after1,
                cancel_after1_task,
                move |_sr, tok| {
                    Ok(Box::new(StepBlockingSink {
                        cancel: tok,
                        block_on_write_idx: 2,
                        entered_blocked_write: Arc::clone(&entered_second_sink),
                        writes: 0,
                    }))
                },
            )
            .await
        });

        tokio::time::timeout(Duration::from_secs(1), wait_second)
            .await
            .expect("should complete sentence 1 and enter sentence 2 write");
        tokio::time::sleep(Duration::from_millis(180)).await;
        cancel_after1.cancel();
        let after1 = h_after1.await.unwrap().unwrap();
        assert!(after1.interrupted);
        assert_eq!(after1.sentences_spoken, 1);
        assert_eq!(after1.spoken_sentences, vec!["First heard sentence."]);

        // 4. Interrupted BEFORE 1st sentence finishes writing: `spoken_sentences` is empty.
        let (tx_before1, rx_before1) = mpsc::channel::<String>(8);
        tx_before1
            .send("First cut-off sentence.".into())
            .await
            .unwrap();
        tx_before1
            .send("Second unheard sentence.".into())
            .await
            .unwrap();
        drop(tx_before1);

        let cancel_before1 = CancellationToken::new();
        let cancel_before1_task = cancel_before1.clone();
        let entered_first = Arc::new(Notify::new());
        let entered_first_sink = Arc::clone(&entered_first);
        let wait_first = entered_first.notified();
        tokio::pin!(wait_first);
        wait_first.as_mut().enable();

        let h_before1 = tokio::spawn(async move {
            speak_stream_with_sink_factory(
                short_engine,
                audio,
                rx_before1,
                cancel_before1_task,
                move |_sr, tok| {
                    Ok(Box::new(StepBlockingSink {
                        cancel: tok,
                        block_on_write_idx: 1,
                        entered_blocked_write: Arc::clone(&entered_first_sink),
                        writes: 0,
                    }))
                },
            )
            .await
        });

        tokio::time::timeout(Duration::from_secs(1), wait_first)
            .await
            .expect("should enter sentence 1 write");
        cancel_before1.cancel();
        let before1 = h_before1.await.unwrap().unwrap();
        assert!(before1.interrupted);
        assert_eq!(before1.sentences_spoken, 0);
        assert!(before1.spoken_sentences.is_empty());
    }

    #[tokio::test]
    async fn speak_outcome_underrun_gap_and_kill_teardown_do_not_falsely_mark_sentence_heard() {
        use std::sync::atomic::AtomicU64;

        struct PerSentenceSizedTtsEngine;

        #[async_trait]
        impl TtsEngine for PerSentenceSizedTtsEngine {
            fn name(&self) -> &'static str {
                "mock-per-sentence-sized"
            }

            fn sample_rate_hz(&self) -> u32 {
                24_000
            }

            async fn synthesize(&self, text: &str) -> Result<TtsAudio, TtsError> {
                // Sentence 1: 700 ms (16_800 samples at 24 kHz)
                // Sentence 2: 1500 ms (36_000 samples at 24 kHz)
                let samples = if text.contains("First") {
                    16_800
                } else {
                    36_000
                };
                Ok(TtsAudio {
                    pcm_i16: vec![123i16; samples],
                    sample_rate_hz: 24_000,
                })
            }
        }

        struct SlowKillTrackingSink {
            writes: Arc<AtomicUsize>,
            write_notify: Arc<Notify>,
            clock_ms: Arc<AtomicU64>,
            kill_advance_ms: u64,
        }

        #[async_trait]
        impl PlaybackSink for SlowKillTrackingSink {
            async fn write_pcm(&mut self, _pcm_i16: &[i16]) -> Result<bool, AudioError> {
                self.writes.fetch_add(1, Ordering::SeqCst);
                self.write_notify.notify_waiters();
                Ok(true)
            }

            async fn finish(self: Box<Self>) -> Result<bool, AudioError> {
                Ok(true)
            }

            async fn kill_now(&mut self) {
                // Advance the clock during teardown by 2000 ms (far exceeding sentence 2 duration)
                // to prove `interrupted_ms` is captured BEFORE `p.kill_now().await`.
                self.clock_ms
                    .fetch_add(self.kill_advance_ms, Ordering::SeqCst);
            }
        }

        let audio = Arc::new(AudioManager::new(AudioConfig::default()));
        let engine: Arc<dyn TtsEngine> = Arc::new(PerSentenceSizedTtsEngine);
        let (tx, rx) = mpsc::channel::<String>(8);
        let cancel = CancellationToken::new();
        let cancel_task = cancel.clone();
        let clock_ms = Arc::new(AtomicU64::new(0));
        let clock_for_stream = Arc::clone(&clock_ms);
        let clock_for_sink = Arc::clone(&clock_ms);
        let writes = Arc::new(AtomicUsize::new(0));
        let writes_sink = Arc::clone(&writes);
        let write_notify = Arc::new(Notify::new());
        let write_notify_sink = Arc::clone(&write_notify);

        let stream_task = tokio::spawn(async move {
            speak_stream_with_sink_factory_and_clock(
                engine,
                audio,
                rx,
                cancel_task,
                move |_sr, _tok| {
                    Ok(Box::new(SlowKillTrackingSink {
                        writes: Arc::clone(&writes_sink),
                        write_notify: Arc::clone(&write_notify_sink),
                        clock_ms: Arc::clone(&clock_for_sink),
                        kill_advance_ms: 2_000,
                    }))
                },
                move || clock_for_stream.load(Ordering::SeqCst),
            )
            .await
        });

        // Send sentence 1 (700 ms) and wait until it is written to the sink at t = 0 ms.
        let wait_w1 = write_notify.notified();
        tokio::pin!(wait_w1);
        wait_w1.as_mut().enable();
        tx.send("First sentence before tool pause.".into())
            .await
            .unwrap();
        if writes.load(Ordering::SeqCst) < 1 {
            tokio::time::timeout(Duration::from_secs(1), wait_w1)
                .await
                .expect("sentence 1 should be written");
        }

        // Simulate a 2500 ms pipe underrun gap (e.g. multi-round tool calls between sentences).
        clock_ms.store(2_500, Ordering::SeqCst);

        // Send sentence 2 (1500 ms) at t = 2500 ms and wait until written to the pipe.
        let wait_w2 = write_notify.notified();
        tokio::pin!(wait_w2);
        wait_w2.as_mut().enable();
        tx.send("Second sentence interrupted right after pipe write.".into())
            .await
            .unwrap();
        if writes.load(Ordering::SeqCst) < 2 {
            tokio::time::timeout(Duration::from_secs(1), wait_w2)
                .await
                .expect("sentence 2 should be written");
        }

        // Interrupt 50 ms after sentence 2 was written (t = 2550 ms):
        // Sentence 1 ended at 700 ms (<= 2550 - 120 = 2430 ms -> HEARD).
        // Sentence 2 started at 2500 ms and ends at 4000 ms (> 2430 ms -> NOT HEARD),
        // even though `kill_now()` advances the clock by 2000 ms of teardown time.
        clock_ms.store(2_550, Ordering::SeqCst);
        cancel.cancel();

        let outcome = tokio::time::timeout(Duration::from_secs(1), stream_task)
            .await
            .expect("stream task should finish promptly")
            .unwrap()
            .unwrap();
        assert!(outcome.interrupted);
        assert_eq!(outcome.sentences_spoken, 2);
        assert_eq!(
            outcome.spoken_sentences,
            vec!["First sentence before tool pause.".to_string()],
            "2500 ms underrun gap before 1500 ms sentence 2 interrupted 50 ms after write must mark ONLY sentence 1 as heard"
        );
    }
}
