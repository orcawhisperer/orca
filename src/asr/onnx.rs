//! Warm resident local ONNX STT engine (`onnx-community/moonshine-base-ONNX` & `moonshine-tiny-ONNX`).
//!
//! Zero-RAM when idle: [`OnnxAsrEngine::new`] never loads ONNX Runtime or model weights until
//! the first transcription request, and [`OnnxAsrEngine::unload_if_idle`] (paired with
//! [`OnnxAsrEngine::spawn_idle_reaper`]) drops the loaded encoder/decoder sessions and trims
//! freed glibc heap pages back to the OS after `idle_unload_secs` of inactivity.

use std::borrow::Cow;
use std::fmt;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, TryLockError};
use std::time::{Duration, Instant};

use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Tensor, TensorElementType, ValueType};
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use crate::asr::tokenizer::HfTokenizer;
use crate::asr::{clean_transcript, AsrError};
use crate::fs_safe;
use crate::ort_runtime::{ensure_ort_initialized, trim_glibc_heap, ModelDownloadSpec};
use crate::types::{
    AsrResult, MAX_ASR_IDLE_UNLOAD_SECS, MAX_ASR_INTRA_THREADS, MIN_ASR_IDLE_UNLOAD_SECS,
    MIN_ASR_INTRA_THREADS,
};

/// Quantized Moonshine encoder ONNX artifact filename.
pub const MOONSHINE_ENCODER_FILENAME: &str = "encoder_model_quantized.onnx";
/// Quantized Moonshine merged KV-cache decoder ONNX artifact filename.
pub const MOONSHINE_DECODER_FILENAME: &str = "decoder_model_merged_quantized.onnx";
/// HuggingFace tokenizer JSON filename paired with Moonshine ONNX weights.
pub const MOONSHINE_TOKENIZER_FILENAME: &str = "tokenizer.json";

/// Target sample rate expected by Moonshine audio encoders (`16 kHz` mono `f32`).
pub const TARGET_SAMPLE_RATE_HZ: u32 = 16_000;
/// Minimum audio clip length in 16 kHz samples (`10 ms`). Shorter clips return `EmptyTranscript`.
pub const MIN_AUDIO_SAMPLES: usize = 160;
/// Reject longer recordings whole. A clipped final word can reverse the request.
pub const MAX_AUDIO_SECONDS: u32 = 30;
pub const MAX_AUDIO_SAMPLES: usize = (MAX_AUDIO_SECONDS * TARGET_SAMPLE_RATE_HZ) as usize;

/// Give short commands room for the onset of the first word. This pads
/// the local encoder input in memory, never the recording or the reported
/// duration. Never discard a tail (which can contain a withdrawal). The
/// separate short approval recognizer does not use this preprocessing.
fn prepare_command(samples: &mut Vec<f32>) {
    const LEAD: usize = 160 * (TARGET_SAMPLE_RATE_HZ as usize / 1000);
    // At 2.5 seconds + 160 ms, the decoder still has the same minimum
    // 16-token budget. Keep longer commands (including repairs) unchanged.
    const SHORT: usize = 2500 * (TARGET_SAMPLE_RATE_HZ as usize / 1000);
    if samples.len() > SHORT || samples.iter().take(LEAD).all(|s| *s == 0.0) {
        return;
    }
    let original = samples.len();
    samples.resize(original + LEAD, 0.0);
    samples.copy_within(0..original, LEAD);
    samples[..LEAD].fill(0.0);
}

/// Hard cap on WAV input file size read into memory (`128 MiB`).
const MAX_WAV_FILE_BYTES: u64 = 128 * 1024 * 1024;
/// Polling cadence for [`OnnxAsrEngine::spawn_idle_reaper`].
const IDLE_REAPER_POLL_SECS: u64 = 30;
/// Cooldown window after a fatal ONNX/tokenizer load failure before retrying session init.
const LOAD_FAILURE_COOLDOWN: Duration = Duration::from_secs(60);

/// Default Moonshine Base KV-cache head count when an ONNX input has symbolic `-1` dims.
const DEFAULT_MOONSHINE_NUM_KV_HEADS: usize = 8;
/// Default Moonshine Base KV-cache head dimension (`416 / 8 = 52`) when symbolic `-1`.
const DEFAULT_MOONSHINE_HEAD_DIM: usize = 52;

/// Static registry of Moonshine Base ONNX artifacts downloaded by `orca-ctl download-models --asr`.
static ASR_MODEL_SPECS: [ModelDownloadSpec; 3] = [
    ModelDownloadSpec {
        filename: MOONSHINE_ENCODER_FILENAME,
            bytes: 20_513_063,
            sha256: "1dd9ab0a7f987113d30affcba5a068d11c8f90fa0223caa3e491ade431ad9751",
            url: "https://huggingface.co/onnx-community/moonshine-base-ONNX/resolve/b1e9b6aae3c3c7298f10c3798393fdf38e8fbbad/onnx/encoder_model_quantized.onnx",
        description: "Moonshine Base INT8 quantized ONNX audio encoder (~21 MB)",
    },
    ModelDownloadSpec {
        filename: MOONSHINE_DECODER_FILENAME,
            bytes: 42_498_870,
            sha256: "cc9f3cd6698a369c6008b41aa60aa3fb3322e7f03c9bdf19d8e6b7200afca4f3",
            url: "https://huggingface.co/onnx-community/moonshine-base-ONNX/resolve/b1e9b6aae3c3c7298f10c3798393fdf38e8fbbad/onnx/decoder_model_merged_quantized.onnx",
        description: "Moonshine Base INT8 quantized merged KV-cache ONNX decoder (~42 MB)",
    },
    ModelDownloadSpec {
        filename: MOONSHINE_TOKENIZER_FILENAME,
            bytes: 3_761_754,
            sha256: "7b913404bdd039af4756783218af4440bc07fb7d6d8258d677e34f95b3ec416f",
            url: "https://huggingface.co/onnx-community/moonshine-base-ONNX/resolve/b1e9b6aae3c3c7298f10c3798393fdf38e8fbbad/tokenizer.json",
        description: "Moonshine Base HuggingFace tokenizer.json (~3.8 MB)",
    },
];

/// Returns the canonical HuggingFace download specifications for resident local Moonshine Base
/// ONNX ASR models.
pub fn asr_model_specs() -> &'static [ModelDownloadSpec] {
    &ASR_MODEL_SPECS
}

// ============================================================================
// Symlink-Safe File & Atomic Download Helpers
// ============================================================================

fn reject_symlink_ancestors_and_leaf(path: &Path) -> Result<(), AsrError> {
    fs_safe::reject_symlink_path(path).map_err(|err| {
        if fs_safe::is_symlink_rejection(&err) {
            AsrError::SymlinkRejected(err.to_string())
        } else {
            AsrError::Io(err)
        }
    })
}

fn is_non_empty_regular_non_symlink_file(path: &Path) -> bool {
    if path.as_os_str().is_empty() {
        return false;
    }
    if reject_symlink_ancestors_and_leaf(path).is_err() {
        return false;
    }
    std::fs::symlink_metadata(path)
        .is_ok_and(|meta| meta.is_file() && !meta.file_type().is_symlink() && meta.len() > 0)
}

fn validate_model_file_path(path: &Path, label: &str) -> Result<(), AsrError> {
    if path.as_os_str().is_empty() {
        return Err(AsrError::MissingModel(format!("{label} path is empty")));
    }
    reject_symlink_ancestors_and_leaf(path)?;
    match fs_safe::open_file_nofollow(path) {
        Ok(file) => {
            let meta = file.metadata()?;
            if meta.len() == 0 {
                return Err(AsrError::MissingModel(format!(
                    "{label} at '{}' is empty (run: orca-ctl download-models --asr)",
                    path.display()
                )));
            }
            Ok(())
        }
        Err(err) if fs_safe::is_symlink_rejection(&err) => Err(AsrError::SymlinkRejected(format!(
            "refusing to follow symlink '{}'",
            path.display()
        ))),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            Err(AsrError::MissingModel(format!(
                "{label} not found at '{}' (run: orca-ctl download-models --asr)",
                path.display()
            )))
        }
        Err(err) if err.kind() == std::io::ErrorKind::InvalidData => Err(AsrError::MissingModel(
            format!("{label} '{}' is not a regular file", path.display()),
        )),
        Err(err) => Err(AsrError::Io(err)),
    }
}

/// Verify cached models, then fetch any missing files over HTTPS. Reject
/// mismatched files without replacing them. All new files are private.
pub async fn download_asr_models(models_dir: &Path) -> Result<Vec<PathBuf>, AsrError> {
    reject_symlink_ancestors_and_leaf(models_dir)?;
    for spec in asr_model_specs() {
        reject_symlink_ancestors_and_leaf(&models_dir.join(spec.filename))?;
    }
    Ok(crate::ort_runtime::download::install(models_dir, asr_model_specs()).await?)
}

// ============================================================================
// Pure-Rust WAV Loader & Linear Resampler (16 kHz Mono f32)
// ============================================================================

/// Decoded mono `16 kHz` `f32` audio buffer ready for Moonshine encoder inference.
#[derive(Debug, Clone)]
pub struct LoadedWavAudio {
    pub samples: Vec<f32>,
    pub audio_duration_ms: Option<i64>,
}

/// Reads a WAV file (`i16`, `i24`, `i32`, `f32`, mono or multi-channel), mixes down to mono
/// `f32` in `[-1.0, 1.0]`, linear-resamples to `16 kHz` when needed, rejects `< 160` samples
/// (`10 ms`) as [`AsrError::EmptyTranscript`] and rejects audio beyond `30 s`
/// before resampling. A command must never be transcribed from a prefix.
pub fn load_wav_16k_mono(wav_path: &Path) -> Result<LoadedWavAudio, AsrError> {
    let file = match fs_safe::open_file_nofollow(wav_path) {
        Ok(f) => f,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(AsrError::MissingAudioFile(wav_path.display().to_string()));
        }
        Err(err) if fs_safe::is_symlink_rejection(&err) => {
            return Err(AsrError::SymlinkRejected(format!(
                "refusing to follow symlink '{}'",
                wav_path.display()
            )));
        }
        Err(err) if err.kind() == std::io::ErrorKind::InvalidData => {
            return Err(AsrError::InvalidAudio(format!(
                "WAV path '{}' is not a regular file",
                wav_path.display()
            )));
        }
        Err(err) => return Err(AsrError::Io(err)),
    };

    let meta = file.metadata()?;
    if meta.len() > MAX_WAV_FILE_BYTES {
        return Err(AsrError::InvalidAudio(format!(
            "WAV file '{}' ({} bytes) exceeds {} byte limit",
            wav_path.display(),
            meta.len(),
            MAX_WAV_FILE_BYTES
        )));
    }

    let bounded = BufReader::new(file.take(MAX_WAV_FILE_BYTES));
    let mut reader = hound::WavReader::new(bounded).map_err(|e| {
        AsrError::InvalidAudio(format!("failed to open WAV '{}': {e}", wav_path.display()))
    })?;
    let spec = reader.spec();
    let channels = usize::from(spec.channels);
    if channels == 0 {
        return Err(AsrError::InvalidAudio("WAV file has 0 channels".into()));
    }
    if spec.sample_rate == 0 {
        return Err(AsrError::InvalidAudio(
            "WAV file has 0 Hz sample rate".into(),
        ));
    }

    let header_frames = reader.duration();
    let header_duration_ms = if header_frames > 0 {
        Some(((u128::from(header_frames) * 1000) / u128::from(spec.sample_rate)) as i64)
    } else {
        None
    };

    // Use the original sample count so a partial millisecond over the
    // limit cannot disappear through duration rounding or resampling.
    let max_src_frames = (MAX_AUDIO_SAMPLES as u128 * u128::from(spec.sample_rate))
        / u128::from(TARGET_SAMPLE_RATE_HZ);
    if u128::from(header_frames) > max_src_frames {
        return Err(AsrError::RecordingTooLong);
    }
    let max_interleaved = (header_frames as usize).saturating_mul(channels);

    let mono = match spec.sample_format {
        hound::SampleFormat::Float => {
            if spec.bits_per_sample != 32 {
                return Err(AsrError::InvalidAudio(format!(
                    "unsupported float WAV bit depth: {}",
                    spec.bits_per_sample
                )));
            }
            read_mono_samples(
                reader.samples::<f32>(),
                channels,
                max_interleaved,
                |sample| {
                    if sample.is_finite() {
                        sample.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    }
                },
            )?
        }
        hound::SampleFormat::Int => {
            let bits = spec.bits_per_sample;
            if bits == 0 || bits > 32 {
                return Err(AsrError::InvalidAudio(format!(
                    "unsupported integer WAV bit depth: {bits}"
                )));
            }
            match bits {
                1..=16 => {
                    let scale = f64::from(1u32 << (bits - 1));
                    read_mono_samples(
                        reader.samples::<i16>(),
                        channels,
                        max_interleaved,
                        |sample| ((f64::from(sample) / scale) as f32).clamp(-1.0, 1.0),
                    )?
                }
                17..=32 => {
                    let scale = 2.0_f64.powi(i32::from(bits) - 1);
                    read_mono_samples(
                        reader.samples::<i32>(),
                        channels,
                        max_interleaved,
                        |sample| ((f64::from(sample) / scale) as f32).clamp(-1.0, 1.0),
                    )?
                }
                _ => unreachable!("bits checked in 1..=32"),
            }
        }
    };

    let audio_duration_ms = header_duration_ms.or_else(|| {
        (!mono.is_empty())
            .then_some(((mono.len() as u128 * 1000) / u128::from(spec.sample_rate)) as i64)
    });

    let resampled = resample_linear_16k(&mono, spec.sample_rate);
    if resampled.len() < MIN_AUDIO_SAMPLES {
        return Err(AsrError::EmptyTranscript);
    }

    Ok(LoadedWavAudio {
        samples: resampled,
        audio_duration_ms,
    })
}

fn read_mono_samples<T, I, F>(
    samples: I,
    channels: usize,
    max_interleaved: usize,
    mut to_unit_f32: F,
) -> Result<Vec<f32>, AsrError>
where
    I: Iterator<Item = Result<T, hound::Error>>,
    F: FnMut(T) -> f32,
{
    let inv_channels = 1.0_f32 / (channels as f32);
    let mut mono = Vec::new();
    let mut acc = 0.0_f32;
    let mut ch_idx = 0usize;

    for (seen, raw) in samples.enumerate() {
        if seen >= max_interleaved {
            break;
        }
        let sample = raw.map_err(|e| AsrError::InvalidAudio(format!("corrupt WAV sample: {e}")))?;
        acc += to_unit_f32(sample);
        ch_idx += 1;
        if ch_idx == channels {
            mono.push((acc * inv_channels).clamp(-1.0, 1.0));
            acc = 0.0;
            ch_idx = 0;
        }
    }

    Ok(mono)
}

/// Linearly resamples mono `f32` audio from `src_sample_rate` to `16 kHz`, clamping output length
/// cleanly to [`MAX_AUDIO_SAMPLES`] (`30 s`).
pub fn resample_linear_16k(mono: &[f32], src_sample_rate: u32) -> Vec<f32> {
    if mono.is_empty() || src_sample_rate == 0 {
        return Vec::new();
    }
    if src_sample_rate == TARGET_SAMPLE_RATE_HZ {
        let len = mono.len().min(MAX_AUDIO_SAMPLES);
        return mono[..len].to_vec();
    }

    let ratio = f64::from(src_sample_rate) / f64::from(TARGET_SAMPLE_RATE_HZ);
    let out_len = (((mono.len() as f64) / ratio).round() as usize).min(MAX_AUDIO_SAMPLES);
    if out_len == 0 {
        return Vec::new();
    }

    let last_idx = mono.len() - 1;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx0 = (pos.floor() as usize).min(last_idx);
        let idx1 = (idx0 + 1).min(last_idx);
        let frac = (pos - idx0 as f64) as f32;
        let sample = mono[idx0] + (mono[idx1] - mono[idx0]) * frac;
        out.push(sample.clamp(-1.0, 1.0));
    }
    out
}

// ============================================================================
// Dynamic ONNX I/O Introspection, Decode Budget & Repetition Guard
// ============================================================================

/// Computes the dynamic autoregressive decode token budget (`6` tokens/sec, clamped `16..=256`).
pub fn compute_max_tokens(audio_secs: f64) -> usize {
    let clamped_secs = if audio_secs.is_finite() && audio_secs > 0.0 {
        audio_secs
    } else {
        0.0
    };
    ((clamped_secs * 6.0).ceil() as usize).clamp(16, 256)
}

/// Returns `true` when generated tokens enter a hallucination loop:
/// - Same single token repeated 8 consecutive times, OR
/// - Same 4-gram repeated 3 consecutive times (`[a,b,c,d, a,b,c,d, a,b,c,d]`).
pub fn has_repetition_loop(tokens: &[i64]) -> bool {
    let n = tokens.len();
    if n >= 8 {
        let tail = &tokens[n - 8..];
        if tail.iter().all(|&t| t == tail[0]) {
            return true;
        }
    }
    if n >= 12 {
        let g1 = &tokens[n - 12..n - 8];
        let g2 = &tokens[n - 8..n - 4];
        let g3 = &tokens[n - 4..n];
        return g1 == g2 && g2 == g3;
    }
    false
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct EncoderIoSchema {
    input_values_name: String,
    attention_mask_ty: Option<TensorElementType>,
    output_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct KvInputSpec {
    pub(crate) input_name: String,
    pub(crate) output_name: String,
    pub(crate) is_encoder: bool,
    pub(crate) num_heads: usize,
    pub(crate) head_dim: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DecoderIoSchema {
    input_ids_name: String,
    encoder_hidden_states_name: Option<String>,
    encoder_attention_mask_ty: Option<TensorElementType>,
    has_use_cache_branch: bool,
    use_cache_branch_rank: usize,
    kv_inputs: Vec<KvInputSpec>,
    logits_output_name: String,
}

pub(crate) fn parse_kv_input_spec(name: &str, shape: Option<&[i64]>) -> Option<KvInputSpec> {
    let suffix = name.strip_prefix("past_key_values.")?;
    let output_name = format!("present.{suffix}");
    let is_encoder = suffix.contains(".encoder.");
    let num_heads = shape
        .and_then(|dims| dims.get(1).copied())
        .filter(|&d| d > 0)
        .and_then(|d| usize::try_from(d).ok())
        .unwrap_or(DEFAULT_MOONSHINE_NUM_KV_HEADS);
    let head_dim = shape
        .and_then(|dims| dims.get(3).copied())
        .filter(|&d| d > 0)
        .and_then(|d| usize::try_from(d).ok())
        .unwrap_or(DEFAULT_MOONSHINE_HEAD_DIM);

    Some(KvInputSpec {
        input_name: name.to_string(),
        output_name,
        is_encoder,
        num_heads,
        head_dim,
    })
}

fn inspect_encoder_io(session: &Session) -> Result<EncoderIoSchema, AsrError> {
    let inputs = session.inputs();
    let input_values_name = inputs
        .iter()
        .find(|inp| inp.name() == "input_values")
        .or_else(|| inputs.first())
        .map(|inp| inp.name().to_string())
        .ok_or_else(|| AsrError::OrtInit("Moonshine encoder has no inputs".into()))?;

    let attention_mask_ty = inputs
        .iter()
        .find(|inp| inp.name() == "attention_mask")
        .and_then(|inp| inp.dtype().tensor_type());

    let outputs = session.outputs();
    let output_name = outputs
        .iter()
        .find(|out| out.name() == "last_hidden_state")
        .or_else(|| {
            outputs
                .iter()
                .find(|out| out.name() == "encoder_hidden_states")
        })
        .or_else(|| outputs.first())
        .map(|out| out.name().to_string())
        .ok_or_else(|| AsrError::OrtInit("Moonshine encoder has no outputs".into()))?;

    Ok(EncoderIoSchema {
        input_values_name,
        attention_mask_ty,
        output_name,
    })
}

fn inspect_decoder_io(session: &Session) -> Result<DecoderIoSchema, AsrError> {
    let inputs = session.inputs();
    let input_ids_name = inputs
        .iter()
        .find(|inp| inp.name() == "input_ids")
        .or_else(|| inputs.first())
        .map(|inp| inp.name().to_string())
        .ok_or_else(|| AsrError::OrtInit("Moonshine decoder has no inputs".into()))?;

    let encoder_hidden_states_name = inputs
        .iter()
        .find(|inp| inp.name() == "encoder_hidden_states")
        .or_else(|| {
            inputs
                .iter()
                .find(|inp| inp.name().contains("encoder_hidden"))
        })
        .map(|inp| inp.name().to_string());

    let encoder_attention_mask_ty = inputs
        .iter()
        .find(|inp| inp.name() == "encoder_attention_mask")
        .and_then(|inp| inp.dtype().tensor_type());

    let use_cache_input = inputs.iter().find(|inp| inp.name() == "use_cache_branch");
    let has_use_cache_branch = use_cache_input.is_some();
    let use_cache_branch_rank = use_cache_input
        .and_then(|inp| inp.dtype().tensor_shape())
        .map(|shape| shape.len())
        .unwrap_or(1);

    let mut kv_inputs = Vec::new();
    for inp in inputs {
        let shape_slice = match inp.dtype() {
            ValueType::Tensor { shape, .. } => Some(shape.as_ref()),
            _ => None,
        };
        if let Some(spec) = parse_kv_input_spec(inp.name(), shape_slice) {
            kv_inputs.push(spec);
        }
    }

    let outputs = session.outputs();
    let logits_output_name = outputs
        .iter()
        .find(|out| out.name() == "logits")
        .or_else(|| outputs.first())
        .map(|out| out.name().to_string())
        .ok_or_else(|| AsrError::OrtInit("Moonshine decoder has no outputs".into()))?;

    Ok(DecoderIoSchema {
        input_ids_name,
        encoder_hidden_states_name,
        encoder_attention_mask_ty,
        has_use_cache_branch,
        use_cache_branch_rank,
        kv_inputs,
        logits_output_name,
    })
}

fn build_ones_mask_tensor(ty: TensorElementType, seq_len: usize) -> Result<DynValue, AsrError> {
    let dyn_val = match ty {
        TensorElementType::Int32 => Tensor::from_array(([1usize, seq_len], vec![1i32; seq_len]))
            .map_err(|e| AsrError::Inference(format!("failed to create i32 attention_mask: {e}")))?
            .into_dyn(),
        TensorElementType::Float32 => {
            Tensor::from_array(([1usize, seq_len], vec![1.0f32; seq_len]))
                .map_err(|e| {
                    AsrError::Inference(format!("failed to create f32 attention_mask: {e}"))
                })?
                .into_dyn()
        }
        _ => Tensor::from_array(([1usize, seq_len], vec![1i64; seq_len]))
            .map_err(|e| AsrError::Inference(format!("failed to create i64 attention_mask: {e}")))?
            .into_dyn(),
    };
    Ok(dyn_val)
}

fn argmax_last_step_logits(shape: &[i64], data: &[f32]) -> Result<i64, AsrError> {
    let vocab_i64 = shape
        .last()
        .copied()
        .ok_or_else(|| AsrError::Inference("decoder logits tensor has empty shape".into()))?;
    let vocab_size = usize::try_from(vocab_i64).map_err(|_| {
        AsrError::Inference(format!(
            "invalid decoder logits vocab dimension {vocab_i64}"
        ))
    })?;
    if vocab_size == 0 || data.len() < vocab_size {
        return Err(AsrError::Inference(format!(
            "decoder logits buffer too small (len={}, vocab_size={vocab_size})",
            data.len()
        )));
    }
    let last_row = &data[data.len() - vocab_size..];
    let mut best_idx: Option<usize> = None;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in last_row.iter().enumerate() {
        if val.is_finite() && (best_idx.is_none() || val > best_val) {
            best_val = val;
            best_idx = Some(idx);
        }
    }
    let idx = best_idx
        .ok_or_else(|| AsrError::Inference("decoder logits contained no finite values".into()))?;
    Ok(idx as i64)
}

// ============================================================================
// Resident Lazy-Loading / Idle-Unloading Moonshine ONNX ASR Engine
// ============================================================================

struct LoadedMoonshineState {
    encoder: Session,
    decoder: Session,
    encoder_schema: EncoderIoSchema,
    decoder_schema: DecoderIoSchema,
    tokenizer: HfTokenizer,
    last_used: Instant,
}

enum LoadedAsrSlot {
    Moonshine(Box<LoadedMoonshineState>),
    #[cfg(test)]
    MockLoaded {
        last_used: Instant,
    },
}

impl LoadedAsrSlot {
    fn last_used(&self) -> Instant {
        match self {
            Self::Moonshine(state) => state.last_used,
            #[cfg(test)]
            Self::MockLoaded { last_used } => *last_used,
        }
    }
}

/// Lazy-loading, zero-RAM-when-idle resident local Moonshine ONNX STT engine.
///
/// Consumes `0 MiB` of model RAM at startup: [`OnnxAsrEngine::new`] never initializes ORT or
/// reads `tokenizer.json`. Encoder/decoder sessions load on first capture or transcription and are
/// automatically unloaded by [`OnnxAsrEngine::unload_if_idle`] after `idle_unload_secs`.
pub struct OnnxAsrEngine {
    models_dir: PathBuf,
    ort_dylib_path: PathBuf,
    idle_unload_secs: u64,
    intra_threads: usize,
    loaded: AtomicBool,
    basic_decoder: AtomicBool,
    state: Mutex<Option<LoadedAsrSlot>>,
    load_failure: Mutex<Option<(Instant, String)>>,
    load_failure_cooldown: Duration,
}

fn pcm_audio(pcm: &[i16]) -> LoadedWavAudio {
    LoadedWavAudio {
        samples: pcm.iter().map(|&sample| sample as f32 / 32768.0).collect(),
        audio_duration_ms: Some(crate::audio::pcm_duration_ms(
            pcm.len(),
            TARGET_SAMPLE_RATE_HZ,
        )),
    }
}

// ORT 1.25.1 and 1.26.0 can reject Moonshine's quantized decoder in an
// extended graph rewrite. Avoid the pass only on this specific failure and
// remember a successful fallback across idle unloads of this engine.
fn load_moonshine_decoder<T>(
    basic: &AtomicBool,
    mut load: impl FnMut(GraphOptimizationLevel) -> Result<T, AsrError>,
) -> Result<T, AsrError> {
    if basic.load(Ordering::Relaxed) {
        return load(GraphOptimizationLevel::Level1);
    }
    match load(GraphOptimizationLevel::Level3) {
        Err(AsrError::OrtInit(message))
            if message.contains("TransposeDQWeightsForMatMulNBits")
                && message.contains("Missing required scale") =>
        {
            warn!("ONNX Runtime rejected the Moonshine int8 graph rewrite, retrying the decoder with basic optimization");
            let decoder = load(GraphOptimizationLevel::Level1)?;
            basic.store(true, Ordering::Relaxed);
            Ok(decoder)
        }
        result => result,
    }
}

impl fmt::Debug for OnnxAsrEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OnnxAsrEngine")
            .field("models_dir", &self.models_dir)
            .field("ort_dylib_path", &self.ort_dylib_path)
            .field("idle_unload_secs", &self.idle_unload_secs)
            .field("intra_threads", &self.intra_threads)
            .field("loaded", &self.is_loaded())
            .finish()
    }
}

impl OnnxAsrEngine {
    /// Creates a lazy [`OnnxAsrEngine`] without loading ONNX Runtime or any model files.
    pub fn new(
        models_dir: PathBuf,
        ort_dylib_path: PathBuf,
        idle_unload_secs: u64,
        intra_threads: usize,
    ) -> Self {
        let effective_idle = if idle_unload_secs == 0 {
            0
        } else {
            idle_unload_secs.clamp(MIN_ASR_IDLE_UNLOAD_SECS, MAX_ASR_IDLE_UNLOAD_SECS)
        };
        let effective_threads = intra_threads.clamp(MIN_ASR_INTRA_THREADS, MAX_ASR_INTRA_THREADS);
        Self {
            models_dir,
            ort_dylib_path,
            idle_unload_secs: effective_idle,
            intra_threads: effective_threads,
            loaded: AtomicBool::new(false),
            basic_decoder: AtomicBool::new(false),
            state: Mutex::new(None),
            load_failure: Mutex::new(None),
            load_failure_cooldown: LOAD_FAILURE_COOLDOWN,
        }
    }

    /// Returns the configured local ASR models directory.
    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    fn encoder_path(&self) -> PathBuf {
        self.models_dir.join(MOONSHINE_ENCODER_FILENAME)
    }

    fn decoder_path(&self) -> PathBuf {
        self.models_dir.join(MOONSHINE_DECODER_FILENAME)
    }

    fn tokenizer_path(&self) -> PathBuf {
        self.models_dir.join(MOONSHINE_TOKENIZER_FILENAME)
    }

    /// Returns `true` when all 3 required Moonshine ONNX artifacts exist as non-empty regular
    /// non-symlink files inside `models_dir`.
    pub fn is_installed(&self) -> bool {
        is_non_empty_regular_non_symlink_file(&self.encoder_path())
            && is_non_empty_regular_non_symlink_file(&self.decoder_path())
            && is_non_empty_regular_non_symlink_file(&self.tokenizer_path())
    }

    /// Returns `true` when Moonshine encoder/decoder ONNX sessions are currently resident in RAM.
    pub fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Acquire)
    }

    fn is_in_load_failure_backoff(&self, now: Instant) -> Option<String> {
        let guard = match self.load_failure.try_lock() {
            Ok(g) => g,
            Err(TryLockError::WouldBlock) | Err(TryLockError::Poisoned(_)) => return None,
        };
        guard.as_ref().and_then(|(failed_at, reason)| {
            if now.saturating_duration_since(*failed_at) < self.load_failure_cooldown {
                Some(reason.clone())
            } else {
                None
            }
        })
    }

    fn record_load_failure(&self, reason: String) {
        if let Ok(mut guard) = self.load_failure.lock() {
            *guard = Some((Instant::now(), reason));
        }
    }

    fn clear_load_failure(&self) {
        if let Ok(mut guard) = self.load_failure.lock() {
            *guard = None;
        }
    }

    fn load_sessions(&self) -> Result<LoadedMoonshineState, AsrError> {
        let encoder_path = self.encoder_path();
        let decoder_path = self.decoder_path();
        let tokenizer_path = self.tokenizer_path();

        validate_model_file_path(&encoder_path, "Moonshine encoder ONNX model")?;
        validate_model_file_path(&decoder_path, "Moonshine decoder ONNX model")?;
        validate_model_file_path(&tokenizer_path, "Moonshine tokenizer.json")?;

        let tokenizer = HfTokenizer::from_file(&tokenizer_path)?;
        ensure_ort_initialized(&self.ort_dylib_path).map_err(AsrError::OrtInit)?;

        let threads = self.intra_threads.max(1);
        let encoder = Session::builder()
            .map_err(|e| AsrError::OrtInit(e.to_string()))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| AsrError::OrtInit(e.to_string()))?
            .with_intra_threads(threads)
            .map_err(|e| AsrError::OrtInit(e.to_string()))?
            .with_inter_threads(1)
            .map_err(|e| AsrError::OrtInit(e.to_string()))?
            .with_parallel_execution(false)
            .map_err(|e| AsrError::OrtInit(e.to_string()))?
            .commit_from_file(&encoder_path)
            .map_err(|e| {
                AsrError::OrtInit(format!(
                    "failed to load Moonshine encoder {}: {e}",
                    encoder_path.display()
                ))
            })?;

        let decoder = load_moonshine_decoder(&self.basic_decoder, |level| {
            Session::builder()
                .map_err(|e| AsrError::OrtInit(e.to_string()))?
                .with_optimization_level(level)
                .map_err(|e| AsrError::OrtInit(e.to_string()))?
                .with_intra_threads(threads)
                .map_err(|e| AsrError::OrtInit(e.to_string()))?
                .with_inter_threads(1)
                .map_err(|e| AsrError::OrtInit(e.to_string()))?
                .with_parallel_execution(false)
                .map_err(|e| AsrError::OrtInit(e.to_string()))?
                .commit_from_file(&decoder_path)
                .map_err(|e| {
                    AsrError::OrtInit(format!(
                        "failed to load Moonshine decoder {}: {e}",
                        decoder_path.display()
                    ))
                })
        })?;

        let encoder_schema = inspect_encoder_io(&encoder)?;
        let decoder_schema = inspect_decoder_io(&decoder)?;

        info!(
            models_dir = %self.models_dir.display(),
            intra_threads = threads,
            vocab_size = tokenizer.vocab_size(),
            kv_tensors = decoder_schema.kv_inputs.len(),
            has_use_cache_branch = decoder_schema.has_use_cache_branch,
            encoder_attention_mask = encoder_schema.attention_mask_ty.is_some(),
            "loaded warm resident local Moonshine ONNX ASR sessions"
        );

        Ok(LoadedMoonshineState {
            encoder,
            decoder,
            encoder_schema,
            decoder_schema,
            tokenizer,
            last_used: Instant::now(),
        })
    }

    /// Runs blocking local ONNX transcription on `wav_path` (intended for `spawn_blocking`).
    pub fn transcribe_blocking(&self, wav_path: &Path) -> Result<AsrResult, AsrError> {
        self.transcribe_blocking_inner(wav_path, None, &Default::default())
    }

    /// Runs blocking local ONNX transcription on `wav_path` with a cooperative `deadline`
    /// checked before session load, before encoder execution, and before each autoregressive
    /// decode step so timed-out calls release the session mutex promptly.
    pub fn transcribe_blocking_with_deadline(
        &self,
        wav_path: &Path,
        deadline: Instant,
        timeout_secs: u64,
    ) -> Result<AsrResult, AsrError> {
        self.transcribe_blocking_inner(
            wav_path,
            Some((deadline, timeout_secs)),
            &Default::default(),
        )
    }

    pub(super) fn transcribe_blocking_inner(
        &self,
        wav_path: &Path,
        deadline: Option<(Instant, u64)>,
        run: &crate::ort_runtime::InferenceRun,
    ) -> Result<AsrResult, AsrError> {
        let started = Instant::now();
        check_deadline(deadline)?;
        let mut loaded_audio = load_wav_16k_mono(wav_path)?;
        prepare_command(&mut loaded_audio.samples);
        self.transcribe_samples(loaded_audio, started, deadline, run)
    }

    pub(super) fn transcribe_command_samples(
        &self,
        pcm: &[i16],
        deadline: (Instant, u64),
        run: &crate::ort_runtime::InferenceRun,
    ) -> Result<AsrResult, AsrError> {
        let started = Instant::now();
        check_deadline(Some(deadline))?;
        if pcm.len() > MAX_AUDIO_SAMPLES {
            return Err(AsrError::RecordingTooLong);
        }
        let mut audio = pcm_audio(pcm);
        prepare_command(&mut audio.samples);
        self.transcribe_samples(audio, started, Some(deadline), run)
    }

    /// Decode a short, locally captured answer without writing audio or invoking external ASR.
    pub fn transcribe_review(&self, pcm: &[i16]) -> Result<AsrResult, AsrError> {
        self.transcribe_short_local(pcm, &Default::default())
    }

    pub(crate) fn transcribe_short_local(
        &self,
        pcm: &[i16],
        run: &crate::ort_runtime::InferenceRun,
    ) -> Result<AsrResult, AsrError> {
        if !(MIN_AUDIO_SAMPLES..=4 * TARGET_SAMPLE_RATE_HZ as usize).contains(&pcm.len()) {
            return Err(AsrError::EmptyTranscript);
        }
        let started = Instant::now();
        let audio = pcm_audio(pcm);
        self.transcribe_samples(
            audio,
            started,
            Some((started + Duration::from_secs(3), 3)),
            run,
        )
    }

    fn ensure_loaded(&self, slot: &mut Option<LoadedAsrSlot>) -> Result<(), AsrError> {
        if slot.is_none() {
            if let Some(reason) = self.is_in_load_failure_backoff(Instant::now()) {
                return Err(AsrError::OrtInit(format!(
                    "ONNX ASR session load paused during failure cooldown: {reason}"
                )));
            }
            let loaded_state = match self.load_sessions() {
                Ok(state) => {
                    self.clear_load_failure();
                    state
                }
                Err(err) => {
                    warn!(
                        models_dir = %self.models_dir.display(),
                        cooldown_secs = self.load_failure_cooldown.as_secs(),
                        error = %err,
                        "local Moonshine ONNX ASR session load failed; entering cooldown"
                    );
                    self.record_load_failure(err.to_string());
                    return Err(err);
                }
            };
            *slot = Some(LoadedAsrSlot::Moonshine(Box::new(loaded_state)));
            self.loaded.store(true, Ordering::Release);
        }

        Ok(())
    }

    /// Warm the recognizer without capturing audio, waiting on a running
    /// decode, or invoking a fallback. Real recognition retains its deadline.
    pub(super) fn prewarm(&self) -> Result<(), AsrError> {
        let Ok(mut slot) = self.state.try_lock() else {
            return Ok(());
        };
        match slot.as_mut() {
            Some(LoadedAsrSlot::Moonshine(state)) => state.last_used = Instant::now(),
            #[cfg(test)]
            Some(LoadedAsrSlot::MockLoaded { last_used }) => *last_used = Instant::now(),
            None if self.is_installed() => self.ensure_loaded(&mut slot)?,
            None => {}
        }
        Ok(())
    }

    fn transcribe_samples(
        &self,
        loaded_audio: LoadedWavAudio,
        started: Instant,
        deadline: Option<(Instant, u64)>,
        run: &crate::ort_runtime::InferenceRun,
    ) -> Result<AsrResult, AsrError> {
        check_deadline(deadline)?;

        let mut guard = self
            .state
            .lock()
            .map_err(|_| AsrError::Inference("ONNX ASR session mutex poisoned".into()))?;
        check_deadline(deadline)?;

        self.ensure_loaded(&mut guard)?;
        let Some(LoadedAsrSlot::Moonshine(loaded)) = guard.as_mut() else {
            return Err(AsrError::Inference(
                "ONNX ASR session unexpectedly unavailable after load".into(),
            ));
        };

        let options = run.options().map_err(AsrError::Inference)?;
        let transcript = run_moonshine_inference(loaded, loaded_audio.samples, deadline, &options)?;
        loaded.last_used = Instant::now();

        let cleaned = clean_transcript(&transcript);
        if cleaned.is_empty() {
            return Err(AsrError::EmptyTranscript);
        }

        let latency_asr_ms = started.elapsed().as_millis() as i64;
        debug!(
            latency_asr_ms,
            audio_duration_ms = ?loaded_audio.audio_duration_ms,
            chars = cleaned.len(),
            "local Moonshine ONNX ASR transcription complete"
        );

        Ok(AsrResult {
            transcript_raw: cleaned,
            latency_asr_ms,
            audio_duration_ms: loaded_audio.audio_duration_ms,
        })
    }

    /// Unloads resident encoder/decoder ONNX sessions and trims glibc heap pages back to the OS
    /// if idle for at least `idle_unload_secs`. Never blocks an active transcription (`try_lock`).
    pub fn unload_if_idle(&self) -> bool {
        self.unload_if_idle_at(Instant::now())
    }

    fn unload_if_idle_at(&self, now: Instant) -> bool {
        if self.idle_unload_secs == 0 {
            return false;
        }
        let mut guard = match self.state.try_lock() {
            Ok(g) => g,
            Err(TryLockError::WouldBlock) | Err(TryLockError::Poisoned(_)) => return false,
        };
        let should_unload = guard
            .as_ref()
            .is_some_and(|slot| is_idle_expired(slot.last_used(), self.idle_unload_secs, now));
        if should_unload {
            *guard = None;
            self.loaded.store(false, Ordering::Release);
            drop(guard);
            trim_glibc_heap();
            info!(
                idle_unload_secs = self.idle_unload_secs,
                "unloaded idle local ONNX ASR sessions to reclaim RAM"
            );
            true
        } else {
            false
        }
    }

    /// Spawns a background idle reaper polling every 30 seconds to call [`Self::unload_if_idle`]
    /// on a blocking worker thread until `shutdown` is cancelled.
    pub fn spawn_idle_reaper(
        self: &Arc<Self>,
        shutdown: CancellationToken,
    ) -> tokio::task::JoinHandle<()> {
        let this = Arc::clone(self);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(IDLE_REAPER_POLL_SECS));
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            ticker.tick().await;
            loop {
                tokio::select! {
                    biased;
                    _ = shutdown.cancelled() => break,
                    _ = ticker.tick() => {
                        let engine = Arc::clone(&this);
                        let _ = tokio::task::spawn_blocking(move || {
                            let _ = engine.unload_if_idle();
                        })
                        .await;
                    }
                }
            }
        })
    }

    #[cfg(test)]
    pub(crate) fn install_mock_loaded_for_test(&self, last_used: Instant) {
        let mut guard = self.state.lock().unwrap();
        *guard = Some(LoadedAsrSlot::MockLoaded { last_used });
        self.loaded.store(true, Ordering::Release);
    }
}

#[inline]
fn check_deadline(deadline: Option<(Instant, u64)>) -> Result<(), AsrError> {
    if let Some((limit, timeout_secs)) = deadline {
        if Instant::now() >= limit {
            return Err(AsrError::Timeout(timeout_secs));
        }
    }
    Ok(())
}

/// Returns `true` when `spec`'s KV-cache slot must be refreshed on decode `step`:
/// - Step 0 (`use_cache_branch = false`): refreshes BOTH decoder self-attention AND encoder
///   cross-attention KV states.
/// - Step >= 1 (`use_cache_branch = true`): refreshes ONLY decoder self-attention KV states,
///   keeping step-0 encoder cross-attention KV states untouched.
#[inline]
pub(crate) fn should_update_kv_slot(step: usize, spec: &KvInputSpec) -> bool {
    step == 0 || !spec.is_encoder
}

/// Applies one decode step's merged-decoder KV-cache updates across `slots`.
pub(crate) fn apply_kv_cache_updates<V, F>(
    step: usize,
    specs: &[KvInputSpec],
    slots: &mut [V],
    mut take_present: F,
) where
    F: FnMut(&str) -> Option<V>,
{
    for (spec, slot) in specs.iter().zip(slots.iter_mut()) {
        if should_update_kv_slot(step, spec) {
            if let Some(updated) = take_present(spec.output_name.as_str()) {
                *slot = updated;
            }
        }
    }
}

fn run_moonshine_inference(
    loaded: &mut LoadedMoonshineState,
    samples_16k: Vec<f32>,
    deadline: Option<(Instant, u64)>,
    options: &ort::session::RunOptions,
) -> Result<String, AsrError> {
    check_deadline(deadline)?;
    let num_samples = samples_16k.len();
    let audio_secs = (num_samples as f64) / f64::from(TARGET_SAMPLE_RATE_HZ);
    let max_tokens = compute_max_tokens(audio_secs);

    // 1. Run audio encoder -> `encoder_hidden_states`.
    let input_values = Tensor::from_array(([1usize, num_samples], samples_16k))
        .map_err(|e| AsrError::Inference(format!("failed to build encoder input tensor: {e}")))?;

    let enc_attn_mask = match loaded.encoder_schema.attention_mask_ty {
        Some(ty) => Some(build_ones_mask_tensor(ty, num_samples)?),
        None => None,
    };

    let mut enc_inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = Vec::with_capacity(2);
    enc_inputs.push((
        Cow::Borrowed(loaded.encoder_schema.input_values_name.as_str()),
        SessionInputValue::from(&input_values),
    ));
    if let Some(ref mask) = enc_attn_mask {
        enc_inputs.push((
            Cow::Borrowed("attention_mask"),
            SessionInputValue::from(mask),
        ));
    }

    let encoder_hidden_states = {
        let mut enc_outputs = loaded
            .encoder
            .run_with_options(enc_inputs, options)
            .map_err(|e| AsrError::Inference(format!("Moonshine encoder run failed: {e}")))?;
        enc_outputs
            .remove(loaded.encoder_schema.output_name.as_str())
            .or_else(|| {
                let first_key = enc_outputs.keys().next().map(str::to_string);
                first_key.and_then(|k| enc_outputs.remove(k))
            })
            .ok_or_else(|| {
                AsrError::Inference("Moonshine encoder produced no hidden state output".into())
            })?
    };

    let enc_seq_len = encoder_hidden_states
        .dtype()
        .tensor_shape()
        .and_then(|dims| dims.get(1).copied())
        .filter(|&d| d > 0)
        .and_then(|d| usize::try_from(d).ok())
        .unwrap_or(1);

    let dec_encoder_mask = match loaded.decoder_schema.encoder_attention_mask_ty {
        Some(ty) => Some(build_ones_mask_tensor(ty, enc_seq_len)?),
        None => None,
    };

    // 2. Initialize empty step-0 KV cache tensors `[1, num_heads, 0, head_dim]`.
    let mut kv_cache: Vec<DynValue> = Vec::with_capacity(loaded.decoder_schema.kv_inputs.len());
    for spec in &loaded.decoder_schema.kv_inputs {
        let empty = Tensor::from_array((
            [1usize, spec.num_heads, 0usize, spec.head_dim],
            Vec::<f32>::new(),
        ))
        .map_err(|e| {
            AsrError::Inference(format!(
                "failed to allocate empty KV tensor '{}': {e}",
                spec.input_name
            ))
        })?
        .into_dyn();
        kv_cache.push(empty);
    }

    // 3. Greedy autoregressive decode loop with merged KV cache + repetition guard.
    let bos_token_id = loaded.tokenizer.bos_token_id();
    let eos_token_id = loaded.tokenizer.eos_token_id();
    let mut current_token = bos_token_id;
    let mut generated_tokens: Vec<i64> = Vec::with_capacity(max_tokens.min(128));

    for step in 0..max_tokens {
        check_deadline(deadline)?;
        let input_ids = Tensor::from_array(([1usize, 1usize], vec![current_token]))
            .map_err(|e| AsrError::Inference(format!("failed to create input_ids tensor: {e}")))?;

        let use_cache = step > 0;
        let use_cache_tensor = if loaded.decoder_schema.has_use_cache_branch {
            let tensor = if loaded.decoder_schema.use_cache_branch_rank == 0 {
                Tensor::from_array(((), vec![use_cache]))
            } else {
                Tensor::from_array(([1usize], vec![use_cache]))
            }
            .map_err(|e| {
                AsrError::Inference(format!("failed to create use_cache_branch tensor: {e}"))
            })?;
            Some(tensor)
        } else {
            None
        };

        let mut dec_inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(loaded.decoder_schema.kv_inputs.len() + 4);
        dec_inputs.push((
            Cow::Borrowed(loaded.decoder_schema.input_ids_name.as_str()),
            SessionInputValue::from(&input_ids),
        ));
        if let Some(ref enc_name) = loaded.decoder_schema.encoder_hidden_states_name {
            dec_inputs.push((
                Cow::Borrowed(enc_name.as_str()),
                SessionInputValue::from(&encoder_hidden_states),
            ));
        }
        if let Some(ref mask) = dec_encoder_mask {
            dec_inputs.push((
                Cow::Borrowed("encoder_attention_mask"),
                SessionInputValue::from(mask),
            ));
        }
        if let Some(ref uc) = use_cache_tensor {
            dec_inputs.push((
                Cow::Borrowed("use_cache_branch"),
                SessionInputValue::from(uc),
            ));
        }
        for (spec, kv_val) in loaded.decoder_schema.kv_inputs.iter().zip(kv_cache.iter()) {
            dec_inputs.push((
                Cow::Borrowed(spec.input_name.as_str()),
                SessionInputValue::from(kv_val),
            ));
        }

        let mut dec_outputs = loaded
            .decoder
            .run_with_options(dec_inputs, options)
            .map_err(|e| {
                AsrError::Inference(format!("Moonshine decoder step {step} failed: {e}"))
            })?;

        let next_token = if let Some(logits_val) =
            dec_outputs.get(loaded.decoder_schema.logits_output_name.as_str())
        {
            let (shape, data) = logits_val.try_extract_tensor::<f32>().map_err(|e| {
                AsrError::Inference(format!("failed to extract decoder logits: {e}"))
            })?;
            argmax_last_step_logits(shape, data)?
        } else if let Some(logits_val) = dec_outputs.values().next() {
            let (shape, data) = logits_val.try_extract_tensor::<f32>().map_err(|e| {
                AsrError::Inference(format!("failed to extract fallback decoder logits: {e}"))
            })?;
            argmax_last_step_logits(shape, data)?
        } else {
            return Err(AsrError::Inference(
                "Moonshine decoder produced no logits output".into(),
            ));
        };

        if next_token == eos_token_id {
            return Ok(loaded.tokenizer.decode(&generated_tokens));
        }

        generated_tokens.push(next_token);
        if has_repetition_loop(&generated_tokens) {
            debug!(
                step,
                tokens = generated_tokens.len(),
                "discarding incomplete Moonshine decode due to repetition guard"
            );
            return Err(AsrError::IncompleteTranscript);
        }

        // Step 0 caches BOTH decoder self-attention AND encoder cross-attention KV states.
        // Step >= 1 updates ONLY decoder self-attention KV states so step-0 encoder KV stays exact.
        apply_kv_cache_updates(
            step,
            &loaded.decoder_schema.kv_inputs,
            &mut kv_cache,
            |name| dec_outputs.remove(name),
        );

        current_token = next_token;
    }

    // Exhaustion is not an end-of-speech token. The missing tail could
    // contain a correction or a withdrawal.
    Err(AsrError::IncompleteTranscript)
}

#[inline]
fn is_idle_expired(last_used: Instant, idle_unload_secs: u64, now: Instant) -> bool {
    idle_unload_secs > 0
        && now.saturating_duration_since(last_used) >= Duration::from_secs(idle_unload_secs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoder_reuses_only_a_successful_graph_rewrite_fallback() {
        let basic = AtomicBool::new(false);
        let rewrite_error = || {
            AsrError::OrtInit(
                "qdq_actions.cc:136 TransposeDQWeightsForMatMulNBits Missing required scale".into(),
            )
        };
        let mut calls = 0;
        let result: Result<(), _> = load_moonshine_decoder(&basic, |level| {
            calls += 1;
            if matches!(level, GraphOptimizationLevel::Level3) {
                Err(rewrite_error())
            } else {
                Err(AsrError::OrtInit("broken file".into()))
            }
        });
        assert!(matches!(result, Err(AsrError::OrtInit(s)) if s=="broken file"));
        assert_eq!(calls, 2);
        assert!(!basic.load(Ordering::Relaxed));
        for expected_calls in [2, 1] {
            let mut attempts = 0;
            load_moonshine_decoder(&basic, |level| {
                attempts += 1;
                match level {
                    GraphOptimizationLevel::Level3 => Err(rewrite_error()),
                    GraphOptimizationLevel::Level1 => Ok(()),
                    _ => panic!("unexpected optimization level"),
                }
            })
            .unwrap();
            assert_eq!(attempts, expected_calls);
        }
    }

    #[test]
    fn decoder_does_not_downgrade_on_unrelated_errors() {
        let basic = AtomicBool::new(false);
        for message in [
            "invalid model",
            "Missing required scale",
            "TransposeDQWeightsForMatMulNBits",
        ] {
            let mut attempts = 0;
            let result: Result<(), _> = load_moonshine_decoder(&basic, |level| {
                attempts += 1;
                assert!(matches!(level, GraphOptimizationLevel::Level3));
                Err(AsrError::OrtInit(message.into()))
            });
            assert!(matches!(result, Err(AsrError::OrtInit(s)) if s==message));
            assert_eq!(attempts, 1);
            assert!(!basic.load(Ordering::Relaxed));
        }
    }

    fn make_temp_dir(prefix: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_wav_i16_channels(path: &Path, samples: &[i16], sample_rate: u32, channels: u16) {
        let spec = hound::WavSpec {
            channels,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(path, spec).unwrap();
        for &s in samples {
            writer.write_sample(s).unwrap();
        }
        writer.finalize().unwrap();
    }

    fn write_wav_f32_channels(path: &Path, samples: &[f32], sample_rate: u32, channels: u16) {
        let spec = hound::WavSpec {
            channels,
            sample_rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut writer = hound::WavWriter::create(path, spec).unwrap();
        for &s in samples {
            writer.write_sample(s).unwrap();
        }
        writer.finalize().unwrap();
    }

    #[test]
    fn capture_prewarm_refreshes_idle_time_without_blocking_a_busy_engine() {
        let engine = OnnxAsrEngine::new(PathBuf::from("/unused"), PathBuf::new(), 60, 2);
        let now = Instant::now();
        let stale = now.checked_sub(Duration::from_secs(1)).unwrap();
        engine.install_mock_loaded_for_test(stale);
        let busy = engine.state.lock().unwrap();
        engine.prewarm().unwrap();
        assert_eq!(busy.as_ref().unwrap().last_used(), stale);
        drop(busy);
        engine.prewarm().unwrap();
        assert!(engine.state.lock().unwrap().as_ref().unwrap().last_used() >= now);
        assert!(engine.unload_if_idle_at(Instant::now() + Duration::from_secs(61)));
    }

    #[test]
    fn model_specs_list_all_three_moonshine_base_artifacts() {
        let specs = asr_model_specs();
        assert_eq!(specs.len(), 3);
        assert_eq!(specs[0].filename, MOONSHINE_ENCODER_FILENAME);
        assert_eq!(specs[1].filename, MOONSHINE_DECODER_FILENAME);
        assert_eq!(specs[2].filename, MOONSHINE_TOKENIZER_FILENAME);
        for spec in specs {
            assert!(spec
                .url
                .starts_with("https://huggingface.co/onnx-community/moonshine-base-ONNX/"));
        }
    }

    #[test]
    fn wav_loader_16k_passthrough_and_48k_stereo_downsample() {
        let dir = make_temp_dir("orca-asr-wav");

        // 1. 16 kHz mono passthrough (0.1 s = 1600 samples)
        let wav_16k = dir.join("mono16k.wav");
        let pcm_16k: Vec<i16> = (0..1600)
            .map(|i| if (i & 1) == 0 { 16384 } else { -16384 })
            .collect();
        write_wav_i16_channels(&wav_16k, &pcm_16k, 16_000, 1);

        let loaded = load_wav_16k_mono(&wav_16k).expect("load 16k mono WAV");
        assert_eq!(loaded.samples.len(), 1600);
        assert_eq!(loaded.audio_duration_ms, Some(100));
        assert!((loaded.samples[0] - 0.5).abs() < 1e-4);
        assert!((loaded.samples[1] + 0.5).abs() < 1e-4);

        // 2. 48 kHz stereo -> 16 kHz mono (1.0 s = 48_000 frames -> 16_000 samples)
        let wav_48k = dir.join("stereo48k.wav");
        let mut interleaved = Vec::with_capacity(48_000 * 2);
        for _ in 0..48_000 {
            interleaved.push(0.6_f32); // L
            interleaved.push(0.2_f32); // R -> mono average = 0.4
        }
        write_wav_f32_channels(&wav_48k, &interleaved, 48_000, 2);

        let down = load_wav_16k_mono(&wav_48k).expect("resample 48k stereo -> 16k mono");
        assert_eq!(down.samples.len(), 16_000);
        assert_eq!(down.audio_duration_ms, Some(1000));
        assert!((down.samples[0] - 0.4).abs() < 1e-5);
        assert!((down.samples[8_000] - 0.4).abs() < 1e-5);
        assert!((down.samples[15_999] - 0.4).abs() < 1e-5);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wav_loader_rejects_short_clips_and_incomplete_commands_over_30_seconds() {
        let dir = make_temp_dir("orca-asr-wav-bounds");

        // 1. < 10 ms (< 160 samples @ 16 kHz) -> EmptyTranscript
        let short_wav = dir.join("short.wav");
        write_wav_i16_channels(&short_wav, &[1000i16; 159], 16_000, 1);
        let err = load_wav_16k_mono(&short_wav).unwrap_err();
        assert!(matches!(err, AsrError::EmptyTranscript));

        // 2. Exactly 30 seconds fits the graph. Even one more frame
        // must not be silently dropped, including before resampling.
        let long_wav = dir.join("long.wav");
        for rate in [16_000u32, 44_100, 48_000] {
            let mut pcm = vec![2048i16; 30 * rate as usize];
            write_wav_i16_channels(&long_wav, &pcm, rate, 1);
            let loaded = load_wav_16k_mono(&long_wav).unwrap();
            assert_eq!(loaded.samples.len(), MAX_AUDIO_SAMPLES);
            assert_eq!(loaded.audio_duration_ms, Some(30_000));
            pcm.push(2048);
            write_wav_i16_channels(&long_wav, &pcm, rate, 1);
            assert!(matches!(
                load_wav_16k_mono(&long_wav),
                Err(AsrError::RecordingTooLong)
            ));
        }

        // 3. Linear resampler also clamps > 30 s directly
        let big_48k = vec![0.25_f32; 48_000 * 35];
        let clamped = resample_linear_16k(&big_48k, 48_000);
        assert_eq!(clamped.len(), MAX_AUDIO_SAMPLES);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn leading_silence_keeps_all_speech_and_leaves_long_or_padded_input_intact() {
        let mut short = vec![0.25; 16_000];
        short[15_999] = -0.5;
        let raw = short.clone();
        prepare_command(&mut short);
        assert_eq!(&short[..2560], &[0.0; 2560]);
        assert_eq!(&short[2560..], raw);
        let padded = short.clone();
        prepare_command(&mut short);
        assert_eq!(short, padded);
        for mut original in [
            vec![0.0; 1600],
            vec![0.25; 40_001],
            vec![-0.1; MAX_AUDIO_SAMPLES],
        ] {
            let before = original.clone();
            prepare_command(&mut original);
            assert_eq!(original, before);
        }
    }

    #[test]
    fn compute_max_tokens_and_repetition_guard_behave_accurately() {
        // Dynamic budget: ceil(audio_secs * 6.0).clamp(16, 256)
        assert_eq!(compute_max_tokens(0.0), 16);
        assert_eq!(compute_max_tokens(-5.0), 16);
        assert_eq!(compute_max_tokens(f64::NAN), 16);
        assert_eq!(compute_max_tokens(1.0), 16);
        assert_eq!(compute_max_tokens(3.0), 18);
        assert_eq!(compute_max_tokens(10.0), 60);
        assert_eq!(compute_max_tokens(30.0), 180);
        assert_eq!(compute_max_tokens(60.0), 256);

        // Single-token repetition guard: 7 repeats OK, 8 repeats triggers.
        assert!(!has_repetition_loop(&[42; 7]));
        assert!(has_repetition_loop(&[42; 8]));
        assert!(has_repetition_loop(&[1, 2, 7, 7, 7, 7, 7, 7, 7, 7]));

        // 4-gram repetition guard: 2 consecutive repeats OK, 3 consecutive repeats triggers.
        assert!(!has_repetition_loop(&[10, 20, 30, 40, 10, 20, 30, 40]));
        assert!(has_repetition_loop(&[
            10, 20, 30, 40, 10, 20, 30, 40, 10, 20, 30, 40
        ]));
        assert!(has_repetition_loop(&[
            99, 10, 20, 30, 40, 10, 20, 30, 40, 10, 20, 30, 40
        ]));
        assert!(!has_repetition_loop(&[
            10, 20, 30, 40, 10, 20, 30, 41, 10, 20, 30, 40
        ]));
    }

    #[test]
    fn kv_input_introspection_supports_base_tiny_and_symbolic_dims() {
        // Moonshine Base explicit dims: 8 heads, 52 head_dim
        let base_dec =
            parse_kv_input_spec("past_key_values.0.decoder.key", Some(&[-1, 8, -1, 52])).unwrap();
        assert_eq!(base_dec.output_name, "present.0.decoder.key");
        assert!(!base_dec.is_encoder);
        assert_eq!(base_dec.num_heads, 8);
        assert_eq!(base_dec.head_dim, 52);

        // Moonshine Tiny explicit dims: 8 heads, 36 head_dim
        let tiny_enc =
            parse_kv_input_spec("past_key_values.5.encoder.value", Some(&[-1, 8, -1, 36])).unwrap();
        assert_eq!(tiny_enc.output_name, "present.5.encoder.value");
        assert!(tiny_enc.is_encoder);
        assert_eq!(tiny_enc.num_heads, 8);
        assert_eq!(tiny_enc.head_dim, 36);

        // Symbolic `-1` dims fall back cleanly to Moonshine Base defaults (8 / 52).
        let symbolic =
            parse_kv_input_spec("past_key_values.3.decoder.value", Some(&[-1, -1, -1, -1]))
                .unwrap();
        assert_eq!(symbolic.num_heads, DEFAULT_MOONSHINE_NUM_KV_HEADS);
        assert_eq!(symbolic.head_dim, DEFAULT_MOONSHINE_HEAD_DIM);

        // Non-KV inputs are ignored.
        assert!(parse_kv_input_spec("input_ids", Some(&[-1, -1])).is_none());
        assert!(parse_kv_input_spec("use_cache_branch", Some(&[1])).is_none());
    }

    #[test]
    fn onnx_engine_idle_unload_and_installed_detection() {
        let dir = make_temp_dir("orca-asr-idle");
        let engine = OnnxAsrEngine::new(dir.clone(), PathBuf::new(), 60, 4);
        assert!(!engine.is_installed());
        assert!(!engine.is_loaded());

        // Partial files -> still not installed.
        std::fs::write(dir.join(MOONSHINE_ENCODER_FILENAME), b"enc").unwrap();
        std::fs::write(dir.join(MOONSHINE_DECODER_FILENAME), b"dec").unwrap();
        assert!(!engine.is_installed());

        // Empty third file -> still not installed.
        std::fs::write(dir.join(MOONSHINE_TOKENIZER_FILENAME), b"").unwrap();
        assert!(!engine.is_installed());

        // All three non-empty regular files -> installed!
        std::fs::write(dir.join(MOONSHINE_TOKENIZER_FILENAME), b"{}").unwrap();
        assert!(engine.is_installed());

        // Simulate a freshly loaded session -> should NOT unload yet.
        let now = Instant::now();
        engine.install_mock_loaded_for_test(now);
        assert!(engine.is_loaded());
        assert!(!engine.unload_if_idle_at(now + Duration::from_secs(30)));
        assert!(engine.is_loaded());

        // Once idle >= 60 s -> unloads cleanly and clears loaded flag.
        assert!(engine.unload_if_idle_at(now + Duration::from_secs(60)));
        assert!(!engine.is_loaded());
        // Second call is an idempotent no-op.
        assert!(!engine.unload_if_idle_at(now + Duration::from_secs(120)));

        // `idle_unload_secs == 0` never unloads.
        let pinned = OnnxAsrEngine::new(dir.clone(), PathBuf::new(), 0, 4);
        pinned.install_mock_loaded_for_test(now);
        assert!(!pinned.unload_if_idle_at(now + Duration::from_secs(99_999)));
        assert!(pinned.is_loaded());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn argmax_last_step_logits_selects_highest_finite_token() {
        // Shape [1, 2, 4] -> last step slice is indices 4..8 -> max is 3.5 at token 2.
        let data = [99.0, 1.0, 2.0, 3.0, -1.0, 0.5, 3.5, f32::NAN];
        let tok = argmax_last_step_logits(&[1, 2, 4], &data).unwrap();
        assert_eq!(tok, 2);

        // All NaN -> error
        assert!(argmax_last_step_logits(&[1, 1, 2], &[f32::NAN, f32::NAN]).is_err());
    }

    #[test]
    fn wav_loader_supports_i24_and_i32_formats() {
        let dir = make_temp_dir("orca-asr-wav-int-depths");

        let wav_i24 = dir.join("mono24.wav");
        {
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: 16_000,
                bits_per_sample: 24,
                sample_format: hound::SampleFormat::Int,
            };
            let mut w = hound::WavWriter::create(&wav_i24, spec).unwrap();
            // 2^22 = half full scale (+0.5)
            for _ in 0..320 {
                w.write_sample(4_194_304i32).unwrap();
            }
            w.finalize().unwrap();
        }
        let loaded_24 = load_wav_16k_mono(&wav_i24).expect("load 24-bit WAV");
        assert_eq!(loaded_24.samples.len(), 320);
        assert!((loaded_24.samples[0] - 0.5).abs() < 1e-4);

        let wav_i32 = dir.join("mono32.wav");
        {
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: 16_000,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Int,
            };
            let mut w = hound::WavWriter::create(&wav_i32, spec).unwrap();
            // -2^30 = -0.5 full scale
            for _ in 0..320 {
                w.write_sample(-1_073_741_824i32).unwrap();
            }
            w.finalize().unwrap();
        }
        let loaded_32 = load_wav_16k_mono(&wav_i32).expect("load 32-bit WAV");
        assert_eq!(loaded_32.samples.len(), 320);
        assert!((loaded_32.samples[0] + 0.5).abs() < 1e-4);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn symlink_rejection_for_installed_models_and_wav_input() {
        use std::os::unix::fs::symlink;
        let dir = make_temp_dir("orca-asr-sec");

        let models_dir = dir.join("models");
        std::fs::create_dir_all(&models_dir).unwrap();
        std::fs::write(models_dir.join(MOONSHINE_ENCODER_FILENAME), b"enc").unwrap();
        std::fs::write(models_dir.join(MOONSHINE_DECODER_FILENAME), b"dec").unwrap();
        let real_tok = dir.join("outside_tok.json");
        std::fs::write(&real_tok, b"{}").unwrap();
        symlink(&real_tok, models_dir.join(MOONSHINE_TOKENIZER_FILENAME)).unwrap();

        let engine = OnnxAsrEngine::new(models_dir, PathBuf::new(), 300, 4);
        assert!(!engine.is_installed());

        // 3. `load_wav_16k_mono` rejects symlink WAVs and directories via `open_file_nofollow`.
        let real_wav = dir.join("real.wav");
        write_wav_i16_channels(&real_wav, &[500i16; 320], 16_000, 1);
        let link_wav = dir.join("link.wav");
        symlink(&real_wav, &link_wav).unwrap();
        let sym_err = load_wav_16k_mono(&link_wav).unwrap_err();
        assert!(matches!(sym_err, AsrError::SymlinkRejected(_)));

        let dir_wav = dir.join("dir.wav");
        std::fs::create_dir_all(&dir_wav).unwrap();
        let dir_err = load_wav_16k_mono(&dir_wav).unwrap_err();
        assert!(matches!(dir_err, AsrError::InvalidAudio(_)));

        let missing_err = load_wav_16k_mono(&dir.join("absent.wav")).unwrap_err();
        assert!(matches!(missing_err, AsrError::MissingAudioFile(_)));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn download_asr_models_rejects_symlinks_non_files_and_mismatched_files_offline() {
        let dir = make_temp_dir("orca-asr-dl-offline");

        // 1. Corrupt or custom files are left in place and never called verified.
        let ready_dir = dir.join("ready");
        std::fs::create_dir_all(&ready_dir).unwrap();
        std::fs::write(ready_dir.join(MOONSHINE_ENCODER_FILENAME), b"enc-v1").unwrap();
        std::fs::write(ready_dir.join(MOONSHINE_DECODER_FILENAME), b"dec-v1").unwrap();
        std::fs::write(ready_dir.join(MOONSHINE_TOKENIZER_FILENAME), b"tok-v1").unwrap();

        let err = download_asr_models(&ready_dir).await.unwrap_err();
        assert!(matches!(err, AsrError::Io(ref e) if e.kind()==std::io::ErrorKind::InvalidData));
        assert_eq!(
            std::fs::read(ready_dir.join(MOONSHINE_ENCODER_FILENAME)).unwrap(),
            b"enc-v1"
        );
        assert_eq!(
            std::fs::read(ready_dir.join(MOONSHINE_DECODER_FILENAME)).unwrap(),
            b"dec-v1"
        );
        assert_eq!(
            std::fs::read(ready_dir.join(MOONSHINE_TOKENIZER_FILENAME)).unwrap(),
            b"tok-v1"
        );

        // 2. Non-regular existing leaf destination (directory) is rejected before any download.
        let bad_leaf_dir = dir.join("bad-leaf");
        std::fs::create_dir_all(bad_leaf_dir.join(MOONSHINE_ENCODER_FILENAME)).unwrap();
        let err = download_asr_models(&bad_leaf_dir).await.unwrap_err();
        assert!(
            matches!(err, AsrError::Io(ref io_err) if io_err.kind() == std::io::ErrorKind::InvalidData),
            "expected InvalidData for directory destination, got {err:?}"
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            // 3. Symlinked models_dir is rejected fail-closed.
            let real_dir = dir.join("real-models");
            std::fs::create_dir_all(&real_dir).unwrap();
            let link_dir = dir.join("link-models");
            symlink(&real_dir, &link_dir).unwrap();
            let dir_sym_err = download_asr_models(&link_dir).await.unwrap_err();
            assert!(
                matches!(dir_sym_err, AsrError::SymlinkRejected(_)),
                "expected SymlinkRejected for symlink models_dir, got {dir_sym_err:?}"
            );

            // 4. Symlinked leaf destination inside real models_dir is rejected fail-closed.
            let leaf_sym_dir = dir.join("leaf-sym-models");
            std::fs::create_dir_all(&leaf_sym_dir).unwrap();
            let outside = dir.join("outside-file");
            std::fs::write(&outside, b"secret").unwrap();
            symlink(&outside, leaf_sym_dir.join(MOONSHINE_ENCODER_FILENAME)).unwrap();
            let leaf_sym_err = download_asr_models(&leaf_sym_dir).await.unwrap_err();
            assert!(
                matches!(leaf_sym_err, AsrError::SymlinkRejected(_)),
                "expected SymlinkRejected for symlink leaf, got {leaf_sym_err:?}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn merged_decoder_kv_cache_update_preserves_step0_encoder_kv_on_cached_steps() {
        use std::collections::HashMap;

        let specs = [
            parse_kv_input_spec("past_key_values.0.decoder.key", Some(&[-1, 8, -1, 52])).unwrap(),
            parse_kv_input_spec("past_key_values.0.decoder.value", Some(&[-1, 8, -1, 52])).unwrap(),
            parse_kv_input_spec("past_key_values.0.encoder.key", Some(&[-1, 8, -1, 52])).unwrap(),
            parse_kv_input_spec("past_key_values.0.encoder.value", Some(&[-1, 8, -1, 52])).unwrap(),
        ];

        let mut kv_slots = [
            "empty-dec-k".to_string(),
            "empty-dec-v".to_string(),
            "empty-enc-k".to_string(),
            "empty-enc-v".to_string(),
        ];

        // Step 0 (`use_cache_branch = false`): MUST update BOTH decoder AND encoder KV states.
        let mut step0_outputs = HashMap::from([
            ("present.0.decoder.key", "step0-dec-k".to_string()),
            ("present.0.decoder.value", "step0-dec-v".to_string()),
            ("present.0.encoder.key", "step0-enc-k".to_string()),
            ("present.0.encoder.value", "step0-enc-v".to_string()),
        ]);
        apply_kv_cache_updates(0, &specs, &mut kv_slots, |name| step0_outputs.remove(name));
        assert_eq!(
            kv_slots,
            ["step0-dec-k", "step0-dec-v", "step0-enc-k", "step0-enc-v"]
        );

        // Step 1 (`use_cache_branch = true`): MUST update ONLY decoder KV states and keep
        // step-0 encoder KV intact even if the merged decoder emits placeholder encoder tensors.
        let mut step1_outputs = HashMap::from([
            ("present.0.decoder.key", "step1-dec-k".to_string()),
            ("present.0.decoder.value", "step1-dec-v".to_string()),
            ("present.0.encoder.key", "garbage-enc-k".to_string()),
            ("present.0.encoder.value", "garbage-enc-v".to_string()),
        ]);
        apply_kv_cache_updates(1, &specs, &mut kv_slots, |name| step1_outputs.remove(name));
        assert_eq!(
            kv_slots,
            ["step1-dec-k", "step1-dec-v", "step0-enc-k", "step0-enc-v"]
        );

        // Step 2 (`use_cache_branch = true`): continues updating decoder KV only.
        let mut step2_outputs = HashMap::from([
            ("present.0.decoder.key", "step2-dec-k".to_string()),
            ("present.0.decoder.value", "step2-dec-v".to_string()),
            ("present.0.encoder.key", "garbage2-enc-k".to_string()),
            ("present.0.encoder.value", "garbage2-enc-v".to_string()),
        ]);
        apply_kv_cache_updates(2, &specs, &mut kv_slots, |name| step2_outputs.remove(name));
        assert_eq!(
            kv_slots,
            ["step2-dec-k", "step2-dec-v", "step0-enc-k", "step0-enc-v"]
        );
    }

    #[test]
    fn cooperative_deadline_returns_timeout_immediately_when_expired() {
        let dir = make_temp_dir("orca-asr-deadline");
        let wav = dir.join("clip.wav");
        write_wav_i16_channels(&wav, &[500i16; 320], 16_000, 1);

        let engine = OnnxAsrEngine::new(dir.clone(), PathBuf::new(), 300, 4);
        let expired = Instant::now() - Duration::from_secs(1);
        let err = engine
            .transcribe_blocking_with_deadline(&wav, expired, 7)
            .unwrap_err();
        assert!(matches!(err, AsrError::Timeout(7)));
        assert!(!engine.is_loaded());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
