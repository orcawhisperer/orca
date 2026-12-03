//! Local quantized ONNX embedding engine (`bge-small-en-v1.5` INT8), pure-Rust BERT
//! WordPiece tokenizer, IEEE-754 binary16 (`f16`) vector codec and cosine similarity,
//! deterministic content fingerprinting, Reciprocal Rank Fusion (RRF), and optional
//! model downloader.
//!
//! Designed for zero-RAM idle footprint: [`OnnxEmbedder::new`] never loads ONNX Runtime
//! or vocabulary tables until the first embedding request, and [`OnnxEmbedder::unload_if_idle`]
//! (paired with [`OnnxEmbedder::spawn_idle_reaper`]) drops the loaded session after the
//! configured idle timeout. When model files are absent, callers degrade gracefully to
//! lexical FTS5 search without error.

use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, TryLockError};
use std::time::{Duration, Instant};

use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use thiserror::Error;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use crate::wake::{ensure_ort_initialized, ModelDownloadSpec};

/// Default quantized ONNX embedding model filename (`BAAI/bge-small-en-v1.5` INT8).
pub const DEFAULT_EMBED_MODEL_FILENAME: &str = "bge-small-en-v1.5-int8.onnx";
/// Pinned SHA-256 hex digest for `Xenova/bge-small-en-v1.5/onnx/model_quantized.onnx`.
pub const DEFAULT_EMBED_MODEL_SHA256: &str =
    "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4";
/// Default BERT WordPiece vocabulary filename paired with the embedding model.
pub const DEFAULT_EMBED_VOCAB_FILENAME: &str = "bge-small-en-v1.5-vocab.txt";
/// Pinned SHA-256 hex digest for `Xenova/bge-small-en-v1.5/vocab.txt`.
pub const DEFAULT_EMBED_VOCAB_SHA256: &str =
    "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3";
/// Canonical model version tag persisted alongside stored vectors for cache invalidation.
pub const DEFAULT_EMBED_MODEL_VER: &str = "bge-small-en-v1.5-int8-v1";
/// Default embedding dimensionality for `bge-small-en-v1.5`.
pub const DEFAULT_EMBED_DIMS: usize = 384;
/// Default maximum WordPiece token sequence length (including `[CLS]` and `[SEP]`).
pub const DEFAULT_EMBED_MAX_SEQ_LEN: usize = 256;
/// Official BGE v1.5 retrieval instruction prepended to search queries (never to documents).
pub const DEFAULT_BGE_QUERY_PREFIX: &str =
    "Represent this sentence for searching relevant passages: ";
/// Standard Reciprocal Rank Fusion smoothing constant `k`.
pub const RRF_DEFAULT_K: f64 = 60.0;

/// Maximum accepted vocabulary file size (4 MiB).
const MAX_VOCAB_FILE_BYTES: u64 = 4 * 1024 * 1024;
/// Maximum accepted download size per embedding artifact (100 MiB).
const MAX_EMBED_DOWNLOAD_BYTES: u64 = 100 * 1024 * 1024;
/// Maximum Unicode characters per word before WordPiece falls back to `[UNK]`.
const WORDPIECE_MAX_CHARS_PER_WORD: usize = 100;
/// Polling cadence for [`OnnxEmbedder::spawn_idle_reaper`].
const IDLE_REAPER_POLL_SECS: u64 = 30;
/// Cooldown window after a fatal ONNX/vocab load failure before retrying session init.
const LOAD_FAILURE_COOLDOWN: Duration = Duration::from_secs(60);
/// Minimum allowed sequence length for [`WordPieceTokenizer::encode`].
const MIN_SEQ_LEN: usize = 4;
/// Maximum allowed sequence length for [`WordPieceTokenizer::encode`].
const MAX_SEQ_LEN: usize = 512;

/// Linux `O_NOFOLLOW` constant (architecture-dependent on Linux).
#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64"
    )
))]
const LINUX_O_NOFOLLOW: i32 = 0o100_000;
#[cfg(all(
    target_os = "linux",
    not(any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64"
    ))
))]
const LINUX_O_NOFOLLOW: i32 = 0o400_000;

/// Linux `O_NONBLOCK` constant so opening a FIFO never blocks before regular-file verification.
#[cfg(target_os = "linux")]
const LINUX_O_NONBLOCK: i32 = 0x800;

/// Linux `ELOOP` errno returned when opening a symlink with `O_NOFOLLOW`.
#[cfg(target_os = "linux")]
const LINUX_ELOOP: i32 = 40;

/// Errors produced by local embedding tokenization, inference, and model management.
#[derive(Debug, Error)]
pub enum EmbedError {
    #[error("embedding model unavailable: {0}")]
    MissingModel(String),
    #[error("invalid vocabulary: {0}")]
    InvalidVocab(String),
    #[error("symlink rejected: {0}")]
    SymlinkRejected(String),
    #[error("ONNX Runtime initialization failed: {0}")]
    OrtInit(String),
    #[error("embedding inference failed: {0}")]
    Inference(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("HTTP download error: {0}")]
    Http(String),
    #[error("SHA-256 checksum mismatch for '{filename}': expected {expected}, got {actual}")]
    ChecksumMismatch {
        filename: String,
        expected: String,
        actual: String,
    },
}

// ============================================================================
// Symlink & Secure File Helpers
// ============================================================================

/// Rejects any symlink along the path's existing ancestor components or at the leaf itself.
fn reject_symlink_ancestors_and_leaf(path: &Path) -> Result<(), EmbedError> {
    let mut prefix = PathBuf::new();
    for comp in path.components() {
        prefix.push(comp.as_os_str());
        match std::fs::symlink_metadata(&prefix) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(EmbedError::SymlinkRejected(format!(
                        "refusing symlink path component '{}'",
                        prefix.display()
                    )));
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(EmbedError::Io(err)),
        }
    }
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(EmbedError::SymlinkRejected(format!(
                    "refusing symlink path '{}'",
                    path.display()
                )));
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(EmbedError::Io(err)),
    }
    Ok(())
}

/// Opens a regular non-symlink file safely using `O_NOFOLLOW | O_NONBLOCK` on Linux.
fn open_regular_file_nofollow(path: &Path) -> Result<File, EmbedError> {
    reject_symlink_ancestors_and_leaf(path)?;
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(LINUX_O_NOFOLLOW | LINUX_O_NONBLOCK);
    }
    let file = match opts.open(path) {
        Ok(f) => f,
        #[cfg(target_os = "linux")]
        Err(err) if err.raw_os_error() == Some(LINUX_ELOOP) => {
            return Err(EmbedError::SymlinkRejected(format!(
                "refusing to follow symlink '{}'",
                path.display()
            )));
        }
        Err(err) => return Err(EmbedError::Io(err)),
    };
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(EmbedError::MissingModel(format!(
            "path '{}' is not a regular file",
            path.display()
        )));
    }
    Ok(file)
}

/// Fast non-opening validation that `path` exists as a regular file with no symlink ancestors.
fn is_regular_non_symlink_file(path: &Path) -> bool {
    if path.as_os_str().is_empty() {
        return false;
    }
    if reject_symlink_ancestors_and_leaf(path).is_err() {
        return false;
    }
    std::fs::symlink_metadata(path)
        .is_ok_and(|meta| meta.is_file() && !meta.file_type().is_symlink())
}

// ============================================================================
// Pure-Rust BERT WordPiece Tokenizer
// ============================================================================

/// Tokenized BERT model inputs ready for ONNX Runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedInput {
    pub input_ids: Vec<i64>,
    pub attention_mask: Vec<i64>,
    pub token_type_ids: Vec<i64>,
}

/// Pure-Rust BERT uncased BasicTokenizer + greedy longest-match WordPiece tokenizer.
#[derive(Debug, Clone)]
pub struct WordPieceTokenizer {
    vocab: HashMap<String, i64>,
    cls_id: i64,
    sep_id: i64,
    unk_id: i64,
    max_chars_per_word: usize,
}

impl WordPieceTokenizer {
    /// Loads a BERT `vocab.txt` file (one token per line), rejecting symlinks, non-regular
    /// files, and files larger than 4 MiB.
    pub fn from_vocab_file(path: &Path) -> Result<Self, EmbedError> {
        let file = match open_regular_file_nofollow(path) {
            Ok(f) => f,
            Err(EmbedError::MissingModel(msg)) => return Err(EmbedError::InvalidVocab(msg)),
            Err(err) => return Err(err),
        };
        let meta = file.metadata()?;
        if meta.len() > MAX_VOCAB_FILE_BYTES {
            return Err(EmbedError::InvalidVocab(format!(
                "vocab file '{}' ({} bytes) exceeds {} byte limit",
                path.display(),
                meta.len(),
                MAX_VOCAB_FILE_BYTES
            )));
        }
        let mut buf = Vec::with_capacity((meta.len() as usize).min(MAX_VOCAB_FILE_BYTES as usize));
        let mut bounded = file.take(MAX_VOCAB_FILE_BYTES + 1);
        bounded.read_to_end(&mut buf)?;
        if buf.len() as u64 > MAX_VOCAB_FILE_BYTES {
            return Err(EmbedError::InvalidVocab(format!(
                "vocab file '{}' exceeded {} byte limit while reading",
                path.display(),
                MAX_VOCAB_FILE_BYTES
            )));
        }
        let raw = String::from_utf8(buf).map_err(|err| {
            EmbedError::InvalidVocab(format!(
                "vocab file '{}' is not valid UTF-8: {err}",
                path.display()
            ))
        })?;
        Self::from_vocab_str(&raw)
    }

    /// Parses a BERT vocabulary string (one token per line, 0-based line index = token ID).
    pub fn from_vocab_str(raw: &str) -> Result<Self, EmbedError> {
        let mut vocab = HashMap::new();
        for (idx, line) in raw.lines().enumerate() {
            if !line.is_empty() {
                vocab.entry(line.to_string()).or_insert(idx as i64);
            }
        }
        if vocab.is_empty() {
            return Err(EmbedError::InvalidVocab("vocabulary is empty".into()));
        }
        let cls_id = *vocab
            .get("[CLS]")
            .ok_or_else(|| EmbedError::InvalidVocab("missing required [CLS] token".into()))?;
        let sep_id = *vocab
            .get("[SEP]")
            .ok_or_else(|| EmbedError::InvalidVocab("missing required [SEP] token".into()))?;
        let unk_id = *vocab
            .get("[UNK]")
            .ok_or_else(|| EmbedError::InvalidVocab("missing required [UNK] token".into()))?;

        Ok(Self {
            vocab,
            cls_id,
            sep_id,
            unk_id,
            max_chars_per_word: WORDPIECE_MAX_CHARS_PER_WORD,
        })
    }

    /// Returns the number of distinct entries in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Looks up a raw vocabulary token ID if present.
    pub fn token_id(&self, token: &str) -> Option<i64> {
        self.vocab.get(token).copied()
    }

    /// Encodes `text` into `[CLS] ... [SEP]` token IDs, attention mask, and zeroed token type IDs,
    /// cleanly clamped to `max_seq_len.clamp(4, 512)`.
    pub fn encode(&self, text: &str, max_seq_len: usize) -> EncodedInput {
        let limit = max_seq_len.clamp(MIN_SEQ_LEN, MAX_SEQ_LEN);
        let max_content = limit - 2;

        let basic_tokens = basic_tokenize(text);
        let mut content_ids = Vec::with_capacity(basic_tokens.len().min(max_content));
        let mut scratch = String::new();

        for token in &basic_tokens {
            if content_ids.len() >= max_content {
                break;
            }
            self.wordpiece_into(token, &mut content_ids, &mut scratch);
        }
        content_ids.truncate(max_content);

        let total_len = content_ids.len() + 2;
        let mut input_ids = Vec::with_capacity(total_len);
        input_ids.push(self.cls_id);
        input_ids.extend(content_ids);
        input_ids.push(self.sep_id);

        EncodedInput {
            input_ids,
            attention_mask: vec![1i64; total_len],
            token_type_ids: vec![0i64; total_len],
        }
    }

    fn wordpiece_into(&self, token: &str, out: &mut Vec<i64>, scratch: &mut String) {
        let char_count = token.chars().count();
        if char_count == 0 {
            return;
        }
        if char_count > self.max_chars_per_word {
            out.push(self.unk_id);
            return;
        }

        // Fast path: whole token is in vocabulary.
        if let Some(&id) = self.vocab.get(token) {
            out.push(id);
            return;
        }

        let boundaries: Vec<usize> = token
            .char_indices()
            .map(|(idx, _)| idx)
            .chain(std::iter::once(token.len()))
            .collect();
        let num_chars = boundaries.len() - 1;

        let mut start = 0usize;
        let mut sub_ids = Vec::new();
        let mut is_bad = false;

        while start < num_chars {
            let mut end = num_chars;
            let mut matched_id: Option<i64> = None;

            while start < end {
                let slice = &token[boundaries[start]..boundaries[end]];
                let key = if start > 0 {
                    scratch.clear();
                    scratch.push_str("##");
                    scratch.push_str(slice);
                    scratch.as_str()
                } else {
                    slice
                };
                if let Some(&id) = self.vocab.get(key) {
                    matched_id = Some(id);
                    break;
                }
                end -= 1;
            }

            if let Some(id) = matched_id {
                sub_ids.push(id);
                start = end;
            } else {
                is_bad = true;
                break;
            }
        }

        if is_bad {
            out.push(self.unk_id);
        } else {
            out.extend(sub_ids);
        }
    }
}

/// BERT-style BasicTokenizer: strips control/bidi characters, lowercases, separates CJK
/// ideographs, and splits on whitespace and ASCII/Unicode punctuation (keeping each punctuation
/// mark as a standalone token).
fn basic_tokenize(text: &str) -> Vec<String> {
    let mut cleaned = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch == '\0' || ch == '\u{FFFD}' || is_bidi_or_format_char(ch) {
            continue;
        }
        if ch.is_whitespace() {
            cleaned.push(' ');
            continue;
        }
        if ch.is_control() {
            continue;
        }
        if is_cjk_char(ch) {
            cleaned.push(' ');
            cleaned.push(ch);
            cleaned.push(' ');
            continue;
        }
        for lower in ch.to_lowercase() {
            if !is_combining_diacritic(lower) {
                cleaned.push(fold_latin_accent(lower));
            }
        }
    }

    let mut tokens = Vec::new();
    for raw_word in cleaned.split_whitespace() {
        let mut current = String::new();
        for ch in raw_word.chars() {
            if is_bert_punctuation(ch) {
                if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                }
                tokens.push(ch.to_string());
            } else {
                current.push(ch);
            }
        }
        if !current.is_empty() {
            tokens.push(current);
        }
    }
    tokens
}

#[inline]
fn is_bidi_or_format_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{00AD}'
            | '\u{061C}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
            | '\u{FEFF}'
    )
}

#[inline]
fn is_combining_diacritic(ch: char) -> bool {
    matches!(ch, '\u{0300}'..='\u{036F}')
}

/// Folds precomposed Latin-1 Supplement (`À..ÿ`), Latin Extended-A (`Ā..ž`), and common
/// European Latin diacritic letters to their base ASCII letters so BERT uncased WordPiece
/// tokenizes words like `"Résumé"`, `"José"`, and `"café"` cleanly instead of `[UNK]`.
#[inline]
fn fold_latin_accent(ch: char) -> char {
    match ch {
        // Latin-1 Supplement (U+00C0..=U+00FF)
        'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' => 'A',
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => 'a',
        'Ç' => 'C',
        'ç' => 'c',
        'È' | 'É' | 'Ê' | 'Ë' => 'E',
        'è' | 'é' | 'ê' | 'ë' => 'e',
        'Ì' | 'Í' | 'Î' | 'Ï' => 'I',
        'ì' | 'í' | 'î' | 'ï' => 'i',
        'Ð' => 'D',
        'ð' => 'd',
        'Ñ' => 'N',
        'ñ' => 'n',
        'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | 'Ø' => 'O',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' => 'o',
        'Ù' | 'Ú' | 'Û' | 'Ü' => 'U',
        'ù' | 'ú' | 'û' | 'ü' => 'u',
        'Ý' => 'Y',
        'ý' | 'ÿ' => 'y',
        // Latin Extended-A (U+0100..=U+017F) + Romanian S/T comma below
        'Ā' | 'Ă' | 'Ą' => 'A',
        'ā' | 'ă' | 'ą' => 'a',
        'Ć' | 'Ĉ' | 'Ċ' | 'Č' => 'C',
        'ć' | 'ĉ' | 'ċ' | 'č' => 'c',
        'Ď' | 'Đ' => 'D',
        'ď' | 'đ' => 'd',
        'Ē' | 'Ĕ' | 'Ė' | 'Ę' | 'Ě' => 'E',
        'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => 'e',
        'Ĝ' | 'Ğ' | 'Ġ' | 'Ģ' => 'G',
        'ĝ' | 'ğ' | 'ġ' | 'ģ' => 'g',
        'Ĥ' | 'Ħ' => 'H',
        'ĥ' | 'ħ' => 'h',
        'Ĩ' | 'Ī' | 'Ĭ' | 'Į' | 'İ' => 'I',
        'ĩ' | 'ī' | 'ĭ' | 'į' | 'ı' => 'i',
        'Ĵ' => 'J',
        'ĵ' => 'j',
        'Ķ' => 'K',
        'ķ' => 'k',
        'Ĺ' | 'Ļ' | 'Ľ' | 'Ŀ' | 'Ł' => 'L',
        'ĺ' | 'ļ' | 'ľ' | 'ŀ' | 'ł' => 'l',
        'Ń' | 'Ņ' | 'Ň' => 'N',
        'ń' | 'ņ' | 'ň' => 'n',
        'Ō' | 'Ŏ' | 'Ő' => 'O',
        'ō' | 'ŏ' | 'ő' => 'o',
        'Ŕ' | 'Ŗ' | 'Ř' => 'R',
        'ŕ' | 'ŗ' | 'ř' => 'r',
        'Ś' | 'Ŝ' | 'Ş' | 'Š' | '\u{0218}' => 'S',
        'ś' | 'ŝ' | 'ş' | 'š' | '\u{0219}' => 's',
        'Ţ' | 'Ť' | 'Ŧ' | '\u{021A}' => 'T',
        'ţ' | 'ť' | 'ŧ' | '\u{021B}' => 't',
        'Ũ' | 'Ū' | 'Ŭ' | 'Ů' | 'Ű' | 'Ų' => 'U',
        'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' => 'u',
        'Ŵ' => 'W',
        'ŵ' => 'w',
        'Ŷ' | 'Ÿ' => 'Y',
        'ŷ' => 'y',
        'Ź' | 'Ż' | 'Ž' => 'Z',
        'ź' | 'ż' | 'ž' => 'z',
        other => other,
    }
}

#[inline]
fn is_cjk_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B820..=0x2CEAF
            | 0xF900..=0xFAFF
            | 0x2F800..=0x2FA1F
    )
}

#[inline]
fn is_bert_punctuation(ch: char) -> bool {
    if ch.is_ascii_punctuation() {
        return true;
    }
    matches!(
        ch,
        '\u{00A1}'
            | '\u{00A7}'
            | '\u{00AB}'
            | '\u{00B6}'
            | '\u{00B7}'
            | '\u{00BB}'
            | '\u{00BF}'
            | '\u{2010}'..='\u{2027}'
            | '\u{2030}'..='\u{205E}'
            | '\u{2E00}'..='\u{2E7F}'
            | '\u{3001}'..='\u{303F}'
            | '\u{FE10}'..='\u{FE19}'
            | '\u{FE30}'..='\u{FE6B}'
            | '\u{FF01}'..='\u{FF0F}'
            | '\u{FF1A}'..='\u{FF20}'
            | '\u{FF3B}'..='\u{FF40}'
            | '\u{FF5B}'..='\u{FF65}'
    )
}

// ============================================================================
// Pure-Rust IEEE-754 f16 Codec, L2 Normalization, Cosine, Hashing & RRF
// ============================================================================

/// L2-normalizes `vec` in place using `f64` norm accumulation.
///
/// Returns `false` (leaving `vec` unchanged) if `vec` is empty, has zero norm, or contains
/// any non-finite (`NaN`/`±Inf`) element.
pub fn l2_normalize(vec: &mut [f32]) -> bool {
    if vec.is_empty() {
        return false;
    }
    let mut sum_sq = 0.0f64;
    for &v in vec.iter() {
        if !v.is_finite() {
            return false;
        }
        let vf = f64::from(v);
        sum_sq += vf * vf;
    }
    if !sum_sq.is_finite() || sum_sq <= 0.0 {
        return false;
    }
    let inv_norm = 1.0 / sum_sq.sqrt();
    if !inv_norm.is_finite() {
        return false;
    }
    for v in vec.iter_mut() {
        *v = (f64::from(*v) * inv_norm) as f32;
    }
    true
}

/// Converts an IEEE-754 `f32` into IEEE-754 binary16 (`f16`) raw bit representation
/// with round-to-nearest-even, handling normals, subnormals, signed zero, infinity, and NaN.
#[inline]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if frac != 0 {
            let payload = ((frac >> 13) as u16) & 0x03FF;
            return sign | 0x7E00 | payload;
        }
        return sign | 0x7C00;
    }

    let f16_exp = exp - 112;
    if f16_exp >= 31 {
        return sign | 0x7C00;
    }

    if f16_exp <= 0 {
        if f16_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - f16_exp) as u32;
        let shifted = mant >> shift;
        let remainder = mant & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let rounded = if remainder > half || (remainder == half && (shifted & 1) != 0) {
            shifted + 1
        } else {
            shifted
        };
        return sign | (rounded as u16);
    }

    let shifted = frac >> 13;
    let remainder = frac & 0x1FFF;
    let half = 0x1000;
    let mut exp_u16 = f16_exp as u16;
    let mut frac_u16 = shifted as u16;
    if remainder > half || (remainder == half && (frac_u16 & 1) != 0) {
        frac_u16 += 1;
        if frac_u16 == 0x0400 {
            frac_u16 = 0;
            exp_u16 += 1;
            if exp_u16 >= 31 {
                return sign | 0x7C00;
            }
        }
    }
    sign | (exp_u16 << 10) | frac_u16
}

/// Converts an IEEE-754 binary16 (`f16`) raw bit representation into an exact `f32`,
/// handling normals, subnormals, signed zero, infinity, and NaN.
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);

    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e: u32 = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        if frac == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (frac << 13)
        }
    } else {
        let f32_exp = exp + 112;
        sign | (f32_exp << 23) | (frac << 13)
    };

    f32::from_bits(f32_bits)
}

/// Encodes an `f32` vector into compact little-endian `f16` bytes (`2 * vec.len()` bytes),
/// safely clamping non-finite / out-of-range values to finite binary16 bounds.
pub fn encode_f16_le(vec: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vec.len() * 2);
    for &v in vec {
        let safe = if v.is_nan() {
            0.0f32
        } else {
            v.clamp(-65_504.0, 65_504.0)
        };
        out.extend_from_slice(&f32_to_f16_bits(safe).to_le_bytes());
    }
    out
}

/// Decodes little-endian `f16` bytes back into `f32` values. Returns `None` if `bytes.len()` is odd.
pub fn decode_f16_le(bytes: &[u8]) -> Option<Vec<f32>> {
    let (pairs, rem) = bytes.as_chunks::<2>();
    if !rem.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(pairs.len());
    for &pair in pairs {
        out.push(f16_bits_to_f32(u16::from_le_bytes(pair)));
    }
    Some(out)
}

/// Zero-allocation tight loop computing the dot product (cosine similarity on L2-normalized
/// vectors) between a query `f32` vector and a stored little-endian `f16` byte slice.
///
/// Returns `None` if lengths mismatch, `stored_f16_le` has odd byte length, or the accumulated
/// result is non-finite.
pub fn dot_f32_f16_le(query_unit: &[f32], stored_f16_le: &[u8]) -> Option<f32> {
    let (pairs, rem) = stored_f16_le.as_chunks::<2>();
    if !rem.is_empty() || pairs.len() != query_unit.len() {
        return None;
    }
    let mut acc = 0.0f32;
    for (&q, &pair) in query_unit.iter().zip(pairs.iter()) {
        let val = f16_bits_to_f32(u16::from_le_bytes(pair));
        acc += q * val;
    }
    if acc.is_finite() {
        Some(acc)
    } else {
        None
    }
}

/// Computes a deterministic 64-character lowercase SHA-256 hex content fingerprint (pure Rust,
/// zero external dependencies) so unchanged documents and memories are never re-embedded.
pub fn content_hash_hex(text: &str) -> String {
    sha256_hex(text.as_bytes())
}

/// Reciprocal Rank Fusion (RRF) over weighted ranked ID lists.
///
/// Each unique ID in a list at 0-based `rank` contributes `weight / (k + (rank + 1) as f64)`
/// (duplicates within the same list only take their best/earliest rank). Results are sorted
/// deterministically by fused score descending, then ID ascending, and truncated to `limit`.
pub fn rrf_fuse(lists: &[(&[String], f64)], k: f64, limit: usize) -> Vec<(String, f64)> {
    if limit == 0 || lists.is_empty() {
        return Vec::new();
    }
    let effective_k = if k.is_finite() && k >= 0.0 {
        k
    } else {
        RRF_DEFAULT_K
    };

    let mut scores: HashMap<String, f64> = HashMap::new();
    for &(list, weight) in lists {
        if !weight.is_finite() || weight <= 0.0 {
            continue;
        }
        let mut seen_in_list: HashSet<&str> = HashSet::with_capacity(list.len());
        for (rank, id) in list.iter().enumerate() {
            if !seen_in_list.insert(id.as_str()) {
                continue;
            }
            let contribution = weight / (effective_k + (rank + 1) as f64);
            *scores.entry(id.clone()).or_insert(0.0) += contribution;
        }
    }

    let mut ranked: Vec<(String, f64)> = scores.into_iter().collect();
    ranked.sort_by(|(id_a, score_a), (id_b, score_b)| {
        score_b.total_cmp(score_a).then_with(|| id_a.cmp(id_b))
    });
    ranked.truncate(limit);
    ranked
}

// ============================================================================
// EmbeddingBackend Trait + Lazy/Idle-Unload OnnxEmbedder + HashMockEmbedder
// ============================================================================

/// Pluggable local text embedding backend producing L2-normalized dense `f32` vectors.
pub trait EmbeddingBackend: Send + Sync {
    fn model_version(&self) -> &str;
    fn dims(&self) -> usize;
    fn is_available(&self) -> bool;
    fn is_loaded(&self) -> bool;
    fn embed_document(&self, text: &str) -> Result<Vec<f32>, EmbedError>;
    fn embed_query(&self, query: &str) -> Result<Vec<f32>, EmbedError>;
    fn unload_if_idle(&self) -> bool;
}

/// Configuration for [`OnnxEmbedder`].
#[derive(Debug, Clone)]
pub struct OnnxEmbedderConfig {
    pub enabled: bool,
    pub model_path: PathBuf,
    pub vocab_path: PathBuf,
    pub ort_dylib_path: PathBuf,
    pub intra_threads: usize,
    pub max_seq_len: usize,
    pub idle_unload_secs: u64,
    pub model_version: String,
    pub query_prefix: String,
}

impl Default for OnnxEmbedderConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            model_path: PathBuf::from(DEFAULT_EMBED_MODEL_FILENAME),
            vocab_path: PathBuf::from(DEFAULT_EMBED_VOCAB_FILENAME),
            ort_dylib_path: PathBuf::new(),
            intra_threads: 4,
            max_seq_len: DEFAULT_EMBED_MAX_SEQ_LEN,
            idle_unload_secs: 300,
            model_version: DEFAULT_EMBED_MODEL_VER.to_string(),
            query_prefix: DEFAULT_BGE_QUERY_PREFIX.to_string(),
        }
    }
}

struct LoadedOnnxState {
    session: Session,
    tokenizer: WordPieceTokenizer,
    has_token_type_ids: bool,
    dims: usize,
    last_used: Instant,
}

/// Lazy-loading, idle-unloading ONNX Runtime text embedding engine (`bge-small-en-v1.5` INT8).
///
/// Consumes 0 MiB of model RAM at startup: [`OnnxEmbedder::new`] validates file availability
/// without initializing ORT or reading `vocab.txt`. The ONNX session and vocabulary are loaded
/// on first [`EmbeddingBackend::embed_document`] or [`EmbeddingBackend::embed_query`] call and
/// automatically dropped by [`EmbeddingBackend::unload_if_idle`] after `idle_unload_secs`.
pub struct OnnxEmbedder {
    cfg: OnnxEmbedderConfig,
    base_model_version: String,
    loaded_model_version: OnceLock<String>,
    available: AtomicBool,
    loaded: AtomicBool,
    dims: AtomicUsize,
    state: Mutex<Option<LoadedOnnxState>>,
    load_failure: Mutex<Option<(Instant, String)>>,
    load_failure_cooldown: Duration,
}

impl OnnxEmbedder {
    /// Creates a lazy [`OnnxEmbedder`] without allocating an ONNX session or loading vocab.
    pub fn new(cfg: OnnxEmbedderConfig) -> Self {
        let ready = cfg.enabled
            && is_regular_non_symlink_file(&cfg.model_path)
            && is_regular_non_symlink_file(&cfg.vocab_path);
        let base_model_version =
            derive_onnx_model_version(&cfg.model_path, &cfg.model_version, DEFAULT_EMBED_DIMS);
        Self {
            cfg,
            base_model_version,
            loaded_model_version: OnceLock::new(),
            available: AtomicBool::new(ready),
            loaded: AtomicBool::new(false),
            dims: AtomicUsize::new(DEFAULT_EMBED_DIMS),
            state: Mutex::new(None),
            load_failure: Mutex::new(None),
            load_failure_cooldown: LOAD_FAILURE_COOLDOWN,
        }
    }

    #[cfg(test)]
    fn with_load_failure_cooldown(mut self, cooldown: Duration) -> Self {
        self.load_failure_cooldown = cooldown;
        self
    }

    fn is_in_load_failure_backoff(&self, now: Instant) -> Option<String> {
        let guard = match self.load_failure.try_lock() {
            Ok(guard) => guard,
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
        self.available.store(false, Ordering::Relaxed);
    }

    fn clear_load_failure(&self) {
        if let Ok(mut guard) = self.load_failure.lock() {
            *guard = None;
        }
    }

    fn load_session(&self) -> Result<LoadedOnnxState, EmbedError> {
        let tokenizer = WordPieceTokenizer::from_vocab_file(&self.cfg.vocab_path)?;
        ensure_ort_initialized(&self.cfg.ort_dylib_path).map_err(EmbedError::OrtInit)?;

        let threads = self.cfg.intra_threads.max(1);
        let session = Session::builder()
            .map_err(|e| EmbedError::OrtInit(e.to_string()))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| EmbedError::OrtInit(e.to_string()))?
            .with_intra_threads(threads)
            .map_err(|e| EmbedError::OrtInit(e.to_string()))?
            .with_inter_threads(1)
            .map_err(|e| EmbedError::OrtInit(e.to_string()))?
            .with_parallel_execution(false)
            .map_err(|e| EmbedError::OrtInit(e.to_string()))?
            .commit_from_file(&self.cfg.model_path)
            .map_err(|e| {
                EmbedError::OrtInit(format!(
                    "failed to load embedding ONNX model {}: {e}",
                    self.cfg.model_path.display()
                ))
            })?;

        let has_token_type_ids = session
            .inputs()
            .iter()
            .any(|inp| inp.name() == "token_type_ids");

        info!(
            model = %self.cfg.model_path.display(),
            vocab_size = tokenizer.vocab_size(),
            has_token_type_ids,
            intra_threads = threads,
            "loaded local ONNX embedding session"
        );

        Ok(LoadedOnnxState {
            session,
            tokenizer,
            has_token_type_ids,
            dims: DEFAULT_EMBED_DIMS,
            last_used: Instant::now(),
        })
    }

    /// Returns the immutable configuration for this embedder.
    pub fn config(&self) -> &OnnxEmbedderConfig {
        &self.cfg
    }

    /// Spawns a background reaper task ticking every 30 seconds to call [`Self::unload_if_idle`]
    /// until `cancel` is triggered.
    pub fn spawn_idle_reaper(
        self: &Arc<Self>,
        cancel: CancellationToken,
    ) -> tokio::task::JoinHandle<()> {
        let this = Arc::clone(self);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(IDLE_REAPER_POLL_SECS));
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            ticker.tick().await;
            loop {
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => break,
                    _ = ticker.tick() => {
                        let _ = this.unload_if_idle();
                    }
                }
            }
        })
    }

    fn validate_files_for_load(&self) -> Result<(), EmbedError> {
        if !self.cfg.enabled {
            return Err(EmbedError::MissingModel(
                "local embeddings are disabled in configuration".into(),
            ));
        }
        validate_model_file_path(&self.cfg.model_path, "embedding ONNX model")?;
        validate_model_file_path(&self.cfg.vocab_path, "embedding vocabulary")?;
        Ok(())
    }

    fn embed_raw(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        if !self.cfg.enabled {
            return Err(EmbedError::MissingModel(
                "local embeddings are disabled in configuration".into(),
            ));
        }

        let mut guard = self
            .state
            .lock()
            .map_err(|_| EmbedError::Inference("embedding session mutex poisoned".into()))?;

        if guard.is_none() {
            if let Some(reason) = self.is_in_load_failure_backoff(Instant::now()) {
                return Err(EmbedError::OrtInit(format!(
                    "ONNX embedding session load paused during failure cooldown: {reason}"
                )));
            }
            self.validate_files_for_load()?;
            let loaded_state = match self.load_session() {
                Ok(state) => {
                    self.clear_load_failure();
                    state
                }
                Err(err) => {
                    warn!(
                        model = %self.cfg.model_path.display(),
                        cooldown_secs = self.load_failure_cooldown.as_secs(),
                        error = %err,
                        "ONNX embedding session load failed; entering cooldown"
                    );
                    self.record_load_failure(err.to_string());
                    return Err(err);
                }
            };

            self.available.store(true, Ordering::Relaxed);
            *guard = Some(loaded_state);
            self.loaded.store(true, Ordering::Release);
        }

        let Some(loaded) = guard.as_mut() else {
            return Err(EmbedError::Inference(
                "embedding session unexpectedly missing after load".into(),
            ));
        };

        let encoded = loaded.tokenizer.encode(text, self.cfg.max_seq_len);
        let seq_len = encoded.input_ids.len();

        let input_ids_tensor = Tensor::from_array(([1usize, seq_len], encoded.input_ids))
            .map_err(|e| EmbedError::Inference(e.to_string()))?;
        let attention_mask_tensor = Tensor::from_array(([1usize, seq_len], encoded.attention_mask))
            .map_err(|e| EmbedError::Inference(e.to_string()))?;

        let outputs = if loaded.has_token_type_ids {
            let token_type_ids_tensor =
                Tensor::from_array(([1usize, seq_len], encoded.token_type_ids))
                    .map_err(|e| EmbedError::Inference(e.to_string()))?;
            loaded
                .session
                .run(ort::inputs![
                    "input_ids" => input_ids_tensor,
                    "attention_mask" => attention_mask_tensor,
                    "token_type_ids" => token_type_ids_tensor,
                ])
                .map_err(|e| EmbedError::Inference(format!("ONNX embedding run failed: {e}")))?
        } else {
            loaded
                .session
                .run(ort::inputs![
                    "input_ids" => input_ids_tensor,
                    "attention_mask" => attention_mask_tensor,
                ])
                .map_err(|e| EmbedError::Inference(format!("ONNX embedding run failed: {e}")))?
        };

        let (shape, data) = outputs[0].try_extract_tensor::<f32>().map_err(|e| {
            EmbedError::Inference(format!("failed to extract f32 embedding tensor: {e}"))
        })?;

        let dims = extract_cls_dims(shape, data.len())?;
        let mut embedding = data[..dims].to_vec();
        if !l2_normalize(&mut embedding) {
            return Err(EmbedError::Inference(
                "embedding output had zero or non-finite L2 norm".into(),
            ));
        }

        loaded.dims = dims;
        loaded.last_used = Instant::now();
        self.dims.store(dims, Ordering::Relaxed);
        if dims != DEFAULT_EMBED_DIMS {
            let derived =
                derive_onnx_model_version(&self.cfg.model_path, &self.cfg.model_version, dims);
            if derived != self.base_model_version {
                let _ = self.loaded_model_version.set(derived);
            }
        }
        Ok(embedding)
    }
}

impl EmbeddingBackend for OnnxEmbedder {
    fn model_version(&self) -> &str {
        self.loaded_model_version
            .get()
            .map(String::as_str)
            .unwrap_or(&self.base_model_version)
    }

    fn dims(&self) -> usize {
        self.dims.load(Ordering::Relaxed)
    }

    fn is_available(&self) -> bool {
        if !self.cfg.enabled {
            self.available.store(false, Ordering::Relaxed);
            return false;
        }
        if self.is_loaded() {
            self.available.store(true, Ordering::Relaxed);
            return true;
        }
        if self.is_in_load_failure_backoff(Instant::now()).is_some() {
            self.available.store(false, Ordering::Relaxed);
            return false;
        }
        let ready = is_regular_non_symlink_file(&self.cfg.model_path)
            && is_regular_non_symlink_file(&self.cfg.vocab_path);
        self.available.store(ready, Ordering::Relaxed);
        ready
    }

    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Acquire)
    }

    fn embed_document(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        self.embed_raw(text)
    }

    fn embed_query(&self, query: &str) -> Result<Vec<f32>, EmbedError> {
        if self.cfg.query_prefix.is_empty() || query.starts_with(&self.cfg.query_prefix) {
            self.embed_raw(query)
        } else {
            let prefixed = format!("{}{query}", self.cfg.query_prefix);
            self.embed_raw(&prefixed)
        }
    }

    fn unload_if_idle(&self) -> bool {
        if self.cfg.idle_unload_secs == 0 {
            return false;
        }
        let mut guard = match self.state.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::WouldBlock) | Err(TryLockError::Poisoned(_)) => return false,
        };
        let should_unload = guard.as_ref().is_some_and(|loaded| {
            is_idle_expired(loaded.last_used, self.cfg.idle_unload_secs, Instant::now())
        });
        if should_unload {
            *guard = None;
            self.loaded.store(false, Ordering::Release);
            drop(guard);
            trim_glibc_heap();
            info!(
                idle_unload_secs = self.cfg.idle_unload_secs,
                "unloaded idle ONNX embedding session to reclaim RAM"
            );
            true
        } else {
            false
        }
    }
}

/// Returns freed glibc heap pages back to the OS immediately after dropping a heavy ONNX
/// Runtime session so idle RSS does not stay pinned in glibc arenas (no-op on non-glibc targets).
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub fn trim_glibc_heap() {
    extern "C" {
        fn malloc_trim(pad: usize) -> std::ffi::c_int;
    }
    // SAFETY: `malloc_trim(0)` is a thread-safe glibc heap-trimming hint taking no pointers.
    unsafe {
        let _ = malloc_trim(0);
    }
}

/// No-op heap trim fallback on non-glibc targets.
#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
pub fn trim_glibc_heap() {}

fn derive_onnx_model_version(model_path: &Path, configured_version: &str, dims: usize) -> String {
    let trimmed_ver = configured_version.trim();
    if !trimmed_ver.is_empty() && trimmed_ver != DEFAULT_EMBED_MODEL_VER {
        return trimmed_ver.to_string();
    }
    let filename = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_EMBED_MODEL_FILENAME);
    if filename == DEFAULT_EMBED_MODEL_FILENAME && dims == DEFAULT_EMBED_DIMS {
        DEFAULT_EMBED_MODEL_VER.to_string()
    } else {
        format!("{filename}:{dims}")
    }
}

fn validate_model_file_path(path: &Path, label: &str) -> Result<(), EmbedError> {
    if path.as_os_str().is_empty() {
        return Err(EmbedError::MissingModel(format!("{label} path is empty")));
    }
    reject_symlink_ancestors_and_leaf(path)?;
    match open_regular_file_nofollow(path) {
        Ok(_) => Ok(()),
        Err(EmbedError::Io(err)) if err.kind() == std::io::ErrorKind::NotFound => Err(
            EmbedError::MissingModel(format!("{label} not found at '{}'", path.display())),
        ),
        Err(err) => Err(err),
    }
}

fn extract_cls_dims(shape: &[i64], data_len: usize) -> Result<usize, EmbedError> {
    let dims_i64 = match shape {
        [batch, seq, dims] if *batch >= 1 && *seq >= 1 && *dims > 0 => *dims,
        [batch, dims] if *batch >= 1 && *dims > 0 => *dims,
        other => {
            return Err(EmbedError::Inference(format!(
                "unexpected ONNX embedding output tensor shape {other:?}"
            )));
        }
    };
    let dims = usize::try_from(dims_i64)
        .map_err(|_| EmbedError::Inference(format!("invalid embedding dimension {dims_i64}")))?;
    if data_len < dims {
        return Err(EmbedError::Inference(format!(
            "embedding tensor data too short ({data_len} < {dims})"
        )));
    }
    Ok(dims)
}

#[inline]
fn is_idle_expired(last_used: Instant, idle_unload_secs: u64, now: Instant) -> bool {
    idle_unload_secs > 0
        && now.saturating_duration_since(last_used) >= Duration::from_secs(idle_unload_secs)
}

/// Deterministic bag-of-word + character-trigram unit-vector embedder for fast offline tests
/// across `embed`, `files`, and `ledger` without requiring ONNX Runtime or model downloads.
#[derive(Debug, Clone)]
pub struct HashMockEmbedder {
    dims: usize,
    model_version: String,
    available: bool,
}

impl Default for HashMockEmbedder {
    fn default() -> Self {
        Self::new(64)
    }
}

impl HashMockEmbedder {
    /// Creates an available mock embedder with `dims.max(8)` output dimensions.
    pub fn new(dims: usize) -> Self {
        Self {
            dims: dims.max(8),
            model_version: "hash-mock-v1".to_string(),
            available: true,
        }
    }

    /// Creates an available mock embedder with an explicit `model_version` tag.
    pub fn with_version(dims: usize, version: impl Into<String>) -> Self {
        Self {
            dims: dims.max(8),
            model_version: version.into(),
            available: true,
        }
    }

    /// Creates an unavailable mock embedder to exercise graceful FTS-only fallback paths.
    pub fn unavailable(dims: usize) -> Self {
        Self {
            dims: dims.max(8),
            model_version: "hash-mock-v1".to_string(),
            available: false,
        }
    }

    fn embed_text(&self, text: &str) -> Vec<f32> {
        let mut vec = vec![0.0f32; self.dims];
        let words: Vec<String> = text
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(ToString::to_string)
            .collect();

        if words.is_empty() {
            accumulate_feature(&mut vec, "__empty__", 1.0);
        } else {
            for word in &words {
                // Whole word feature (strongest lexical signal)
                accumulate_feature(&mut vec, word, 2.0);

                // Padded character trigrams capture morphological similarity (e.g. rust/rusty,
                // invoice/invoices, optimize/optimization).
                let padded = format!("_{word}_");
                let chars: Vec<char> = padded.chars().collect();
                if chars.len() >= 3 {
                    let mut tri = String::with_capacity(12);
                    for win in chars.windows(3) {
                        tri.clear();
                        tri.push(win[0]);
                        tri.push(win[1]);
                        tri.push(win[2]);
                        accumulate_feature(&mut vec, &tri, 1.0);
                    }
                }
            }
            for pair in words.windows(2) {
                let bigram = format!("{}_{}", pair[0], pair[1]);
                accumulate_feature(&mut vec, &bigram, 1.25);
            }
        }

        if !l2_normalize(&mut vec) {
            vec[0] = 1.0;
        }
        vec
    }
}

impl EmbeddingBackend for HashMockEmbedder {
    fn model_version(&self) -> &str {
        &self.model_version
    }

    fn dims(&self) -> usize {
        self.dims
    }

    fn is_available(&self) -> bool {
        self.available
    }

    fn is_loaded(&self) -> bool {
        self.available
    }

    fn embed_document(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        if !self.available {
            return Err(EmbedError::MissingModel(
                "mock embedder marked unavailable".into(),
            ));
        }
        Ok(self.embed_text(text))
    }

    fn embed_query(&self, query: &str) -> Result<Vec<f32>, EmbedError> {
        if !self.available {
            return Err(EmbedError::MissingModel(
                "mock embedder marked unavailable".into(),
            ));
        }
        Ok(self.embed_text(query))
    }

    fn unload_if_idle(&self) -> bool {
        false
    }
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[inline]
fn accumulate_feature(vec: &mut [f32], feature: &str, weight: f32) {
    let h = fnv1a_64(feature.as_bytes());
    let bucket = (h as usize) % vec.len();
    let sign = if (h >> 63) == 0 { 1.0f32 } else { -1.0f32 };
    vec[bucket] += sign * weight;
}

// ============================================================================
// Pure-Rust FIPS 180-4 SHA-256 (Zero External Crates)
// ============================================================================

const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// Streaming FIPS 180-4 SHA-256 hasher (zero external dependencies).
#[derive(Debug, Clone)]
struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_bytes: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: SHA256_H0,
            block: [0u8; 64],
            block_len: 0,
            total_bytes: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.saturating_add(data.len() as u64);

        if self.block_len > 0 {
            let need = 64 - self.block_len;
            if data.len() < need {
                self.block[self.block_len..self.block_len + data.len()].copy_from_slice(data);
                self.block_len += data.len();
                return;
            }
            self.block[self.block_len..64].copy_from_slice(&data[..need]);
            let full = self.block;
            self.compress(&full);
            self.block_len = 0;
            data = &data[need..];
        }

        while data.len() >= 64 {
            let chunk: [u8; 64] = data[..64].try_into().expect("64-byte SHA-256 chunk");
            self.compress(&chunk);
            data = &data[64..];
        }

        if !data.is_empty() {
            self.block[..data.len()].copy_from_slice(data);
            self.block_len = data.len();
        }
    }

    fn compress(&mut self, chunk: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            let off = i * 4;
            *word =
                u32::from_be_bytes([chunk[off], chunk[off + 1], chunk[off + 2], chunk[off + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.total_bytes.wrapping_mul(8);
        self.block[self.block_len] = 0x80;
        self.block_len += 1;

        if self.block_len > 56 {
            self.block[self.block_len..64].fill(0);
            let full = self.block;
            self.compress(&full);
            self.block_len = 0;
        }
        self.block[self.block_len..56].fill(0);
        self.block[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let final_block = self.block;
        self.compress(&final_block);

        let mut digest = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            digest[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        digest
    }

    fn finalize_hex(self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let digest = self.finalize();
        let mut out = String::with_capacity(64);
        for b in digest {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    }
}

/// Computes the lowercase hex-encoded SHA-256 digest of `data` (FIPS 180-4, zero external deps).
pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize_hex()
}

/// Returns the pinned SHA-256 hex digest for a built-in embedding artifact filename, if pinned.
pub fn expected_embed_sha256(filename: &str) -> Option<&'static str> {
    match filename {
        DEFAULT_EMBED_MODEL_FILENAME => Some(DEFAULT_EMBED_MODEL_SHA256),
        DEFAULT_EMBED_VOCAB_FILENAME => Some(DEFAULT_EMBED_VOCAB_SHA256),
        _ => None,
    }
}

// ============================================================================
// Optional Embedding Model Download Registry
// ============================================================================

/// Returns the canonical pinned HuggingFace download specifications for local semantic
/// embeddings (`bge-small-en-v1.5` INT8 ONNX model + BERT WordPiece vocabulary).
pub fn embed_model_specs() -> Vec<ModelDownloadSpec> {
    vec![
        ModelDownloadSpec {
            filename: DEFAULT_EMBED_MODEL_FILENAME,
            url: "https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/main/onnx/model_quantized.onnx",
            description: "BGE-small-en-v1.5 INT8 quantized ONNX text embedding model (~33 MB)",
        },
        ModelDownloadSpec {
            filename: DEFAULT_EMBED_VOCAB_FILENAME,
            url: "https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/main/vocab.txt",
            description: "BGE-small-en-v1.5 BERT WordPiece vocabulary (~230 KB)",
        },
    ]
}

/// Returns the per-artifact maximum download size in bytes (`4 MiB` for vocabulary files,
/// `100 MiB` for ONNX model artifacts).
fn max_download_bytes_for_spec(spec: &ModelDownloadSpec) -> u64 {
    if spec.filename == DEFAULT_EMBED_VOCAB_FILENAME {
        MAX_VOCAB_FILE_BYTES
    } else {
        MAX_EMBED_DOWNLOAD_BYTES
    }
}

struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Downloads a single embedding artifact into `models_dir`, enforcing symlink checks, hard byte
/// caps, streaming SHA-256 verification (when `expected_sha256` is provided), and atomic rename
/// from an exclusive `0o600` temp file with RAII cleanup on any error or checksum mismatch.
async fn download_verified_artifact(
    client: &reqwest::Client,
    models_dir: &Path,
    filename: &str,
    url: &str,
    max_bytes: u64,
    expected_sha256: Option<&str>,
) -> Result<PathBuf, EmbedError> {
    let dest = models_dir.join(filename);
    reject_symlink_ancestors_and_leaf(&dest)?;

    if let Ok(meta) = std::fs::symlink_metadata(&dest) {
        if meta.file_type().is_symlink() {
            return Err(EmbedError::SymlinkRejected(format!(
                "refusing symlink destination '{}'",
                dest.display()
            )));
        }
        if meta.is_file() && meta.len() > 0 {
            debug!(path = %dest.display(), "embedding artifact already present; skipping");
            return Ok(dest);
        }
    }

    info!(file = filename, url = url, "downloading embedding artifact");
    let mut resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| EmbedError::Http(format!("{filename}: {e}")))?
        .error_for_status()
        .map_err(|e| EmbedError::Http(format!("{filename}: {e}")))?;

    if let Some(len) = resp.content_length() {
        if len > max_bytes {
            return Err(EmbedError::Http(format!(
                "{filename}: Content-Length {len} exceeds hard cap of {max_bytes} bytes"
            )));
        }
    }

    let (tmp_path, mut tmp_file) = create_secure_temp_file(models_dir, filename)?;
    let mut tmp_guard = TempFileGuard::new(tmp_path.clone());
    let mut total_bytes: u64 = 0;
    let mut hasher = Sha256::new();

    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| EmbedError::Http(format!("{filename}: {e}")))?
    {
        total_bytes = total_bytes.saturating_add(chunk.len() as u64);
        if total_bytes > max_bytes {
            return Err(EmbedError::Http(format!(
                "{filename}: download exceeded hard cap of {max_bytes} bytes"
            )));
        }
        hasher.update(&chunk);
        tmp_file.write_all(&chunk)?;
    }

    if total_bytes == 0 {
        return Err(EmbedError::Http(format!(
            "{filename}: downloaded file was empty"
        )));
    }
    tmp_file.flush()?;
    tmp_file.sync_all()?;
    drop(tmp_file);

    let actual_sha256 = hasher.finalize_hex();
    if let Some(expected) = expected_sha256 {
        let normalized_expected = expected.trim().to_ascii_lowercase();
        if actual_sha256 != normalized_expected {
            return Err(EmbedError::ChecksumMismatch {
                filename: filename.to_string(),
                expected: normalized_expected,
                actual: actual_sha256,
            });
        }
    }

    reject_symlink_ancestors_and_leaf(&dest)?;
    std::fs::rename(&tmp_path, &dest)?;
    tmp_guard.disarm();
    Ok(dest)
}

/// Downloads missing local embedding model artifacts into `models_dir` on explicit user request.
///
/// Security & reliability guarantees:
/// - Rejects symlinks across `models_dir` ancestors and destination paths.
/// - Enforces HTTPS-only requests and redirects plus hard per-artifact size caps
///   (100 MiB for ONNX model weights, 4 MiB for vocabulary files).
/// - Verifies pinned SHA-256 checksums before atomic rename so tampered downloads are rejected
///   and removed via RAII cleanup.
/// - Streams chunks directly into an exclusive `0o600` temp file with RAII cleanup on error,
///   then atomically renames into place.
/// - Skips files that already exist as regular non-empty non-symlink files.
pub async fn download_embed_models(models_dir: &Path) -> Result<Vec<PathBuf>, EmbedError> {
    reject_symlink_ancestors_and_leaf(models_dir)?;
    tokio::fs::create_dir_all(models_dir).await?;
    reject_symlink_ancestors_and_leaf(models_dir)?;

    let client = reqwest::Client::builder()
        .https_only(true)
        .timeout(Duration::from_secs(300))
        .build()
        .map_err(|e| EmbedError::Http(e.to_string()))?;

    let mut paths = Vec::new();
    for spec in embed_model_specs() {
        let max_bytes = max_download_bytes_for_spec(&spec);
        let expected_sha256 = expected_embed_sha256(spec.filename).ok_or_else(|| {
            EmbedError::Http(format!("{}: missing pinned SHA-256 digest", spec.filename))
        })?;
        let dest = download_verified_artifact(
            &client,
            models_dir,
            spec.filename,
            spec.url,
            max_bytes,
            Some(expected_sha256),
        )
        .await?;
        paths.push(dest);
    }

    Ok(paths)
}

fn create_secure_temp_file(dir: &Path, stem: &str) -> Result<(PathBuf, File), EmbedError> {
    reject_symlink_ancestors_and_leaf(dir)?;
    let safe_stem: String = stem
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_' || *c == '.')
        .collect();
    let tmp_name = format!(
        ".{safe_stem}.tmp.{}.{}",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    );
    let tmp_path = dir.join(tmp_name);
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts.open(&tmp_path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    Ok((tmp_path, file))
}

#[cfg(test)]
fn atomic_write_artifact_bytes(
    models_dir: &Path,
    filename: &str,
    bytes: &[u8],
    max_bytes: u64,
) -> Result<PathBuf, EmbedError> {
    if bytes.is_empty() {
        return Err(EmbedError::Http(format!("{filename}: empty payload")));
    }
    if bytes.len() as u64 > max_bytes {
        return Err(EmbedError::Http(format!(
            "{filename}: payload ({} bytes) exceeds cap of {max_bytes} bytes",
            bytes.len()
        )));
    }
    reject_symlink_ancestors_and_leaf(models_dir)?;
    std::fs::create_dir_all(models_dir)?;
    let dest = models_dir.join(filename);
    reject_symlink_ancestors_and_leaf(&dest)?;
    let (tmp_path, mut file) = create_secure_temp_file(models_dir, filename)?;
    let mut guard = TempFileGuard::new(tmp_path.clone());
    file.write_all(bytes)?;
    file.flush()?;
    file.sync_all()?;
    drop(file);
    reject_symlink_ancestors_and_leaf(&dest)?;
    std::fs::rename(&tmp_path, &dest)?;
    guard.disarm();
    Ok(dest)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_vocab() -> &'static str {
        concat!(
            "[PAD]\n",
            "[UNK]\n",
            "[CLS]\n",
            "[SEP]\n",
            "hello\n",
            "world\n",
            ",\n",
            "!\n",
            "?\n",
            ".\n",
            "-\n",
            "play\n",
            "##ing\n",
            "##er\n",
            "un\n",
            "##believ\n",
            "##able\n",
            "rust\n",
            "orca\n",
            "embedding\n",
        )
    }

    fn unique_temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "orca-embed-test-{label}-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn wordpiece_subwords_punctuation_unk_and_truncation() {
        let tok = WordPieceTokenizer::from_vocab_str(sample_vocab()).expect("parse vocab");
        assert_eq!(tok.vocab_size(), 20);

        let cls = tok.token_id("[CLS]").unwrap();
        let sep = tok.token_id("[SEP]").unwrap();
        let unk = tok.token_id("[UNK]").unwrap();

        // Lowercasing, punctuation splitting, greedy WordPiece subword splitting,
        // control/bidi stripping, and [UNK] fallback for unmatched word.
        let enc = tok.encode(
            "Hello, \u{202E}PLAYING\x07 un-believable xyzzy!",
            DEFAULT_EMBED_MAX_SEQ_LEN,
        );
        let expected = vec![
            cls,
            tok.token_id("hello").unwrap(),
            tok.token_id(",").unwrap(),
            tok.token_id("play").unwrap(),
            tok.token_id("##ing").unwrap(),
            tok.token_id("un").unwrap(),
            tok.token_id("-").unwrap(),
            unk, // "believable" cannot start without "believ" (only "##believ" exists)
            unk, // "xyzzy" unknown
            tok.token_id("!").unwrap(),
            sep,
        ];
        assert_eq!(enc.input_ids, expected);
        assert_eq!(enc.attention_mask, vec![1; expected.len()]);
        assert_eq!(enc.token_type_ids, vec![0; expected.len()]);

        // Multi-subword decomposition: "unbelievable" -> ["un", "##believ", "##able"].
        let enc2 = tok.encode("Unbelievable", 16);
        assert_eq!(
            enc2.input_ids,
            vec![
                cls,
                tok.token_id("un").unwrap(),
                tok.token_id("##believ").unwrap(),
                tok.token_id("##able").unwrap(),
                sep,
            ]
        );

        // Word exceeding max_chars_per_word (100) collapses cleanly to [UNK].
        let huge_word = "a".repeat(101);
        let enc_huge = tok.encode(&huge_word, 16);
        assert_eq!(enc_huge.input_ids, vec![cls, unk, sep]);

        // Truncation and clamp to [4, 512]: max_seq_len=2 clamps to 4 => [CLS, t0, t1, SEP].
        let enc_trunc = tok.encode("hello world rust orca embedding", 2);
        assert_eq!(enc_trunc.input_ids.len(), 4);
        assert_eq!(enc_trunc.input_ids[0], cls);
        assert_eq!(enc_trunc.input_ids[1], tok.token_id("hello").unwrap());
        assert_eq!(enc_trunc.input_ids[2], tok.token_id("world").unwrap());
        assert_eq!(enc_trunc.input_ids[3], sep);

        // Empty input produces clean [CLS, SEP].
        let enc_empty = tok.encode("   \x00\u{200F}\n\t ", 32);
        assert_eq!(enc_empty.input_ids, vec![cls, sep]);
    }

    #[test]
    fn wordpiece_rejects_missing_special_tokens_symlinks_and_oversized_vocab() {
        assert!(matches!(
            WordPieceTokenizer::from_vocab_str("hello\nworld\n"),
            Err(EmbedError::InvalidVocab(_))
        ));
        assert!(matches!(
            WordPieceTokenizer::from_vocab_str(""),
            Err(EmbedError::InvalidVocab(_))
        ));

        let dir = unique_temp_dir("vocab-sec");
        let real_vocab = dir.join("vocab.txt");
        std::fs::write(&real_vocab, sample_vocab()).expect("write vocab");

        // Regular file loads cleanly.
        let tok = WordPieceTokenizer::from_vocab_file(&real_vocab).expect("load regular vocab");
        assert_eq!(tok.vocab_size(), 20);

        // Leaf symlink must be rejected.
        #[cfg(unix)]
        {
            let link_vocab = dir.join("vocab_link.txt");
            std::os::unix::fs::symlink(&real_vocab, &link_vocab).expect("create leaf symlink");
            assert!(matches!(
                WordPieceTokenizer::from_vocab_file(&link_vocab),
                Err(EmbedError::SymlinkRejected(_))
            ));

            // Ancestor directory symlink must also be rejected.
            let sub_real = dir.join("real_sub");
            std::fs::create_dir_all(&sub_real).expect("create subdir");
            let sub_vocab = sub_real.join("vocab.txt");
            std::fs::write(&sub_vocab, sample_vocab()).expect("write sub vocab");
            let sub_link = dir.join("link_sub");
            std::os::unix::fs::symlink(&sub_real, &sub_link).expect("create dir symlink");
            assert!(matches!(
                WordPieceTokenizer::from_vocab_file(&sub_link.join("vocab.txt")),
                Err(EmbedError::SymlinkRejected(_))
            ));
        }

        // Oversized vocab (> 4 MiB) must be rejected without OOM.
        let huge_vocab = dir.join("huge_vocab.txt");
        let f = File::create(&huge_vocab).expect("create huge vocab");
        f.set_len(MAX_VOCAB_FILE_BYTES + 1).expect("set huge len");
        drop(f);
        assert!(matches!(
            WordPieceTokenizer::from_vocab_file(&huge_vocab),
            Err(EmbedError::InvalidVocab(_))
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn f16_codec_exhaustive_roundtrip_special_values_and_cosine_accuracy() {
        // Exhaustive proof across all 65,536 IEEE-754 binary16 bit patterns:
        // every non-NaN f16 bit pattern converts to f32 and back identically.
        for bits in 0u16..=u16::MAX {
            let f = f16_bits_to_f32(bits);
            let exp = (bits >> 10) & 0x1F;
            let frac = bits & 0x03FF;
            if exp == 31 && frac != 0 {
                assert!(f.is_nan(), "bits 0x{bits:04X} must decode to NaN");
                let re = f32_to_f16_bits(f);
                assert_eq!((re >> 10) & 0x1F, 31, "NaN must encode with exp=31");
                assert_ne!(re & 0x03FF, 0, "NaN must encode with non-zero mantissa");
            } else {
                let re = f32_to_f16_bits(f);
                assert_eq!(
                    re, bits,
                    "round-trip mismatch for 0x{bits:04X} (f32={f}, got 0x{re:04X})"
                );
            }
        }

        // Known IEEE-754 binary16 constants.
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xC000);
        assert_eq!(f32_to_f16_bits(65_504.0), 0x7BFF);
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
        assert_eq!(f32_to_f16_bits(100_000.0), 0x7C00);
        assert_eq!(f32_to_f16_bits(-100_000.0), 0xFC00);
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-24)), 0x0001); // min positive subnormal
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-26)), 0x0000); // underflow -> +0
        assert_eq!(f32_to_f16_bits(-2.0f32.powi(-26)), 0x8000); // underflow -> -0

        // encode_f16_le clamps non-finite/out-of-range safely and decode_f16_le rejects odd bytes.
        let safe_bytes = encode_f16_le(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.5]);
        assert_eq!(safe_bytes.len(), 8);
        let decoded = decode_f16_le(&safe_bytes).expect("decode even length");
        assert_eq!(decoded, vec![0.0, 65_504.0, -65_504.0, 0.5]);
        assert!(decode_f16_le(&[0x00, 0x3C, 0xFF]).is_none());

        // Cosine accuracy on unit-normalized 384-dim vectors (< 1e-3 error).
        let mut a: Vec<f32> = (0..DEFAULT_EMBED_DIMS)
            .map(|i| ((i as f32) * 0.137).sin())
            .collect();
        let mut b: Vec<f32> = (0..DEFAULT_EMBED_DIMS)
            .map(|i| ((i as f32) * 0.137 + 0.42).cos())
            .collect();
        assert!(l2_normalize(&mut a));
        assert!(l2_normalize(&mut b));
        let exact_dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let b_f16 = encode_f16_le(&b);
        let f16_dot = dot_f32_f16_le(&a, &b_f16).expect("dot product");
        assert!(
            (exact_dot - f16_dot).abs() < 1e-3,
            "f16 cosine error too large: exact={exact_dot} f16={f16_dot}"
        );

        // Mismatched lengths return None.
        assert!(dot_f32_f16_le(&a[..10], &b_f16).is_none());
        assert!(dot_f32_f16_le(&a, &b_f16[..b_f16.len() - 1]).is_none());

        // l2_normalize edge cases.
        let mut zero = vec![0.0, 0.0, 0.0];
        assert!(!l2_normalize(&mut zero));
        let mut bad = vec![1.0, f32::NAN];
        assert!(!l2_normalize(&mut bad));
        let mut empty: Vec<f32> = Vec::new();
        assert!(!l2_normalize(&mut empty));
    }

    #[test]
    fn content_hash_hex_matches_sha256_vectors_and_determinism() {
        assert_eq!(
            content_hash_hex(""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            content_hash_hex("abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            content_hash_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_ne!(content_hash_hex("doc a"), content_hash_hex("doc b"));
    }

    #[test]
    fn rrf_fuse_consensus_ranking_dedup_and_deterministic_tiebreak() {
        let fts = vec![
            "doc-a".to_string(),
            "doc-b".to_string(),
            "doc-c".to_string(),
        ];
        let vec_hits = vec![
            "doc-b".to_string(),
            "doc-d".to_string(),
            "doc-a".to_string(),
        ];

        let fused = rrf_fuse(&[(&fts, 1.0), (&vec_hits, 1.0)], RRF_DEFAULT_K, 10);
        // doc-b: 1/62 + 1/61, doc-a: 1/61 + 1/63 -> doc-b strictly outranks doc-a
        assert_eq!(fused[0].0, "doc-b");
        assert_eq!(fused[1].0, "doc-a");
        assert!(fused[0].1 > fused[1].1);
        assert_eq!(fused.len(), 4);

        // Exact score tie breaks deterministically by ID ascending.
        let l1 = vec!["zebra".to_string(), "alpha".to_string()];
        let l2 = vec!["alpha".to_string(), "zebra".to_string()];
        let tied = rrf_fuse(&[(&l1, 1.0), (&l2, 1.0)], 60.0, 10);
        assert_eq!(tied[0].0, "alpha");
        assert_eq!(tied[1].0, "zebra");

        // Duplicate entries within a single list only count once (earliest rank).
        let dup_list = vec!["same".to_string(), "same".to_string(), "other".to_string()];
        let deduped = rrf_fuse(&[(&dup_list, 1.0)], 60.0, 10);
        let expected_same = 1.0 / 61.0;
        assert!((deduped[0].1 - expected_same).abs() < 1e-12);

        // Limit & non-positive weights honored cleanly.
        let limited = rrf_fuse(&[(&fts, 1.0), (&vec_hits, 0.0)], 60.0, 2);
        assert_eq!(limited.len(), 2);
        assert_eq!(limited[0].0, "doc-a");
        assert_eq!(limited[1].0, "doc-b");
        assert!(rrf_fuse(&[(&fts, 1.0)], 60.0, 0).is_empty());
    }

    #[test]
    fn hash_mock_embedder_produces_unit_vectors_and_semantic_ranking() {
        let embedder = HashMockEmbedder::default();
        assert_eq!(embedder.dims(), 64);
        assert!(embedder.is_available());
        assert!(embedder.is_loaded());
        assert_eq!(embedder.model_version(), "hash-mock-v1");

        let q = embedder
            .embed_query("quarterly tax invoice 2025")
            .expect("embed query");
        let rel = embedder
            .embed_document("Q4 quarterly tax invoices for 2025 accounting")
            .expect("embed related");
        let unrel = embedder
            .embed_document("chocolate banana pancake breakfast recipe")
            .expect("embed unrelated");

        let q_norm: f32 = q.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((q_norm - 1.0).abs() < 1e-5, "query must be unit normalized");

        let sim_rel = dot_f32_f16_le(&q, &encode_f16_le(&rel)).unwrap();
        let sim_unrel = dot_f32_f16_le(&q, &encode_f16_le(&unrel)).unwrap();
        assert!(
            sim_rel > sim_unrel + 0.25,
            "related doc ({sim_rel}) must significantly outrank unrelated doc ({sim_unrel})"
        );

        let unavail = HashMockEmbedder::unavailable(32);
        assert!(!unavail.is_available());
        assert!(matches!(
            unavail.embed_document("test"),
            Err(EmbedError::MissingModel(_))
        ));
    }

    #[tokio::test]
    async fn onnx_embedder_missing_model_lazy_init_idle_timer_and_reaper() {
        let dir = unique_temp_dir("missing-onnx");
        let cfg = OnnxEmbedderConfig {
            enabled: true,
            model_path: dir.join(DEFAULT_EMBED_MODEL_FILENAME),
            vocab_path: dir.join(DEFAULT_EMBED_VOCAB_FILENAME),
            ort_dylib_path: PathBuf::new(),
            intra_threads: 2,
            max_seq_len: DEFAULT_EMBED_MAX_SEQ_LEN,
            idle_unload_secs: 300,
            model_version: DEFAULT_EMBED_MODEL_VER.to_string(),
            query_prefix: DEFAULT_BGE_QUERY_PREFIX.to_string(),
        };

        let embedder = Arc::new(OnnxEmbedder::new(cfg));
        assert!(!embedder.is_available());
        assert!(!embedder.is_loaded());
        assert_eq!(embedder.dims(), DEFAULT_EMBED_DIMS);
        assert_eq!(embedder.model_version(), DEFAULT_EMBED_MODEL_VER);
        assert!(!embedder.unload_if_idle());
        assert!(matches!(
            embedder.embed_document("hello"),
            Err(EmbedError::MissingModel(_))
        ));
        assert!(matches!(
            embedder.embed_query("hello"),
            Err(EmbedError::MissingModel(_))
        ));

        // Verify idle-expiry helper boundary conditions directly.
        let t0 = Instant::now();
        assert!(!is_idle_expired(t0, 0, t0 + Duration::from_secs(999)));
        assert!(!is_idle_expired(t0, 300, t0 + Duration::from_secs(299)));
        assert!(is_idle_expired(t0, 300, t0 + Duration::from_secs(300)));

        // Verify reaper task exits promptly upon cancellation.
        let cancel = CancellationToken::new();
        let handle = embedder.spawn_idle_reaper(cancel.clone());
        cancel.cancel();
        tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .expect("reaper should stop immediately on cancel")
            .expect("reaper task join");

        // Verify disabled config stays unavailable even if files exist.
        std::fs::write(dir.join(DEFAULT_EMBED_MODEL_FILENAME), b"fake").unwrap();
        std::fs::write(dir.join(DEFAULT_EMBED_VOCAB_FILENAME), sample_vocab()).unwrap();
        let disabled_cfg = OnnxEmbedderConfig {
            enabled: false,
            model_path: dir.join(DEFAULT_EMBED_MODEL_FILENAME),
            vocab_path: dir.join(DEFAULT_EMBED_VOCAB_FILENAME),
            ..OnnxEmbedderConfig::default()
        };
        let disabled = OnnxEmbedder::new(disabled_cfg);
        assert!(!disabled.is_available());
        assert!(!disabled.is_loaded());

        // Verify symlinked model file is rejected even when enabled.
        #[cfg(unix)]
        {
            let link_model = dir.join("symlink_model.onnx");
            std::os::unix::fs::symlink(dir.join(DEFAULT_EMBED_MODEL_FILENAME), &link_model)
                .expect("symlink model");
            let sym_cfg = OnnxEmbedderConfig {
                enabled: true,
                model_path: link_model,
                vocab_path: dir.join(DEFAULT_EMBED_VOCAB_FILENAME),
                ..OnnxEmbedderConfig::default()
            };
            let sym_embedder = OnnxEmbedder::new(sym_cfg);
            assert!(!sym_embedder.is_available());
            assert!(matches!(
                sym_embedder.embed_document("test"),
                Err(EmbedError::SymlinkRejected(_))
            ));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn embed_model_specs_and_atomic_download_guards() {
        let specs = embed_model_specs();
        assert_eq!(specs.len(), 2);
        assert_eq!(specs[0].filename, DEFAULT_EMBED_MODEL_FILENAME);
        assert!(specs[0]
            .url
            .starts_with("https://huggingface.co/Xenova/bge-small-en-v1.5/"));
        assert_eq!(specs[1].filename, DEFAULT_EMBED_VOCAB_FILENAME);
        assert!(specs[1]
            .url
            .starts_with("https://huggingface.co/Xenova/bge-small-en-v1.5/"));

        let dir = unique_temp_dir("dl-guards");
        let dest = atomic_write_artifact_bytes(&dir, "vocab.txt", sample_vocab().as_bytes(), 1024)
            .expect("atomic write");
        assert!(dest.is_file());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&dest).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "downloaded artifact must have 0o600 perms");
        }

        // Empty payload and over-cap payload are rejected without leaving temp files.
        assert!(matches!(
            atomic_write_artifact_bytes(&dir, "empty.bin", b"", 1024),
            Err(EmbedError::Http(_))
        ));
        assert!(matches!(
            atomic_write_artifact_bytes(&dir, "big.bin", &[1u8; 32], 16),
            Err(EmbedError::Http(_))
        ));

        // Symlink destination is rejected.
        #[cfg(unix)]
        {
            let target = dir.join("target.bin");
            std::fs::write(&target, b"existing").unwrap();
            let link = dir.join("link.bin");
            std::os::unix::fs::symlink(&target, &link).unwrap();
            assert!(matches!(
                atomic_write_artifact_bytes(&dir, "link.bin", b"overwrite", 1024),
                Err(EmbedError::SymlinkRejected(_))
            ));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn onnx_embedder_lock_free_status_and_non_blocking_unload_under_contention() {
        let dir = unique_temp_dir("lock-free");
        let model_path = dir.join(DEFAULT_EMBED_MODEL_FILENAME);
        let vocab_path = dir.join(DEFAULT_EMBED_VOCAB_FILENAME);
        std::fs::write(&model_path, b"fake-onnx").expect("write model");
        std::fs::write(&vocab_path, sample_vocab()).expect("write vocab");

        let embedder = OnnxEmbedder::new(OnnxEmbedderConfig {
            enabled: true,
            model_path,
            vocab_path,
            idle_unload_secs: 1,
            ..OnnxEmbedderConfig::default()
        });

        assert!(embedder.is_available());
        assert!(!embedder.is_loaded());

        // Hold the session mutex on the same thread to simulate active cold-load or inference.
        // Any blocking `.lock()` inside `is_loaded()`, `is_available()`, or `unload_if_idle()`
        // would deadlock here instead of returning immediately.
        {
            let _held = embedder.state.lock().expect("lock state");
            assert!(!embedder.is_loaded());
            assert!(embedder.is_available());
            assert!(!embedder.unload_if_idle());

            embedder.loaded.store(true, Ordering::Release);
            assert!(embedder.is_loaded());
            assert!(embedder.is_available());
            assert!(
                !embedder.unload_if_idle(),
                "contended unload_if_idle must return false immediately via try_lock"
            );
            assert!(
                embedder.is_loaded(),
                "failed try_lock must not clear the loaded flag"
            );
            embedder.loaded.store(false, Ordering::Release);
        }

        assert!(!embedder.is_loaded());
        assert!(!embedder.unload_if_idle());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn download_caps_enforce_per_artifact_limits() {
        let specs = embed_model_specs();
        let onnx_spec = specs
            .iter()
            .find(|s| s.filename == DEFAULT_EMBED_MODEL_FILENAME)
            .expect("onnx spec present");
        let vocab_spec = specs
            .iter()
            .find(|s| s.filename == DEFAULT_EMBED_VOCAB_FILENAME)
            .expect("vocab spec present");

        assert_eq!(
            max_download_bytes_for_spec(vocab_spec),
            MAX_VOCAB_FILE_BYTES
        );
        assert_eq!(max_download_bytes_for_spec(vocab_spec), 4 * 1024 * 1024);
        assert_eq!(
            max_download_bytes_for_spec(onnx_spec),
            MAX_EMBED_DOWNLOAD_BYTES
        );
        assert_eq!(max_download_bytes_for_spec(onnx_spec), 100 * 1024 * 1024);

        let dir = unique_temp_dir("dl-caps");
        let oversized_vocab = vec![b'a'; (MAX_VOCAB_FILE_BYTES + 1) as usize];
        assert!(matches!(
            atomic_write_artifact_bytes(
                &dir,
                vocab_spec.filename,
                &oversized_vocab,
                max_download_bytes_for_spec(vocab_spec),
            ),
            Err(EmbedError::Http(_))
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn download_embed_models_skips_existing_regular_files() {
        let dir = unique_temp_dir("dl-skip");
        let model_path = dir.join(DEFAULT_EMBED_MODEL_FILENAME);
        let vocab_path = dir.join(DEFAULT_EMBED_VOCAB_FILENAME);
        std::fs::write(&model_path, b"already-present-model").unwrap();
        std::fs::write(&vocab_path, sample_vocab()).unwrap();

        let paths = download_embed_models(&dir)
            .await
            .expect("existing files should skip network");
        assert_eq!(paths, vec![model_path, vocab_path]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_onnx_bge_smoke_if_model_installed() {
        let models_dir = if let Some(xdg) = std::env::var_os("XDG_DATA_HOME") {
            PathBuf::from(xdg).join("orca").join("models")
        } else if let Some(home) = std::env::var_os("HOME") {
            PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("orca")
                .join("models")
        } else {
            return;
        };

        let model_path = models_dir.join(DEFAULT_EMBED_MODEL_FILENAME);
        let vocab_path = models_dir.join(DEFAULT_EMBED_VOCAB_FILENAME);
        if !model_path.is_file() || !vocab_path.is_file() {
            // Optional model not installed on this machine; graceful skip.
            return;
        }

        let tok = WordPieceTokenizer::from_vocab_file(&vocab_path)
            .expect("load real bge-small-en-v1.5 vocab");
        let unk_id = tok.token_id("[UNK]").unwrap();
        let accented = tok.encode("Résumé café José", DEFAULT_EMBED_MAX_SEQ_LEN);
        assert!(
            !accented.input_ids.contains(&unk_id),
            "real BGE vocab must tokenize accented Latin words without [UNK]: {:?}",
            accented.input_ids
        );

        let embedder = OnnxEmbedder::new(OnnxEmbedderConfig {
            enabled: true,
            model_path,
            vocab_path,
            ort_dylib_path: PathBuf::new(),
            intra_threads: 4,
            max_seq_len: DEFAULT_EMBED_MAX_SEQ_LEN,
            idle_unload_secs: 1,
            model_version: DEFAULT_EMBED_MODEL_VER.to_string(),
            query_prefix: DEFAULT_BGE_QUERY_PREFIX.to_string(),
        });

        assert!(embedder.is_available());
        assert!(
            !embedder.is_loaded(),
            "must stay unloaded until first embed"
        );

        let t_cold = std::time::Instant::now();
        let q = embedder
            .embed_query("quarterly tax return PDF")
            .expect("live query embedding");
        let cold_query_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
        assert!(embedder.is_loaded());
        assert_eq!(q.len(), DEFAULT_EMBED_DIMS);

        let t_rel = std::time::Instant::now();
        let d_rel = embedder
            .embed_document("2025 IRS quarterly tax filing and federal return form")
            .expect("live doc embedding");
        let warm_rel_ms = t_rel.elapsed().as_secs_f64() * 1000.0;

        let t_unrel = std::time::Instant::now();
        let d_unrel = embedder
            .embed_document("blueberry sourdough waffle breakfast recipe")
            .expect("live unrelated embedding");
        let warm_unrel_ms = t_unrel.elapsed().as_secs_f64() * 1000.0;

        let sim_rel = dot_f32_f16_le(&q, &encode_f16_le(&d_rel)).unwrap();
        let sim_unrel = dot_f32_f16_le(&q, &encode_f16_le(&d_unrel)).unwrap();
        eprintln!(
            "live_onnx_bge_smoke: dims={} cold_load+query={cold_query_ms:.2}ms warm_doc_rel={warm_rel_ms:.2}ms warm_doc_unrel={warm_unrel_ms:.2}ms sim_rel={sim_rel:.4} sim_unrel={sim_unrel:.4}",
            q.len()
        );
        assert!(
            sim_rel > sim_unrel,
            "live BGE model should rank tax return ({sim_rel}) above waffles ({sim_unrel})"
        );

        std::thread::sleep(Duration::from_millis(1100));
        assert!(embedder.unload_if_idle(), "idle session should unload");
        assert!(!embedder.is_loaded());
    }

    #[test]
    fn wordpiece_folds_latin_diacritics_and_combining_marks_without_unk() {
        let vocab = concat!(
            "[PAD]\n",
            "[UNK]\n",
            "[CLS]\n",
            "[SEP]\n",
            "resume\n",
            "cafe\n",
            "jose\n",
            "naive\n",
            "uber\n",
            "facade\n",
            "lodz\n",
            "czesc\n",
            "istanbul\n",
            "sgo\n",
            "##u\n",
        );
        let tok = WordPieceTokenizer::from_vocab_str(vocab).expect("parse accented test vocab");
        let cls = tok.token_id("[CLS]").unwrap();
        let sep = tok.token_id("[SEP]").unwrap();
        let unk = tok.token_id("[UNK]").unwrap();

        // Precomposed NFC Latin-1 Supplement: "Résumé café José" -> zero [UNK] tokens!
        let enc_nfc = tok.encode("Résumé café José", DEFAULT_EMBED_MAX_SEQ_LEN);
        assert!(
            !enc_nfc.input_ids.contains(&unk),
            "accented Latin words must not produce [UNK]: {:?}",
            enc_nfc.input_ids
        );
        assert_eq!(
            enc_nfc.input_ids,
            vec![
                cls,
                tok.token_id("resume").unwrap(),
                tok.token_id("cafe").unwrap(),
                tok.token_id("jose").unwrap(),
                sep,
            ]
        );

        // Decomposed NFD combining marks (e + U+0301) must match NFC identically.
        let enc_nfd = tok.encode("Re\u{0301}sume\u{0301} cafe\u{0301} Jose\u{0301}", 32);
        assert_eq!(enc_nfd.input_ids, enc_nfc.input_ids);

        // Additional Latin-1 Supplement & Latin Extended-A words (naïve, über, façade, Łódź, część, İstanbul).
        let enc_ext = tok.encode("naïve Über façade Łódź część İstanbul şğőű", 64);
        assert!(
            !enc_ext.input_ids.contains(&unk),
            "Latin Extended-A words must fold cleanly without [UNK]: {:?}",
            enc_ext.input_ids
        );
        assert_eq!(
            enc_ext.input_ids,
            vec![
                cls,
                tok.token_id("naive").unwrap(),
                tok.token_id("uber").unwrap(),
                tok.token_id("facade").unwrap(),
                tok.token_id("lodz").unwrap(),
                tok.token_id("czesc").unwrap(),
                tok.token_id("istanbul").unwrap(),
                tok.token_id("sgo").unwrap(),
                tok.token_id("##u").unwrap(),
                sep,
            ]
        );

        // Spot-check direct `fold_latin_accent` mappings including Turkish dotless i (`ı`) and Polish (`ź`/`ż`/`ń`/`ś`).
        assert_eq!(fold_latin_accent('É'), 'E');
        assert_eq!(fold_latin_accent('é'), 'e');
        assert_eq!(fold_latin_accent('ı'), 'i');
        assert_eq!(fold_latin_accent('ł'), 'l');
        assert_eq!(fold_latin_accent('ń'), 'n');
        assert_eq!(fold_latin_accent('ś'), 's');
        assert_eq!(fold_latin_accent('ź'), 'z');
        assert_eq!(fold_latin_accent('ż'), 'z');
        assert_eq!(fold_latin_accent('ő'), 'o');
        assert_eq!(fold_latin_accent('ű'), 'u');
    }

    #[test]
    fn onnx_embedder_derives_dynamic_model_version_from_filename_and_dims() {
        let dir = unique_temp_dir("dyn-ver");

        // 1. Default filename + default dims keeps canonical DEFAULT_EMBED_MODEL_VER.
        let default_emb = OnnxEmbedder::new(OnnxEmbedderConfig {
            model_path: dir.join(DEFAULT_EMBED_MODEL_FILENAME),
            vocab_path: dir.join(DEFAULT_EMBED_VOCAB_FILENAME),
            ..OnnxEmbedderConfig::default()
        });
        assert_eq!(default_emb.model_version(), DEFAULT_EMBED_MODEL_VER);

        // 2. Changing model_filename automatically derives `{filename}:{dims}` even when config
        //    still holds DEFAULT_EMBED_MODEL_VER, invalidating stale cached vectors.
        let custom_emb = OnnxEmbedder::new(OnnxEmbedderConfig {
            model_path: dir.join("bge-base-en-v1.5-int8.onnx"),
            vocab_path: dir.join(DEFAULT_EMBED_VOCAB_FILENAME),
            model_version: DEFAULT_EMBED_MODEL_VER.to_string(),
            ..OnnxEmbedderConfig::default()
        });
        assert_eq!(
            custom_emb.model_version(),
            format!("bge-base-en-v1.5-int8.onnx:{DEFAULT_EMBED_DIMS}")
        );
        assert_ne!(custom_emb.model_version(), DEFAULT_EMBED_MODEL_VER);

        // 3. Explicit custom model_version override is respected verbatim.
        let pinned_emb = OnnxEmbedder::new(OnnxEmbedderConfig {
            model_path: dir.join("custom.onnx"),
            vocab_path: dir.join(DEFAULT_EMBED_VOCAB_FILENAME),
            model_version: "custom-pinned-v3".to_string(),
            ..OnnxEmbedderConfig::default()
        });
        assert_eq!(pinned_emb.model_version(), "custom-pinned-v3");

        // 4. Non-default runtime dims derive `{filename}:{dims}` even for default filename.
        assert_eq!(
            derive_onnx_model_version(
                &dir.join(DEFAULT_EMBED_MODEL_FILENAME),
                DEFAULT_EMBED_MODEL_VER,
                768,
            ),
            format!("{DEFAULT_EMBED_MODEL_FILENAME}:768")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn onnx_embedder_caches_load_failure_with_cooldown_and_recovers_after_expiry() {
        let dir = unique_temp_dir("load-fail-cooldown");
        let model_path = dir.join(DEFAULT_EMBED_MODEL_FILENAME);
        let vocab_path = dir.join(DEFAULT_EMBED_VOCAB_FILENAME);
        // Write regular files on disk so `is_available()` starts true, but vocab is invalid
        // (missing [CLS]/[SEP]/[UNK]) so load fails deterministically without requiring ORT.
        std::fs::write(&model_path, b"not-a-valid-onnx-model").unwrap();
        std::fs::write(&vocab_path, "invalid_vocab_without_special_tokens\n").unwrap();

        let embedder = OnnxEmbedder::new(OnnxEmbedderConfig {
            enabled: true,
            model_path,
            vocab_path,
            ..OnnxEmbedderConfig::default()
        })
        .with_load_failure_cooldown(Duration::from_millis(80));

        assert!(
            embedder.is_available(),
            "files exist before first load attempt"
        );

        // First attempt hits InvalidVocab and caches the load failure.
        let err1 = embedder.embed_document("hello world").unwrap_err();
        assert!(matches!(err1, EmbedError::InvalidVocab(_)));

        // During cooldown, `is_available()` returns false and direct calls fail fast from cache.
        assert!(
            !embedder.is_available(),
            "is_available() must return false while in load-failure cooldown"
        );
        let err2 = embedder.embed_document("hello again").unwrap_err();
        assert!(
            matches!(err2, EmbedError::OrtInit(ref msg) if msg.contains("cooldown")),
            "second attempt during cooldown must short-circuit with cooldown error, got: {err2:?}"
        );

        // After cooldown expires, `is_available()` flips back to true so callers can retry.
        std::thread::sleep(Duration::from_millis(100));
        assert!(
            embedder.is_available(),
            "is_available() must recover once load-failure cooldown expires"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn trim_glibc_heap_is_safe_and_idempotent() {
        let mut scratch = vec![0x5Au8; 1024 * 1024];
        scratch[0] = 1;
        drop(scratch);
        trim_glibc_heap();
        trim_glibc_heap();
    }

    #[test]
    fn onnx_embedder_idle_unload_respects_disabled_and_expiry_boundaries() {
        let now = Instant::now();
        assert!(!is_idle_expired(now, 0, now + Duration::from_secs(3600)));
        assert!(!is_idle_expired(now, 300, now + Duration::from_secs(299)));
        assert!(is_idle_expired(now, 300, now + Duration::from_secs(300)));
        assert!(is_idle_expired(now, 300, now + Duration::from_secs(301)));

        let dir = unique_temp_dir("idle-unload-disabled");
        let model_path = dir.join(DEFAULT_EMBED_MODEL_FILENAME);
        let vocab_path = dir.join(DEFAULT_EMBED_VOCAB_FILENAME);
        std::fs::write(&model_path, b"fake-onnx").unwrap();
        std::fs::write(&vocab_path, sample_vocab()).unwrap();

        let keep_resident = OnnxEmbedder::new(OnnxEmbedderConfig {
            enabled: true,
            model_path,
            vocab_path,
            idle_unload_secs: 0,
            ..OnnxEmbedderConfig::default()
        });
        assert!(!keep_resident.is_loaded());
        assert!(!keep_resident.unload_if_idle());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sha256_matches_nist_fips_180_4_test_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            sha256_hex(
                b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"
            ),
            "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"
        );

        // Streaming 1,000,000 'a' bytes across unaligned chunk boundaries (NIST FIPS 180-4).
        let mut hasher = Sha256::new();
        let chunk = [b'a'; 777];
        let mut remaining = 1_000_000usize;
        while remaining > 0 {
            let take = remaining.min(chunk.len());
            hasher.update(&chunk[..take]);
            remaining -= take;
        }
        assert_eq!(
            hasher.finalize_hex(),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );

        // Every built-in embed_model_specs() entry has a pinned 64-hex SHA-256 digest.
        for spec in embed_model_specs() {
            let digest = expected_embed_sha256(spec.filename)
                .unwrap_or_else(|| panic!("missing pinned SHA-256 for {}", spec.filename));
            assert_eq!(digest.len(), 64);
            assert!(digest.chars().all(|c| c.is_ascii_hexdigit()));
        }
    }

    #[tokio::test]
    async fn download_verified_artifact_accepts_valid_sha256_and_rejects_tampered_payload() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let payload = b"genuine-onnx-model-bytes-for-sha256-verification";
        let expected = sha256_hex(payload);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            for idx in 0..2 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut req_buf = [0u8; 1024];
                let _ = sock.read(&mut req_buf).await;
                let body: &[u8] = if idx == 0 {
                    payload
                } else {
                    b"tampered-onnx-model-bytes-attacker-payload"
                };
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = sock.write_all(header.as_bytes()).await;
                let _ = sock.write_all(body).await;
                let _ = sock.shutdown().await;
            }
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let dir = unique_temp_dir("sha256-verify");
        let url = format!("http://{addr}/model.onnx");

        // 1. Matching SHA-256 installs atomically.
        let ok_path = download_verified_artifact(
            &client,
            &dir,
            "valid.onnx",
            &url,
            1024 * 1024,
            Some(&expected),
        )
        .await
        .expect("matching SHA-256 must succeed");
        assert_eq!(std::fs::read(&ok_path).unwrap(), payload);

        // 2. Tampered download is rejected BEFORE atomic rename and temp file is unlinked.
        let err = download_verified_artifact(
            &client,
            &dir,
            "tampered.onnx",
            &url,
            1024 * 1024,
            Some(&expected),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, EmbedError::ChecksumMismatch { ref filename, .. } if filename == "tampered.onnx"),
            "expected ChecksumMismatch, got {err:?}"
        );
        assert!(
            !dir.join("tampered.onnx").exists(),
            "tampered artifact must never be renamed into destination"
        );
        let entries: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            entries,
            vec!["valid.onnx".to_string()],
            "no leftover temp files may remain after checksum failure"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
