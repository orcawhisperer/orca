//! Pure-Rust HuggingFace `tokenizer.json` decoder for local ONNX ASR models
//! (Moonshine Base/Tiny SentencePiece BPE, Unigram, and GPT-2 ByteLevel BPE).
//!
//! Zero external tokenizer crates required: enforces strict symlink rejection and a 16 MiB
//! file-size cap via [`crate::fs_safe`], skips special tokens, decodes SentencePiece `▁`
//! (`U+2581`), ByteLevel `Ġ` (via the standard GPT-2 byte-to-unicode inverse map), and
//! `<0xXX>` raw UTF-8 byte fallback tokens cleanly.

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::Path;

use crate::asr::AsrError;
use crate::fs_safe;

/// Maximum accepted HuggingFace `tokenizer.json` file size (16 MiB).
pub const MAX_TOKENIZER_FILE_BYTES: u64 = 16 * 1024 * 1024;
/// Fallback beginning-of-sequence token ID for Moonshine / Llama SentencePiece tokenizers.
pub const DEFAULT_BOS_TOKEN_ID: i64 = 1;
/// Fallback end-of-sequence token ID for Moonshine / Llama SentencePiece tokenizers.
pub const DEFAULT_EOS_TOKEN_ID: i64 = 2;

const BOS_TOKEN_CANDIDATES: &[&str] = &["<s>", "<|startoftranscript|>", "<bos>", "[BOS]"];
const EOS_TOKEN_CANDIDATES: &[&str] = &["</s>", "<|endoftext|>", "<eos>", "[EOS]"];
const ALWAYS_SPECIAL_TOKENS: &[&str] = &[
    "<s>",
    "</s>",
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    "[BOS]",
    "[EOS]",
    "[PAD]",
    "[UNK]",
    "<|startoftranscript|>",
    "<|endoftext|>",
];

/// Subword decoding convention detected from `tokenizer.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecoderStyle {
    /// SentencePiece / Metaspace (`▁` = space, plus `<0xXX>` byte fallback).
    SentencePiece,
    /// GPT-2 / RoBERTa / Whisper ByteLevel BPE (`Ġ` = space via inverse byte-to-unicode table).
    ByteLevel,
}

/// Pure-Rust HuggingFace `tokenizer.json` token-ID decoder.
#[derive(Debug, Clone)]
pub struct HfTokenizer {
    id_to_token: HashMap<i64, String>,
    special_ids: HashSet<i64>,
    bos_token_id: i64,
    eos_token_id: i64,
    style: DecoderStyle,
    gpt2_unicode_to_byte: HashMap<char, u8>,
}

impl HfTokenizer {
    /// Loads and parses a HuggingFace `tokenizer.json` file safely, rejecting symlinks
    /// across ancestor directories and the leaf file as well as files exceeding 16 MiB.
    pub fn from_file(path: &Path) -> Result<Self, AsrError> {
        fs_safe::reject_symlink_path(path).map_err(|err| {
            if fs_safe::is_symlink_rejection(&err) {
                AsrError::SymlinkRejected(err.to_string())
            } else {
                AsrError::Io(err)
            }
        })?;

        let file = match fs_safe::open_file_nofollow(path) {
            Ok(f) => f,
            Err(err) if fs_safe::is_symlink_rejection(&err) => {
                return Err(AsrError::SymlinkRejected(format!(
                    "refusing to follow symlink '{}'",
                    path.display()
                )));
            }
            Err(err) if err.kind() == std::io::ErrorKind::InvalidData => {
                return Err(AsrError::InvalidTokenizer(format!(
                    "tokenizer path '{}' is not a regular file",
                    path.display()
                )));
            }
            Err(err) => return Err(AsrError::Io(err)),
        };

        let meta = file.metadata()?;
        if meta.len() > MAX_TOKENIZER_FILE_BYTES {
            return Err(AsrError::InvalidTokenizer(format!(
                "tokenizer file '{}' ({} bytes) exceeds {} byte limit",
                path.display(),
                meta.len(),
                MAX_TOKENIZER_FILE_BYTES
            )));
        }

        let cap = (meta.len() as usize).min(MAX_TOKENIZER_FILE_BYTES as usize);
        let mut buf = Vec::with_capacity(cap);
        let mut bounded = file.take(MAX_TOKENIZER_FILE_BYTES + 1);
        bounded.read_to_end(&mut buf)?;
        if buf.len() as u64 > MAX_TOKENIZER_FILE_BYTES {
            return Err(AsrError::InvalidTokenizer(format!(
                "tokenizer file '{}' exceeded {} byte limit while reading",
                path.display(),
                MAX_TOKENIZER_FILE_BYTES
            )));
        }

        let raw = String::from_utf8(buf).map_err(|err| {
            AsrError::InvalidTokenizer(format!(
                "tokenizer file '{}' is not valid UTF-8: {err}",
                path.display()
            ))
        })?;
        Self::from_json_str(&raw)
    }

    /// Parses a HuggingFace `tokenizer.json` payload from JSON text.
    pub fn from_json_str(raw: &str) -> Result<Self, AsrError> {
        let root: serde_json::Value = serde_json::from_str(raw)
            .map_err(|err| AsrError::InvalidTokenizer(format!("invalid tokenizer.json: {err}")))?;
        let obj = root.as_object().ok_or_else(|| {
            AsrError::InvalidTokenizer("tokenizer.json root must be a JSON object".into())
        })?;

        let mut id_to_token: HashMap<i64, String> = HashMap::new();
        let mut token_to_id: HashMap<String, i64> = HashMap::new();
        let mut special_ids: HashSet<i64> = HashSet::new();

        if let Some(vocab_val) = obj.get("model").and_then(|m| m.get("vocab")) {
            match vocab_val {
                serde_json::Value::Object(map) => {
                    id_to_token.reserve(map.len());
                    for (token, id_val) in map {
                        if let Some(id) = id_val.as_i64() {
                            id_to_token.insert(id, token.clone());
                            token_to_id.entry(token.clone()).or_insert(id);
                        }
                    }
                }
                serde_json::Value::Array(items) => {
                    id_to_token.reserve(items.len());
                    for (idx, item) in items.iter().enumerate() {
                        let token = item
                            .as_array()
                            .and_then(|pair| pair.first())
                            .and_then(serde_json::Value::as_str)
                            .or_else(|| item.as_str());
                        if let Some(tok) = token {
                            let id = idx as i64;
                            id_to_token.insert(id, tok.to_string());
                            token_to_id.entry(tok.to_string()).or_insert(id);
                        }
                    }
                }
                _ => {
                    return Err(AsrError::InvalidTokenizer(
                        "tokenizer.json model.vocab must be an object or array".into(),
                    ));
                }
            }
        }

        let mut added_special_tokens: HashMap<String, i64> = HashMap::new();
        if let Some(added) = obj
            .get("added_tokens")
            .and_then(serde_json::Value::as_array)
        {
            for entry in added {
                let Some(entry_obj) = entry.as_object() else {
                    continue;
                };
                let Some(id) = entry_obj.get("id").and_then(serde_json::Value::as_i64) else {
                    continue;
                };
                let Some(content) = entry_obj.get("content").and_then(serde_json::Value::as_str)
                else {
                    continue;
                };
                let is_special = entry_obj
                    .get("special")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);

                id_to_token.insert(id, content.to_string());
                token_to_id.insert(content.to_string(), id);
                if is_special {
                    special_ids.insert(id);
                    added_special_tokens.insert(content.to_string(), id);
                }
            }
        }

        if id_to_token.is_empty() {
            return Err(AsrError::InvalidTokenizer(
                "tokenizer.json contains an empty vocabulary".into(),
            ));
        }

        let bos_token_id = find_token_id(
            BOS_TOKEN_CANDIDATES,
            &added_special_tokens,
            &token_to_id,
            DEFAULT_BOS_TOKEN_ID,
        );
        let eos_token_id = find_token_id(
            EOS_TOKEN_CANDIDATES,
            &added_special_tokens,
            &token_to_id,
            DEFAULT_EOS_TOKEN_ID,
        );

        special_ids.insert(bos_token_id);
        special_ids.insert(eos_token_id);
        for &tok in ALWAYS_SPECIAL_TOKENS {
            if let Some(&id) = token_to_id.get(tok) {
                special_ids.insert(id);
            }
        }

        let style = detect_decoder_style(obj, &id_to_token, &special_ids);
        let gpt2_unicode_to_byte = if style == DecoderStyle::ByteLevel {
            build_gpt2_unicode_to_byte()
        } else {
            HashMap::new()
        };

        Ok(Self {
            id_to_token,
            special_ids,
            bos_token_id,
            eos_token_id,
            style,
            gpt2_unicode_to_byte,
        })
    }

    /// Returns the total number of distinct token IDs loaded from `tokenizer.json`.
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Returns the beginning-of-sequence token ID (`1` fallback).
    pub fn bos_token_id(&self) -> i64 {
        self.bos_token_id
    }

    /// Returns the end-of-sequence token ID (`2` fallback).
    pub fn eos_token_id(&self) -> i64 {
        self.eos_token_id
    }

    /// Returns the detected subword decoding style.
    pub fn decoder_style(&self) -> DecoderStyle {
        self.style
    }

    /// Returns `true` if `id` is marked as a special token and skipped during decoding.
    pub fn is_special(&self, id: i64) -> bool {
        self.special_ids.contains(&id)
    }

    /// Decodes a sequence of generated token IDs into trimmed UTF-8 text, skipping special tokens.
    pub fn decode(&self, token_ids: &[i64]) -> String {
        let mut bytes: Vec<u8> = Vec::with_capacity(token_ids.len().saturating_mul(4));
        let mut utf8_buf = [0u8; 4];

        for &id in token_ids {
            if self.special_ids.contains(&id) {
                continue;
            }
            let Some(token) = self.id_to_token.get(&id) else {
                continue;
            };
            if let Some(raw_byte) = parse_hex_byte_token(token) {
                bytes.push(raw_byte);
                continue;
            }

            match self.style {
                DecoderStyle::SentencePiece => {
                    for ch in token.chars() {
                        if ch == '\u{2581}' {
                            bytes.push(b' ');
                        } else {
                            bytes.extend_from_slice(ch.encode_utf8(&mut utf8_buf).as_bytes());
                        }
                    }
                }
                DecoderStyle::ByteLevel => {
                    for ch in token.chars() {
                        if let Some(&b) = self.gpt2_unicode_to_byte.get(&ch) {
                            bytes.push(b);
                        } else if ch == '\u{2581}' {
                            bytes.push(b' ');
                        } else {
                            bytes.extend_from_slice(ch.encode_utf8(&mut utf8_buf).as_bytes());
                        }
                    }
                }
            }
        }

        String::from_utf8_lossy(&bytes).trim().to_string()
    }
}

fn find_token_id(
    candidates: &[&str],
    added_special: &HashMap<String, i64>,
    vocab: &HashMap<String, i64>,
    fallback: i64,
) -> i64 {
    for &name in candidates {
        if let Some(&id) = added_special.get(name) {
            return id;
        }
    }
    for &name in candidates {
        if let Some(&id) = vocab.get(name) {
            return id;
        }
    }
    fallback
}

/// Parses SentencePiece raw byte fallback tokens of the exact form `<0xXX>` (2 strict ASCII hex digits).
#[inline]
fn parse_hex_byte_token(token: &str) -> Option<u8> {
    let bytes = token.as_bytes();
    if bytes.len() == 6
        && bytes[0] == b'<'
        && bytes[1] == b'0'
        && bytes[2] == b'x'
        && bytes[5] == b'>'
        && bytes[3].is_ascii_hexdigit()
        && bytes[4].is_ascii_hexdigit()
    {
        u8::from_str_radix(&token[3..5], 16).ok()
    } else {
        None
    }
}

fn json_spec_has_type(val: &serde_json::Value, target_type: &str) -> bool {
    let Some(obj) = val.as_object() else {
        return false;
    };
    if obj.get("type").and_then(serde_json::Value::as_str) == Some(target_type) {
        return true;
    }
    for child_key in ["decoders", "pretokenizers"] {
        if let Some(arr) = obj.get(child_key).and_then(serde_json::Value::as_array) {
            if arr.iter().any(|item| json_spec_has_type(item, target_type)) {
                return true;
            }
        }
    }
    false
}

fn detect_decoder_style(
    root: &serde_json::Map<String, serde_json::Value>,
    id_to_token: &HashMap<i64, String>,
    special_ids: &HashSet<i64>,
) -> DecoderStyle {
    if let Some(decoder) = root.get("decoder") {
        if json_spec_has_type(decoder, "ByteLevel") {
            return DecoderStyle::ByteLevel;
        }
        if json_spec_has_type(decoder, "Metaspace")
            || json_spec_has_type(decoder, "ByteFallback")
            || json_spec_has_type(decoder, "Replace")
        {
            return DecoderStyle::SentencePiece;
        }
    }
    if let Some(pre) = root.get("pre_tokenizer") {
        if json_spec_has_type(pre, "ByteLevel") {
            return DecoderStyle::ByteLevel;
        }
        if json_spec_has_type(pre, "Metaspace") {
            return DecoderStyle::SentencePiece;
        }
    }

    let mut saw_byte_level_space = false;
    let mut saw_sentencepiece_space = false;
    for (id, tok) in id_to_token {
        if special_ids.contains(id) {
            continue;
        }
        if tok.contains('\u{2581}') {
            saw_sentencepiece_space = true;
            break;
        }
        if tok.contains('\u{0120}') {
            saw_byte_level_space = true;
        }
    }
    if saw_byte_level_space && !saw_sentencepiece_space {
        DecoderStyle::ByteLevel
    } else {
        DecoderStyle::SentencePiece
    }
}

/// Builds the exact inverse of HuggingFace/GPT-2's `bytes_to_unicode()` 256-entry bijection.
fn build_gpt2_unicode_to_byte() -> HashMap<char, u8> {
    let mut direct = [false; 256];
    for b in b'!'..=b'~' {
        direct[b as usize] = true;
    }
    for b in 0xA1u8..=0xACu8 {
        direct[b as usize] = true;
    }
    for b in 0xAEu8..=0xFFu8 {
        direct[b as usize] = true;
    }

    let mut map = HashMap::with_capacity(256);
    let mut next_codepoint: u32 = 256;
    for raw in 0u16..=255 {
        let b = raw as u8;
        if direct[b as usize] {
            map.insert(char::from(b), b);
        } else {
            if let Some(ch) = char::from_u32(next_codepoint) {
                map.insert(ch, b);
            }
            next_codepoint += 1;
        }
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn make_temp_dir(prefix: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn decodes_sentencepiece_metaspace_and_skips_special_tokens() {
        let json = r#"{
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
                    {"type": "ByteFallback"},
                    {"type": "Fuse"}
                ]
            },
            "added_tokens": [
                {"id": 0, "content": "<unk>", "special": true},
                {"id": 1, "content": "<s>", "special": true},
                {"id": 2, "content": "</s>", "special": true},
                {"id": 99, "content": "<|custom_special|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "<unk>": 0,
                    "<s>": 1,
                    "</s>": 2,
                    "\u2581open": 10,
                    "\u2581the": 11,
                    "\u2581term": 12,
                    "inal": 13,
                    "!": 14
                }
            }
        }"#;

        let tok = HfTokenizer::from_json_str(json).expect("parse SentencePiece tokenizer.json");
        assert_eq!(tok.decoder_style(), DecoderStyle::SentencePiece);
        assert_eq!(tok.bos_token_id(), 1);
        assert_eq!(tok.eos_token_id(), 2);
        assert!(tok.is_special(0));
        assert!(tok.is_special(1));
        assert!(tok.is_special(2));
        assert!(tok.is_special(99));
        assert!(!tok.is_special(10));

        let decoded = tok.decode(&[1, 10, 99, 11, 12, 13, 14, 2, 0]);
        assert_eq!(decoded, "open the terminal!");
    }

    #[test]
    fn decodes_bytelevel_bpe_with_gpt2_inverse_map_and_utf8() {
        // GPT-2 ByteLevel: 'Ġ' (U+0120) -> space; 'Ã' (0xC3) + '©' (0xA9) -> UTF-8 "é".
        let json = r#"{
            "decoder": {"type": "ByteLevel"},
            "added_tokens": [
                {"id": 50257, "content": "<|startoftranscript|>", "special": true},
                {"id": 50256, "content": "<|endoftext|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "Hello": 10,
                    "\u0120caf": 11,
                    "\u00c3\u00a9": 12,
                    "\u0120world": 13
                }
            }
        }"#;

        let tok = HfTokenizer::from_json_str(json).expect("parse ByteLevel tokenizer.json");
        assert_eq!(tok.decoder_style(), DecoderStyle::ByteLevel);
        assert_eq!(tok.bos_token_id(), 50257);
        assert_eq!(tok.eos_token_id(), 50256);

        let decoded = tok.decode(&[50257, 10, 11, 12, 13, 50256]);
        assert_eq!(decoded, "Hello café world");
    }

    #[test]
    fn decodes_raw_hex_byte_fallback_utf8_sequences() {
        // UTF-8 for "’" (U+2019 RIGHT SINGLE QUOTATION MARK) is E2 80 99;
        // UTF-8 for "é" (U+00E9) is C3 A9.
        let json = r#"{
            "model": {
                "type": "BPE",
                "vocab": {
                    "<s>": 1,
                    "</s>": 2,
                    "\u2581it": 10,
                    "<0xE2>": 11,
                    "<0x80>": 12,
                    "<0x99>": 13,
                    "s": 14,
                    "\u2581caf": 15,
                    "<0xC3>": 16,
                    "<0xA9>": 17
                }
            }
        }"#;

        let tok = HfTokenizer::from_json_str(json).expect("parse byte fallback tokenizer.json");
        assert_eq!(tok.decoder_style(), DecoderStyle::SentencePiece);
        assert_eq!(
            tok.decode(&[1, 10, 11, 12, 13, 14, 15, 16, 17, 2]),
            "it’s café"
        );

        // Guard against Rust's `u8::from_str_radix("+A", 16) == Ok(0x0A)` quirk.
        assert_eq!(parse_hex_byte_token("<0x0A>"), Some(0x0A));
        assert_eq!(parse_hex_byte_token("<0xff>"), Some(0xFF));
        assert_eq!(parse_hex_byte_token("<0x+A>"), None);
        assert_eq!(parse_hex_byte_token("<0x-1>"), None);
        assert_eq!(parse_hex_byte_token("<0x A>"), None);

        let sign_json = r#"{
            "model": {
                "type": "BPE",
                "vocab": {
                    "<0x+A>": 3
                }
            }
        }"#;
        let sign_tok = HfTokenizer::from_json_str(sign_json).unwrap();
        assert_eq!(sign_tok.decode(&[3]), "<0x+A>");
    }

    #[test]
    fn decodes_unigram_array_vocab_format_and_defaults_bos_eos() {
        let json = r#"{
            "model": {
                "type": "Unigram",
                "vocab": [
                    ["<unk>", 0.0],
                    ["<s>", 0.0],
                    ["</s>", 0.0],
                    ["\u2581hey", -1.2],
                    ["\u2581orca", -1.5]
                ]
            }
        }"#;

        let tok = HfTokenizer::from_json_str(json).expect("parse Unigram tokenizer.json");
        assert_eq!(tok.vocab_size(), 5);
        assert_eq!(tok.bos_token_id(), 1);
        assert_eq!(tok.eos_token_id(), 2);
        assert_eq!(tok.decode(&[1, 3, 4, 2]), "hey orca");
    }

    #[test]
    fn rejects_symlink_and_oversized_tokenizer_files() {
        let dir = make_temp_dir("orca-asr-tok-sec");

        // 1. Symlink rejection
        #[cfg(unix)]
        {
            let real = dir.join("real_tokenizer.json");
            std::fs::write(&real, r#"{"model":{"vocab":{"a":3}}}"#).unwrap();
            let link = dir.join("link_tokenizer.json");
            std::os::unix::fs::symlink(&real, &link).unwrap();
            let err = HfTokenizer::from_file(&link).unwrap_err();
            assert!(
                matches!(err, AsrError::SymlinkRejected(_)),
                "expected SymlinkRejected, got {err:?}"
            );
        }

        // 2. Oversized file (> 16 MiB) rejection
        let huge = dir.join("huge_tokenizer.json");
        {
            let f = std::fs::File::create(&huge).unwrap();
            f.set_len(MAX_TOKENIZER_FILE_BYTES + 1).unwrap();
        }
        let err = HfTokenizer::from_file(&huge).unwrap_err();
        assert!(
            matches!(err, AsrError::InvalidTokenizer(ref msg) if msg.contains("exceeds")),
            "expected InvalidTokenizer size error, got {err:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
