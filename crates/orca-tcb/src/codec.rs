//! Layer-0 pure-Rust codecs and text sanitization helpers:
//! - Canonical FIPS 180-4 SHA-256 ([`Sha256`], [`sha256_bytes`], [`sha256_hex`])
//! - Canonical RFC 4648 Base64 encoder ([`encode_base64`])
//! - Canonical single-line text sanitizer & bidi/ellipsis helpers ([`sanitize_single_line`])
//!
//! Architectural invariant: zero external crate dependencies and zero upward dependencies.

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
pub struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_bytes: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    /// Creates a new SHA-256 streaming hasher initialized to the FIPS 180-4 IV.
    pub fn new() -> Self {
        Self {
            state: SHA256_H0,
            block: [0u8; 64],
            block_len: 0,
            total_bytes: 0,
        }
    }

    /// Feeds `data` into the SHA-256 compression state.
    pub fn update(&mut self, mut data: &[u8]) {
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

    /// Finalizes the digest and returns the 32-byte raw SHA-256 hash.
    pub fn finalize(mut self) -> [u8; 32] {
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

    /// Finalizes the digest and returns a 64-character lowercase hexadecimal string.
    pub fn finalize_hex(self) -> String {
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

/// Computes the raw 32-byte SHA-256 digest of `data` (FIPS 180-4, pure Rust).
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize()
}

/// Computes the lowercase hex-encoded SHA-256 digest of `data` (FIPS 180-4, pure Rust).
pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize_hex()
}

// ============================================================================
// Pure-Rust RFC 4648 Base64 Encoder
// ============================================================================

const BASE64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard RFC 4648 base64 encoder (used for inline image payloads across brain providers).
pub fn encode_base64(input: &[u8]) -> String {
    if input.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let (chunks, rem) = input.as_chunks::<3>();
    for chunk in chunks {
        let n = (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]);
        out.push(BASE64_TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(BASE64_TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(BASE64_TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push(BASE64_TABLE[(n & 0x3F) as usize] as char);
    }
    match rem.len() {
        1 => {
            let n = u32::from(rem[0]) << 16;
            out.push(BASE64_TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(BASE64_TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let n = (u32::from(rem[0]) << 16) | (u32::from(rem[1]) << 8);
            out.push(BASE64_TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(BASE64_TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push(BASE64_TABLE[((n >> 6) & 0x3F) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

// ============================================================================
// Single-Line Text Sanitization & Unicode Bidi Guards
// ============================================================================

/// Returns `true` if `c` is a Unicode bidirectional override / isolate control character.
pub fn is_bidi_control(c: char) -> bool {
    matches!(
        c,
        '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
    )
}

/// Truncates `input` to at most `max_chars` Unicode scalar values, appending `'…'` when truncated.
pub fn truncate_chars_ellipsis(input: &str, max_chars: usize) -> String {
    let count = input.chars().count();
    if count <= max_chars {
        return input.to_string();
    }
    if max_chars == 0 {
        return String::new();
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let mut out: String = input.chars().take(max_chars - 1).collect();
    while out.ends_with(' ') {
        out.pop();
    }
    out.push('…');
    out
}

/// Sanitizes single-line UI/event text fields: strips control & bidi override characters,
/// collapses whitespace, and bounds output to `<= max_chars` Unicode scalar characters.
/// Preserves literal `<` and `>` for `Text.PlainText` rendering.
pub fn sanitize_single_line(input: &str, max_chars: usize) -> String {
    if max_chars == 0 || input.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(input.len().min(max_chars.saturating_mul(4)));
    let mut prev_space = true;
    for ch in input.chars() {
        let mapped = match ch {
            '\n' | '\r' | '\t' => Some(' '),
            c if c.is_control() || is_bidi_control(c) => None,
            c => Some(c),
        };
        let Some(c) = mapped else {
            continue;
        };
        if c == ' ' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(c);
            prev_space = false;
        }
    }
    while out.ends_with(' ') {
        out.pop();
    }
    truncate_chars_ellipsis(&out, max_chars)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_fips_180_4_test_vectors() {
        // NIST FIPS 180-4 empty message
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(sha256_bytes(b"")[0], 0xe3);
        assert_eq!(sha256_bytes(b"")[31], 0x55);

        // NIST single-block vector: "abc"
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        // NIST 448-bit (two-block padding boundary) vector
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );

        // NIST 896-bit multi-block vector
        assert_eq!(
            sha256_hex(
                b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"
            ),
            "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"
        );

        // NIST 1,000,000 repetitions of 'a'
        let million_a = vec![b'a'; 1_000_000];
        assert_eq!(
            sha256_hex(&million_a),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );

        // Streaming chunked equivalence across misaligned block sizes
        let payload =
            b"The quick brown fox jumps over the lazy dog. 0123456789 ABCDEFGHIJKLMNOPQRSTUVWXYZ!";
        let expected = sha256_bytes(payload);
        for step in [1usize, 3, 7, 15, 55, 56, 63, 64, 65] {
            let mut h = Sha256::new();
            for chunk in payload.chunks(step) {
                h.update(chunk);
            }
            assert_eq!(h.finalize(), expected, "streaming mismatch at step={step}");
        }
    }

    #[test]
    fn base64_matches_rfc_4648_vectors() {
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foob"), "Zm9vYg==");
        assert_eq!(encode_base64(b"fooba"), "Zm9vYmE=");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
        assert_eq!(encode_base64(&[0x89, b'P', b'N', b'G']), "iVBORw==");
    }

    #[test]
    fn sanitize_single_line_strips_controls_bidi_and_truncates() {
        assert_eq!(
            sanitize_single_line("  \x00hello\t\r\n  \u{202E}world\x07!  ", 64),
            "hello world!"
        );
        assert_eq!(sanitize_single_line("<b>literal</b>", 64), "<b>literal</b>");
        assert_eq!(sanitize_single_line("abcdef", 4), "abc…");
        assert_eq!(sanitize_single_line("abcdef", 1), "…");
        assert_eq!(sanitize_single_line("abcdef", 0), "");
    }

    fn decode_base64_for_test(encoded: &str) -> Vec<u8> {
        assert!(
            encoded.len().is_multiple_of(4),
            "base64 output length must be a multiple of 4"
        );
        let val = |b: u8| -> u8 {
            match b {
                b'A'..=b'Z' => b - b'A',
                b'a'..=b'z' => b - b'a' + 26,
                b'0'..=b'9' => b - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                other => panic!("unexpected base64 byte: {other:#x}"),
            }
        };
        let bytes = encoded.as_bytes();
        let (chunks, rem) = bytes.as_chunks::<4>();
        assert!(rem.is_empty());
        let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
        for (idx, chunk) in chunks.iter().enumerate() {
            let is_last = (idx + 1) * 4 == bytes.len();
            let pad = chunk.iter().rev().take_while(|&&b| b == b'=').count();
            assert!(
                pad == 0 || (is_last && pad <= 2),
                "padding only allowed at end (<=2)"
            );
            let a = val(chunk[0]);
            let b = val(chunk[1]);
            out.push((a << 2) | (b >> 4));
            if chunk[2] != b'=' {
                let c = val(chunk[2]);
                out.push((b << 4) | (c >> 2));
                if chunk[3] != b'=' {
                    let d = val(chunk[3]);
                    out.push((c << 6) | d);
                }
            } else {
                assert_eq!(chunk[3], b'=', "double padding must be symmetric");
            }
        }
        out
    }

    #[test]
    fn adversarial_bidi_overrides_c0_c1_controls_and_nul_are_stripped() {
        // Every bidi override / isolate / directional mark in the guarded set.
        let bidi_chars = [
            '\u{061C}', '\u{200E}', '\u{200F}', '\u{202A}', '\u{202B}', '\u{202C}', '\u{202D}',
            '\u{202E}', '\u{2066}', '\u{2067}', '\u{2068}', '\u{2069}',
        ];
        for ch in bidi_chars {
            assert!(
                is_bidi_control(ch),
                "expected bidi control for U+{:04X}",
                ch as u32
            );
            let payload = format!("safe{ch}text");
            let cleaned = sanitize_single_line(&payload, 64);
            assert_eq!(cleaned, "safetext", "failed to strip U+{:04X}", ch as u32);
            assert!(!cleaned.chars().any(is_bidi_control));
        }

        // Trojan Source style mixed bidi + NUL + C0 + DEL + C1 controls.
        let mut all_controls = String::from("alpha");
        for code in 0x00u32..=0x1F {
            if !matches!(code, 0x09 | 0x0A | 0x0D) {
                all_controls.push(char::from_u32(code).unwrap());
            }
        }
        all_controls.push('\u{007F}');
        for code in 0x80u32..=0x9F {
            all_controls.push(char::from_u32(code).unwrap());
        }
        all_controls.push_str("beta\0\u{202E}\u{2066}gamma\u{2069}");

        let sanitized = sanitize_single_line(&all_controls, 128);
        assert_eq!(sanitized, "alphabetagamma");
        assert!(!sanitized
            .chars()
            .any(|c| c.is_control() || is_bidi_control(c)));

        // Control-only and whitespace+bidi-only inputs collapse cleanly to empty string.
        assert_eq!(
            sanitize_single_line("\0\x01\x07\u{0085}\u{009F}\u{202E}\u{2066}", 32),
            ""
        );
        assert_eq!(sanitize_single_line(" \t\r\n \u{200E}\u{202D} \t ", 32), "");
    }

    #[test]
    fn adversarial_multibyte_utf8_truncation_boundaries_never_split_codepoints() {
        // Mix 1-byte ASCII, 2-byte accented, 3-byte CJK/symbols, and 4-byte emoji.
        let corpus = [
            "café résumé naïve",
            "日本語テスト文字列です",
            "🦀🚀🔥✨🧪🎯",
            "aé中🦀bö漢🚀c",
            "word   \t\n  🦀🚀🔥  \u{202E}end",
        ];
        for raw in corpus {
            let full = sanitize_single_line(raw, 1024);
            let full_chars = full.chars().count();
            for cap in 0..=(full_chars + 2) {
                let s = sanitize_single_line(raw, cap);
                let t = truncate_chars_ellipsis(&full, cap);
                assert_eq!(s, t, "sanitize and truncate diverged at cap={cap}");
                assert!(
                    s.chars().count() <= cap,
                    "exceeded char cap {cap}: got {} chars ({s:?})",
                    s.chars().count()
                );
                if cap == 0 {
                    assert!(s.is_empty());
                } else if full_chars > cap {
                    assert!(
                        s.ends_with('…'),
                        "expected ellipsis at cap={cap}, got {s:?}"
                    );
                } else {
                    assert_eq!(s, full);
                }
            }
        }

        // Trailing space immediately before the truncation cut is trimmed before '…'.
        assert_eq!(truncate_chars_ellipsis("abc def", 5), "abc…");
    }

    #[test]
    fn adversarial_base64_roundtrip_across_all_byte_values_and_padding_boundaries() {
        // Every length 0..=67 covers all mod-3 padding classes and multi-chunk boundaries.
        for len in 0..=67usize {
            let input: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(37).wrapping_add(13)) & 0xFF) as u8)
                .collect();
            let encoded = encode_base64(&input);
            let decoded = decode_base64_for_test(&encoded);
            assert_eq!(decoded, input, "base64 round-trip failed for len={len}");
        }

        // Full 0x00..=0xFF byte alphabet, all-NUL, and all-0xFF adversarial buffers.
        let all_bytes: Vec<u8> = (0u8..=255).collect();
        assert_eq!(
            decode_base64_for_test(&encode_base64(&all_bytes)),
            all_bytes
        );
        let all_nul = vec![0u8; 35];
        assert_eq!(decode_base64_for_test(&encode_base64(&all_nul)), all_nul);
        let all_ff = vec![0xFFu8; 37];
        assert_eq!(decode_base64_for_test(&encode_base64(&all_ff)), all_ff);
    }
}
