//! Zero-new-crate, zero-`unsafe` RFC 6455 client-only WebSocket transport over `tokio-rustls` +
//! `rustls` (`ring`) + `webpki-roots`.
//!
//! Security invariants:
//! - Production [`LiveWsClient::connect`] strictly requires `wss://` with `webpki-roots` TLS
//!   certificate verification; plaintext `ws://` is permitted ONLY in `#[cfg(test)]` loopback
//!   helpers targeting `127.0.0.1` or `::1`.
//! - API keys are passed strictly via the `x-goog-api-key` HTTP request header, NEVER in URL query
//!   strings, `Debug` output, logs, or error strings.
//! - All host, path, query, and header inputs are validated against CR/LF/NUL control characters
//!   to prevent HTTP header injection.
//! - Hard memory caps: [`MAX_HTTP_HEADER_BYTES`] (16 KiB) and [`MAX_WS_MESSAGE_BYTES`] (4 MiB).
//! - [`LiveWsReader::recv_event`] is strictly cancellation-safe inside `tokio::select!`.

use std::io;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use rustls::RootCertStore;
use rustls_pki_types::ServerName;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf, ReadHalf, WriteHalf};
use tokio::net::TcpStream;
use tokio_rustls::client::TlsStream;
use tokio_rustls::TlsConnector;
use url::Url;
use uuid::Uuid;

use crate::codec::encode_base64;

use super::LiveError;

/// Maximum allowed HTTP/1.1 WebSocket upgrade response header size (16 KiB).
pub const MAX_HTTP_HEADER_BYTES: usize = 16 * 1024;

/// Maximum allowed WebSocket message payload size after fragmentation reassembly (4 MiB).
pub const MAX_WS_MESSAGE_BYTES: usize = 4 * 1024 * 1024;

/// Default timeout covering TCP connect, TLS handshake, and HTTP/1.1 WebSocket upgrade.
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum payload length for RFC 6455 control frames (Close, Ping, Pong).
const MAX_CONTROL_FRAME_BYTES: usize = 125;

/// RFC 6455 Section 1.3 WebSocket handshake GUID.
const WS_GUID: &[u8] = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

const OPCODE_CONTINUATION: u8 = 0x0;
const OPCODE_TEXT: u8 = 0x1;
const OPCODE_BINARY: u8 = 0x2;
const OPCODE_CLOSE: u8 = 0x8;
const OPCODE_PING: u8 = 0x9;
const OPCODE_PONG: u8 = 0xA;

/// Pure-Rust RFC 3174 SHA-1 digest (used exclusively for RFC 6455 `Sec-WebSocket-Accept`).
pub fn sha1_digest(data: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len().saturating_add(72));
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let (blocks, _) = padded.as_chunks::<64>();
    for block in blocks {
        let mut w = [0u32; 80];
        let (words, _) = block.as_chunks::<4>();
        for (dst, &src) in w[..16].iter_mut().zip(words.iter()) {
            *dst = u32::from_be_bytes(src);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &word) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC_u32),
                _ => (b ^ c ^ d, 0xCA62_C1D6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(word);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }

        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0u8; 20];
    out[0..4].copy_from_slice(&h0.to_be_bytes());
    out[4..8].copy_from_slice(&h1.to_be_bytes());
    out[8..12].copy_from_slice(&h2.to_be_bytes());
    out[12..16].copy_from_slice(&h3.to_be_bytes());
    out[16..20].copy_from_slice(&h4.to_be_bytes());
    out
}

/// Computes the expected RFC 6455 `Sec-WebSocket-Accept` header value for `sec_websocket_key`.
pub fn compute_websocket_accept(sec_websocket_key: &str) -> String {
    let key = sec_websocket_key.trim().as_bytes();
    let mut combined = Vec::with_capacity(key.len() + WS_GUID.len());
    combined.extend_from_slice(key);
    combined.extend_from_slice(WS_GUID);
    let digest = sha1_digest(&combined);
    encode_base64(&digest)
}

/// Generates a random 16-byte base64-encoded `Sec-WebSocket-Key` using OS CSPRNG via `Uuid::new_v4`.
fn generate_ws_key() -> String {
    let a = *Uuid::new_v4().as_bytes();
    let b = *Uuid::new_v4().as_bytes();
    let mut nonce = [0u8; 16];
    for (i, slot) in nonce.iter_mut().enumerate() {
        *slot = a[i] ^ b[(i + 5) % 16];
    }
    encode_base64(&nonce)
}

/// Generates a 4-byte RFC 6455 client masking key using OS CSPRNG bytes from `Uuid::new_v4`.
fn generate_mask_key() -> [u8; 4] {
    let b = *Uuid::new_v4().as_bytes();
    // Bytes 0..4 of a v4 UUID are pure CSPRNG bits (version/variant bits live at bytes 6 and 8).
    [b[0], b[1], b[2], b[3]]
}

/// Rejects CR, LF, NUL, and any ASCII control characters to prevent HTTP header/request smuggling.
pub(crate) fn validate_no_control_chars(value: &str, field_name: &str) -> Result<(), LiveError> {
    if value
        .bytes()
        .any(|b| b == b'\r' || b == b'\n' || b == b'\0' || b < 0x20 || b == 0x7F)
    {
        return Err(LiveError::InvalidConfig(format!(
            "{field_name} contains forbidden control characters"
        )));
    }
    Ok(())
}

/// Validated WebSocket target parsed from a `wss://` (or test-only loopback `ws://`) URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedWsUrl {
    pub(crate) use_tls: bool,
    pub(crate) host: String,
    pub(crate) port: u16,
    pub(crate) host_header: String,
    pub(crate) request_target: String,
}

impl ParsedWsUrl {
    pub(crate) fn parse(raw_url: &str, allow_plaintext_loopback: bool) -> Result<Self, LiveError> {
        let trimmed = raw_url.trim();
        if trimmed.is_empty() {
            return Err(LiveError::InvalidConfig(
                "WebSocket URL cannot be empty".to_string(),
            ));
        }
        validate_no_control_chars(trimmed, "WebSocket URL")?;

        let parsed = Url::parse(trimmed)
            .map_err(|e| LiveError::InvalidConfig(format!("invalid WebSocket URL: {e}")))?;

        if !parsed.username().is_empty() || parsed.password().is_some() {
            return Err(LiveError::InvalidConfig(
                "WebSocket URL must not contain userinfo credentials".to_string(),
            ));
        }

        let (use_tls, default_port) = match parsed.scheme() {
            "wss" => (true, 443u16),
            "ws" if allow_plaintext_loopback => (false, 80u16),
            other => {
                return Err(LiveError::InvalidConfig(format!(
                    "WebSocket scheme '{other}' is forbidden (production requires wss://)"
                )));
            }
        };

        let host_raw = parsed
            .host_str()
            .filter(|h| !h.is_empty())
            .ok_or_else(|| LiveError::InvalidConfig("WebSocket URL missing host".to_string()))?;
        validate_no_control_chars(host_raw, "WebSocket host")?;

        // Strip brackets for IPv6 host handling when building TCP addr / ServerName.
        let bare_host = host_raw
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(host_raw);

        if !use_tls && !matches!(bare_host, "127.0.0.1" | "::1") {
            return Err(LiveError::InvalidConfig(
                "plaintext ws:// is restricted strictly to loopback 127.0.0.1 or ::1".to_string(),
            ));
        }

        // Defense-in-depth: never allow API keys to be passed via URL query parameters.
        for (k, _) in parsed.query_pairs() {
            let lower = k.to_ascii_lowercase();
            if matches!(
                lower.as_str(),
                "key" | "api_key" | "apikey" | "x-goog-api-key"
            ) {
                return Err(LiveError::InvalidConfig(
                    "API keys must never be placed in WebSocket URL query strings".to_string(),
                ));
            }
        }

        let port = parsed.port().unwrap_or(default_port);
        let path = if parsed.path().is_empty() {
            "/"
        } else {
            parsed.path()
        };
        let request_target = match parsed.query() {
            Some(q) if !q.is_empty() => format!("{path}?{q}"),
            _ => path.to_string(),
        };
        validate_no_control_chars(&request_target, "WebSocket request target")?;
        if request_target.bytes().any(|b| b.is_ascii_whitespace()) {
            return Err(LiveError::InvalidConfig(
                "WebSocket request target contains whitespace".to_string(),
            ));
        }

        let formatted_host = if bare_host.contains(':') {
            format!("[{bare_host}]")
        } else {
            bare_host.to_string()
        };
        let host_header = if port == default_port {
            formatted_host
        } else {
            format!("{formatted_host}:{port}")
        };

        Ok(Self {
            use_tls,
            host: bare_host.to_string(),
            port,
            host_header,
            request_target,
        })
    }

    pub(crate) fn connect_addr(&self) -> String {
        if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }
}

/// Incoming RFC 6455 WebSocket event yielded by [`LiveWsReader::recv_event`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WsIncoming {
    Text(String),
    Binary(Vec<u8>),
    Ping(Vec<u8>),
    Pong(Vec<u8>),
    Close { code: Option<u16>, reason: String },
}

/// High-level incoming WebSocket message yielded by [`LiveWsClient::recv_message`]
/// (Ping frames are answered automatically with Pong).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WsMessage {
    Text(String),
    Binary(Vec<u8>),
    Close { code: Option<u16>, reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RawFrame {
    pub(crate) fin: bool,
    pub(crate) opcode: u8,
    pub(crate) payload: Vec<u8>,
}

/// Encodes an RFC 6455 client-to-server masked frame.
pub fn encode_client_frame(
    fin: bool,
    opcode: u8,
    payload: &[u8],
    mask_key: [u8; 4],
) -> Result<Vec<u8>, LiveError> {
    if opcode >= 0x8 {
        if !fin {
            return Err(LiveError::Protocol(
                "control frames must not be fragmented".to_string(),
            ));
        }
        if payload.len() > MAX_CONTROL_FRAME_BYTES {
            return Err(LiveError::Protocol(format!(
                "control frame payload {} exceeds 125 bytes",
                payload.len()
            )));
        }
    }
    if payload.len() > MAX_WS_MESSAGE_BYTES {
        return Err(LiveError::Protocol(format!(
            "outgoing WebSocket frame {} exceeds {MAX_WS_MESSAGE_BYTES} byte cap",
            payload.len()
        )));
    }

    let extra_len_bytes = if payload.len() <= 125 {
        0
    } else if payload.len() <= u16::MAX as usize {
        2
    } else {
        8
    };
    let mut out = Vec::with_capacity(2 + extra_len_bytes + 4 + payload.len());
    let b0 = if fin { 0x80 } else { 0x00 } | (opcode & 0x0F);
    out.push(b0);

    if payload.len() <= 125 {
        out.push(0x80 | (payload.len() as u8));
    } else if payload.len() <= u16::MAX as usize {
        out.push(0x80 | 126);
        out.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    } else {
        out.push(0x80 | 127);
        out.extend_from_slice(&(payload.len() as u64).to_be_bytes());
    }

    out.extend_from_slice(&mask_key);
    for (i, &byte) in payload.iter().enumerate() {
        out.push(byte ^ mask_key[i & 3]);
    }
    Ok(out)
}

/// Encodes an RFC 6455 Close frame payload (`u16` big-endian status code + UTF-8 reason, capped to
/// 125 bytes total).
pub fn encode_close_payload(code: u16, reason: &str) -> Vec<u8> {
    let mut payload = Vec::with_capacity(2 + reason.len().min(MAX_CONTROL_FRAME_BYTES - 2));
    payload.extend_from_slice(&code.to_be_bytes());
    let max_reason = MAX_CONTROL_FRAME_BYTES - 2;
    let mut reason_end = reason.len().min(max_reason);
    while reason_end > 0 && !reason.is_char_boundary(reason_end) {
        reason_end -= 1;
    }
    payload.extend_from_slice(&reason.as_bytes()[..reason_end]);
    payload
}

/// Parses an RFC 6455 Close frame payload into `(code, reason)`.
pub fn parse_close_payload(payload: &[u8]) -> Result<(Option<u16>, String), LiveError> {
    match payload.len() {
        0 => Ok((None, String::new())),
        1 => Err(LiveError::Protocol(
            "RFC 6455 close frame payload cannot be 1 byte".to_string(),
        )),
        _ => {
            let code = u16::from_be_bytes([payload[0], payload[1]]);
            let reason = String::from_utf8(payload[2..].to_vec()).map_err(|_| {
                LiveError::Protocol("RFC 6455 close reason is not valid UTF-8".to_string())
            })?;
            Ok((Some(code), reason))
        }
    }
}

/// Attempts to parse one complete RFC 6455 frame from `buf[pos..]`.
///
/// Returns `Ok(None)` when more bytes are needed without mutating `pos` (strictly cancel-safe).
/// Immediately rejects malformed headers or payloads exceeding `max_payload` before buffering.
pub(crate) fn try_decode_frame(
    buf: &[u8],
    pos: &mut usize,
    max_payload: usize,
    allow_masked: bool,
) -> Result<Option<RawFrame>, LiveError> {
    let avail = &buf[*pos..];
    if avail.len() < 2 {
        return Ok(None);
    }

    let b0 = avail[0];
    let b1 = avail[1];

    if (b0 & 0x70) != 0 {
        return Err(LiveError::Protocol(
            "RFC 6455 non-zero RSV bits received without negotiated extension".to_string(),
        ));
    }

    let fin = (b0 & 0x80) != 0;
    let opcode = b0 & 0x0F;
    let masked = (b1 & 0x80) != 0;
    if masked && !allow_masked {
        return Err(LiveError::Protocol(
            "server sent masked WebSocket frame (forbidden by RFC 6455)".to_string(),
        ));
    }

    let is_control = opcode >= 0x8;
    if !matches!(
        opcode,
        OPCODE_CONTINUATION
            | OPCODE_TEXT
            | OPCODE_BINARY
            | OPCODE_CLOSE
            | OPCODE_PING
            | OPCODE_PONG
    ) {
        return Err(LiveError::Protocol(format!(
            "unsupported WebSocket opcode 0x{opcode:x}"
        )));
    }
    if is_control && !fin {
        return Err(LiveError::Protocol(
            "fragmented WebSocket control frame".to_string(),
        ));
    }

    let len7 = b1 & 0x7F;
    let (payload_len, mut header_len): (usize, usize) = match len7 {
        0..=125 => (usize::from(len7), 2),
        126 => {
            if avail.len() < 4 {
                return Ok(None);
            }
            let len = u16::from_be_bytes([avail[2], avail[3]]);
            (usize::from(len), 4)
        }
        127 => {
            if avail.len() < 10 {
                return Ok(None);
            }
            let raw = u64::from_be_bytes([
                avail[2], avail[3], avail[4], avail[5], avail[6], avail[7], avail[8], avail[9],
            ]);
            if (raw & (1u64 << 63)) != 0 {
                return Err(LiveError::Protocol(
                    "RFC 6455 64-bit frame length has MSB set".to_string(),
                ));
            }
            let len = usize::try_from(raw).map_err(|_| {
                LiveError::Protocol("WebSocket frame length exceeds addressable limit".to_string())
            })?;
            (len, 10)
        }
        _ => unreachable!(),
    };

    if is_control && payload_len > MAX_CONTROL_FRAME_BYTES {
        return Err(LiveError::Protocol(format!(
            "control frame payload {payload_len} exceeds 125 bytes"
        )));
    }
    if payload_len > max_payload {
        return Err(LiveError::Protocol(format!(
            "WebSocket frame payload {payload_len} exceeds maximum {max_payload} bytes"
        )));
    }

    let mask_key = if masked {
        if avail.len() < header_len + 4 {
            return Ok(None);
        }
        let k = [
            avail[header_len],
            avail[header_len + 1],
            avail[header_len + 2],
            avail[header_len + 3],
        ];
        header_len += 4;
        Some(k)
    } else {
        None
    };

    let total_len = header_len.checked_add(payload_len).ok_or_else(|| {
        LiveError::Protocol("WebSocket frame length arithmetic overflow".to_string())
    })?;
    if avail.len() < total_len {
        return Ok(None);
    }

    let mut payload = avail[header_len..total_len].to_vec();
    if let Some(k) = mask_key {
        for (i, byte) in payload.iter_mut().enumerate() {
            *byte ^= k[i & 3];
        }
    }

    *pos += total_len;
    Ok(Some(RawFrame {
        fin,
        opcode,
        payload,
    }))
}

/// Stateful RFC 6455 fragmentation reassembler enforcing [`MAX_WS_MESSAGE_BYTES`].
#[derive(Debug, Default)]
struct FrameAssembler {
    frag_opcode: Option<u8>,
    frag_buf: Vec<u8>,
}

impl FrameAssembler {
    fn push_frame(&mut self, frame: RawFrame) -> Result<Option<WsIncoming>, LiveError> {
        match frame.opcode {
            OPCODE_PING => Ok(Some(WsIncoming::Ping(frame.payload))),
            OPCODE_PONG => Ok(Some(WsIncoming::Pong(frame.payload))),
            OPCODE_CLOSE => {
                let (code, reason) = parse_close_payload(&frame.payload)?;
                Ok(Some(WsIncoming::Close { code, reason }))
            }
            OPCODE_TEXT | OPCODE_BINARY => {
                if self.frag_opcode.is_some() {
                    return Err(LiveError::Protocol(
                        "received new data frame while fragmented message in progress".to_string(),
                    ));
                }
                if frame.fin {
                    self.finish_data_message(frame.opcode, frame.payload)
                        .map(Some)
                } else {
                    self.frag_opcode = Some(frame.opcode);
                    self.frag_buf = frame.payload;
                    Ok(None)
                }
            }
            OPCODE_CONTINUATION => {
                let Some(opcode) = self.frag_opcode else {
                    return Err(LiveError::Protocol(
                        "received continuation frame with no fragmented message in progress"
                            .to_string(),
                    ));
                };
                let next_len = self.frag_buf.len().saturating_add(frame.payload.len());
                if next_len > MAX_WS_MESSAGE_BYTES {
                    self.frag_opcode = None;
                    self.frag_buf.clear();
                    return Err(LiveError::Protocol(format!(
                        "fragmented WebSocket message {next_len} exceeds {MAX_WS_MESSAGE_BYTES} byte cap"
                    )));
                }
                self.frag_buf.extend_from_slice(&frame.payload);
                if frame.fin {
                    self.frag_opcode = None;
                    let payload = std::mem::take(&mut self.frag_buf);
                    self.finish_data_message(opcode, payload).map(Some)
                } else {
                    Ok(None)
                }
            }
            other => Err(LiveError::Protocol(format!(
                "unexpected WebSocket opcode 0x{other:x}"
            ))),
        }
    }

    fn finish_data_message(&self, opcode: u8, payload: Vec<u8>) -> Result<WsIncoming, LiveError> {
        match opcode {
            OPCODE_TEXT => {
                let text = String::from_utf8(payload).map_err(|_| {
                    LiveError::Protocol("WebSocket text frame is not valid UTF-8".to_string())
                })?;
                Ok(WsIncoming::Text(text))
            }
            OPCODE_BINARY => Ok(WsIncoming::Binary(payload)),
            other => Err(LiveError::Protocol(format!(
                "unexpected data opcode 0x{other:x}"
            ))),
        }
    }
}

/// Validates an HTTP/1.1 `101 Switching Protocols` upgrade response header block.
pub(crate) fn validate_handshake_response(
    header_bytes: &[u8],
    expected_accept: &str,
) -> Result<(), LiveError> {
    let text = std::str::from_utf8(header_bytes).map_err(|_| {
        LiveError::Protocol("WebSocket handshake response headers are not valid UTF-8".to_string())
    })?;
    let mut lines = text.split("\r\n");
    let status_line = lines.next().ok_or_else(|| {
        LiveError::Protocol("empty WebSocket HTTP handshake response".to_string())
    })?;

    let mut status_parts = status_line.splitn(3, ' ');
    let version = status_parts.next().unwrap_or("");
    let status_str = status_parts.next().unwrap_or("");
    let reason = status_parts.next().unwrap_or("").trim();

    if !version.eq_ignore_ascii_case("HTTP/1.1") {
        return Err(LiveError::Protocol(format!(
            "unexpected WebSocket handshake HTTP version '{version}'"
        )));
    }
    let status: u16 = status_str.parse().map_err(|_| {
        LiveError::Protocol(format!(
            "invalid WebSocket handshake HTTP status '{status_str}'"
        ))
    })?;
    if status != 101 {
        let short_reason: String = reason
            .chars()
            .filter(|c| !c.is_control())
            .take(120)
            .collect();
        return Err(LiveError::HttpHandshakeStatus {
            status,
            reason: short_reason,
        });
    }

    let mut saw_upgrade = false;
    let mut saw_connection = false;
    let mut accept_value: Option<&str> = None;

    for line in lines {
        if line.is_empty() {
            break;
        }
        let Some((name, val)) = line.split_once(':') else {
            continue;
        };
        let name = name.trim();
        let val = val.trim();
        if name.eq_ignore_ascii_case("upgrade") {
            if val.eq_ignore_ascii_case("websocket") {
                saw_upgrade = true;
            }
        } else if name.eq_ignore_ascii_case("connection") {
            if val
                .split(',')
                .any(|tok| tok.trim().eq_ignore_ascii_case("upgrade"))
            {
                saw_connection = true;
            }
        } else if name.eq_ignore_ascii_case("sec-websocket-accept") {
            accept_value = Some(val);
        }
    }

    if !saw_upgrade {
        return Err(LiveError::Protocol(
            "WebSocket 101 response missing 'Upgrade: websocket' header".to_string(),
        ));
    }
    if !saw_connection {
        return Err(LiveError::Protocol(
            "WebSocket 101 response missing 'Connection: Upgrade' header".to_string(),
        ));
    }
    match accept_value {
        Some(actual) if actual == expected_accept => Ok(()),
        Some(_) => Err(LiveError::Protocol(
            "WebSocket 101 response Sec-WebSocket-Accept mismatch".to_string(),
        )),
        None => Err(LiveError::Protocol(
            "WebSocket 101 response missing Sec-WebSocket-Accept header".to_string(),
        )),
    }
}

/// Builds the raw HTTP/1.1 WebSocket Upgrade request bytes, placing `api_key` strictly in
/// `x-goog-api-key` (never in URL query parameters).
pub(crate) fn build_upgrade_request(
    parsed: &ParsedWsUrl,
    ws_key: &str,
    api_key: &str,
) -> Result<Vec<u8>, LiveError> {
    let trimmed_key = api_key.trim();
    if trimmed_key.is_empty() {
        return Err(LiveError::MissingApiKey);
    }
    validate_no_control_chars(trimmed_key, "x-goog-api-key")?;
    validate_no_control_chars(ws_key, "Sec-WebSocket-Key")?;

    let req = format!(
        "GET {} HTTP/1.1\r\n\
         Host: {}\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Key: {}\r\n\
         Sec-WebSocket-Version: 13\r\n\
         x-goog-api-key: {}\r\n\
         \r\n",
        parsed.request_target, parsed.host_header, ws_key, trimmed_key
    );
    Ok(req.into_bytes())
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

/// Internal transport stream abstracting production TLS and test-only loopback TCP.
enum WsStream {
    Tls(Box<TlsStream<TcpStream>>),
    #[cfg(test)]
    Plain(TcpStream),
}

impl AsyncRead for WsStream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Tls(stream) => Pin::new(stream).poll_read(cx, buf),
            #[cfg(test)]
            Self::Plain(stream) => Pin::new(stream).poll_read(cx, buf),
        }
    }
}

impl AsyncWrite for WsStream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            Self::Tls(stream) => Pin::new(stream).poll_write(cx, buf),
            #[cfg(test)]
            Self::Plain(stream) => Pin::new(stream).poll_write(cx, buf),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Tls(stream) => Pin::new(stream).poll_flush(cx),
            #[cfg(test)]
            Self::Plain(stream) => Pin::new(stream).poll_flush(cx),
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Tls(stream) => Pin::new(stream).poll_shutdown(cx),
            #[cfg(test)]
            Self::Plain(stream) => Pin::new(stream).poll_shutdown(cx),
        }
    }
}

/// Cancellation-safe read half of a connected [`LiveWsClient`].
pub struct LiveWsReader {
    half: ReadHalf<WsStream>,
    read_buf: Vec<u8>,
    read_pos: usize,
    assembler: FrameAssembler,
}

impl LiveWsReader {
    fn new(half: ReadHalf<WsStream>, leftover: Vec<u8>) -> Self {
        Self {
            half,
            read_buf: leftover,
            read_pos: 0,
            assembler: FrameAssembler::default(),
        }
    }

    fn compact_if_needed(&mut self) {
        if self.read_pos == self.read_buf.len() {
            self.read_buf.clear();
            self.read_pos = 0;
        } else if self.read_pos >= 8192 {
            self.read_buf.drain(..self.read_pos);
            self.read_pos = 0;
        }
    }

    /// Reads the next complete RFC 6455 event (`Text`, `Binary`, `Ping`, `Pong`, or `Close`),
    /// returning `Ok(None)` on clean EOF.
    ///
    /// **Cancellation safety:** safe to poll directly inside `tokio::select!`. Partial network
    /// reads and partially reassembled fragments remain intact if another select branch fires.
    pub async fn recv_event(&mut self) -> Result<Option<WsIncoming>, LiveError> {
        loop {
            while let Some(frame) = try_decode_frame(
                &self.read_buf,
                &mut self.read_pos,
                MAX_WS_MESSAGE_BYTES,
                false,
            )? {
                self.compact_if_needed();
                if let Some(event) = self.assembler.push_frame(frame)? {
                    return Ok(Some(event));
                }
            }
            self.compact_if_needed();

            let mut tmp = [0u8; 8192];
            let n = self
                .half
                .read(&mut tmp)
                .await
                .map_err(|e| LiveError::Transport(format!("WebSocket read error: {e}")))?;
            if n == 0 {
                return Ok(None);
            }
            self.read_buf.extend_from_slice(&tmp[..n]);
        }
    }
}

/// Write half of a connected [`LiveWsClient`].
pub struct LiveWsWriter {
    half: WriteHalf<WsStream>,
}

impl LiveWsWriter {
    fn new(half: WriteHalf<WsStream>) -> Self {
        Self { half }
    }

    /// Sends a masked RFC 6455 UTF-8 Text frame.
    pub async fn send_text(&mut self, text: &str) -> Result<(), LiveError> {
        self.send_frame(OPCODE_TEXT, text.as_bytes()).await
    }

    /// Sends a masked RFC 6455 Binary frame.
    pub async fn send_binary(&mut self, data: &[u8]) -> Result<(), LiveError> {
        self.send_frame(OPCODE_BINARY, data).await
    }

    /// Sends a masked RFC 6455 Pong frame replying to a server Ping.
    pub async fn send_pong(&mut self, payload: &[u8]) -> Result<(), LiveError> {
        let bounded = &payload[..payload.len().min(MAX_CONTROL_FRAME_BYTES)];
        self.send_frame(OPCODE_PONG, bounded).await
    }

    /// Sends a masked RFC 6455 Close frame with `code` (e.g. `1000`) and optional `reason`.
    pub async fn send_close(&mut self, code: u16, reason: &str) -> Result<(), LiveError> {
        let payload = encode_close_payload(code, reason);
        self.send_frame(OPCODE_CLOSE, &payload).await
    }

    async fn send_frame(&mut self, opcode: u8, payload: &[u8]) -> Result<(), LiveError> {
        let frame = encode_client_frame(true, opcode, payload, generate_mask_key())?;
        self.half
            .write_all(&frame)
            .await
            .map_err(|e| LiveError::Transport(format!("WebSocket write error: {e}")))?;
        self.half
            .flush()
            .await
            .map_err(|e| LiveError::Transport(format!("WebSocket flush error: {e}")))?;
        Ok(())
    }
}

/// Connected RFC 6455 WebSocket client.
pub struct LiveWsClient {
    reader: LiveWsReader,
    writer: LiveWsWriter,
}

impl LiveWsClient {
    /// Connects to a `wss://` endpoint over `tokio-rustls` + `webpki-roots` and completes the
    /// RFC 6455 HTTP/1.1 Upgrade handshake with `x-goog-api-key` authentication.
    ///
    /// Strictly refuses non-`wss://` schemes in production.
    pub async fn connect(
        url: &str,
        api_key: &str,
        connect_timeout: Duration,
    ) -> Result<Self, LiveError> {
        let parsed = ParsedWsUrl::parse(url, false)?;
        Self::connect_parsed(parsed, api_key, connect_timeout).await
    }

    /// Connected test pair after the upgrade. The server side receives real masked frames.
    #[cfg(test)]
    pub(crate) async fn test_pair() -> (Self, TcpStream) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let (client, server) = tokio::join!(
            TcpStream::connect(listener.local_addr().unwrap()),
            listener.accept()
        );
        let (reader, writer) = tokio::io::split(WsStream::Plain(client.unwrap()));
        (
            Self {
                reader: LiveWsReader::new(reader, Vec::new()),
                writer: LiveWsWriter::new(writer),
            },
            server.unwrap().0,
        )
    }

    /// Test-only helper allowing plaintext `ws://127.0.0.1:<port>/...` or `ws://[::1]:<port>/...`
    /// connections against an in-process mock WebSocket server.
    #[cfg(test)]
    pub(crate) async fn connect_loopback_for_test(
        url: &str,
        api_key: &str,
        connect_timeout: Duration,
    ) -> Result<Self, LiveError> {
        let parsed = ParsedWsUrl::parse(url, true)?;
        Self::connect_parsed(parsed, api_key, connect_timeout).await
    }

    async fn connect_parsed(
        parsed: ParsedWsUrl,
        api_key: &str,
        connect_timeout: Duration,
    ) -> Result<Self, LiveError> {
        let ws_key = generate_ws_key();
        let expected_accept = compute_websocket_accept(&ws_key);
        let upgrade_bytes = build_upgrade_request(&parsed, &ws_key, api_key)?;
        let connect_addr = parsed.connect_addr();

        let connect_fut = async move {
            let tcp = TcpStream::connect(&connect_addr)
                .await
                .map_err(|e| LiveError::Connect(format!("TCP connect failed: {e}")))?;
            let _ = tcp.set_nodelay(true);

            let mut stream = if parsed.use_tls {
                let tls_cfg = build_tls_client_config()?;
                let connector = TlsConnector::from(tls_cfg);
                let server_name = ServerName::try_from(parsed.host.clone()).map_err(|_| {
                    LiveError::InvalidConfig(format!("invalid TLS server name '{}'", parsed.host))
                })?;
                let tls = connector
                    .connect(server_name, tcp)
                    .await
                    .map_err(|e| LiveError::Tls(format!("TLS handshake failed: {e}")))?;
                WsStream::Tls(Box::new(tls))
            } else {
                #[cfg(test)]
                {
                    WsStream::Plain(tcp)
                }
                #[cfg(not(test))]
                {
                    return Err(LiveError::InvalidConfig(
                        "plaintext ws:// is disabled outside tests".to_string(),
                    ));
                }
            };

            stream.write_all(&upgrade_bytes).await.map_err(|e| {
                LiveError::Connect(format!("failed to send WebSocket upgrade request: {e}"))
            })?;
            stream.flush().await.map_err(|e| {
                LiveError::Connect(format!("failed to flush WebSocket upgrade request: {e}"))
            })?;

            let mut header_buf = Vec::with_capacity(1024);
            let mut scratch = [0u8; 2048];
            let header_end = loop {
                if let Some(idx) = find_header_end(&header_buf) {
                    break idx;
                }
                if header_buf.len() >= MAX_HTTP_HEADER_BYTES {
                    return Err(LiveError::Protocol(format!(
                        "WebSocket HTTP upgrade response exceeded {MAX_HTTP_HEADER_BYTES} bytes"
                    )));
                }
                let n = stream.read(&mut scratch).await.map_err(|e| {
                    LiveError::Connect(format!("failed to read WebSocket upgrade response: {e}"))
                })?;
                if n == 0 {
                    return Err(LiveError::Connect(
                        "server closed connection during WebSocket upgrade handshake".to_string(),
                    ));
                }
                let remaining = MAX_HTTP_HEADER_BYTES.saturating_sub(header_buf.len());
                if n > remaining && find_header_end(&header_buf).is_none() {
                    // Check if the terminator lies within the allowed header cap before rejecting.
                    header_buf.extend_from_slice(&scratch[..n]);
                    if let Some(idx) = find_header_end(&header_buf) {
                        if idx + 4 <= MAX_HTTP_HEADER_BYTES {
                            break idx;
                        }
                    }
                    return Err(LiveError::Protocol(format!(
                        "WebSocket HTTP upgrade response exceeded {MAX_HTTP_HEADER_BYTES} bytes"
                    )));
                }
                header_buf.extend_from_slice(&scratch[..n]);
            };

            validate_handshake_response(&header_buf[..header_end], &expected_accept)?;
            let leftover = header_buf[header_end + 4..].to_vec();

            let (read_half, write_half) = tokio::io::split(stream);
            Ok(Self {
                reader: LiveWsReader::new(read_half, leftover),
                writer: LiveWsWriter::new(write_half),
            })
        };

        tokio::time::timeout(connect_timeout, connect_fut)
            .await
            .map_err(|_| {
                LiveError::Connect(format!(
                    "WebSocket connect/handshake timed out after {}s",
                    connect_timeout.as_secs()
                ))
            })?
    }

    /// Splits this client into independent cancel-safe [`LiveWsReader`] and [`LiveWsWriter`] halves
    /// for full-duplex `tokio::select!` loops.
    pub fn split(self) -> (LiveWsReader, LiveWsWriter) {
        (self.reader, self.writer)
    }

    /// Sends a masked UTF-8 Text frame.
    pub async fn send_text(&mut self, text: &str) -> Result<(), LiveError> {
        self.writer.send_text(text).await
    }

    /// Sends a masked Binary frame.
    pub async fn send_binary(&mut self, data: &[u8]) -> Result<(), LiveError> {
        self.writer.send_binary(data).await
    }

    /// Sends a masked RFC 6455 Close frame (`code`, `reason`).
    pub async fn send_close(&mut self, code: u16, reason: &str) -> Result<(), LiveError> {
        self.writer.send_close(code, reason).await
    }

    /// Receives the next high-level message (`Text`, `Binary`, or `Close`), automatically replying
    /// with `Pong` on any server `Ping` frame and ignoring unsolicited `Pong` frames.
    pub async fn recv_message(&mut self) -> Result<Option<WsMessage>, LiveError> {
        loop {
            match self.reader.recv_event().await? {
                None => return Ok(None),
                Some(WsIncoming::Text(t)) => return Ok(Some(WsMessage::Text(t))),
                Some(WsIncoming::Binary(b)) => return Ok(Some(WsMessage::Binary(b))),
                Some(WsIncoming::Ping(payload)) => {
                    self.writer.send_pong(&payload).await?;
                }
                Some(WsIncoming::Pong(_)) => {}
                Some(WsIncoming::Close { code, reason }) => {
                    return Ok(Some(WsMessage::Close { code, reason }));
                }
            }
        }
    }
}

fn build_tls_client_config() -> Result<Arc<rustls::ClientConfig>, LiveError> {
    let mut root_store = RootCertStore::empty();
    root_store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());

    let mut config = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .map_err(|e| LiveError::Tls(format!("TLS protocol version setup failed: {e}")))?
    .with_root_certificates(root_store)
    .with_no_client_auth();
    // Force HTTP/1.1 ALPN so TLS frontends never negotiate h2 before HTTP/1.1 Upgrade.
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(Arc::new(config))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;

    fn to_hex(bytes: &[u8]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
        out
    }

    fn encode_server_frame(fin: bool, opcode: u8, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(if fin { 0x80 } else { 0x00 } | (opcode & 0x0F));
        if payload.len() <= 125 {
            out.push(payload.len() as u8);
        } else if payload.len() <= u16::MAX as usize {
            out.push(126);
            out.extend_from_slice(&(payload.len() as u16).to_be_bytes());
        } else {
            out.push(127);
            out.extend_from_slice(&(payload.len() as u64).to_be_bytes());
        }
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn sha1_and_websocket_accept_match_rfc3174_and_rfc6455_vectors() {
        // RFC 3174 / FIPS 180-1 vectors
        assert_eq!(
            to_hex(&sha1_digest(b"")),
            "da39a3ee5e6b4b0d3255bfef95601890afd80709"
        );
        assert_eq!(
            to_hex(&sha1_digest(b"abc")),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
        assert_eq!(
            to_hex(&sha1_digest(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
        );
        let million_a = vec![b'a'; 1_000_000];
        assert_eq!(
            to_hex(&sha1_digest(&million_a)),
            "34aa973cd4c4daa4f61eeb2bdbad27316534016f"
        );

        // RFC 6455 Section 1.3 canonical handshake vector
        assert_eq!(
            compute_websocket_accept("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    #[test]
    fn frame_encode_decode_masking_length_tiers_and_fragmentation() {
        // 7-bit length masked client frame
        let mask = [0x37, 0xFA, 0x21, 0x3D];
        let encoded = encode_client_frame(true, OPCODE_TEXT, b"Hello", mask).unwrap();
        assert_eq!(encoded[0], 0x81);
        assert_eq!(encoded[1], 0x85);
        let mut pos = 0;
        let decoded = try_decode_frame(&encoded, &mut pos, MAX_WS_MESSAGE_BYTES, true)
            .unwrap()
            .unwrap();
        assert_eq!(pos, encoded.len());
        assert!(decoded.fin);
        assert_eq!(decoded.opcode, OPCODE_TEXT);
        assert_eq!(decoded.payload, b"Hello");

        // Server-to-client decoder rejects masked frames per RFC 6455 §5.1
        let mut pos_strict = 0;
        assert!(try_decode_frame(&encoded, &mut pos_strict, MAX_WS_MESSAGE_BYTES, false).is_err());

        // 16-bit extended payload length (300 bytes)
        let med = vec![b'x'; 300];
        let enc_med = encode_client_frame(true, OPCODE_BINARY, &med, mask).unwrap();
        assert_eq!(enc_med[1], 0x80 | 126);
        let mut pos_med = 0;
        let dec_med = try_decode_frame(&enc_med, &mut pos_med, MAX_WS_MESSAGE_BYTES, true)
            .unwrap()
            .unwrap();
        assert_eq!(dec_med.payload, med);

        // 64-bit extended payload length (70_000 bytes)
        let large = vec![0x42u8; 70_000];
        let enc_large = encode_client_frame(true, OPCODE_BINARY, &large, mask).unwrap();
        assert_eq!(enc_large[1], 0x80 | 127);
        let mut pos_large = 0;
        let dec_large = try_decode_frame(&enc_large, &mut pos_large, MAX_WS_MESSAGE_BYTES, true)
            .unwrap()
            .unwrap();
        assert_eq!(dec_large.payload.len(), 70_000);

        // Oversized (>4 MiB) payload rejected immediately
        let mut oversized_hdr = vec![0x82, 127];
        oversized_hdr.extend_from_slice(&((MAX_WS_MESSAGE_BYTES as u64) + 1).to_be_bytes());
        let mut pos_big = 0;
        assert!(
            try_decode_frame(&oversized_hdr, &mut pos_big, MAX_WS_MESSAGE_BYTES, false).is_err()
        );

        // Fragmented Text message with interleaved Ping control frame
        let mut asm = FrameAssembler::default();
        assert_eq!(
            asm.push_frame(RawFrame {
                fin: false,
                opcode: OPCODE_TEXT,
                payload: b"Hel".to_vec(),
            })
            .unwrap(),
            None
        );
        assert_eq!(
            asm.push_frame(RawFrame {
                fin: true,
                opcode: OPCODE_PING,
                payload: b"keepalive".to_vec(),
            })
            .unwrap(),
            Some(WsIncoming::Ping(b"keepalive".to_vec()))
        );
        assert_eq!(
            asm.push_frame(RawFrame {
                fin: true,
                opcode: OPCODE_CONTINUATION,
                payload: b"lo!".to_vec(),
            })
            .unwrap(),
            Some(WsIncoming::Text("Hello!".to_string()))
        );

        // Close frame parsing
        let close_bytes = encode_close_payload(1000, "normal closure");
        assert_eq!(
            parse_close_payload(&close_bytes).unwrap(),
            (Some(1000), "normal closure".to_string())
        );
        assert_eq!(parse_close_payload(&[]).unwrap(), (None, String::new()));
        assert!(parse_close_payload(&[0x03]).is_err());
    }

    #[test]
    fn url_and_header_security_guards_reject_plaintext_query_keys_and_crlf() {
        // Production strictly forbids ws:// even on loopback
        assert!(ParsedWsUrl::parse("ws://127.0.0.1:8080/live", false).is_err());
        assert!(ParsedWsUrl::parse("http://example.com/live", false).is_err());
        assert!(ParsedWsUrl::parse("wss://user:pass@example.com/live", false).is_err());
        assert!(ParsedWsUrl::parse("wss://example.com/live?key=secret", false).is_err());
        assert!(ParsedWsUrl::parse("wss://example.com/live?api_key=secret", false).is_err());

        // Test loopback helper still rejects non-loopback ws://
        assert!(ParsedWsUrl::parse("ws://example.com/live", true).is_err());
        assert!(ParsedWsUrl::parse("ws://localhost:8080/live", true).is_err());
        assert!(ParsedWsUrl::parse("ws://127.0.0.1:8080/live", true).is_ok());

        // Valid wss URL
        let parsed = ParsedWsUrl::parse(
            "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
            false,
        )
        .unwrap();
        assert!(parsed.use_tls);
        assert_eq!(parsed.port, 443);
        assert_eq!(parsed.host_header, "generativelanguage.googleapis.com");

        // CRLF / NUL injection in API key or URL rejected
        assert!(build_upgrade_request(&parsed, "key==", "abc\r\nX-Evil: 1").is_err());
        assert!(build_upgrade_request(&parsed, "key==", "abc\nEvil").is_err());
        assert!(build_upgrade_request(&parsed, "key==", "abc\0def").is_err());
        assert!(build_upgrade_request(&parsed, "key==", "   ").is_err());
        assert!(ParsedWsUrl::parse("wss://example.com/live\r\nX-Injected: 1", false).is_err());

        // TLS config builds cleanly with webpki-roots and ring provider
        assert!(build_tls_client_config().is_ok());
    }

    async fn read_next_client_frame(
        sock: &mut TcpStream,
        in_buf: &mut Vec<u8>,
        in_pos: &mut usize,
    ) -> RawFrame {
        loop {
            if let Some(frame) =
                try_decode_frame(in_buf, in_pos, MAX_WS_MESSAGE_BYTES, true).unwrap()
            {
                return frame;
            }
            let mut b = [0u8; 4096];
            let n = sock.read(&mut b).await.unwrap();
            assert!(n > 0, "unexpected client EOF");
            in_buf.extend_from_slice(&b[..n]);
        }
    }

    #[tokio::test]
    async fn loopback_mock_ws_server_full_bidi_protocol_handshake_and_framing() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req_buf = Vec::new();
            let mut tmp = [0u8; 2048];
            let header_end = loop {
                let n = sock.read(&mut tmp).await.unwrap();
                assert!(n > 0);
                req_buf.extend_from_slice(&tmp[..n]);
                if let Some(idx) = find_header_end(&req_buf) {
                    break idx;
                }
            };
            let req_text = std::str::from_utf8(&req_buf[..header_end]).unwrap();
            assert!(req_text.starts_with("GET /ws/live HTTP/1.1\r\n"));
            assert!(
                req_text
                    .lines()
                    .any(|line| line.trim_end_matches('\r')
                        == "x-goog-api-key: test-secret-token-123")
            );
            assert!(!req_text.contains("?key="));

            let ws_key = req_text
                .lines()
                .find_map(|line| {
                    let (k, v) = line.split_once(':')?;
                    k.trim()
                        .eq_ignore_ascii_case("sec-websocket-key")
                        .then(|| v.trim().to_string())
                })
                .expect("Sec-WebSocket-Key header");
            let accept = compute_websocket_accept(&ws_key);
            let resp = format!(
                "HTTP/1.1 101 Switching Protocols\r\n\
                 Upgrade: websocket\r\n\
                 Connection: Upgrade\r\n\
                 Sec-WebSocket-Accept: {accept}\r\n\
                 \r\n"
            );
            sock.write_all(resp.as_bytes()).await.unwrap();

            let mut in_buf = req_buf[header_end + 4..].to_vec();
            let mut in_pos = 0usize;

            // 1. Receive BidiSetup text frame
            let f1 = read_next_client_frame(&mut sock, &mut in_buf, &mut in_pos).await;
            assert_eq!(f1.opcode, OPCODE_TEXT);
            let setup_text = String::from_utf8(f1.payload).unwrap();
            assert!(setup_text.contains("\"setup\""));

            // 2. Send Ping + fragmented setupComplete!
            sock.write_all(&encode_server_frame(true, OPCODE_PING, b"ping-1"))
                .await
                .unwrap();
            sock.write_all(&encode_server_frame(false, OPCODE_TEXT, b"{\"setup"))
                .await
                .unwrap();
            sock.write_all(&encode_server_frame(
                true,
                OPCODE_CONTINUATION,
                b"Complete\":{}}",
            ))
            .await
            .unwrap();

            // 3. Receive automatic Pong reply
            let pong = read_next_client_frame(&mut sock, &mut in_buf, &mut in_pos).await;
            assert_eq!(pong.opcode, OPCODE_PONG);
            assert_eq!(pong.payload, b"ping-1");

            // 4. Receive RealtimeInput PCM
            let f2 = read_next_client_frame(&mut sock, &mut in_buf, &mut in_pos).await;
            assert_eq!(f2.opcode, OPCODE_TEXT);
            assert!(String::from_utf8(f2.payload)
                .unwrap()
                .contains("\"realtimeInput\""));

            // 5. Send toolCall
            sock.write_all(&encode_server_frame(
                true,
                OPCODE_TEXT,
                br#"{"toolCall":{"functionCalls":[{"id":"call-1","name":"window_list","args":{}}]}}"#,
            ))
            .await
            .unwrap();

            // 6. Receive toolResponse
            let f3 = read_next_client_frame(&mut sock, &mut in_buf, &mut in_pos).await;
            assert_eq!(f3.opcode, OPCODE_TEXT);
            assert!(String::from_utf8(f3.payload)
                .unwrap()
                .contains("\"toolResponse\""));

            // 7. Send serverContent audio + interrupted
            sock.write_all(&encode_server_frame(
                true,
                OPCODE_TEXT,
                br#"{"serverContent":{"modelTurn":{"parts":[{"inlineData":{"mimeType":"audio/pcm;rate=24000","data":"AAAA"}}]},"interrupted":true}}"#,
            ))
            .await
            .unwrap();

            // 8. Receive Close 1000
            let close = read_next_client_frame(&mut sock, &mut in_buf, &mut in_pos).await;
            assert_eq!(close.opcode, OPCODE_CLOSE);
            let (code, _) = parse_close_payload(&close.payload).unwrap();
            assert_eq!(code, Some(1000));
        });

        let url = format!("ws://{addr}/ws/live");
        // Production connect MUST refuse ws:// even on loopback!
        assert!(
            LiveWsClient::connect(&url, "test-secret-token-123", Duration::from_secs(2))
                .await
                .is_err()
        );

        let mut client = LiveWsClient::connect_loopback_for_test(
            &url,
            "test-secret-token-123",
            Duration::from_secs(5),
        )
        .await
        .unwrap();

        client
            .send_text(r#"{"setup":{"model":"models/gemini-4-live"}}"#)
            .await
            .unwrap();

        // recv_message automatically answers Ping and reassembles fragmented setupComplete
        let m1 = client.recv_message().await.unwrap().unwrap();
        assert_eq!(m1, WsMessage::Text(r#"{"setupComplete":{}}"#.to_string()));

        client
            .send_text(
                r#"{"realtimeInput":{"audio":{"mimeType":"audio/pcm;rate=16000","data":"AAAA"}}}"#,
            )
            .await
            .unwrap();

        let m2 = client.recv_message().await.unwrap().unwrap();
        assert!(matches!(m2, WsMessage::Text(ref s) if s.contains("\"toolCall\"")));

        client
            .send_text(
                r#"{"toolResponse":{"functionResponses":[{"id":"call-1","name":"window_list","response":{"ok":true,"output":"ok"}}]}}"#,
            )
            .await
            .unwrap();

        let m3 = client.recv_message().await.unwrap().unwrap();
        assert!(matches!(m3, WsMessage::Text(ref s) if s.contains("\"interrupted\":true")));

        client.send_close(1000, "done").await.unwrap();
        server.await.unwrap();
    }

    #[tokio::test]
    async fn loopback_mock_websocket_server_handles_fragmented_binary_json_envelopes() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req_buf = Vec::new();
            let mut tmp = [0u8; 1024];
            let end = loop {
                let n = sock.read(&mut tmp).await.unwrap();
                assert!(n > 0);
                req_buf.extend_from_slice(&tmp[..n]);
                if let Some(idx) = find_header_end(&req_buf) {
                    break idx;
                }
            };
            let req_text = std::str::from_utf8(&req_buf[..end]).unwrap();
            let ws_key = req_text
                .lines()
                .find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.trim()
                        .eq_ignore_ascii_case("sec-websocket-key")
                        .then(|| v.trim().to_string())
                })
                .unwrap();
            let accept = compute_websocket_accept(&ws_key);
            let resp = format!(
                "HTTP/1.1 101 Switching Protocols\r\n\
                 Upgrade: websocket\r\n\
                 Connection: Upgrade\r\n\
                 Sec-WebSocket-Accept: {accept}\r\n\r\n"
            );
            sock.write_all(resp.as_bytes()).await.unwrap();

            let mut in_buf = req_buf[end + 4..].to_vec();
            let mut in_pos = 0usize;
            let _setup = read_next_client_frame(&mut sock, &mut in_buf, &mut in_pos).await;

            // Real Gemini Live servers deliver UTF-8 JSON inside Binary frames (opcode 2).
            sock.write_all(&encode_server_frame(false, OPCODE_BINARY, b"{\"setup"))
                .await
                .unwrap();
            sock.write_all(&encode_server_frame(
                true,
                OPCODE_CONTINUATION,
                b"Complete\":{}}",
            ))
            .await
            .unwrap();
            sock.write_all(&encode_server_frame(
                true,
                OPCODE_BINARY,
                br#"{"serverContent":{"turnComplete":true}}"#,
            ))
            .await
            .unwrap();

            let close = read_next_client_frame(&mut sock, &mut in_buf, &mut in_pos).await;
            assert_eq!(close.opcode, OPCODE_CLOSE);
        });

        let url = format!("ws://{addr}/ws/live");
        let mut client = LiveWsClient::connect_loopback_for_test(
            &url,
            "test-secret-token-bin",
            Duration::from_secs(5),
        )
        .await
        .unwrap();

        client
            .send_text(r#"{"setup":{"model":"models/gemini-4-live"}}"#)
            .await
            .unwrap();

        let m1 = client.recv_message().await.unwrap().unwrap();
        assert_eq!(m1, WsMessage::Binary(br#"{"setupComplete":{}}"#.to_vec()));
        let m2 = client.recv_message().await.unwrap().unwrap();
        assert_eq!(
            m2,
            WsMessage::Binary(br#"{"serverContent":{"turnComplete":true}}"#.to_vec())
        );

        client.send_close(1000, "done").await.unwrap();
        server.await.unwrap();
    }
}
