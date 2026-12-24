// Wire protocol constants, URL validation, and envelope constructors shared
// between the MV3 service worker and Node.js unit tests (zero npm deps).

export const PROTOCOL_VERSION = 1;
export const NATIVE_HOST_NAME = "com.orca.browser_bridge";
export const EXPECTED_EXTENSION_ID = "impkpchfibifmcehmadlbcgchiaccean";
export const MAX_NATIVE_FRAME_BYTES = 512 * 1024;
export const MAX_EXTRACT_TEXT_FRAME_BYTES = 480 * 1024;
export const MAX_SCREENSHOT_B64_BYTES = 350 * 1024;

export const CAPABILITIES = Object.freeze([
  "tabs",
  "navigate",
  "snapshot",
  "check_fresh",
  "act",
  "screenshot",
  "badges",
  "inspect_badge",
  "indicator",
  "guide_control",
  "extract_text",
  "media",
  "youtube_player_fullscreen",
  "focused_video_close",
  "tab_ops",
  "active_input",
]);

export const ERROR_CODES = Object.freeze({
  no_active_tab: "no_active_tab",
  restricted_url: "restricted_url",
  stale_snapshot: "stale_snapshot",
  target_occluded: "target_occluded",
  target_disabled: "target_disabled",
  target_not_found: "target_not_found",
  user_takeover: "user_takeover",
  invalid_option: "invalid_option",
  navigation_timeout: "navigation_timeout",
  permission_denied: "permission_denied",
  pinned_tab: "pinned_tab",
  invalid_request: "invalid_request",
  internal_error: "internal_error",
});

const VALID_ERROR_CODE_SET = new Set(Object.values(ERROR_CODES));
const CONTROL_CHAR_RE = /[\u0000-\u001f\u007f]/;
const UTF8_ENCODER = new TextEncoder();

/**
 * Strictly allow ONLY http:// and https:// URLs with a non-empty hostname.
 * Blocks chrome://, brave://, edge://, about:, file://, chrome-extension://,
 * devtools://, javascript:, data:, blob:, ftp:, view-source:, etc.
 */
export function isAllowedHttpUrl(url) {
  if (typeof url !== "string" || url.length === 0) return false;
  if (url !== url.trim()) return false;
  if (CONTROL_CHAR_RE.test(url)) return false;

  let parsed;
  try {
    parsed = new URL(url);
  } catch {
    return false;
  }

  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return false;
  }
  if (!parsed.hostname || parsed.hostname.length === 0) {
    return false;
  }
  return true;
}

export function makeHello(extId, extVersion, ua, capabilities = CAPABILITIES) {
  return {
    v: PROTOCOL_VERSION,
    type: "hello",
    extension_id: String(extId ?? EXPECTED_EXTENSION_ID),
    extension_version: String(extVersion ?? "0.6.0"),
    browser_user_agent: String(ua ?? ""),
    capabilities: Array.from(capabilities),
  };
}

export function makePong(id, tsMs = Date.now()) {
  return {
    v: PROTOCOL_VERSION,
    type: "pong",
    id: String(id),
    ts_ms: Number.isFinite(tsMs) ? Math.trunc(tsMs) : Date.now(),
  };
}

export function makeOkResponse(id, result) {
  return {
    v: PROTOCOL_VERSION,
    type: "response",
    id: String(id),
    ok: true,
    result,
  };
}

export function makeErrResponse(id, code, message, stale = false) {
  const safeCode = VALID_ERROR_CODE_SET.has(code)
    ? code
    : ERROR_CODES.internal_error;
  return {
    v: PROTOCOL_VERSION,
    type: "response",
    id: String(id),
    ok: false,
    error: {
      code: safeCode,
      message: String(message ?? ""),
      stale: Boolean(stale),
    },
  };
}

/**
 * Compute UTF-8 byte length of a JSON-serialized protocol frame.
 */
export function utf8JsonByteLength(value) {
  return UTF8_ENCODER.encode(JSON.stringify(value)).byteLength;
}

/**
 * Map first 16 bytes of a SHA-256 digest to a 32-char Chrome Extension ID (a..p).
 */
export function chromeExtensionIdFromSha256Bytes(bytes) {
  if (!bytes || bytes.length < 16) {
    throw new RangeError("Expected at least 16 digest bytes");
  }
  const alphabet = "abcdefghijklmnop";
  let out = "";
  for (let i = 0; i < 16; i += 1) {
    const b = bytes[i] & 0xff;
    out += alphabet[(b >> 4) & 0x0f];
    out += alphabet[b & 0x0f];
  }
  return out;
}
