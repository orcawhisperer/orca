// MV3 Service Worker: maintains a persistent Native Messaging port to
// `com.orca.browser_bridge` and dispatches Daemon -> Extension RPCs.

import {
  CAPABILITIES,
  ERROR_CODES,
  EXPECTED_EXTENSION_ID,
  MAX_EXTRACT_TEXT_FRAME_BYTES,
  MAX_NATIVE_FRAME_BYTES,
  MAX_SCREENSHOT_B64_BYTES,
  NATIVE_HOST_NAME,
  PROTOCOL_VERSION,
  isAllowedHttpUrl,
  makeErrResponse,
  makeHello,
  makeOkResponse,
  makePong,
  utf8JsonByteLength,
} from "./protocol.js";
import {
  executeOrcaPageCommand,
  executeYoutubeMediaControlMain,
} from "./content_snapshot.js";

export const KEEPALIVE_ALARM_NAME = "orca-browser-bridge-keepalive";
export const MIN_RECONNECT_BACKOFF_MS = 500;
export const MAX_RECONNECT_BACKOFF_MS = 15000;
export const DEFAULT_HISTORY_NAV_WAIT_MS = 1400;

const MAX_TAB_URL_CHARS = 2048;
const MAX_TAB_TITLE_CHARS = 500;
const UTF8_ENCODER = new TextEncoder();

const VIDEO_DISPLAY_ACTIONS = new Set(["fullscreen", "exit_fullscreen", "toggle_fullscreen"]);
const MEDIA_ACTIONS = new Set([
  ...VIDEO_DISPLAY_ACTIONS,
  "volume_set",
  "volume_adjust",
  "mute",
  "unmute",
  "toggle_mute",
  "play",
  "pause",
  "toggle_play",
  "seek_relative",
  "speed",
  "status",
]);

const MEDIA_VALUE_REQUIRED_ACTIONS = new Set([
  "volume_set",
  "volume_adjust",
  "seek_relative",
  "speed",
]);

const TAB_CONTROL_ACTIONS = new Set([
  "close_tab", "close_video", "close_youtube_video",
  "go_back",
  "go_forward",
  "reload_tab",
  "duplicate_tab",
  "pin_tab",
  "unpin_tab",
  "mute_tab",
  "unmute_tab",
]);

const ALLOWED_CLOSE_SPECIAL_URLS = new Set([
  "about:blank",
  "chrome://newtab",
  "chrome://newtab/",
  "brave://newtab",
  "brave://newtab/",
]);

function isClosableTabUrl(url) {
  if (isAllowedHttpUrl(url)) return true;
  if (typeof url !== "string" || url.length === 0) return false;
  if (url !== url.trim()) return false;
  return ALLOWED_CLOSE_SPECIAL_URLS.has(url.toLowerCase());
}

const YOUTUBE_HOSTNAMES = new Set([
  "youtube.com",
  "www.youtube.com",
  "m.youtube.com",
  "music.youtube.com",
]);

const MAX_MEDIA_TIME_SECS = 604800; // 7 days
const MIN_MEDIA_PLAYBACK_RATE = 0.0625;
const MAX_MEDIA_PLAYBACK_RATE = 16.0;

/**
 * Map a media_control error code strictly to a static trusted error response.
 * NEVER forwards raw strings originating from page / `world: "MAIN"` scripts.
 */
function mapTrustedMediaError(rawCode) {
  switch (rawCode) {
    case ERROR_CODES.target_not_found:
      return {
        code: ERROR_CODES.target_not_found,
        message: "No playable video or audio element found on this tab.",
      };
    case ERROR_CODES.invalid_request:
      return {
        code: ERROR_CODES.invalid_request,
        message: "Invalid media_control request.",
      };
    case ERROR_CODES.permission_denied:
      return {
        code: ERROR_CODES.permission_denied,
        message: "Permission denied while controlling media playback.",
      };
    case ERROR_CODES.restricted_url:
      return {
        code: ERROR_CODES.restricted_url,
        message: "Blocked restricted or non-HTTP(S) tab URL.",
      };
    default:
      return {
        code: ERROR_CODES.internal_error,
        message: "Failed to control media playback",
      };
  }
}

class RpcError extends Error {
  constructor(code, message, stale = false) {
    super(message);
    this.code = code;
    this.stale = Boolean(stale);
  }
}

export function hasValidTabId(tab) {
  return (
    Boolean(tab) &&
    typeof tab.id === "number" &&
    Number.isInteger(tab.id) &&
    tab.id >= 0 &&
    typeof tab.windowId === "number" &&
    Number.isInteger(tab.windowId)
  );
}

function capField(value, maxChars) {
  const s = String(value ?? "");
  return s.length <= maxChars ? s : s.slice(0, maxChars);
}

function safeTabOrigin(url) {
  const raw = String(url || "");
  if (!isAllowedHttpUrl(raw)) return "";
  try {
    return capField(new URL(raw).origin, MAX_TAB_URL_CHARS);
  } catch {
    return "";
  }
}

function normalizeHostForMatch(rawUrl) {
  if (!isAllowedHttpUrl(rawUrl)) return "";
  try {
    const host = new URL(rawUrl).hostname.replace(/\.$/, "").toLowerCase();
    return host.startsWith("www.") ? host.slice(4) : host;
  } catch {
    return "";
  }
}

function sameHostFamily(urlA, urlB) {
  const a = normalizeHostForMatch(urlA);
  const b = normalizeHostForMatch(urlB);
  if (!a || !b) return false;
  if (a === b) return true;
  if (
    (a === "x.com" && b === "twitter.com") ||
    (a === "twitter.com" && b === "x.com") ||
    (a === "gmail.com" && b === "mail.google.com") ||
    (a === "mail.google.com" && b === "gmail.com")
  ) {
    return true;
  }
  return false;
}

function normalizePathPrefix(pathname) {
  const raw = String(pathname || "/");
  return raw.replace(/\/+$/, "");
}

function matchesTargetUrl(currentUrl, targetUrl) {
  if (!isAllowedHttpUrl(currentUrl) || !isAllowedHttpUrl(targetUrl)) {
    return false;
  }
  if (!sameHostFamily(currentUrl, targetUrl)) {
    return false;
  }
  try {
    const cur = new URL(currentUrl);
    const req = new URL(targetUrl);
    // Never accept an HTTPS -> HTTP downgrade
    if (req.protocol === "https:" && cur.protocol !== "https:") {
      return false;
    }
    // Explicit non-default ports must match (default ports 80/443 both normalize to "")
    if (req.port !== cur.port) {
      return false;
    }
    // Segment-boundary path prefix match (e.g. /mail/u/1 MUST NOT match /mail/u/0 or /mail/u/10)
    const reqPath = normalizePathPrefix(req.pathname);
    const curPath = normalizePathPrefix(cur.pathname);
    if (
      reqPath !== "" &&
      curPath !== reqPath &&
      !curPath.startsWith(`${reqPath}/`)
    ) {
      return false;
    }
    // If targetUrl specifies query params, the committed URL must preserve them
    for (const [k, v] of req.searchParams.entries()) {
      const curVals = cur.searchParams.getAll(k);
      if (!curVals.includes(v)) {
        return false;
      }
    }
    return true;
  } catch {
    return false;
  }
}

/**
 * Slice a JS string so its UTF-8 encoding fits within `maxBytes` without
 * splitting UTF-16 surrogate pairs.
 */
export function sliceUtf8Bytes(str, maxBytes) {
  const s = String(str ?? "");
  if (maxBytes <= 0 || s.length === 0) return "";
  if (UTF8_ENCODER.encode(s).byteLength <= maxBytes) return s;

  let lo = 0;
  let hi = s.length;
  while (lo < hi) {
    let mid = (lo + hi + 1) >> 1;
    // Avoid splitting a surrogate pair
    const code = s.charCodeAt(mid - 1);
    if (code >= 0xd800 && code <= 0xdbff && mid < s.length) {
      mid -= 1;
    }
    if (mid <= lo) break;
    if (UTF8_ENCODER.encode(s.slice(0, mid)).byteLength <= maxBytes) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return s.slice(0, lo);
}

export function serializeTab(tab, { allowPendingFallback = true } = {}) {
  const committedUrl = String(tab.url || "");
  const effectiveUrl = committedUrl || (allowPendingFallback ? String(tab.pendingUrl || "") : "");
  return {
    tab_id: tab.id,
    window_id: tab.windowId,
    index: Number.isInteger(tab.index) ? tab.index : 0,
    active: Boolean(tab.active),
    url: capField(effectiveUrl, MAX_TAB_URL_CHARS),
    title: capField(tab.title || "", MAX_TAB_TITLE_CHARS),
    audible: Boolean(tab.audible),
    pinned: Boolean(tab.pinned),
  };
}

function stripDataUriPrefix(dataUrl) {
  if (typeof dataUrl !== "string") return "";
  const idx = dataUrl.indexOf("base64,");
  return idx >= 0 ? dataUrl.slice(idx + 7) : dataUrl;
}

function classifyChromeError(err) {
  const msg = String(err?.message || err || "Internal extension error");
  const lower = msg.toLowerCase();
  if (
    lower.includes("cannot access") ||
    lower.includes("permission") ||
    lower.includes("extensions gallery") ||
    lower.includes("restricted") ||
    lower.includes("missing host permission")
  ) {
    return new RpcError(ERROR_CODES.permission_denied, msg, false);
  }
  if (lower.includes("no tab with id") || lower.includes("tab was closed")) {
    return new RpcError(ERROR_CODES.target_not_found, msg, true);
  }
  return new RpcError(ERROR_CODES.internal_error, msg, false);
}

/**
 * Guarantee that EVERY outgoing response frame fits strictly within
 * `maxBytes` (default 512 KiB) so untrusted webpage content can NEVER crash
 * `orca-browser-host` with FrameTooLarge.
 */
export function enforceFrameBudget(response, maxBytes = MAX_NATIVE_FRAME_BYTES) {
  if (utf8JsonByteLength(response) <= maxBytes) {
    return response;
  }

  const id = response?.id ?? "unknown";
  const result = response?.ok && response.result && typeof response.result === "object"
    ? response.result
    : null;

  if (result) {
    // 1. Drop screenshot first
    if (result.screenshot_b64) {
      result.screenshot_b64 = null;
      if (utf8JsonByteLength(response) <= maxBytes) return response;
    }

    // 2. Trim visible/extracted page text by exact serialized JSON UTF-8 byte budget
    if (typeof result.text === "string" && result.text.length > 0) {
      const originalText = result.text;
      const originalLen = originalText.length;
      const hadCharCount = typeof result.char_count === "number";
      const hadTruncated = typeof result.truncated === "boolean";
      result.text = "";
      if (hadTruncated) result.truncated = true;
      if (hadCharCount) result.char_count = originalLen;
      const emptyFrameBytes = utf8JsonByteLength(response);

      let lo = 0;
      if (emptyFrameBytes < maxBytes) {
        const allowedJsonTextBytes = maxBytes - emptyFrameBytes + 2;
        let hi = originalLen;
        while (lo < hi) {
          let mid = (lo + hi + 1) >> 1;
          const code = originalText.charCodeAt(mid - 1);
          if (code >= 0xd800 && code <= 0xdbff && mid < originalLen) {
            mid -= 1;
          }
          if (mid <= lo) break;
          const jsonLen = UTF8_ENCODER.encode(
            JSON.stringify(originalText.slice(0, mid)),
          ).byteLength;
          if (jsonLen <= allowedJsonTextBytes) {
            lo = mid;
          } else {
            hi = mid - 1;
          }
        }
      }
      result.text = originalText.slice(0, lo);
      if (hadCharCount) {
        result.char_count = result.text.length;
      }
      if (hadTruncated && result.text.length < originalLen) {
        result.truncated = true;
      }
      if (utf8JsonByteLength(response) <= maxBytes) return response;
    }

    // 3. Trim show_badges list if present
    if (Array.isArray(result.badges)) {
      for (const b of result.badges) {
        if (b && typeof b.label === "string" && b.label.length > 80) {
          b.label = b.label.slice(0, 80);
        }
      }
      while (result.badges.length > 0 && utf8JsonByteLength(response) > maxBytes) {
        const drop = Math.max(1, Math.ceil(result.badges.length / 4));
        result.badges.splice(result.badges.length - drop, drop);
        if (typeof result.count === "number") {
          result.count = result.badges.length;
        }
      }
      if (utf8JsonByteLength(response) <= maxBytes) return response;
    }

    // 4. Trim list_tabs array if present
    if (Array.isArray(result.tabs)) {
      for (const t of result.tabs) {
        if (t && typeof t.title === "string" && t.title.length > 120) {
          t.title = t.title.slice(0, 120);
        }
        if (t && typeof t.url === "string" && t.url.length > 256) {
          t.url = t.url.slice(0, 256);
        }
      }
      while (result.tabs.length > 0 && utf8JsonByteLength(response) > maxBytes) {
        const drop = Math.max(1, Math.ceil(result.tabs.length / 4));
        result.tabs.splice(result.tabs.length - drop, drop);
      }
      if (utf8JsonByteLength(response) <= maxBytes) return response;
    }

    // 5. Trim snapshot interactive actions + orphaned guards if still oversized
    if (Array.isArray(result.actions)) {
      const synthetic = result.actions.filter((a) => a && a.node_id === null);
      const interactive = result.actions.filter((a) => a && a.node_id !== null);
      let dropped = 0;
      while (interactive.length > 0 && utf8JsonByteLength(response) > maxBytes) {
        const drop = Math.max(1, Math.ceil(interactive.length / 4));
        interactive.splice(interactive.length - drop, drop);
        dropped += drop;
        result.actions = [...interactive, ...synthetic];
        if (result.guards && typeof result.guards === "object") {
          const keepIds = new Set(interactive.map((a) => String(a.node_id)));
          for (const key of Object.keys(result.guards)) {
            if (!keepIds.has(key)) delete result.guards[key];
          }
        }
        if (typeof result.omitted_actions === "number") {
          result.omitted_actions += drop;
        }
      }
      if (dropped > 0 && utf8JsonByteLength(response) <= maxBytes) {
        return response;
      }
    }
  }

  // Hard fail-safe: NEVER return a frame > maxBytes!
  if (utf8JsonByteLength(response) > maxBytes) {
    return makeErrResponse(
      id,
      ERROR_CODES.internal_error,
      "Response exceeded 512 KiB Native Messaging frame budget",
      false,
    );
  }
  return response;
}

/**
 * Create an RPC dispatcher bound to a Chrome extension API object.
 * Exported for deterministic Node.js testing as well as MV3 runtime use.
 */
export function createRpcDispatcher(chromeApi, options = {}) {
  const historyNavWaitMs = Math.min(
    5000,
    Math.max(50, Number(options?.historyNavWaitMs) || DEFAULT_HISTORY_NAV_WAIT_MS),
  );
  const CONTROLLABLE_WINDOW_TYPES = new Set(["normal", "app"]);

  // Local invalidation times only. No passive tab or URL data is sent to
  // the daemon. A worker restart, switch back, or a same-millisecond race
  // must not silently rebind "this page" to the currently visible tab.
  const clock = options.clock ?? Date.now;
  let activation = clock();
  let navigation = activation;
  let lastWindow;
  function changedTab() {
    activation = Math.max(activation, clock());
  }
  chromeApi.tabs?.onActivated?.addListener(changedTab);
  chromeApi.tabs?.onReplaced?.addListener(changedTab);
  chromeApi.tabs?.onAttached?.addListener(changedTab);
  chromeApi.windows?.onFocusChanged?.addListener((id) => {
    // Chromium may emit WINDOW_ID_NONE between windows on Linux.
    if (id >= 0 && lastWindow !== id) {
      lastWindow = id;
      changedTab();
    }
  });
  chromeApi.tabs?.onUpdated?.addListener((_id, changes, tab) => {
    if (tab?.active && (changes.url !== undefined || changes.status === "loading")) {
      navigation = Math.max(navigation, clock());
    }
  });

  function assertActiveInput(msg, tab) {
    const since = msg.active_since_ms;
    if (since === undefined) return;
    const page = msg.page_since_ms ?? since;
    if (!Number.isSafeInteger(since) || !Number.isSafeInteger(page) ||
        since <= activation || page <= navigation || page < since || page > clock() ||
        (tab && (!tab.active || tab.pendingUrl || (msg.tab_id != null && msg.tab_id !== tab.id)))) {
      throw new RpcError(
        ERROR_CODES.user_takeover,
        "The active tab or page changed. Focus the intended tab and ask again.",
      );
    }
  }

  async function resolveTab(tabId) {
    if (tabId !== null && tabId !== undefined) {
      if (!Number.isInteger(tabId) || tabId < 0) {
        throw new RpcError(
          ERROR_CODES.invalid_request,
          `Invalid tab_id: ${String(tabId)}`,
        );
      }
      try {
        const tab = await chromeApi.tabs.get(tabId);
        if (!hasValidTabId(tab)) {
          throw new RpcError(
            ERROR_CODES.target_not_found,
            `Tab ${tabId} not found`,
            true,
          );
        }
        return tab;
      } catch (err) {
        if (err instanceof RpcError) throw err;
        throw new RpcError(
          ERROR_CODES.target_not_found,
          `Tab ${tabId} not found: ${err?.message || err}`,
          true,
        );
      }
    }

    let tabs = await chromeApi.tabs.query({
      active: true,
      lastFocusedWindow: true,
    });
    tabs = (tabs || []).filter(hasValidTabId);
    if (tabs.length === 0) {
      tabs = ((await chromeApi.tabs.query({ active: true, currentWindow: true })) || []).filter(
        hasValidTabId,
      );
    }
    if (tabs.length === 0) {
      tabs = ((await chromeApi.tabs.query({ active: true })) || []).filter(hasValidTabId);
    }
    if (tabs.length === 0) {
      throw new RpcError(ERROR_CODES.no_active_tab, "No active browser tab");
    }
    return tabs[0];
  }

  async function resolveTabForControl(tabId) {
    if (tabId !== null && tabId !== undefined) {
      if (typeof tabId !== "number" || !Number.isInteger(tabId) || tabId <= 0) {
        throw new RpcError(
          ERROR_CODES.invalid_request,
          `Invalid tab_id: ${capField(String(tabId), 64)}`,
        );
      }
      return resolveTab(tabId);
    }

    // K15: Inspect the actual last-focused window so focusing an Omarchy `--app`
    // web app acts on THAT app window, and focusing a popup/devtools/panel window
    // returns a clean error instead of silently mutating window 1 (`tabs[0]`)!
    if (typeof chromeApi.windows?.getLastFocused === "function") {
      let focusedWindow = null;
      try {
        focusedWindow = await chromeApi.windows.getLastFocused({ populate: true });
      } catch {
        focusedWindow = null;
      }
      if (!focusedWindow) {
        throw new RpcError(
          ERROR_CODES.no_active_tab,
          "No focused browser window available for tab control",
        );
      }
      const winType = String(focusedWindow.type || "");
      if (!CONTROLLABLE_WINDOW_TYPES.has(winType)) {
        throw new RpcError(
          ERROR_CODES.no_active_tab,
          `Focused window (${winType || "unknown"}) is not a normal browser or web-app window`,
        );
      }
      let activeTabs = Array.isArray(focusedWindow.tabs)
        ? focusedWindow.tabs.filter((t) => Boolean(t?.active) && hasValidTabId(t))
        : [];
      if (activeTabs.length === 0 && Number.isInteger(focusedWindow.id)) {
        activeTabs = (
          (await chromeApi.tabs.query({
            active: true,
            windowId: focusedWindow.id,
          })) || []
        ).filter(hasValidTabId);
      }
      if (activeTabs.length === 0) {
        throw new RpcError(
          ERROR_CODES.no_active_tab,
          "Focused browser window has no active tab",
        );
      }
      return activeTabs[0];
    }

    // Fallback when `windows.getLastFocused` is unavailable: stay strictly inside
    // the last-focused window (NEVER query across all windows!).
    const tabs = (
      (await chromeApi.tabs.query({
        active: true,
        lastFocusedWindow: true,
      })) || []
    ).filter(
      (t) =>
        hasValidTabId(t) &&
        CONTROLLABLE_WINDOW_TYPES.has(String(t.windowType ?? "normal")),
    );
    if (tabs.length === 0) {
      throw new RpcError(ERROR_CODES.no_active_tab, "No active browser tab");
    }
    return tabs[0];
  }

  function assertAllowedUrl(url, context = "URL") {
    if (!isAllowedHttpUrl(url)) {
      throw new RpcError(
        ERROR_CODES.restricted_url,
        `Blocked restricted or non-HTTP(S) ${context}: ${String(url || "<empty>")}`,
      );
    }
  }

  function assertClosableTabUrl(url, context = "tab URL") {
    if (!isClosableTabUrl(url)) {
      throw new RpcError(
        ERROR_CODES.restricted_url,
        `Blocked restricted or privileged ${context}: ${capField(String(url || "<empty>"), 128)}`,
      );
    }
  }

  async function runInTab(tab, command, payload) {
    assertAllowedUrl(tab.url || "", "tab URL");
    let results;
    try {
      results = await chromeApi.scripting.executeScript({
        target: { tabId: tab.id },
        func: executeOrcaPageCommand,
        args: [command, payload],
      });
    } catch (err) {
      throw classifyChromeError(err);
    }
    if (!Array.isArray(results) || results.length === 0) {
      throw new RpcError(
        ERROR_CODES.internal_error,
        `Empty executeScript result for command "${command}"`,
      );
    }
    return results[0].result;
  }

  async function isStillActiveAllowedTab(targetTab, sameUrl = false) {
    let activeTabs;
    try {
      activeTabs = await chromeApi.tabs.query({
        active: true,
        windowId: targetTab.windowId,
      });
    } catch {
      return false;
    }
    const activeTab = (activeTabs || []).find(hasValidTabId) ?? null;
    return Boolean(
      activeTab &&
        activeTab.id === targetTab.id &&
        activeTab.active === true &&
        (!sameUrl || activeTab.url === targetTab.url) &&
        isAllowedHttpUrl(activeTab.url || ""),
    );
  }

  // SECURITY: Never capture an unrelated active tab! Re-verify targetTab is
  // currently active in its window with an allowed HTTP(S) URL before & after capture.
  async function captureSafeScreenshot(targetTab) {
    if (typeof chromeApi.tabs?.captureVisibleTab !== "function") {
      return null;
    }
    if (!hasValidTabId(targetTab) || targetTab.active !== true) {
      return null;
    }
    if (!(await isStillActiveAllowedTab(targetTab))) {
      return null;
    }

    for (const quality of [45, 25]) {
      try {
        const dataUrl = await chromeApi.tabs.captureVisibleTab(targetTab.windowId, {
          format: "jpeg",
          quality,
        });
        if (!(await isStillActiveAllowedTab(targetTab))) {
          return null;
        }
        const b64 = stripDataUriPrefix(dataUrl);
        if (b64.length > 0 && b64.length <= MAX_SCREENSHOT_B64_BYTES) {
          return b64;
        }
      } catch {
        return null;
      }
    }
    return null;
  }

  async function waitForTabNavigation(tab, targetUrl, waitCompleteMs) {
    const timeoutMs = Math.min(
      30000,
      Math.max(500, Number(waitCompleteMs) || 12000),
    );
    const prevRawUrl = String(tab.url || "");
    let isExactSameUrl = false;
    let isSameDocHashOnly = false;
    try {
      const prev = new URL(prevRawUrl);
      const next = new URL(targetUrl);
      if (prev.href === next.href) {
        isExactSameUrl = true;
      } else if (
        prev.origin === next.origin &&
        prev.pathname === next.pathname &&
        prev.search === next.search &&
        prev.hash !== next.hash
      ) {
        isSameDocHashOnly = true;
      }
    } catch {
      // treat as cross-document navigation
    }

    // Same URL + same hash while already complete triggers no onUpdated event in Chrome.
    if (isExactSameUrl && tab.status === "complete") {
      return tab;
    }

    return new Promise((resolve, reject) => {
      let settled = false;
      let timer = null;
      let sawTransition = false;

      function cleanup() {
        if (timer !== null) {
          clearTimeout(timer);
          timer = null;
        }
        chromeApi.tabs.onUpdated?.removeListener(onUpdated);
        chromeApi.tabs.onRemoved?.removeListener(onRemoved);
      }

      function finishOk(updatedTab) {
        if (settled) return;
        settled = true;
        cleanup();
        resolve(updatedTab);
      }

      function finishErr(rpcErr) {
        if (settled) return;
        settled = true;
        cleanup();
        reject(rpcErr);
      }

      function onUpdated(updatedTabId, changeInfo, updatedTab) {
        if (updatedTabId !== tab.id) return;
        const updatedUrl = String(updatedTab?.url || "");
        if (
          changeInfo?.status === "loading" ||
          typeof changeInfo?.url === "string" ||
          (updatedUrl && updatedUrl !== prevRawUrl)
        ) {
          sawTransition = true;
        }
        if (changeInfo?.status === "complete") {
          // Ignore stale prior-load `complete` events that arrive before the new navigation starts.
          if (sawTransition || !prevRawUrl || updatedUrl === targetUrl) {
            finishOk(updatedTab);
          }
        }
      }

      function onRemoved(removedTabId) {
        if (removedTabId !== tab.id) return;
        finishErr(
          new RpcError(
            ERROR_CODES.target_not_found,
            `Tab ${tab.id} was closed during navigation`,
            true,
          ),
        );
      }

      chromeApi.tabs.onUpdated?.addListener(onUpdated);
      chromeApi.tabs.onRemoved?.addListener(onRemoved);

      timer = setTimeout(async () => {
        if (settled) return;
        let currentTab = null;
        if (typeof chromeApi.tabs.get === "function") {
          try {
            currentTab = await chromeApi.tabs.get(tab.id);
          } catch {
            currentTab = null;
          }
        }
        if (settled) return;
        const currentUrl = String(currentTab?.url || "");
        const pendingUrl = String(currentTab?.pendingUrl || "");
        const hasUncommittedPending = Boolean(pendingUrl && pendingUrl !== currentUrl);
        const hasChanged = prevRawUrl ? currentUrl !== prevRawUrl : currentUrl.length > 0;
        if (
          hasValidTabId(currentTab) &&
          isAllowedHttpUrl(currentUrl) &&
          !hasUncommittedPending &&
          hasChanged &&
          matchesTargetUrl(currentUrl, targetUrl)
        ) {
          finishOk({ ...currentTab, partial_load: true });
          return;
        }
        finishErr(
          new RpcError(
            ERROR_CODES.navigation_timeout,
            `Navigation on tab ${tab.id} to ${targetUrl} timed out after ${timeoutMs}ms`,
            false,
          ),
        );
      }, timeoutMs);

      Promise.resolve(chromeApi.tabs.update(tab.id, { url: targetUrl }))
        .then((updated) => {
          if (isSameDocHashOnly && updated) {
            finishOk(updated);
          } else if (isExactSameUrl && updated?.status === "complete") {
            finishOk(updated);
          }
        })
        .catch((err) => {
          finishErr(classifyChromeError(err));
        });
    });
  }

  async function waitForTabCreation(targetUrl, active, waitCompleteMs) {
    const shouldWait =
      waitCompleteMs !== undefined && waitCompleteMs !== null
        ? Number(waitCompleteMs) > 0
        : active !== false;

    if (!shouldWait) {
      const created = await chromeApi.tabs.create({
        url: targetUrl,
        active,
      });
      if (!hasValidTabId(created)) {
        throw new RpcError(
          ERROR_CODES.internal_error,
          "Browser returned a tab without a numeric tab_id",
        );
      }
      return created;
    }

    const timeoutMs = Math.min(
      30000,
      Math.max(500, Number(waitCompleteMs) || 12000),
    );

    function isCommittedComplete(t) {
      if (!t || t.status !== "complete") return false;
      const u = String(t.url || "");
      const pending = String(t.pendingUrl || "");
      if (!u) return false;
      if (u === "about:blank" && pending && pending !== "about:blank") {
        return false;
      }
      return true;
    }

    return new Promise((resolve, reject) => {
      let settled = false;
      let timer = null;
      let targetTabId = null;
      const earlyCompleted = new Map();
      const earlyRemoved = new Set();

      function cleanup() {
        if (timer !== null) {
          clearTimeout(timer);
          timer = null;
        }
        chromeApi.tabs.onUpdated?.removeListener(onUpdated);
        chromeApi.tabs.onRemoved?.removeListener(onRemoved);
      }

      function finishOk(tabObj) {
        if (settled) return;
        settled = true;
        cleanup();
        resolve(tabObj);
      }

      function finishErr(rpcErr) {
        if (settled) return;
        settled = true;
        cleanup();
        reject(rpcErr);
      }

      function onUpdated(updatedTabId, changeInfo, updatedTab) {
        const effective = updatedTab
          ? { ...updatedTab, status: changeInfo?.status || updatedTab.status }
          : null;
        if (!isCommittedComplete(effective)) return;
        if (targetTabId === null) {
          earlyCompleted.set(updatedTabId, effective);
          return;
        }
        if (updatedTabId !== targetTabId) return;
        finishOk(effective);
      }

      function onRemoved(removedTabId) {
        if (targetTabId === null) {
          earlyRemoved.add(removedTabId);
          return;
        }
        if (removedTabId !== targetTabId) return;
        finishErr(
          new RpcError(
            ERROR_CODES.target_not_found,
            `Tab ${targetTabId} was closed during open_tab navigation`,
            true,
          ),
        );
      }

      chromeApi.tabs.onUpdated?.addListener(onUpdated);
      chromeApi.tabs.onRemoved?.addListener(onRemoved);

      timer = setTimeout(async () => {
        if (settled) return;
        let currentTab = null;
        if (targetTabId !== null && typeof chromeApi.tabs.get === "function") {
          try {
            currentTab = await chromeApi.tabs.get(targetTabId);
          } catch {
            currentTab = null;
          }
        }
        if (settled) return;
        const currentUrl = String(currentTab?.url || "");
        const pendingUrl = String(currentTab?.pendingUrl || "");
        const hasUncommittedPending = Boolean(pendingUrl && pendingUrl !== currentUrl);
        if (
          hasValidTabId(currentTab) &&
          isAllowedHttpUrl(currentUrl) &&
          !hasUncommittedPending &&
          matchesTargetUrl(currentUrl, targetUrl)
        ) {
          finishOk({ ...currentTab, partial_load: true });
          return;
        }
        const tabSuffix = targetTabId !== null ? ` ${targetTabId}` : "";
        finishErr(
          new RpcError(
            ERROR_CODES.navigation_timeout,
            `Opening tab${tabSuffix} to ${targetUrl} timed out after ${timeoutMs}ms`,
            false,
          ),
        );
      }, timeoutMs);

      Promise.resolve(chromeApi.tabs.create({ url: targetUrl, active }))
        .then(async (created) => {
          if (settled) return;
          if (!hasValidTabId(created)) {
            finishErr(
              new RpcError(
                ERROR_CODES.internal_error,
                "Browser returned a tab without a numeric tab_id",
              ),
            );
            return;
          }
          targetTabId = created.id;
          if (earlyRemoved.has(targetTabId)) {
            finishErr(
              new RpcError(
                ERROR_CODES.target_not_found,
                `Tab ${targetTabId} was closed during open_tab navigation`,
                true,
              ),
            );
            return;
          }
          if (earlyCompleted.has(targetTabId)) {
            finishOk(earlyCompleted.get(targetTabId));
            return;
          }
          if (isCommittedComplete(created)) {
            finishOk(created);
            return;
          }
          if (typeof chromeApi.tabs.get === "function") {
            try {
              const latest = await chromeApi.tabs.get(targetTabId);
              if (!settled && isCommittedComplete(latest)) {
                finishOk(latest);
              }
            } catch (err) {
              if (!settled) finishErr(classifyChromeError(err));
            }
          }
        })
        .catch((err) => {
          finishErr(classifyChromeError(err));
        });
    });
  }

  async function waitForHistoryNavigation(tab, action, invokeHistoryApi) {
    const prevUrl = String(tab.url || "");
    const timeoutMs = historyNavWaitMs;

    return new Promise((resolve, reject) => {
      let settled = false;
      let timer = null;
      let sawTransition = false;
      let sawLoading = false;

      function cleanup() {
        if (timer !== null) {
          clearTimeout(timer);
          timer = null;
        }
        chromeApi.tabs.onUpdated?.removeListener(onUpdated);
        chromeApi.tabs.onRemoved?.removeListener(onRemoved);
      }

      function finishOk(outcome) {
        if (settled) return;
        settled = true;
        cleanup();
        resolve(outcome);
      }

      function finishErr(rpcErr) {
        if (settled) return;
        settled = true;
        cleanup();
        reject(rpcErr);
      }

      function onUpdated(updatedTabId, changeInfo, updatedTab) {
        if (updatedTabId !== tab.id) return;
        const effectiveTab = updatedTab
          ? {
              ...updatedTab,
              url: updatedTab.url || changeInfo?.url || "",
              title: updatedTab.title ?? changeInfo?.title ?? "",
              status: changeInfo?.status || updatedTab.status,
            }
          : {
              ...tab,
              ...(typeof changeInfo?.url === "string" ? { url: changeInfo.url } : {}),
              ...(typeof changeInfo?.title === "string" ? { title: changeInfo.title } : {}),
              ...(typeof changeInfo?.status === "string" ? { status: changeInfo.status } : {}),
            };
        const updatedUrl = String(effectiveTab.url || "");
        const effectiveStatus = String(effectiveTab.status || "");
        const urlChanged = Boolean(updatedUrl && updatedUrl !== prevUrl);

        if (changeInfo?.status === "loading") {
          sawLoading = true;
          sawTransition = true;
        }
        if (typeof changeInfo?.url === "string" || urlChanged) {
          sawTransition = true;
        }

        if (changeInfo?.status === "complete" && (sawTransition || urlChanged)) {
          finishOk({
            tab: effectiveTab,
            changed: urlChanged || sawLoading,
            navigating: false,
          });
          return;
        }

        // Same-document SPA / hash history navigation: URL updates while status stays "complete".
        if (urlChanged && effectiveStatus === "complete" && !sawLoading) {
          finishOk({
            tab: effectiveTab,
            changed: true,
            navigating: false,
          });
        }
      }

      function onRemoved(removedTabId) {
        if (removedTabId !== tab.id) return;
        finishErr(
          new RpcError(
            ERROR_CODES.target_not_found,
            `Tab ${tab.id} was closed during ${action}`,
            true,
          ),
        );
      }

      chromeApi.tabs.onUpdated?.addListener(onUpdated);
      chromeApi.tabs.onRemoved?.addListener(onRemoved);

      timer = setTimeout(async () => {
        if (settled) return;
        let currentTab = null;
        if (typeof chromeApi.tabs?.get === "function") {
          try {
            const live = await chromeApi.tabs.get(tab.id);
            if (hasValidTabId(live)) currentTab = live;
          } catch {
            currentTab = null;
          }
        }
        if (settled) return;
        const currentUrl = String(currentTab?.url || "");
        if (currentUrl && currentUrl !== prevUrl) {
          finishOk({
            tab: currentTab,
            changed: true,
            navigating: currentTab?.status === "loading",
          });
          return;
        }
        // Still on the old URL at timeout: report navigating:true without claiming
        // the old page's URL/title as the destination (K19).
        finishOk({ tab: null, changed: false, navigating: true });
      }, timeoutMs);

      Promise.resolve()
        .then(() => invokeHistoryApi(tab.id))
        .then(async () => {
          if (settled) return;
          if (typeof chromeApi.tabs?.get === "function") {
            try {
              const live = await chromeApi.tabs.get(tab.id);
              if (settled) return;
              const liveUrl = String(live?.url || "");
              const liveStatus = String(live?.status || "");
              if (
                hasValidTabId(live) &&
                liveUrl &&
                liveUrl !== prevUrl &&
                liveStatus !== "loading"
              ) {
                finishOk({ tab: live, changed: true, navigating: false });
              }
            } catch {
              // Keep waiting for onUpdated or timer.
            }
          }
        })
        .catch((err) => {
          finishErr(classifyChromeError(err));
        });
    });
  }

  async function dispatchInner(msg) {
    if (!msg || typeof msg !== "object") {
      return makeErrResponse("unknown", ERROR_CODES.invalid_request, "Malformed request");
    }
    const id = msg.id ?? "unknown";
    if (msg.v !== PROTOCOL_VERSION) {
      return makeErrResponse(
        id,
        ERROR_CODES.invalid_request,
        `Unsupported protocol version: ${String(msg.v)}`,
      );
    }

    if (msg.type === "ping") {
      return makePong(id, Date.now());
    }

    try {
      // Resolve once inside this request. Recheck events after the async
      // lookup, including a switch away and straight back to the same ID.
      const guarded = msg.active_since_ms !== undefined;
      assertActiveInput(msg);
      const original = guarded ? await resolveTabForControl(null) : null;
      assertActiveInput(msg, original);
      const target = async (control = false) => {
        if (!guarded) return control ? resolveTabForControl(msg.tab_id) : resolveTab(msg.tab_id);
        assertActiveInput(msg, original);
        return original;
      };
      switch (msg.type) {
        case "list_tabs": {
          let tabs = await chromeApi.tabs.query(
            msg.active_window_only ? { lastFocusedWindow: true } : {},
          );
          if (msg.active_window_only && (!tabs || tabs.length === 0)) {
            tabs = await chromeApi.tabs.query({ currentWindow: true });
          }
          return makeOkResponse(id, {
            tabs: (tabs || [])
              .filter(hasValidTabId)
              .map((t) => serializeTab(t, { allowPendingFallback: false })),
          });
        }

        case "get_active_tab": {
          const tab = await target();
          return makeOkResponse(id, { tab: serializeTab(tab) });
        }

        case "open_tab": {
          assertAllowedUrl(msg.url, "open_tab URL");
          const active = msg.active !== false;
          const waited = await waitForTabCreation(
            msg.url,
            active,
            msg.wait_complete_ms,
          );
          let finalTab = waited;
          if (typeof chromeApi.tabs.get === "function") {
            try {
              const live = await chromeApi.tabs.get(waited.id);
              if (hasValidTabId(live)) {
                finalTab = live;
              }
            } catch (err) {
              throw classifyChromeError(err);
            }
          }
          const waitedForCommit =
            msg.wait_complete_ms !== undefined && msg.wait_complete_ms !== null
              ? Number(msg.wait_complete_ms) > 0
              : active;
          const finalUrl = String(finalTab?.url || "");
          if (waitedForCommit) {
            assertAllowedUrl(finalUrl, "opened tab URL");
          } else if (finalUrl) {
            assertAllowedUrl(finalUrl, "opened tab URL");
          }
          return makeOkResponse(id, {
            tab: serializeTab(finalTab, {
              allowPendingFallback: !waitedForCommit,
            }),
            ...(waited?.partial_load ? { partial_load: true } : {}),
          });
        }

        case "focus_tab": {
          const tab = await target();
          const updated = await chromeApi.tabs.update(tab.id, { active: true });
          if (typeof chromeApi.windows?.update === "function") {
            await chromeApi.windows.update(updated.windowId, { focused: true });
          }
          return makeOkResponse(id, {
            tab_id: Number(updated.id),
            window_id: Number(updated.windowId),
          });
        }

        case "close_tab": {
          if (!Number.isInteger(msg.tab_id) || msg.tab_id < 0) {
            throw new RpcError(
              ERROR_CODES.invalid_request,
              `Invalid tab_id: ${String(msg.tab_id)}`,
            );
          }
          await chromeApi.tabs.remove(msg.tab_id);
          return makeOkResponse(id, {
            closed: true,
            tab_id: Number(msg.tab_id),
          });
        }

        case "navigate": {
          assertAllowedUrl(msg.url, "navigate URL");
          const tab = await target();
          const waited = await waitForTabNavigation(tab, msg.url, msg.wait_complete_ms);
          const finalTab = await chromeApi.tabs.get(tab.id);
          const finalUrl = String(finalTab?.url || msg.url);
          assertAllowedUrl(finalUrl, "navigated URL");
          return makeOkResponse(id, {
            tab_id: Number(finalTab.id),
            url: capField(finalUrl, MAX_TAB_URL_CHARS),
            title: capField(finalTab?.title || "", MAX_TAB_TITLE_CHARS),
            status: String(finalTab?.status || (waited?.partial_load ? "loading" : "complete")),
            ...(waited?.partial_load ? { partial_load: true } : {}),
          });
        }

        case "snapshot": {
          const tab = await target();
          const pageData = await runInTab(tab, "snapshot", {
            max_elements: msg.max_elements ?? 200,
            max_text_chars: msg.max_text_chars ?? 6000,
            ...(msg.watch_job ? { watch_job: msg.watch_job } : {}),
          });
          if (pageData?.user_takeover) {
            return makeErrResponse(id, ERROR_CODES.user_takeover, "You took over the tab.");
          }
          let screenshotB64 = null;
          if (msg.include_screenshot === true) {
            screenshotB64 = await captureSafeScreenshot(tab);
          }
          return makeOkResponse(id, {
            tab_id: Number(tab.id),
            window_id: Number(tab.windowId),
            url: pageData.url,
            origin: pageData.origin,
            title: pageData.title,
            snapshot_epoch: pageData.snapshot_epoch,
            time_origin: pageData.time_origin,
            viewport: pageData.viewport,
            text: pageData.text,
            omitted_actions: pageData.omitted_actions,
            actions: pageData.actions,
            page_key: pageData.page_key,
            guards: pageData.guards,
            marker: pageData.marker,
            screenshot_b64: screenshotB64,
          });
        }

        case "check_fresh": {
          const tab = await target();
          const result = await runInTab(tab, "check_fresh", {
            snapshot_epoch: msg.snapshot_epoch,
            origin: msg.origin,
            kind: msg.kind,
            node_id: msg.node_id ?? null,
            option_value: msg.option_value ?? null,
            page_key: msg.page_key ?? null,
            node_guard: msg.node_guard ?? null,
            marker: msg.marker ?? null,
          });
          return makeOkResponse(id, result);
        }

        case "act": {
          const tab = await target();
          const out = await runInTab(tab, "act", {
            snapshot_epoch: msg.snapshot_epoch,
            origin: msg.origin,
            kind: msg.kind,
            node_id: msg.node_id ?? null,
            text: msg.text ?? null,
            option_value: msg.option_value ?? null,
            delta_y: msg.delta_y ?? null,
            page_key: msg.page_key ?? null,
            node_guard: msg.node_guard ?? null,
            marker: msg.marker ?? null,
          });
          if (!out?.ok) {
            return makeErrResponse(
              id,
              out?.error?.code || ERROR_CODES.internal_error,
              out?.error?.message || "Action failed",
              Boolean(out?.error?.stale),
            );
          }
          return makeOkResponse(id, out.result);
        }

        case "guide_control": {
          if (!guarded || !Number.isSafeInteger(msg.tab_id)) {
            throw new RpcError(ERROR_CODES.invalid_request, "Guide requires the original active tab");
          }
          const tab = await target();
          const result = await runInTab(tab, "guide_control", {
            guide_id: msg.guide_id, label: msg.label, role: msg.role,
          });
          assertActiveInput(msg, tab);
          return makeOkResponse(id, { ...result, tab_id: Number(tab.id) });
        }
        case "clear_guide": {
          const tab = await target();
          return makeOkResponse(id, await runInTab(tab, "clear_guide", { guide_id: msg.guide_id }));
        }

        case "show_badges": {
          const tab = await target();
          const result = await runInTab(tab, "show_badges", {
            tab_id: Number(tab.id),
            max_elements: msg.max_elements ?? 200,
          });
          return makeOkResponse(id, {
            ...result,
            tab_id: Number(tab.id),
          });
        }

        case "hide_badges": {
          const tab = await target();
          const result = await runInTab(tab, "hide_badges", {});
          return makeOkResponse(id, result);
        }

        case "inspect_badge": {
          const tab = await target();
          const badgeNum = msg.num ?? msg.badge_num;
          const out = await runInTab(tab, "inspect_badge", {
            tab_id: Number(tab.id),
            num: badgeNum,
          });
          if (!out?.ok) {
            return makeErrResponse(
              id,
              out?.error?.code || ERROR_CODES.internal_error,
              out?.error?.message || "inspect_badge failed",
              Boolean(out?.error?.stale),
            );
          }
          return makeOkResponse(id, {
            ...out.result,
            tab_id: Number(tab.id),
          });
        }

        case "click_badge": {
          const tab = await target();
          const badgeNum = msg.num ?? msg.badge_num;
          const out = await runInTab(tab, "click_badge", {
            num: badgeNum,
            snapshot_epoch: msg.snapshot_epoch ?? null,
            origin: msg.origin ?? null,
            page_key: msg.page_key ?? null,
            node_guard: msg.node_guard ?? null,
          });
          if (!out?.ok) {
            return makeErrResponse(
              id,
              out?.error?.code || ERROR_CODES.internal_error,
              out?.error?.message || "click_badge failed",
              Boolean(out?.error?.stale),
            );
          }
          return makeOkResponse(id, out.result);
        }

        case "set_indicator": {
          const tab = await target();
          const result = await runInTab(tab, "set_indicator", {
            active: Boolean(msg.active),
            label: typeof msg.label === "string" ? msg.label : null,
            step:
              typeof msg.step === "number" && Number.isFinite(msg.step)
                ? Math.trunc(msg.step)
                : null,
            max_steps:
              typeof msg.max_steps === "number" && Number.isFinite(msg.max_steps)
                ? Math.trunc(msg.max_steps)
                : null,
            highlight_node_id:
              typeof msg.highlight_node_id === "number" &&
              Number.isInteger(msg.highlight_node_id)
                ? msg.highlight_node_id
                : null,
          });
          return makeOkResponse(id, {
            active: Boolean(result?.active),
          });
        }

        case "extract_text": {
          const tab = await target();
          const rawMaxChars = msg.max_chars;
          let maxChars = 180000;
          if (rawMaxChars !== null && rawMaxChars !== undefined) {
            const parsed = Number(rawMaxChars);
            if (!Number.isFinite(parsed) || parsed < 0) {
              throw new RpcError(
                ERROR_CODES.invalid_request,
                `Invalid max_chars: ${String(rawMaxChars)}`,
              );
            }
            maxChars = Math.min(450000, Math.trunc(parsed));
          }
          const pageData = await runInTab(tab, "extract_text", {
            max_chars: maxChars,
          });
          const text = String(pageData?.text ?? "");
          const reply = makeOkResponse(id, {
            tab_id: Number(tab.id),
            url: capField(pageData?.url || tab.url || "", MAX_TAB_URL_CHARS),
            origin: String(pageData?.origin ?? ""),
            title: capField(pageData?.title || tab.title || "", MAX_TAB_TITLE_CHARS),
            text,
            char_count:
              typeof pageData?.char_count === "number" && Number.isFinite(pageData.char_count)
                ? Math.trunc(pageData.char_count)
                : text.length,
            truncated: Boolean(pageData?.truncated),
          });
          return enforceFrameBudget(reply, MAX_EXTRACT_TEXT_FRAME_BYTES);
        }

        case "media_control": {
          const action = typeof msg.action === "string" ? msg.action.trim() : "";
          if (!MEDIA_ACTIONS.has(action)) {
            throw new RpcError(
              ERROR_CODES.invalid_request,
              `Invalid media_control action: ${String(msg.action)}`,
            );
          }

          let safeValue = null;
          if (MEDIA_VALUE_REQUIRED_ACTIONS.has(action)) {
            if (typeof msg.value !== "number" || !Number.isFinite(msg.value)) {
              throw new RpcError(
                ERROR_CODES.invalid_request,
                `media_control action "${action}" requires a finite numeric value`,
              );
            }
            safeValue = msg.value;
          }

          const tab = await target();
          const tabUrl = String(tab.url || "");
          assertAllowedUrl(tabUrl, "tab URL");
          const parsedTabUrl = new URL(tabUrl);
          const tabOrigin = parsedTabUrl.origin;
          const isYoutube = YOUTUBE_HOSTNAMES.has(parsedTabUrl.hostname.toLowerCase());
          const videoDisplay = VIDEO_DISPLAY_ACTIONS.has(action);
          if (videoDisplay) {
            // Fullscreen applies to the foreground document. Never set window state.
            if (!tab.active) {
              // Skip background homepages or article tabs without moving focus.
              const check = await runInTab(tab, "media_control", {
                action, expected_url: tabUrl, check_only: true,
              });
              if (!check?.ok || check.result?.origin !== tabOrigin || check.result.ready !== true) {
                return makeErrResponse(id, ERROR_CODES.target_not_found, "No visible video player found on this tab.", false);
              }
              await chromeApi.tabs.update(tab.id, { active: true });
            }
            if (typeof chromeApi.windows?.update === "function") {
              await chromeApi.windows.update(tab.windowId, { focused: true });
            }
            if (!(await isStillActiveAllowedTab(tab, true))) {
              throw new RpcError(ERROR_CODES.stale_snapshot, "The video tab changed.");
            }
          }

          let out = null;
          let fromMainWorld = false;
          if (isYoutube && !videoDisplay) {
            let mainResults = null;
            try {
              mainResults = await chromeApi.scripting.executeScript({
                target: { tabId: tab.id },
                world: "MAIN",
                func: executeYoutubeMediaControlMain,
                args: [action, safeValue],
              });
            } catch (err) {
              const classified = classifyChromeError(err);
              if (
                classified.code === ERROR_CODES.permission_denied ||
                classified.code === ERROR_CODES.target_not_found
              ) {
                throw classified;
              }
              mainResults = null;
            }
            const mainOut =
              Array.isArray(mainResults) && mainResults.length > 0
                ? mainResults[0]?.result
                : null;
            if (
              typeof mainOut === "object" &&
              mainOut !== null &&
              mainOut.handled === true
            ) {
              out = mainOut;
              fromMainWorld = true;
            }
          }

          if (!out) {
            out = await runInTab(tab, "media_control", {
              action,
              value: safeValue,
              ...(videoDisplay ? { expected_url: tabUrl } : {}),
            });
          }

          if (typeof out !== "object" || out === null || out.ok !== true) {
            const rawErrCode =
              typeof out === "object" &&
              out !== null &&
              typeof out.error === "object" &&
              out.error !== null &&
              typeof out.error.code === "string"
                ? out.error.code
                : null;
            if (videoDisplay && rawErrCode === ERROR_CODES.permission_denied) {
              return makeErrResponse(id, ERROR_CODES.permission_denied,
                isYoutube ? "The browser blocked video fullscreen. Press F in the YouTube player."
                  : "The browser blocked video fullscreen. Use the player's fullscreen button.", false);
            }
            if (videoDisplay && rawErrCode === ERROR_CODES.stale_snapshot) {
              return makeErrResponse(id, ERROR_CODES.stale_snapshot, "The video tab changed.", true);
            }
            if (videoDisplay && rawErrCode === ERROR_CODES.target_not_found) {
              return makeErrResponse(id, ERROR_CODES.target_not_found, "No visible video player found on this tab.", false);
            }
            const mappedErr = mapTrustedMediaError(rawErrCode);
            return makeErrResponse(id, mappedErr.code, mappedErr.message, false);
          }

          const r =
            typeof out.result === "object" && out.result !== null
              ? out.result
              : {};
          if (videoDisplay && (
            r.origin !== tabOrigin || r.action !== action ||
            typeof r.fullscreen !== "boolean" || typeof r.expanded !== "boolean" ||
            (r.expanded && (!isYoutube || r.fullscreen)) ||
            (action === "fullscreen" && !(r.fullscreen || r.expanded)) ||
            (action === "exit_fullscreen" && (r.fullscreen || r.expanded)) ||
            !(await isStillActiveAllowedTab(tab, true))
          )) {
            throw new RpcError(ERROR_CODES.stale_snapshot, "Could not verify video fullscreen.");
          }
          const volumePct =
            typeof r.volume_pct === "number" && Number.isFinite(r.volume_pct)
              ? Math.min(100, Math.max(0, Math.round(r.volume_pct)))
              : 0;
          const playbackRate =
            typeof r.playback_rate === "number" &&
            Number.isFinite(r.playback_rate) &&
            r.playback_rate > 0
              ? Math.min(
                  MAX_MEDIA_PLAYBACK_RATE,
                  Math.max(MIN_MEDIA_PLAYBACK_RATE, r.playback_rate),
                )
              : 1.0;
          const currentTimeSecs =
            typeof r.current_time_secs === "number" &&
            Number.isFinite(r.current_time_secs) &&
            r.current_time_secs >= 0
              ? Math.min(MAX_MEDIA_TIME_SECS, Math.max(0, r.current_time_secs))
              : 0;
          const durationSecs =
            typeof r.duration_secs === "number" &&
            Number.isFinite(r.duration_secs) &&
            r.duration_secs > 0
              ? Math.min(MAX_MEDIA_TIME_SECS, Math.max(0, r.duration_secs))
              : null;

          // SECURITY: Always emit the service worker's own trusted `tabOrigin`,
          // `action`, and `fromMainWorld` — never propagate untrusted strings from page scripts.
          return makeOkResponse(id, {
            tab_id: Number(tab.id),
            origin: tabOrigin,
            action,
            volume_pct: volumePct,
            muted: Boolean(r.muted),
            paused: Boolean(r.paused),
            playback_rate: playbackRate,
            current_time_secs: currentTimeSecs,
            duration_secs: durationSecs,
            used_youtube_api: fromMainWorld,
            ...(videoDisplay ? { fullscreen: r.fullscreen, expanded: r.expanded } : {}),
          });
        }

        case "tab_control": {
          const action = typeof msg.action === "string" ? msg.action.trim() : "";
          if (!TAB_CONTROL_ACTIONS.has(action)) {
            throw new RpcError(
              ERROR_CODES.invalid_request,
              `Invalid tab_control action: ${capField(String(msg.action ?? ""), 64)}`,
            );
          }

          const tab = await target(true);
          const tabUrl = String(tab.url || "");

          switch (action) {
            case "close_video":
            case "close_youtube_video":
            case "close_tab": {
              // Only the foreground player can satisfy a spoken video close.
              // A site title or background media session is never enough.
              if (action !== "close_tab") {
                if (msg.tab_id != null || msg.force_pinned || tab.pinned || tab.pendingUrl || !tab.active) {
                  return makeErrResponse(id, ERROR_CODES.target_disabled, "Focus an unpinned video first.");
                }
                assertAllowedUrl(tabUrl, "video tab URL");
                const url = new URL(tabUrl);
                const youtube = YOUTUBE_HOSTNAMES.has(url.hostname);
                if ((action === "close_youtube_video" && !youtube) ||
                    (youtube && !((url.pathname === "/watch" && url.searchParams.get("v")) ||
                      /^\/(shorts|live|embed)\/[^/]+/.test(url.pathname)))) {
                  return makeErrResponse(id, ERROR_CODES.target_not_found, "Focus the video you want to close.");
                }
                const check = await runInTab(tab, "media_control", {
                  action: "fullscreen", check_only: true, closing_video: true, expected_url: tabUrl,
                });
                if (!check?.ok || check.result?.origin !== url.origin || check.result.ready !== true) {
                  return makeErrResponse(id, ERROR_CODES.target_not_found, "No visible video player here.");
                }
                // Re-read focus, URL and pin state after awaiting the page.
                const win = await chromeApi.windows.getLastFocused({ populate: true });
                const active = win?.tabs?.find(t => t.active);
                if (!win?.focused || win.id !== tab.windowId || active?.id !== tab.id ||
                    active.url !== tabUrl || active.pinned || active.pendingUrl) {
                  return makeErrResponse(id, ERROR_CODES.stale_snapshot, "The video tab changed.");
                }
              }
              const effectiveUrl = tabUrl || String(tab.pendingUrl || "");
              assertClosableTabUrl(effectiveUrl, "tab URL");
              if (
                tabUrl &&
                typeof tab.pendingUrl === "string" &&
                tab.pendingUrl.length > 0
              ) {
                assertClosableTabUrl(tab.pendingUrl, "pending tab URL");
              }
              if (Boolean(tab.pinned) && msg.force_pinned !== true) {
                return makeErrResponse(
                  id,
                  ERROR_CODES.pinned_tab,
                  "Refusing to close pinned tab without confirmation",
                  false,
                );
              }
              const closedOrigin = safeTabOrigin(effectiveUrl);
              assertActiveInput(msg, tab);
              await chromeApi.tabs.remove(tab.id);
              let remainingTabs = 0;
              try {
                const remaining = await chromeApi.tabs.query({
                  windowId: tab.windowId,
                });
                if (remaining?.some(current => current.id === tab.id)) {
                  return makeErrResponse(id, ERROR_CODES.target_disabled, "The tab is still open. Check for a prompt.");
                }
                remainingTabs = (remaining || []).filter(hasValidTabId).length;
              } catch {
                if (action !== "close_tab") {
                  return makeErrResponse(id, ERROR_CODES.stale_snapshot, "Couldn't verify the video closed.");
                }
                remainingTabs = 0;
              }
              return makeOkResponse(id, {
                action,
                tab_id: Number(tab.id),
                closed_origin: closedOrigin,
                remaining_tabs: remainingTabs,
              });
            }

            case "go_back":
            case "go_forward": {
              assertAllowedUrl(tabUrl, "tab URL");
              if (typeof tab.pendingUrl === "string" && tab.pendingUrl.length > 0) {
                assertAllowedUrl(tab.pendingUrl, "pending tab URL");
              }
              const apiName = action === "go_back" ? "goBack" : "goForward";
              if (msg.watch_job) {
                const check = await runInTab(tab, "check_takeover", { watch_job: msg.watch_job });
                if (check?.user_takeover !== false) {
                  return makeErrResponse(id, ERROR_CODES.user_takeover, "You took over the tab.");
                }
              }
              if (typeof chromeApi.tabs?.[apiName] !== "function") {
                throw new RpcError(
                  ERROR_CODES.internal_error,
                  `chrome.tabs.${apiName} API is unavailable`,
                );
              }
              assertActiveInput(msg, tab);
              const nav = await waitForHistoryNavigation(tab, action, (tid) =>
                chromeApi.tabs[apiName](tid),
              );
              if (!nav.changed || !nav.tab) {
                return makeOkResponse(id, {
                  action,
                  tab_id: Number(tab.id),
                  origin: "",
                  navigating: true,
                });
              }
              let finalTab = nav.tab;
              const observedUrl = String(nav.tab?.url || "");
              if (typeof chromeApi.tabs?.get === "function") {
                try {
                  const live = await chromeApi.tabs.get(tab.id);
                  const liveUrl = String(live?.url || "");
                  if (
                    hasValidTabId(live) &&
                    (liveUrl !== tabUrl || observedUrl === tabUrl)
                  ) {
                    finalTab = live;
                  }
                } catch {
                  // Keep observed updated tab snapshot if immediate re-read fails.
                }
              }
              const finalUrl = String(finalTab?.url || "");
              const safeFinal = isAllowedHttpUrl(finalUrl);
              return makeOkResponse(id, {
                action,
                tab_id: Number(tab.id),
                origin: safeFinal ? safeTabOrigin(finalUrl) : "",
                url: safeFinal ? capField(finalUrl, MAX_TAB_URL_CHARS) : "",
                title: safeFinal ? capField(finalTab?.title || "", MAX_TAB_TITLE_CHARS) : "",
                ...(nav.navigating ? { navigating: true } : {}),
              });
            }

            case "reload_tab": {
              assertAllowedUrl(tabUrl, "tab URL");
              if (typeof tab.pendingUrl === "string" && tab.pendingUrl.length > 0) {
                assertAllowedUrl(tab.pendingUrl, "pending tab URL");
              }
              if (typeof chromeApi.tabs?.reload !== "function") {
                throw new RpcError(
                  ERROR_CODES.internal_error,
                  "chrome.tabs.reload API is unavailable",
                );
              }
              const bypassCache = Boolean(msg.bypass_cache);
              await chromeApi.tabs.reload(tab.id, { bypassCache });
              return makeOkResponse(id, {
                action: "reload_tab",
                tab_id: Number(tab.id),
                origin: safeTabOrigin(tabUrl),
                bypass_cache: bypassCache,
              });
            }

            case "duplicate_tab": {
              assertAllowedUrl(tabUrl, "tab URL");
              if (typeof tab.pendingUrl === "string" && tab.pendingUrl.length > 0) {
                assertAllowedUrl(tab.pendingUrl, "pending tab URL");
              }
              if (typeof chromeApi.tabs?.duplicate !== "function") {
                throw new RpcError(
                  ERROR_CODES.internal_error,
                  "chrome.tabs.duplicate API is unavailable",
                );
              }
              const duplicated = await chromeApi.tabs.duplicate(tab.id);
              if (!hasValidTabId(duplicated)) {
                throw new RpcError(
                  ERROR_CODES.internal_error,
                  "Browser returned an invalid duplicated tab",
                );
              }
              const dupUrl = String(duplicated.url || duplicated.pendingUrl || tabUrl);
              return makeOkResponse(id, {
                action: "duplicate_tab",
                tab_id: Number(tab.id),
                new_tab_id: Number(duplicated.id),
                window_id: Number(duplicated.windowId),
                origin: safeTabOrigin(dupUrl),
                tab: serializeTab(duplicated),
              });
            }

            case "pin_tab":
            case "unpin_tab": {
              assertAllowedUrl(tabUrl, "tab URL");
              if (typeof tab.pendingUrl === "string" && tab.pendingUrl.length > 0) {
                assertAllowedUrl(tab.pendingUrl, "pending tab URL");
              }
              const pinned = action === "pin_tab";
              const updated = await chromeApi.tabs.update(tab.id, { pinned });
              const updatedUrl = String(updated?.url || tabUrl);
              return makeOkResponse(id, {
                action,
                tab_id: Number(updated?.id ?? tab.id),
                origin: safeTabOrigin(updatedUrl),
                pinned: Boolean(updated?.pinned ?? pinned),
              });
            }

            case "mute_tab":
            case "unmute_tab": {
              assertAllowedUrl(tabUrl, "tab URL");
              if (typeof tab.pendingUrl === "string" && tab.pendingUrl.length > 0) {
                assertAllowedUrl(tab.pendingUrl, "pending tab URL");
              }
              const muted = action === "mute_tab";
              const updated = await chromeApi.tabs.update(tab.id, { muted });
              const updatedUrl = String(updated?.url || tabUrl);
              const isMuted =
                typeof updated?.mutedInfo?.muted === "boolean"
                  ? updated.mutedInfo.muted
                  : typeof updated?.muted === "boolean"
                    ? updated.muted
                    : muted;
              return makeOkResponse(id, {
                action,
                tab_id: Number(updated?.id ?? tab.id),
                origin: safeTabOrigin(updatedUrl),
                muted: Boolean(isMuted),
              });
            }
          }
        }

        default:
          return makeErrResponse(
            id,
            ERROR_CODES.invalid_request,
            `Unknown request type: ${String(msg.type)}`,
          );
      }
    } catch (err) {
      if (err instanceof RpcError) {
        return makeErrResponse(id, err.code, err.message, err.stale);
      }
      const mapped = classifyChromeError(err);
      return makeErrResponse(id, mapped.code, mapped.message, mapped.stale);
    }
  }

  async function handleRequest(msg) {
    const reply = await dispatchInner(msg);
    return enforceFrameBudget(reply, MAX_NATIVE_FRAME_BYTES);
  }

  return { handleRequest };
}

/**
 * Create the Native Messaging connection controller with bounded exponential
 * backoff (500ms..15s) and MV3 keepalive alarm wiring.
 */
export function createBridgeController(chromeApi, options = {}) {
  const dispatcher = createRpcDispatcher(chromeApi);
  const scheduleTimer = options.setTimeout ?? setTimeout;
  const cancelTimer = options.clearTimeout ?? clearTimeout;
  const minBackoffMs = options.minBackoffMs ?? MIN_RECONNECT_BACKOFF_MS;
  const maxBackoffMs = options.maxBackoffMs ?? MAX_RECONNECT_BACKOFF_MS;

  let port = null;
  let backoffMs = minBackoffMs;
  let reconnectTimer = null;

  function safePost(message) {
    if (!port) return false;
    const bounded = enforceFrameBudget(message, MAX_NATIVE_FRAME_BYTES);
    try {
      port.postMessage(bounded);
      return true;
    } catch {
      handleDisconnect();
      return false;
    }
  }

  function scheduleReconnect() {
    if (reconnectTimer !== null) return;
    const delay = backoffMs;
    backoffMs = Math.min(maxBackoffMs, backoffMs * 2);
    reconnectTimer = scheduleTimer(() => {
      reconnectTimer = null;
      connect();
    }, delay);
  }

  function handleDisconnect() {
    port = null;
    scheduleReconnect();
  }

  function connect() {
    if (port) return port;
    if (reconnectTimer !== null) {
      cancelTimer(reconnectTimer);
      reconnectTimer = null;
    }

    let nextPort;
    try {
      nextPort = chromeApi.runtime.connectNative(NATIVE_HOST_NAME);
    } catch {
      scheduleReconnect();
      return null;
    }

    port = nextPort;
    port.onDisconnect.addListener(() => {
      void chromeApi.runtime?.lastError;
      if (port === nextPort) {
        handleDisconnect();
      }
    });

    port.onMessage.addListener((msg) => {
      backoffMs = minBackoffMs;
      void dispatcher.handleRequest(msg).then((reply) => {
        if (reply && port === nextPort) {
          safePost(reply);
        }
      });
    });

    const manifest = chromeApi.runtime.getManifest?.() || {};
    const hello = makeHello(
      chromeApi.runtime.id || EXPECTED_EXTENSION_ID,
      manifest.version || "0.6.0",
      globalThis.navigator?.userAgent || "",
      CAPABILITIES,
    );
    safePost(hello);
    return port;
  }

  function ensureKeepaliveAlarm() {
    chromeApi.alarms?.create?.(KEEPALIVE_ALARM_NAME, { periodInMinutes: 1 });
  }

  function start() {
    ensureKeepaliveAlarm();
    chromeApi.alarms?.onAlarm?.addListener((alarm) => {
      if (alarm?.name === KEEPALIVE_ALARM_NAME) {
        connect();
      }
    });
    chromeApi.runtime?.onStartup?.addListener(() => {
      ensureKeepaliveAlarm();
      connect();
    });
    chromeApi.runtime?.onInstalled?.addListener(() => {
      ensureKeepaliveAlarm();
      connect();
    });
    connect();
  }

  return {
    connect,
    start,
    getState: () => ({
      connected: port !== null,
      backoffMs,
      reconnectScheduled: reconnectTimer !== null,
    }),
  };
}

// Auto-start when loaded as an MV3 service worker in Brave/Chromium.
if (
  typeof globalThis.chrome !== "undefined" &&
  typeof globalThis.chrome?.runtime?.connectNative === "function"
) {
  const controller = createBridgeController(globalThis.chrome);
  controller.start();
}
