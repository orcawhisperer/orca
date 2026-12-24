// Self-contained MV3 injectable DOM snapshot, freshness/occlusion verification,
// DOM action execution, and numbered voice-badge overlay engine.
//
// IMPORTANT MV3 INVARIANT:
// `executeOrcaPageCommand` MUST remain 100% self-contained with ZERO references
// to module-scoped bindings, because `chrome.scripting.executeScript({ func })`
// serializes only `func.toString()` into the target page's isolated world.

/**
 * Self-contained entry point invoked via `chrome.scripting.executeScript`.
 *
 * Commands:
 * - "snapshot"      -> snapshot payload (jev-ultrafast mechanics + shadow DOM + context + rich viewport)
 * - "check_fresh"   -> { fresh: boolean, reason: string | null }
 * - "act"           -> { ok: true, result } | { ok: false, error }
 * - "show_badges"   -> { tab_id, origin, snapshot_epoch, count, badges }
 * - "hide_badges"   -> { hidden: true }
 * - "inspect_badge" -> { ok: true, result } | { ok: false, error }
 * - "click_badge"   -> { ok: true, result } | { ok: false, error }
 * - "set_indicator" -> { active: boolean }
 * - "extract_text"  -> { url, origin, title, text, char_count, truncated }
 * - "media_control" -> { ok: true, result } | { ok: false, error }
 */
export async function executeOrcaPageCommand(command, payload = {}, targetDocument) {
  const win = targetDocument?.defaultView ?? globalThis.window ?? globalThis;
  const doc = targetDocument ?? win.document ?? globalThis.document;
  const loc = doc?.location ?? win.location ?? globalThis.location;
  const perf = win.performance ?? globalThis.performance ?? {
    timeOrigin: 0,
    now: () => Date.now(),
  };

  const BADGE_ROOT_ID = "orca-voice-badges-root";
  const GUIDE_ROOT_ID = "orca-page-guide";
  const INDICATOR_ROOT_ID = "orca-active-indicator-root";
  const INDICATOR_WATCHDOG_MS = 15000;
  const MAX_SHADOW_DEPTH = 8;
  const MAX_ACTIONS_HARD_CAP = 200;
  const DEFAULT_MAX_TEXT_CHARS = 6000;
  const DEFAULT_EXTRACT_MAX_CHARS = 180000;
  const MAX_EXTRACT_TEXT_BYTES = 450 * 1024;
  const MAX_LABEL_CHARS = 300;
  const MAX_CONTEXT_CHARS = 80;
  const MAX_DIALOG_CONTEXT_CHARS = 160;
  const MAX_VALUE_CHARS = 500;
  const MAX_OPTION_VALUE_CHARS = 1024;
  const MAX_URL_CHARS = 2048;
  const MAX_TITLE_CHARS = 500;
  const MAX_HREF_GUARD_CHARS = 512;
  const GUARD_CONTAINER_TEXT_LIMIT = 6000;
  const GUARD_INLINE_TEXT_MAX = 256;

  const INTERACTIVE_ROLES = new Set([
    "button",
    "link",
    "checkbox",
    "radio",
    "switch",
    "tab",
    "menuitem",
    "menuitemradio",
    "option",
    "gridcell",
    "combobox",
    "textbox",
    "searchbox",
    "spinbutton",
  ]);

  const EDITABLE_ROLES = new Set(["textbox", "searchbox", "spinbutton"]);
  const SKIP_TEXT_TAGS = new Set(["SCRIPT", "STYLE", "NOSCRIPT", "TEMPLATE"]);
  const EXTRACT_SKIP_TAGS = new Set([
    "SCRIPT",
    "STYLE",
    "NOSCRIPT",
    "TEMPLATE",
    "NAV",
    "ASIDE",
    "FOOTER",
  ]);
  const BLOCK_BOUNDARY_TAGS = new Set([
    "H1",
    "H2",
    "H3",
    "H4",
    "H5",
    "H6",
    "P",
    "LI",
    "PRE",
    "DIV",
    "TR",
    "SECTION",
    "ARTICLE",
    "HEADER",
    "MAIN",
    "BLOCKQUOTE",
    "DT",
    "DD",
    "FIGCAPTION",
    "TABLE",
    "UL",
    "OL",
    "HR",
  ]);
  const HEADING_TAGS = new Set(["H1", "H2", "H3", "H4"]);
  const GENERIC_ACTION_LABELS = new Set([
    "copy",
    "copy code",
    "copy code sample",
    "copy page",
    "copy link",
    "edit",
    "close",
    "more",
    "more options",
    "more actions",
    "play",
    "pause",
    "share",
    "menu",
    "delete",
    "remove",
    "send",
    "post",
    "submit",
    "save",
    "cancel",
    "open",
    "add",
    "like",
    "reply",
    "retweet",
    "repost",
    "subscribe",
    "follow",
    "button",
    "link",
  ]);
  const SENSITIVE_AUTOCOMPLETE = new Set([
    "current-password",
    "new-password",
    "cc-number",
    "cc-csc",
    "cc-exp",
    "cc-exp-month",
    "cc-exp-year",
    "one-time-code",
  ]);

  const BADGE_CSS = [
    ":host{all:initial;position:fixed;inset:0;width:100vw;height:100vh;pointer-events:none !important;z-index:2147483647;}",
    ".orca-badge-layer{position:fixed;inset:0;pointer-events:none !important;}",
    ".orca-badge{position:fixed;pointer-events:none !important;box-sizing:border-box;min-width:20px;height:18px;padding:1px 5px;",
    "border-radius:999px;background:#111827;color:#facc15;border:1.5px solid #facc15;",
    "font:700 11px/14px ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;",
    "text-align:center;box-shadow:0 1px 4px rgba(0,0,0,0.75);white-space:nowrap;}",
  ].join("");

  const INDICATOR_CSS = [
    ":host{all:initial;position:fixed;inset:0;width:100vw;height:100vh;pointer-events:none !important;z-index:2147483646;}",
    "@keyframes orcaGlowPulse{0%,100%{box-shadow:inset 0 0 0 2px rgba(96,165,250,0.7),inset 0 0 18px rgba(96,165,250,0.25);}50%{box-shadow:inset 0 0 0 2px rgba(56,189,248,0.85),inset 0 0 24px rgba(56,189,248,0.35);}}",
    "@keyframes orcaDotPulse{0%,100%{opacity:1;transform:scale(1);}50%{opacity:0.45;transform:scale(0.82);}}",
    ".orca-indicator-glow{position:fixed;inset:0;pointer-events:none !important;box-sizing:border-box;",
    "box-shadow:inset 0 0 0 2px rgba(96,165,250,0.7),inset 0 0 18px rgba(96,165,250,0.25);",
    "animation:orcaGlowPulse 2.2s ease-in-out infinite;}",
    ".orca-indicator-highlight{position:fixed;pointer-events:none !important;box-sizing:border-box;display:none;",
    "border:2px solid #60a5fa;background:rgba(96,165,250,0.16);border-radius:6px;",
    "transition:left 120ms ease,top 120ms ease,width 120ms ease,height 120ms ease;}",
    ".orca-indicator-pill{position:fixed;left:50%;bottom:18px;transform:translateX(-50%);pointer-events:none !important;",
    "display:inline-flex;align-items:center;gap:8px;max-width:min(88vw,480px);",
    "background:rgba(17,24,39,0.88);color:#f9fafb;border:1px solid rgba(96,165,250,0.45);",
    "border-radius:999px;padding:6px 14px;font:500 12px/1.3 system-ui,-apple-system,sans-serif;",
    "box-shadow:0 4px 16px rgba(0,0,0,0.32);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}",
    ".orca-indicator-dot{width:8px;height:8px;border-radius:999px;flex:0 0 auto;",
    "background:#60a5fa;box-shadow:0 0 8px rgba(96,165,250,0.9);animation:orcaDotPulse 1.4s ease-in-out infinite;}",
    ".orca-indicator-text{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}",
  ].join("");

  // Shared handle cache on isolated-world window.__orcaFast
  const state = (win.__orcaFast ||= {
    ids: new WeakMap(),
    nodes: new Map(),
    next: 1,
    epoch: 0,
    origin: null,
    time_origin: null,
    lastSnapshotOptions: null,
    badges: null,
    badgesShadowRoot: null,
    badgesCleanup: null,
    indicator: null,
  });
  if (!(state.ids instanceof WeakMap)) state.ids = new WeakMap();
  if (!(state.nodes instanceof Map)) state.nodes = new Map();
  if (typeof state.next !== "number" || !Number.isFinite(state.next)) state.next = 1;
  if (typeof state.epoch !== "number" || !Number.isFinite(state.epoch)) state.epoch = 0;
  if (!("indicator" in state)) state.indicator = null;

  // A job-local latch, never a keystroke log. Synthetic Orca and page events do
  // not count. The first trusted gesture wins even if the DOM returns to its
  // original state before an outstanding approval or model response arrives.
  function watchAutomation(id) {
    if (typeof id !== "string" || !id || id.length > 64) return;
    if (state.watch?.id === id && state.watch.taken) return;
    state.watch?.stop();
    const types = ["pointermove", "pointerdown", "keydown", "wheel"];
    const watch = { id, taken: false, stop };
    state.watch = watch;
    const timer = setTimeout(takeover, 120000);
    function stop() {
      clearTimeout(timer);
      for (const type of types) win.removeEventListener?.(type, gesture, true);
    }
    function takeover() {
      watch.taken = true;
      stop();
    }
    function gesture(event) {
      if (event.isTrusted) takeover();
    }
    for (const type of types) {
      win.addEventListener?.(type, gesture, { capture: true, passive: true });
    }
  }

  // Pure-JS synchronous FIPS 180-4 SHA-256 (works on both http:// and https://).
  const SHA256_K = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
  ];
  const utf8Encoder = new TextEncoder();

  function sha256Hex(str) {
    const bytes = utf8Encoder.encode(String(str ?? ""));
    const bitLen = bytes.length * 8;
    const paddedLen = Math.ceil((bytes.length + 9) / 64) * 64;
    const buf = new Uint8Array(paddedLen);
    buf.set(bytes);
    buf[bytes.length] = 0x80;
    const view = new DataView(buf.buffer);
    view.setUint32(paddedLen - 8, Math.floor(bitLen / 0x100000000), false);
    view.setUint32(paddedLen - 4, bitLen >>> 0, false);

    let h0 = 0x6a09e667;
    let h1 = 0xbb67ae85;
    let h2 = 0x3c6ef372;
    let h3 = 0xa54ff53a;
    let h4 = 0x510e527f;
    let h5 = 0x9b05688c;
    let h6 = 0x1f83d9ab;
    let h7 = 0x5be0cd19;
    const w = new Uint32Array(64);

    for (let offset = 0; offset < paddedLen; offset += 64) {
      for (let i = 0; i < 16; i += 1) {
        w[i] = view.getUint32(offset + i * 4, false);
      }
      for (let i = 16; i < 64; i += 1) {
        const s0 =
          ((w[i - 15] >>> 7) | (w[i - 15] << 25)) ^
          ((w[i - 15] >>> 18) | (w[i - 15] << 14)) ^
          (w[i - 15] >>> 3);
        const s1 =
          ((w[i - 2] >>> 17) | (w[i - 2] << 15)) ^
          ((w[i - 2] >>> 19) | (w[i - 2] << 13)) ^
          (w[i - 2] >>> 10);
        w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
      }

      let a = h0;
      let b = h1;
      let c = h2;
      let d = h3;
      let e = h4;
      let f = h5;
      let g = h6;
      let h = h7;

      for (let i = 0; i < 64; i += 1) {
        const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
        const ch = (e & f) ^ (~e & g);
        const temp1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
        const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
        const maj = (a & b) ^ (a & c) ^ (b & c);
        const temp2 = (S0 + maj) >>> 0;

        h = g;
        g = f;
        f = e;
        e = (d + temp1) >>> 0;
        d = c;
        c = b;
        b = a;
        a = (temp1 + temp2) >>> 0;
      }

      h0 = (h0 + a) >>> 0;
      h1 = (h1 + b) >>> 0;
      h2 = (h2 + c) >>> 0;
      h3 = (h3 + d) >>> 0;
      h4 = (h4 + e) >>> 0;
      h5 = (h5 + f) >>> 0;
      h6 = (h6 + g) >>> 0;
      h7 = (h7 + h) >>> 0;
    }

    return [h0, h1, h2, h3, h4, h5, h6, h7]
      .map((v) => v.toString(16).padStart(8, "0"))
      .join("");
  }

  function normWs(s) {
    return String(s ?? "").replace(/\s+/g, " ").trim();
  }

  function capStr(s, maxLen) {
    const str = String(s ?? "");
    return str.length <= maxLen ? str : str.slice(0, maxLen);
  }

  function compactDigestField(raw, maxInline, maxRead = GUARD_CONTAINER_TEXT_LIMIT) {
    const sliced = String(raw ?? "").slice(0, maxRead);
    if (sliced.length <= maxInline) return sliced;
    return `${sliced.slice(0, Math.min(128, maxInline))}|#${sliced.length}:${sha256Hex(sliced).slice(0, 16)}`;
  }

  function tagOf(e) {
    return String(e?.tagName || "").toUpperCase();
  }

  function getAttr(e, name) {
    return typeof e?.getAttribute === "function" ? e.getAttribute(name) : null;
  }

  function hasAttr(e, name) {
    return typeof e?.hasAttribute === "function"
      ? e.hasAttribute(name)
      : getAttr(e, name) !== null;
  }

  function isOrcaOverlayHost(el) {
    if (!el || el.nodeType !== 1) return false;
    return el.id === BADGE_ROOT_ID || el.id === INDICATOR_ROOT_ID || el.id === GUIDE_ROOT_ID;
  }

  function parentElementDeep(el) {
    if (!el) return null;
    if (el.parentElement && el.parentElement.tagName !== "#SHADOW-ROOT") {
      return el.parentElement;
    }
    const parent = el.parentNode;
    if (parent && parent.host && parent.host.nodeType === 1) {
      return parent.host;
    }
    return el.parentElement ?? null;
  }

  function closestDeep(el, selector) {
    let cur = el;
    let hops = 0;
    while (cur && cur.nodeType === 1 && hops < 64) {
      if (typeof cur.matches === "function") {
        try {
          if (cur.matches(selector)) return cur;
        } catch {
          // ignore unsupported selector in lightweight mocks
        }
      }
      cur = parentElementDeep(cur);
      hops += 1;
    }
    return null;
  }

  function getElementByIdInScope(el, id) {
    if (!id) return null;
    if (typeof el?.getRootNode === "function") {
      try {
        const root = el.getRootNode();
        if (root && root !== doc) {
          if (typeof root.getElementById === "function") {
            const found = root.getElementById(id);
            if (found) return found;
          }
          if (typeof root.querySelector === "function") {
            try {
              const escaped = id.replace(/[^a-zA-Z0-9_-]/g, "\\$&");
              const found = root.querySelector(`#${escaped}`);
              if (found) return found;
            } catch {
              // ignore selector errors
            }
          }
        }
      } catch {
        // ignore getRootNode errors
      }
    }
    return doc.getElementById?.(id) ?? null;
  }

  /**
   * Collect all elements under `root`, recursively descending into open
   * `shadowRoot`s up to `maxShadowDepth` (default 8), while skipping Orca's
   * own overlay roots (`#orca-voice-badges-root`, `#orca-active-indicator-root`).
   */
  function collectElements(root, maxShadowDepth = MAX_SHADOW_DEPTH, maxNodes = Infinity) {
    const out = [];
    if (!root || maxNodes <= 0) return out;
    const seen = new Set();

    function walkContainer(container, shadowDepth) {
      if (!container || out.length >= maxNodes) return;
      const stack = [];
      const initial = container.children || container.childNodes || [];
      for (let i = initial.length - 1; i >= 0; i -= 1) {
        if (initial[i] && initial[i].nodeType === 1) {
          stack.push(initial[i]);
        }
      }
      while (stack.length > 0 && out.length < maxNodes) {
        const node = stack.pop();
        if (!node || node.nodeType !== 1) continue;
        if (seen.has(node) || isOrcaOverlayHost(node)) continue;
        seen.add(node);
        out.push(node);
        if (out.length >= maxNodes) break;

        const children = node.children || node.childNodes || [];
        for (let i = children.length - 1; i >= 0; i -= 1) {
          if (children[i] && children[i].nodeType === 1) {
            stack.push(children[i]);
          }
        }
        if (node.shadowRoot && shadowDepth < maxShadowDepth && out.length < maxNodes) {
          walkContainer(node.shadowRoot, shadowDepth + 1);
        }
      }
    }

    const start = root.documentElement ?? root;
    if (start.nodeType === 1) {
      if (!isOrcaOverlayHost(start)) {
        seen.add(start);
        out.push(start);
        if (start.shadowRoot && maxShadowDepth > 0 && out.length < maxNodes) {
          walkContainer(start.shadowRoot, 1);
        }
        if (out.length < maxNodes) {
          walkContainer(start, 0);
        }
      }
    } else {
      walkContainer(start, 0);
    }
    return out;
  }

  function getComputedStyleSafe(el) {
    if (!el || el.nodeType !== 1) return null;
    if (typeof win.getComputedStyle === "function") {
      try {
        return win.getComputedStyle(el);
      } catch {
        return el.style ?? null;
      }
    }
    return el.style ?? null;
  }

  function hasSensitiveAutocomplete(e) {
    const ac = normWs(getAttr(e, "autocomplete")).toLowerCase();
    if (!ac) return false;
    for (const token of ac.split(" ")) {
      if (SENSITIVE_AUTOCOMPLETE.has(token)) return true;
    }
    return false;
  }

  function isContentEditableEl(e) {
    if (!e) return false;
    if (e.isContentEditable === true) return true;
    const ce = getAttr(e, "contenteditable");
    return ce === "" || String(ce).toLowerCase() === "true";
  }

  // SECURITY INVARIANT: Never expose, read values from, click, or type into
  // input[type=password|file|hidden], sensitive autocomplete controls, or
  // <label> elements associated with or wrapping an unsafe control.
  function safe(e, depth = 0) {
    if (!e || e.nodeType !== 1 || depth > 4) return false;
    if (isOrcaOverlayHost(e)) return false;
    if (closestDeep(e, `#${BADGE_ROOT_ID},#${INDICATOR_ROOT_ID}`)) {
      return false;
    }
    const tag = tagOf(e);
    if (tag === "INPUT") {
      const attrType = String(getAttr(e, "type") || "").trim().toLowerCase();
      const propType = String(e.type || "").trim().toLowerCase();
      if (
        attrType === "password" ||
        propType === "password" ||
        attrType === "file" ||
        propType === "file" ||
        attrType === "hidden" ||
        propType === "hidden"
      ) {
        return false;
      }
      if (hasSensitiveAutocomplete(e)) return false;
    } else if (tag === "TEXTAREA" || tag === "SELECT" || isContentEditableEl(e)) {
      if (hasSensitiveAutocomplete(e)) return false;
    } else if (tag === "LABEL") {
      if (e.control && !safe(e.control, depth + 1)) {
        return false;
      }
      const forId = normWs(getAttr(e, "for"));
      if (forId) {
        const target = getElementByIdInScope(e, forId);
        if (target && !safe(target, depth + 1)) {
          return false;
        }
      }
      if (typeof e.querySelectorAll === "function") {
        for (const desc of e.querySelectorAll("input,textarea,select")) {
          if (!safe(desc, depth + 1)) return false;
        }
      }
    }

    if (tag !== "LABEL") {
      const parentLabel = closestDeep(e, "label");
      if (parentLabel && !safe(parentLabel, depth + 1)) {
        return false;
      }
    }
    return true;
  }

  function getRole(e) {
    if (!e || e.nodeType !== 1) return null;
    const rawRole = normWs(getAttr(e, "role")).toLowerCase().split(" ")[0];
    if (rawRole && INTERACTIVE_ROLES.has(rawRole)) {
      return rawRole;
    }

    const tag = tagOf(e);
    if (tag === "A") {
      return hasAttr(e, "href") ? "link" : null;
    }
    if (tag === "BUTTON" || tag === "SUMMARY") return "button";
    if (tag === "TEXTAREA") return "textbox";
    if (tag === "SELECT") return "combobox";
    if (tag === "INPUT") {
      if (!safe(e)) return null;
      const t = String(getAttr(e, "type") || e.type || "text")
        .trim()
        .toLowerCase();
      if (t === "button" || t === "submit" || t === "reset" || t === "image") {
        return "button";
      }
      if (t === "checkbox") return "checkbox";
      if (t === "radio") return "radio";
      if (t === "search") return "searchbox";
      if (t === "number") return "spinbutton";
      if (t === "range" || t === "color") return null;
      if (hasAttr(e, "list")) return "combobox";
      return "textbox";
    }
    if (isContentEditableEl(e)) return "textbox";
    return null;
  }

  function isEditable(e, role) {
    if (!e || !safe(e)) return false;
    if (e.readOnly === true || getAttr(e, "aria-readonly") === "true") {
      return false;
    }
    const tag = tagOf(e);
    return (
      EDITABLE_ROLES.has(role) ||
      (role === "combobox" && (tag === "INPUT" || tag === "TEXTAREA"))
    );
  }

  function isDisabled(e) {
    if (!e) return true;
    if (e.disabled === true) return true;
    if (typeof e.matches === "function") {
      try {
        if (e.matches(":disabled")) return true;
      } catch {
        // ignore unsupported pseudo-class in lightweight mocks
      }
    }
    if (getAttr(e, "aria-disabled") === "true") return true;
    if (closestDeep(e, '[aria-disabled="true"],[inert]')) {
      return true;
    }
    return false;
  }

  function checkVisibilityCompat(e) {
    if (!e || e.nodeType !== 1) return false;
    if (typeof e.checkVisibility === "function") {
      try {
        if (!e.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true })) {
          return false;
        }
      } catch {
        // fall through to computed style check
      }
    }
    let cur = e;
    let hops = 0;
    while (cur && cur.nodeType === 1 && hops < 128) {
      if (hasAttr(cur, "hidden") || hasAttr(cur, "inert")) return false;
      const st = getComputedStyleSafe(cur);
      if (st) {
        if (st.display === "none") return false;
        if (st.visibility === "hidden" || st.visibility === "collapse") {
          return false;
        }
        if (st.opacity !== undefined && st.opacity !== "" && Number(st.opacity) <= 0) {
          return false;
        }
      }
      cur = parentElementDeep(cur);
      hops += 1;
    }
    return true;
  }

  function isVisibleElement(e) {
    if (!e || !e.isConnected) return false;
    if (isOrcaOverlayHost(e)) return false;
    if (closestDeep(e, '[aria-hidden="true"],[inert]')) {
      return false;
    }
    return checkVisibilityCompat(e);
  }

  function getRectMetrics(e) {
    if (!e || typeof e.getBoundingClientRect !== "function") return null;
    const r = e.getBoundingClientRect();
    if (!r) return null;
    const x = Number(r.x ?? r.left ?? 0);
    const y = Number(r.y ?? r.top ?? 0);
    const w = Number(r.width ?? 0);
    const h = Number(r.height ?? 0);
    if (
      !Number.isFinite(x) ||
      !Number.isFinite(y) ||
      !Number.isFinite(w) ||
      !Number.isFinite(h) ||
      w <= 0 ||
      h <= 0
    ) {
      return null;
    }
    return {
      x,
      y,
      w,
      h,
      cx: x + w / 2,
      cy: y + h / 2,
      rect: {
        x: Math.round(x * 100) / 100,
        y: Math.round(y * 100) / 100,
        w: Math.round(w * 100) / 100,
        h: Math.round(h * 100) / 100,
      },
    };
  }

  function isRootScrollable(rootEl, viewportH) {
    if (!rootEl) return false;
    const htmlEl = doc.documentElement;
    const bodyEl = doc.body;
    const htmlSt = getComputedStyleSafe(htmlEl);
    const bodySt = getComputedStyleSafe(bodyEl);
    const htmlOy = String(htmlSt?.overflowY || htmlSt?.overflow || "").trim().toLowerCase();
    const bodyOy = String(bodySt?.overflowY || bodySt?.overflow || "").trim().toLowerCase();
    if (htmlOy === "hidden" || htmlOy === "clip") return false;
    if ((!htmlOy || htmlOy === "visible") && (bodyOy === "hidden" || bodyOy === "clip")) {
      return false;
    }
    const rootScrollH = Math.max(
      Number(rootEl.scrollHeight ?? 0),
      Number(htmlEl?.scrollHeight ?? 0),
      Number(bodyEl?.scrollHeight ?? 0),
    );
    return rootScrollH > viewportH + 2;
  }

  function findScrollTarget() {
    const w = Number(win.innerWidth ?? doc.documentElement?.clientWidth ?? 0);
    const h = Number(win.innerHeight ?? doc.documentElement?.clientHeight ?? 0);
    const rootEl = doc.scrollingElement ?? doc.documentElement ?? doc.body;
    if (isRootScrollable(rootEl, h)) {
      return { isRoot: true, element: rootEl };
    }

    const viewportArea = Math.max(1, w * h);
    const minArea = viewportArea * 0.25;
    let best = null;
    let bestArea = 0;
    let bestDelta = 0;

    const nodes = collectElements(doc.body ?? doc, MAX_SHADOW_DEPTH);
    for (const el of nodes) {
      if (!el || el === doc.documentElement || isOrcaOverlayHost(el)) continue;
      if (!isVisibleElement(el)) continue;
      const st = getComputedStyleSafe(el);
      const oy = String(st?.overflowY || st?.overflow || "").trim().toLowerCase();
      if (oy !== "auto" && oy !== "scroll" && oy !== "overlay") continue;
      const sh = Number(el.scrollHeight ?? 0);
      const ch = Number(el.clientHeight ?? 0);
      if (!Number.isFinite(sh) || !Number.isFinite(ch) || sh <= ch + 20) continue;
      const metrics = getRectMetrics(el);
      if (!metrics) continue;
      const visW = Math.max(0, Math.min(w, metrics.x + metrics.w) - Math.max(0, metrics.x));
      const visH = Math.max(0, Math.min(h, metrics.y + metrics.h) - Math.max(0, metrics.y));
      const visArea = visW * visH;
      if (visArea < minArea) continue;
      const delta = sh - ch;
      if (visArea > bestArea || (visArea === bestArea && delta > bestDelta)) {
        best = el;
        bestArea = visArea;
        bestDelta = delta;
      }
    }

    if (best) {
      return { isRoot: false, element: best };
    }
    return { isRoot: true, element: rootEl };
  }

  function readScrollTop(target) {
    if (target.isRoot) {
      return Number(win.scrollY ?? win.pageYOffset ?? target.element?.scrollTop ?? 0);
    }
    return Number(target.element?.scrollTop ?? 0);
  }

  function viewportDims(targetOverride = null) {
    const w = Number(win.innerWidth ?? doc.documentElement?.clientWidth ?? 0);
    const h = Number(win.innerHeight ?? doc.documentElement?.clientHeight ?? 0);
    const target = targetOverride ?? findScrollTarget();
    let sx;
    let sy;
    let clientH;
    let sh;
    if (target.isRoot) {
      sx = Number(win.scrollX ?? win.pageXOffset ?? target.element?.scrollLeft ?? 0);
      sy = Number(win.scrollY ?? win.pageYOffset ?? target.element?.scrollTop ?? 0);
      clientH = h;
      sh = Math.max(
        Number(target.element?.scrollHeight ?? 0),
        Number(doc.documentElement?.scrollHeight ?? 0),
        Number(doc.body?.scrollHeight ?? 0),
        clientH,
      );
    } else {
      const el = target.element;
      sx = Number(el.scrollLeft ?? 0);
      sy = Number(el.scrollTop ?? 0);
      clientH = Number(el.clientHeight ?? getRectMetrics(el)?.h ?? h);
      sh = Math.max(Number(el.scrollHeight ?? 0), clientH);
    }
    const maxScroll = Math.max(0, sh - clientH);
    const atTop = sy <= 2;
    const atBottom = maxScroll <= 2 || sy + clientH >= sh - 2;
    const scrollPct =
      maxScroll <= 2
        ? (sy <= 2 ? 0 : 100)
        : atBottom
          ? 100
          : atTop
            ? 0
            : Math.max(0, Math.min(100, Math.round((sy / maxScroll) * 100)));
    return {
      w,
      h,
      scroll_x: sx,
      scroll_y: sy,
      scroll_height: sh,
      scroll_pct: scrollPct,
      at_top: atTop,
      at_bottom: atBottom,
    };
  }

  function isCenterInViewport(metrics, vp) {
    if (!metrics) return false;
    return (
      metrics.cx >= 0 &&
      metrics.cx < vp.w &&
      metrics.cy >= 0 &&
      metrics.cy < vp.h
    );
  }

  function isNodeVisibleForChildText(el) {
    if (!el || el.nodeType !== 1) return false;
    if (SKIP_TEXT_TAGS.has(tagOf(el))) return false;
    if (isOrcaOverlayHost(el)) return false;
    if (getAttr(el, "aria-hidden") === "true") return false;
    if (hasAttr(el, "hidden") || hasAttr(el, "inert")) return false;
    return checkVisibilityCompat(el);
  }

  function visibleChildText(el, seen, shadowDepth = 0) {
    if (!el) return "";
    const parts = [];
    const visitChildren = (list, depth) => {
      for (const child of list || []) {
        if (!child) continue;
        if (child.nodeType === 3) {
          const t = normWs(child.nodeValue ?? child.textContent ?? "");
          if (t) parts.push(t);
        } else if (child.nodeType === 1) {
          if (seen.has(child)) continue;
          if (!isNodeVisibleForChildText(child)) continue;
          const tTag = tagOf(child);
          if (tTag === "IMG") {
            const alt = normWs(getAttr(child, "alt"));
            if (alt) parts.push(alt);
            continue;
          }
          seen.add(child);
          if (tTag === "SLOT" && typeof child.assignedNodes === "function") {
            visitChildren(child.assignedNodes({ flatten: true }), depth);
            continue;
          }
          const sub = visibleChildText(child, seen, depth);
          if (sub) parts.push(sub);
        }
      }
    };

    visitChildren(el.childNodes || [], shadowDepth);
    if (parts.length === 0 && el.shadowRoot && shadowDepth < MAX_SHADOW_DEPTH) {
      visitChildren(el.shadowRoot.childNodes || [], shadowDepth + 1);
    }
    return normWs(parts.join(" "));
  }

  function refNodeText(el, seen) {
    if (!el || seen.has(el)) return "";
    seen.add(el);

    const nestedLabelledBy = normWs(getAttr(el, "aria-labelledby"));
    if (nestedLabelledBy) {
      const pieces = [];
      for (const id of nestedLabelledBy.split(" ")) {
        const target = getElementByIdInScope(el, id);
        if (!target || seen.has(target)) continue;
        const piece = refNodeText(target, seen);
        if (piece) pieces.push(piece);
      }
      const joined = normWs(pieces.join(" "));
      if (joined) return joined;
    }

    const ariaLabel = normWs(getAttr(el, "aria-label"));
    if (ariaLabel) return ariaLabel;

    const parts = [];
    const children = el.childNodes || [];
    if (children.length > 0) {
      for (const child of children) {
        if (!child) continue;
        if (child.nodeType === 3) {
          const t = normWs(child.nodeValue ?? child.textContent ?? "");
          if (t) parts.push(t);
        } else if (child.nodeType === 1) {
          if (seen.has(child)) continue;
          if (SKIP_TEXT_TAGS.has(tagOf(child))) continue;
          const sub = refNodeText(child, seen);
          if (sub) parts.push(sub);
        }
      }
      const joined = normWs(parts.join(" "));
      if (joined) return joined;
    }
    return normWs(el.textContent ?? "");
  }

  // Exact accessible name resolution order (capped to MAX_LABEL_CHARS):
  // aria-labelledby (recursive w/ cycle seen set) -> aria-label -> e.labels ->
  // e.value (for button/submit/reset) -> alt -> visible non-aria-hidden child text
  // (skip for INPUT/SELECT) -> title -> placeholder -> fallback role.
  function accessibleName(e, role, seen = new Set()) {
    if (!e || seen.has(e)) return capStr(role || "", MAX_LABEL_CHARS);
    seen.add(e);

    const labelledBy = normWs(getAttr(e, "aria-labelledby"));
    if (labelledBy) {
      const pieces = [];
      for (const id of labelledBy.split(" ")) {
        const target = getElementByIdInScope(e, id);
        if (!target || seen.has(target)) continue;
        const piece = refNodeText(target, seen);
        if (piece) pieces.push(piece);
      }
      const joined = normWs(pieces.join(" "));
      if (joined) return capStr(joined, MAX_LABEL_CHARS);
    }

    const ariaLabel = normWs(getAttr(e, "aria-label"));
    if (ariaLabel) return capStr(ariaLabel, MAX_LABEL_CHARS);

    if (e.labels && e.labels.length > 0) {
      const pieces = [];
      for (const lbl of e.labels) {
        if (!lbl || seen.has(lbl)) continue;
        const piece = refNodeText(lbl, seen);
        if (piece) pieces.push(piece);
      }
      const joined = normWs(pieces.join(" "));
      if (joined) return capStr(joined, MAX_LABEL_CHARS);
    }

    const tag = tagOf(e);
    if (tag === "INPUT") {
      const inputType = String(getAttr(e, "type") || e.type || "text")
        .trim()
        .toLowerCase();
      if (
        inputType === "button" ||
        inputType === "submit" ||
        inputType === "reset"
      ) {
        const val = normWs(e.value ?? getAttr(e, "value"));
        if (val) return capStr(val, MAX_LABEL_CHARS);
      }
    }

    const alt = normWs(getAttr(e, "alt"));
    if (alt) return capStr(alt, MAX_LABEL_CHARS);

    if (tag !== "INPUT" && tag !== "SELECT") {
      const childText = visibleChildText(e, new Set(seen));
      if (childText) return capStr(childText, MAX_LABEL_CHARS);
    }

    const title = normWs(getAttr(e, "title"));
    if (title) return capStr(title, MAX_LABEL_CHARS);

    const placeholder = normWs(getAttr(e, "placeholder"));
    if (placeholder) return capStr(placeholder, MAX_LABEL_CHARS);

    return capStr(role || "", MAX_LABEL_CHARS);
  }

  function needsNearbyContext(label) {
    const norm = normWs(label).toLowerCase();
    if (!norm) return true;
    if (norm.length <= 16) return true;
    return GENERIC_ACTION_LABELS.has(norm);
  }

  function isHeadingElement(node) {
    if (!node || node.nodeType !== 1) return false;
    if (HEADING_TAGS.has(tagOf(node))) return true;
    return normWs(getAttr(node, "role")).toLowerCase() === "heading";
  }

  function cleanContextCandidate(raw, labelNorm, maxLen = MAX_CONTEXT_CHARS) {
    const norm = normWs(raw);
    if (!norm) return null;
    if (labelNorm && norm.toLowerCase() === labelNorm) return null;
    return capStr(norm, maxLen);
  }

  function findHeadingInside(container, budget = null) {
    if (!container || container.nodeType !== 1) return null;
    const limit = budget ? Math.max(0, budget.remaining) : 64;
    if (limit <= 0) return null;
    const nodes = collectElements(container, 2, limit);
    if (budget) budget.remaining = Math.max(0, budget.remaining - nodes.length);
    for (const node of nodes) {
      if (!isHeadingElement(node)) continue;
      if (!isNodeVisibleForChildText(node)) continue;
      const text = visibleChildText(node, new Set());
      if (text) return text;
    }
    return null;
  }

  function findCodeSnippetInContainer(container, excludeEl, budget = null) {
    if (!container || container.nodeType !== 1) return null;
    const limit = budget ? Math.max(0, budget.remaining) : 64;
    if (limit <= 0) return null;
    const nodes = collectElements(container, 2, limit);
    if (budget) budget.remaining = Math.max(0, budget.remaining - nodes.length);
    for (const node of nodes) {
      if (node === excludeEl) continue;
      const t = tagOf(node);
      if (t !== "PRE" && t !== "CODE") continue;
      if (!isNodeVisibleForChildText(node)) continue;
      const text = visibleChildText(node, new Set());
      if (text) return capStr(text, 40);
    }
    return null;
  }

  function computeNearbyContext(e, label, stopAtEl = null) {
    if (!e || e.nodeType !== 1) return null;
    const labelNorm = normWs(label).toLowerCase();
    // Cap total DOM node visits per element to <= 64 so huge DOMs stay O(1) fast.
    const budget = { remaining: 64 };

    // 1a. Explicit aria-describedby on element
    const describedBy = normWs(getAttr(e, "aria-describedby"));
    if (describedBy) {
      const pieces = [];
      for (const id of describedBy.split(" ")) {
        if (budget.remaining <= 0) break;
        budget.remaining -= 1;
        const target = getElementByIdInScope(e, id);
        if (!target || !safe(target)) continue;
        const piece = refNodeText(target, new Set());
        if (piece) pieces.push(piece);
      }
      const desc = cleanContextCandidate(pieces.join(" "), labelNorm);
      if (desc) return desc;
    }

    // 1b. Walk ancestors (crossing open shadow roots) for nearest preceding heading,
    // ancestor dialog/article/header heading, or nearby code block / toolbar context.
    let codeFallback = null;
    let containerFallback = null;
    let cur = e;

    for (let depth = 0; depth < 10 && cur && budget.remaining > 0; depth += 1) {
      if (stopAtEl && cur === stopAtEl) break;
      const parent = parentElementDeep(cur);
      if (!parent || tagOf(parent) === "HTML") break;
      budget.remaining -= 1;

      // Scan preceding element siblings of `cur` within its immediate parent container
      // (which may be a ShadowRoot before crossing out to the shadow host).
      const immediateContainer =
        cur.parentNode && cur.parentNode !== parent && cur.parentNode.childNodes
          ? cur.parentNode
          : parent;
      const siblings = Array.from(immediateContainer.childNodes || []).filter(
        (n) => n && n.nodeType === 1,
      );
      const curIdx = siblings.indexOf(cur);
      if (curIdx > 0) {
        let checked = 0;
        for (let i = curIdx - 1; i >= 0 && checked < 16 && budget.remaining > 0; i -= 1) {
          const sib = siblings[i];
          if (!sib || isOrcaOverlayHost(sib)) continue;
          checked += 1;
          budget.remaining -= 1;
          if (!safe(sib) || !isNodeVisibleForChildText(sib)) continue;

          if (isHeadingElement(sib)) {
            const hText = cleanContextCandidate(visibleChildText(sib, new Set()), labelNorm);
            if (hText) return hText;
          }
          if (tagOf(sib) === "HEADER") {
            const hText = cleanContextCandidate(
              findHeadingInside(sib, budget) || visibleChildText(sib, new Set()),
              labelNorm,
            );
            if (hText) return hText;
          }
          if (!codeFallback) {
            const sibTag = tagOf(sib);
            if (sibTag === "PRE" || sibTag === "CODE") {
              codeFallback = cleanContextCandidate(visibleChildText(sib, new Set()), labelNorm, 40);
            }
          }
        }
      }

      // Check following sibling for attached <pre><code> (e.g. copy button placed before <pre>)
      if (!codeFallback && curIdx >= 0 && curIdx + 1 < siblings.length && budget.remaining > 0) {
        for (
          let i = curIdx + 1;
          i < Math.min(siblings.length, curIdx + 4) && budget.remaining > 0;
          i += 1
        ) {
          const sib = siblings[i];
          if (!sib || isOrcaOverlayHost(sib)) continue;
          budget.remaining -= 1;
          if (!safe(sib) || !isNodeVisibleForChildText(sib)) continue;
          const sibTag = tagOf(sib);
          if (sibTag === "PRE" || sibTag === "CODE") {
            codeFallback = cleanContextCandidate(visibleChildText(sib, new Set()), labelNorm, 40);
            if (codeFallback) break;
          } else if (sibTag === "DEVSITE-CODE" || sibTag === "FIGURE" || sibTag === "DIV") {
            const snippet = findCodeSnippetInContainer(sib, e, budget);
            if (snippet) {
              codeFallback = cleanContextCandidate(snippet, labelNorm, 40);
              if (codeFallback) break;
            }
          }
        }
      }

      // Check semantic ancestor containers (dialog / article / header / toolbar / section / devsite-code)
      const pTag = tagOf(parent);
      const pRole = normWs(getAttr(parent, "role")).toLowerCase();
      if (
        !codeFallback &&
        budget.remaining > 0 &&
        (pTag === "DEVSITE-CODE" || pTag === "PRE" || pTag === "FIGURE")
      ) {
        const snippet = findCodeSnippetInContainer(parent, e, budget);
        if (snippet) {
          codeFallback = cleanContextCandidate(snippet, labelNorm, 40);
        }
      }

      if (
        pTag === "DIALOG" ||
        pRole === "dialog" ||
        pRole === "alertdialog" ||
        pTag === "ARTICLE" ||
        pTag === "HEADER" ||
        pRole === "toolbar" ||
        pRole === "region"
      ) {
        const pLabelledBy = normWs(getAttr(parent, "aria-labelledby"));
        if (pLabelledBy && !containerFallback) {
          const pieces = [];
          for (const id of pLabelledBy.split(" ")) {
            const target = getElementByIdInScope(parent, id);
            if (target && safe(target)) {
              const piece = refNodeText(target, new Set());
              if (piece) pieces.push(piece);
            }
          }
          containerFallback = cleanContextCandidate(pieces.join(" "), labelNorm);
        }
        if (!containerFallback) {
          const pAria = cleanContextCandidate(getAttr(parent, "aria-label"), labelNorm);
          if (pAria) containerFallback = pAria;
        }
        if (
          !containerFallback &&
          budget.remaining > 0 &&
          (pTag === "DIALOG" ||
            pRole === "dialog" ||
            pRole === "alertdialog" ||
            pTag === "ARTICLE" ||
            pTag === "HEADER")
        ) {
          const innerHeading = findHeadingInside(parent, budget);
          if (innerHeading) {
            containerFallback = cleanContextCandidate(innerHeading, labelNorm);
          }
        }
      }

      if (pTag === "BODY" || (stopAtEl && parent === stopAtEl)) break;
      cur = parent;
    }

    if (codeFallback) return codeFallback;
    if (containerFallback) return containerFallback;

    // 2. Fallback to distinct title / tooltip on element or its shadow host
    const host = e.getRootNode?.()?.host ?? null;
    for (const candidateEl of host && host.nodeType === 1 ? [e, host] : [e]) {
      const tip = cleanContextCandidate(
        getAttr(candidateEl, "title") ||
          getAttr(candidateEl, "data-tooltip") ||
          getAttr(candidateEl, "data-title"),
        labelNorm,
      );
      if (tip) return tip;
    }

    return null;
  }

  function parseTriStateBool(raw) {
    if (raw === "true") return true;
    if (raw === "false") return false;
    return null;
  }

  function safeElementValue(e) {
    if (!safe(e)) return "";
    const tag = tagOf(e);
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
      return capStr(String(e.value ?? ""), MAX_VALUE_CHARS);
    }
    if (isContentEditableEl(e)) {
      if (isXEditor(e)) return capStr(editorText(e), MAX_VALUE_CHARS);
      return capStr(normWs(e.textContent ?? ""), MAX_VALUE_CHARS);
    }
    return "";
  }

  // A label like “Post” or a placeholder like “Alias” cannot identify a composer.
  // Keep the evidence in the node guard so it is recomputed in the isolated world
  // at dispatch, including the exact text, account and audience seen at review.
  const isX = ["https://x.com", "https://twitter.com", "https://www.x.com", "https://www.twitter.com"].includes(loc?.origin);
  const xEditorSelector = '[data-testid="tweetTextarea_0"]';
  function isXEditor(e) {
    return isX && isContentEditableEl(e) && getRole(e) === "textbox" &&
      Boolean(closestDeep(e, xEditorSelector));
  }

  function editorText(e) {
    // Draft.js uses one block per line. textContent alone loses the line breaks.
    const blocks = Array.from(e.querySelectorAll('[data-block="true"]'));
    const value = blocks.length
      ? blocks.map((block) => block.textContent ?? "").join("\n")
      : e.innerText ?? e.textContent ?? "";
    return value.replace(/\r\n?/g, "\n");
  }

  function xAccount() {
    const profile = doc.querySelector('[data-testid="AppTabBar_Profile_Link"]');
    const href = getAttr(profile, "href") ?? "";
    const handle = /^\/([a-zA-Z0-9_]{1,15})\/?$/.exec(href)?.[1];
    const menu = doc.querySelector('[data-testid="SideNav_AccountSwitcher_Button"]');
    const handles = (menu?.innerText ?? menu?.textContent ?? "").match(/@[A-Za-z0-9_]+/g) ?? [];
    if (handles.length > 1 || (menu && handles.length !== 1)) return null;
    if (handle && handles.length && handles[0].slice(1).toLowerCase() !== handle.toLowerCase()) {
      return null;
    }
    return handles[0] ?? (handle ? "@" + handle : null);
  }

  function xComposerGuard(e) {
    if (!isX) return null;
    const testId = getAttr(e, "data-testid");
    if (testId === "SideNav_NewTweet_Button" && tagOf(e) === "A" &&
        getRole(e) === "link" && getAttr(e, "href") === "/compose/post" &&
        !closestDeep(e, 'form,dialog,[role="dialog"]') && !hasAttr(e, "download") &&
        !hasAttr(e, "target")) {
      return ["x-compose-v1", "open"];
    }
    if (isXEditor(e) && safe(e)) {
      const text = editorText(e);
      return text.length <= 1024 ? ["x-compose-v1", "edit", text] : ["x-compose-v1", "unsupported"];
    }
    if (testId !== "tweetButton" && testId !== "tweetButtonInline") return null;
    const unsupported = ["x-compose-v1", "unsupported"];
    const path = new URL(loc.href).pathname;
    const dialog = closestDeep(e, 'dialog,[role="dialog"]');
    if (getRole(e) !== "button" ||
        (testId === "tweetButton" ? !dialog || path !== "/compose/post"
          : dialog || path !== "/home")) return unsupported;
    let root = dialog ?? e.parentElement;
    while (root && root !== doc.body && !root.querySelector(xEditorSelector)) {
      if (dialog) return unsupported;
      root = root.parentElement;
    }
    if (!root || root === doc.body || root === doc.documentElement) return unsupported;
    const editors = Array.from(root.querySelectorAll('[role="textbox"]')).filter(isXEditor);
    if (editors.length !== 1 || !isVisibleElement(editors[0]) || !safe(editors[0]) ||
        root.querySelector('article,[data-testid="tweetTextarea_1"],[data-testid="attachments"],' +
          '[data-testid="tweetPhoto"],[data-testid="videoPlayer"],[data-testid="pollOption_0"],' +
          '[data-testid="quoteTweet"],[data-testid="replyingTo"],[data-testid="scheduledTweetIndicator"]')) {
      return unsupported;
    }
    const text = editorText(editors[0]);
    const account = xAccount();
    const audienceButton = root.querySelector('[data-testid="tweetAudience"]');
    const audience = audienceButton ? normWs(audienceButton.innerText ?? audienceButton.textContent) : null;
    if (!account || !text.trim() || text.length > 1024 ||
        (audienceButton && (!audience || audience.length > 80))) return unsupported;
    return ["x-compose-v1", "submit", account, audience, text, getOrAssignNodeId(editors[0], true)];
  }

  function xReceiptLinks(review) {
    const urls = new Set();
    const handle = review[2].slice(1).toLowerCase();
    function collect(root, timeline = false) {
      for (const link of root.querySelectorAll("a[href]")) {
        // A URL mentioned in the body can point to an older post.
        if (timeline && !link.querySelector("time")) continue;
        const href = getAttr(link, "href");
        const match = /^\/([a-zA-Z0-9_]{1,15})\/status\/(\d{1,20})$/.exec(href);
        if (match && match[1].toLowerCase() === handle && isVisibleElement(link)) {
          urls.add(loc.origin + href);
        }
      }
    }
    for (const toast of doc.querySelectorAll('[data-testid="toast"]')) collect(toast);
    for (const article of doc.querySelectorAll('article[data-testid="tweet"]')) {
      const text = article.querySelector('[data-testid="tweetText"]');
      if (text && editorText(text) === review[4]) collect(article, true);
    }
    return urls;
  }

  // Digests all connected safe form values (including inside open Shadow DOMs) into
  // a fixed 64-byte SHA-256 hex string so pages with thousands of inputs never bloat frames.
  function safeFormValuesDigest() {
    const allEls = collectElements(doc, MAX_SHADOW_DEPTH);
    const parts = [];
    for (const el of allEls) {
      if (!el || !el.isConnected) continue;
      const tag = tagOf(el);
      if (tag !== "INPUT" && tag !== "TEXTAREA" && tag !== "SELECT") continue;
      if (!safe(el)) continue;
      const t = String(getAttr(el, "type") || el.type || "").toLowerCase();
      const key = String(el.name || el.id || "").slice(0, 128);
      if (tag === "INPUT" && (t === "checkbox" || t === "radio")) {
        parts.push(`${tag}|${t}|${key}|${el.checked ? "1" : "0"}`);
      } else if (tag === "SELECT") {
        parts.push(`${tag}||${key}|${Number(el.selectedIndex ?? -1)}|${String(el.value ?? "").slice(0, 500)}`);
      } else {
        parts.push(`${tag}|${t}|${key}|${String(el.value ?? "").slice(0, 500)}`);
      }
    }
    return sha256Hex(parts.join("\u001e"));
  }

  function computePageKey() {
    const vp = viewportDims();
    return [
      Number(perf.timeOrigin ?? 0),
      capStr(String(loc?.href ?? ""), MAX_URL_CHARS),
      vp.scroll_x,
      vp.scroll_y,
      vp.w,
      vp.h,
      safeFormValuesDigest(),
    ];
  }

  function computeGuard(e, nodeId, roleOverride, nameOverride) {
    const role = roleOverride ?? getRole(e) ?? "";
    const name = capStr(nameOverride ?? accessibleName(e, role), MAX_LABEL_CHARS);
    const tag = tagOf(e);
    const rawValue = safe(e)
      ? tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT"
        ? String(e.value ?? "")
        : isContentEditableEl(e)
          ? normWs(e.textContent ?? "")
          : ""
      : "";
    const value = compactDigestField(rawValue, 128, 4096);
    const checked = typeof e.checked === "boolean" ? e.checked : null;
    const selectedIndex = tag === "SELECT" ? Number(e.selectedIndex ?? -1) : null;
    const readOnly = Boolean(e.readOnly) || getAttr(e, "aria-readonly") === "true";
    const disabled = isDisabled(e);
    const ariaDisabled = getAttr(e, "aria-disabled");
    const ariaExpanded = getAttr(e, "aria-expanded");
    const ariaChecked = getAttr(e, "aria-checked");
    const ariaSelected = getAttr(e, "aria-selected");
    const rawHref = getAttr(e, "href");
    const href =
      rawHref === null
        ? null
        : compactDigestField(rawHref, MAX_HREF_GUARD_CHARS, 4096);
    const container = closestDeep(
      e,
      'form,dialog,[role="dialog"],article,li,tr,[role="row"]',
    );
    const rawContainerText = container
      ? String(container.innerText ?? container.textContent ?? "")
      : "";
    const guard = [
      nodeId,
      role,
      name,
      value,
      checked,
      selectedIndex,
      readOnly,
      disabled,
      ariaDisabled,
      ariaExpanded,
      ariaChecked,
      ariaSelected,
      href,
      compactDigestField(rawContainerText, GUARD_INLINE_TEXT_MAX, GUARD_CONTAINER_TEXT_LIMIT),
    ];
    const composer = xComposerGuard(e);
    if (composer) guard.push(composer);
    return guard;
  }

  function collectVisibleText(maxTextChars, vpOverride = null) {
    const cap = Math.max(0, Number(maxTextChars ?? DEFAULT_MAX_TEXT_CHARS));
    if (cap === 0 || !doc.body) return "";
    const vp = vpOverride ?? viewportDims();
    const chunks = [];
    let totalLen = 0;
    const seen = new Set();

    function rectIntersectsViewport(r) {
      if (!r) return false;
      const left = Number(r.left ?? r.x ?? 0);
      const top = Number(r.top ?? r.y ?? 0);
      const width = Number(r.width ?? 0);
      const height = Number(r.height ?? 0);
      const right = Number(r.right ?? left + width);
      const bottom = Number(r.bottom ?? top + height);
      if (width <= 0 || height <= 0) return false;
      return bottom > 0 && top < vp.h && right > 0 && left < vp.w;
    }

    function parentChainVisible(parent) {
      if (!parent || parent.nodeType !== 1) return false;
      let cur = parent;
      let hops = 0;
      while (cur && cur.nodeType === 1 && hops < 128) {
        if (SKIP_TEXT_TAGS.has(tagOf(cur))) return false;
        if (isOrcaOverlayHost(cur)) return false;
        if (!safe(cur)) return false;
        if (getAttr(cur, "aria-hidden") === "true") return false;
        if (hasAttr(cur, "hidden") || hasAttr(cur, "inert")) return false;
        cur = parentElementDeep(cur);
        hops += 1;
      }
      return checkVisibilityCompat(parent);
    }

    function pushText(t) {
      if (!t || totalLen >= cap) return;
      const sep = chunks.length > 0 ? " " : "";
      const remaining = cap - totalLen - sep.length;
      if (remaining <= 0) {
        totalLen = cap;
        return;
      }
      const piece = t.length > remaining ? t.slice(0, remaining) : t;
      chunks.push(sep + piece);
      totalLen += sep.length + piece.length;
    }

    function visit(node, shadowDepth) {
      if (!node || totalLen >= cap || seen.has(node)) return;
      if (node.nodeType === 3) {
        seen.add(node);
        const text = normWs(node.nodeValue ?? node.textContent ?? "");
        if (!text) return;
        const parent = node.parentElement ?? node.parentNode;
        const parentEl =
          parent && parent.nodeType === 1
            ? parent
            : parent?.host && parent.host.nodeType === 1
              ? parent.host
              : null;
        if (!parentEl || !parentChainVisible(parentEl)) return;

        let rect = null;
        if (typeof doc.createRange === "function") {
          try {
            const range = doc.createRange();
            range.selectNodeContents(node);
            rect = range.getBoundingClientRect();
          } catch {
            rect = parentEl.getBoundingClientRect?.() ?? null;
          }
        } else {
          rect = parentEl.getBoundingClientRect?.() ?? null;
        }
        if (!rectIntersectsViewport(rect)) return;
        pushText(text);
        return;
      }
      if (node.nodeType === 1) {
        if (SKIP_TEXT_TAGS.has(tagOf(node)) || isOrcaOverlayHost(node)) return;
        if (!safe(node)) return;
        if (getAttr(node, "aria-hidden") === "true") return;
        if (hasAttr(node, "hidden") || hasAttr(node, "inert")) return;
        if (!checkVisibilityCompat(node)) return;
        seen.add(node);
        if (tagOf(node) === "SLOT" && typeof node.assignedNodes === "function") {
          for (const assigned of node.assignedNodes({ flatten: true })) {
            visit(assigned, shadowDepth);
          }
          return;
        }
        if (node.shadowRoot && shadowDepth < MAX_SHADOW_DEPTH) {
          visit(node.shadowRoot, shadowDepth + 1);
        }
        for (const child of node.childNodes || []) {
          visit(child, shadowDepth);
        }
        return;
      }
      seen.add(node);
      for (const child of node.childNodes || []) {
        visit(child, shadowDepth);
      }
    }

    visit(doc.body, 0);
    return chunks.join("");
  }

  function getOrAssignNodeId(e, allocate) {
    let id = state.ids.get(e);
    if (!id) {
      if (!allocate) return null;
      id = state.next++;
      state.ids.set(e, id);
    }
    if (allocate) {
      state.nodes.set(id, e);
    }
    return id;
  }

  function isDialogContainer(el) {
    if (!el || el.nodeType !== 1) return false;
    const role = normWs(getAttr(el, "role")).toLowerCase();
    if (role === "dialog" || role === "alertdialog") return true;
    if (getAttr(el, "aria-modal") === "true") return true;
    if (tagOf(el) === "DIALOG" && (el.open === true || hasAttr(el, "open"))) {
      return true;
    }
    return false;
  }

  function findEnclosingVisibleDialog(e) {
    let cur = e;
    let hops = 0;
    while (cur && cur.nodeType === 1 && hops < 64) {
      if (isDialogContainer(cur) && isVisibleElement(cur)) {
        return cur;
      }
      cur = parentElementDeep(cur);
      hops += 1;
    }
    return null;
  }

  function computeDialogLabel(dialogEl) {
    if (!dialogEl || dialogEl.nodeType !== 1) return "";
    const labelledBy = normWs(getAttr(dialogEl, "aria-labelledby"));
    if (labelledBy) {
      const pieces = [];
      for (const id of labelledBy.split(" ")) {
        const target = getElementByIdInScope(dialogEl, id);
        if (target && safe(target)) {
          const piece = refNodeText(target, new Set());
          if (piece) pieces.push(piece);
        }
      }
      const joined = normWs(pieces.join(" "));
      if (joined) return capStr(joined, MAX_CONTEXT_CHARS);
    }
    const ariaLabel = normWs(getAttr(dialogEl, "aria-label"));
    if (ariaLabel) return capStr(ariaLabel, MAX_CONTEXT_CHARS);
    const heading = findHeadingInside(dialogEl, { remaining: 64 });
    if (heading) return capStr(heading, MAX_CONTEXT_CHARS);
    const title = normWs(getAttr(dialogEl, "title") || getAttr(dialogEl, "data-tooltip"));
    if (title) return capStr(title, MAX_CONTEXT_CHARS);
    return "";
  }

  function getDeepActiveElement() {
    let active = doc.activeElement ?? null;
    let depth = 0;
    while (
      active &&
      active.shadowRoot &&
      active.shadowRoot.activeElement &&
      active.shadowRoot.activeElement !== active &&
      depth < MAX_SHADOW_DEPTH
    ) {
      active = active.shadowRoot.activeElement;
      depth += 1;
    }
    if (
      !active ||
      active.nodeType !== 1 ||
      active === doc.body ||
      active === doc.documentElement
    ) {
      return null;
    }
    return active;
  }

  function collectSnapshot({
    maxElements = MAX_ACTIONS_HARD_CAP,
    maxTextChars = DEFAULT_MAX_TEXT_CHARS,
    mutateState = true,
  } = {}) {
    const actionCap = Math.min(
      MAX_ACTIONS_HARD_CAP,
      Math.max(1, Number(maxElements) || MAX_ACTIONS_HARD_CAP),
    );
    const textCap = Math.max(0, Number(maxTextChars ?? DEFAULT_MAX_TEXT_CHARS));

    if (mutateState) {
      for (const [id, node] of state.nodes.entries()) {
        if (!node || !node.isConnected) {
          state.nodes.delete(id);
        }
      }
      state.epoch += 1;
      state.origin = String(loc?.origin ?? "");
      state.time_origin = Number(perf.timeOrigin ?? 0);
      state.lastSnapshotOptions = {
        maxElements: actionCap,
        maxTextChars: textCap,
      };
    }

    const scrollTarget = findScrollTarget();
    const vp = viewportDims(scrollTarget);
    const candidates = collectElements(doc, MAX_SHADOW_DEPTH);

    const activeEl = getDeepActiveElement();
    let activeDialogOrForm = null;
    if (activeEl && isVisibleElement(activeEl)) {
      const activeDialog = findEnclosingVisibleDialog(activeEl);
      if (activeDialog) {
        activeDialogOrForm = activeDialog;
      } else {
        const activeRole = getRole(activeEl);
        if (isEditable(activeEl, activeRole)) {
          const enclosingForm = closestDeep(activeEl, 'form,[role="region"]');
          if (
            enclosingForm &&
            enclosingForm !== doc.body &&
            enclosingForm !== doc.documentElement &&
            isVisibleElement(enclosingForm)
          ) {
            activeDialogOrForm = enclosingForm;
          }
        }
      }
    }

    const seenElements = new Set();
    const eligibleEntries = [];
    const maxPrioritySelectOptions = Math.min(16, Math.max(4, Math.floor(actionCap / 4)));
    const maxTier1Actions = Math.max(4, Math.floor(actionCap / 2));
    let tier1ActionCount = 0;
    let hasVisibleDialog = false;
    let totalEstimatedActions = 0;

    for (const e of candidates) {
      if (!e || seenElements.has(e)) continue;
      seenElements.add(e);

      if (!safe(e)) continue;
      // Descendants of a rich-text editor inherit isContentEditable. They are
      // text runs, not independent fields, even when they have accessible names.
      if (isContentEditableEl(e) && isContentEditableEl(e.parentElement)) continue;
      const role = getRole(e);
      if (!role || !INTERACTIVE_ROLES.has(role)) continue;
      if (!isVisibleElement(e)) continue;
      if (isDisabled(e)) continue;

      const metrics = getRectMetrics(e);
      if (!isCenterInViewport(metrics, vp)) continue;

      // Skip gridcell if it contains an interactive button (light or shadow DOM)
      if (
        role === "gridcell" &&
        collectElements(e, 2).some(
          (desc) =>
            desc !== e &&
            (tagOf(desc) === "BUTTON" ||
              normWs(getAttr(desc, "role")).toLowerCase() === "button"),
        )
      ) {
        continue;
      }

      const tag = tagOf(e);
      const editable = isEditable(e, role);
      const enclosingDialog = findEnclosingVisibleDialog(e);
      if (enclosingDialog) {
        hasVisibleDialog = true;
      }

      let estActions = 1;
      let selectEligibleOptions = null;
      if (tag === "SELECT") {
        const options = Array.from(e.options || []);
        selectEligibleOptions = [];
        for (const opt of options) {
          if (!opt || opt.disabled || opt.selected) continue;
          if (
            typeof opt.closest === "function" &&
            opt.closest("optgroup[disabled]")
          ) {
            continue;
          }
          const rawOptVal = String(opt.value ?? "");
          if (rawOptVal.length > MAX_OPTION_VALUE_CHARS) continue;
          selectEligibleOptions.push({ opt, rawOptVal });
        }
        estActions = selectEligibleOptions.length;
      } else if (editable) {
        estActions = 2;
      }

      const isFocused = Boolean(activeEl && e === activeEl);
      const inTableOrGrid =
        role === "gridcell" ||
        tag === "TD" ||
        tag === "TH" ||
        closestDeep(e, '[role="grid"],[role="row"],[role="gridcell"],table,tr,td,th') !== null;
      const isActiveFocusOrContainer = Boolean(
        isFocused ||
          (activeEl &&
            activeDialogOrForm !== null &&
            containsDeep(activeDialogOrForm, e) &&
            (enclosingDialog !== null || (!inTableOrGrid && tag !== "SELECT"))),
      );

      if (tag === "SELECT") {
        const isPrioritySelect = enclosingDialog !== null || isFocused;
        const baseTier = isPrioritySelect ? 0 : inTableOrGrid ? 4 : 3;
        if (
          isPrioritySelect &&
          selectEligibleOptions.length > maxPrioritySelectOptions
        ) {
          const headOpts = selectEligibleOptions.slice(0, maxPrioritySelectOptions);
          const tailOpts = selectEligibleOptions.slice(maxPrioritySelectOptions);
          totalEstimatedActions += selectEligibleOptions.length;
          eligibleEntries.push({
            e,
            role,
            tag,
            editable,
            metrics,
            enclosingDialog,
            isFocused,
            tier: 0,
            domIndex: eligibleEntries.length,
            estActions: headOpts.length,
            selectEligibleOptions: headOpts,
          });
          eligibleEntries.push({
            e,
            role,
            tag,
            editable,
            metrics,
            enclosingDialog,
            isFocused,
            tier: 3,
            domIndex: eligibleEntries.length,
            estActions: tailOpts.length,
            selectEligibleOptions: tailOpts,
          });
        } else {
          totalEstimatedActions += estActions;
          eligibleEntries.push({
            e,
            role,
            tag,
            editable,
            metrics,
            enclosingDialog,
            isFocused,
            tier: baseTier,
            domIndex: eligibleEntries.length,
            estActions,
            selectEligibleOptions,
          });
        }
        continue;
      }

      let tier;
      if (enclosingDialog !== null || isActiveFocusOrContainer) {
        // Tier 0: Foreground dialog/modal elements & focused element/non-table form container (NEVER evicted)
        tier = 0;
      } else if (inTableOrGrid) {
        // Tier 4: Repetitive table/grid/row/cell controls (including editable cells) truncated first
        tier = 4;
      } else if (editable) {
        // Tier 1: Non-table editable inputs, soft-capped so large forms cannot starve Tier 2 toolbars
        if (tier1ActionCount + estActions <= maxTier1Actions) {
          tier = 1;
          tier1ActionCount += estActions;
        } else {
          tier = 3;
        }
      } else {
        // Tier 2: Normal links, buttons, tabs, menuitems, toolbar/header controls outside tables
        tier = 2;
      }

      totalEstimatedActions += estActions;
      eligibleEntries.push({
        e,
        role,
        tag,
        editable,
        metrics,
        enclosingDialog,
        isFocused,
        tier,
        domIndex: eligibleEntries.length,
        estActions,
        selectEligibleOptions,
      });
    }

    // Prioritize by (tier, domIndex) whenever a visible foreground dialog is open or total
    // interactive actions exceed `actionCap`, while preserving exact DOM order on small pages
    // without foreground modals.
    if (hasVisibleDialog || totalEstimatedActions > actionCap) {
      eligibleEntries.sort((a, b) => a.tier - b.tier || a.domIndex - b.domIndex);
    }

    const dialogLabelCache = new Map();
    const dialogDescCache = new Map();
    const dialogHeadingCache = new Map();
    const actions = [];
    const guards = Object.create(null);
    const badgeCandidates = [];
    let interactiveCount = 0;
    let omittedActions = 0;
    let actionCounter = 0;

    function resolveDialogLabel(dialogEl) {
      if (!dialogEl) return "";
      if (!dialogLabelCache.has(dialogEl)) {
        dialogLabelCache.set(dialogEl, computeDialogLabel(dialogEl));
      }
      return dialogLabelCache.get(dialogEl) || "";
    }

    function resolveDialogDescribedBy(dialogEl) {
      if (!dialogEl) return null;
      if (!dialogDescCache.has(dialogEl)) {
        let descText = null;
        const describedBy = normWs(getAttr(dialogEl, "aria-describedby"));
        if (describedBy) {
          const pieces = [];
          for (const id of describedBy.split(" ")) {
            const target = getElementByIdInScope(dialogEl, id);
            if (target && safe(target)) {
              const piece = refNodeText(target, new Set());
              if (piece) pieces.push(piece);
            }
          }
          const desc = normWs(pieces.join(" "));
          if (desc) descText = capStr(desc, MAX_CONTEXT_CHARS);
        }
        dialogDescCache.set(dialogEl, descText);
      }
      return dialogDescCache.get(dialogEl);
    }

    function resolveDialogHeading(dialogEl) {
      if (!dialogEl) return null;
      if (!dialogHeadingCache.has(dialogEl)) {
        const heading = findHeadingInside(dialogEl, { remaining: 64 });
        dialogHeadingCache.set(
          dialogEl,
          heading ? capStr(heading, MAX_CONTEXT_CHARS) : null,
        );
      }
      return dialogHeadingCache.get(dialogEl);
    }

    function resolveDialogContext(dialogEl, el, name) {
      if (!dialogEl) return null;
      const dlgLabel = resolveDialogLabel(dialogEl);
      const dlgLabelLower = dlgLabel.toLowerCase();
      const nameLower = normWs(name).toLowerCase();
      const isRedundantWithLabel = (text) => {
        if (!text) return true;
        const lower = text.toLowerCase();
        if (nameLower && lower === nameLower) return true;
        return Boolean(
          dlgLabelLower &&
            (lower === dlgLabelLower || dlgLabelLower.includes(lower)),
        );
      };

      let nearby = computeNearbyContext(el, name, dialogEl);
      if (isRedundantWithLabel(nearby)) {
        nearby = null;
      }

      const dlgDesc = resolveDialogDescribedBy(dialogEl);
      if (dlgDesc && !isRedundantWithLabel(dlgDesc)) {
        if (!nearby) {
          nearby = dlgDesc;
        } else if (!nearby.toLowerCase().includes(dlgDesc.toLowerCase())) {
          nearby = `${nearby}; ${dlgDesc}`;
        }
      }

      if (!nearby) {
        const dlgHeading = resolveDialogHeading(dialogEl);
        if (dlgHeading && !isRedundantWithLabel(dlgHeading)) {
          nearby = dlgHeading;
        }
      }

      if (dlgLabel && nearby) {
        const full = `in dialog: ${dlgLabel}; ${nearby}`;
        if (full.length <= MAX_DIALOG_CONTEXT_CHARS) {
          return full;
        }
        const maxDlgLen = Math.max(
          20,
          Math.min(dlgLabel.length, MAX_DIALOG_CONTEXT_CHARS - nearby.length - 13),
        );
        const shortDlg = capStr(dlgLabel, maxDlgLen);
        return capStr(`in dialog: ${shortDlg}; ${nearby}`, MAX_DIALOG_CONTEXT_CHARS);
      }
      if (dlgLabel) {
        return capStr(`in dialog: ${dlgLabel}`, MAX_DIALOG_CONTEXT_CHARS);
      }
      if (nearby) {
        return capStr(`in dialog: ${nearby}`, MAX_DIALOG_CONTEXT_CHARS);
      }
      return "in dialog";
    }

    function tryPushInteractive(action, e, role, name, badgeKind) {
      if (interactiveCount >= actionCap) {
        omittedActions += 1;
        return false;
      }
      interactiveCount += 1;
      actions.push(action);
      if (action.node_id != null && !(String(action.node_id) in guards)) {
        guards[String(action.node_id)] = computeGuard(e, action.node_id, role, name);
      }
      if (badgeKind && !badgeCandidates.some((b) => b.node_id === action.node_id)) {
        badgeCandidates.push({
          node_id: action.node_id,
          kind: badgeKind,
          role,
          label: name,
          rect: action.rect,
        });
      }
      return true;
    }

    for (const entry of eligibleEntries) {
      if (interactiveCount >= actionCap) {
        omittedActions += entry.estActions;
        continue;
      }

      const {
        e,
        role,
        tag,
        editable,
        metrics,
        enclosingDialog,
        isFocused,
        selectEligibleOptions,
      } = entry;

      const nodeId = getOrAssignNodeId(e, mutateState);
      const name = accessibleName(e, role);
      const inDialog = enclosingDialog !== null;
      let context = null;
      if (inDialog) {
        context = resolveDialogContext(enclosingDialog, e, name);
      } else if (needsNearbyContext(name)) {
        context = computeNearbyContext(e, name);
      }
      const expanded = parseTriStateBool(getAttr(e, "aria-expanded"));
      const dialogMeta = inDialog ? { in_dialog: true } : {};
      const focusMeta = isFocused ? { focused: true } : {};

      if (tag === "SELECT") {
        const options = Array.from(e.options || []);
        const selectedOpt = options.find((o) => o && o.selected);
        const currentValue = capStr(
          selectedOpt
            ? normWs(selectedOpt.label || selectedOpt.text || selectedOpt.value)
            : String(e.value ?? ""),
          MAX_VALUE_CHARS,
        );

        for (const { opt, rawOptVal } of selectEligibleOptions || []) {
          const optLabel = capStr(
            normWs(opt.label || opt.text || rawOptVal),
            MAX_LABEL_CHARS,
          );
          actionCounter += 1;
          tryPushInteractive(
            {
              id: `e${actionCounter}`,
              kind: "select",
              node_id: nodeId,
              role,
              label: capStr(name ? `${name}: ${optLabel}` : optLabel, MAX_LABEL_CHARS),
              context,
              ...dialogMeta,
              ...focusMeta,
              value: capStr(optLabel, MAX_VALUE_CHARS),
              current_value: currentValue,
              option_value: rawOptVal,
              checked: null,
              selected: false,
              expanded,
              delta_y: null,
              rect: metrics.rect,
            },
            e,
            role,
            name,
            "select",
          );
        }
        continue;
      }

      if (editable) {
        const currentVal = safeElementValue(e);
        actionCounter += 1;
        tryPushInteractive(
          {
            id: `e${actionCounter}`,
            kind: "type_text",
            node_id: nodeId,
            role,
            label: isXEditor(e) ? "Post text" : name,
            context,
            ...dialogMeta,
            ...focusMeta,
            value: currentVal,
            current_value: currentVal,
            option_value: null,
            checked: null,
            selected: null,
            expanded,
            delta_y: null,
            rect: metrics.rect,
          },
          e,
          role,
          name,
          "type_text",
        );

        actionCounter += 1;
        tryPushInteractive(
          {
            id: `e${actionCounter}`,
            kind: "click",
            node_id: nodeId,
            role,
            label: isXEditor(e) ? "Focus post editor" : capStr(`Open ${name}`, MAX_LABEL_CHARS),
            context,
            ...dialogMeta,
            ...focusMeta,
            value: currentVal,
            current_value: currentVal,
            option_value: null,
            checked: null,
            selected: null,
            expanded,
            delta_y: null,
            rect: metrics.rect,
          },
          e,
          role,
          name,
          null,
        );
        continue;
      }

      let checked = null;
      if (role === "checkbox" || role === "radio" || role === "switch") {
        if (typeof e.checked === "boolean") {
          checked = e.checked;
        } else {
          checked = parseTriStateBool(getAttr(e, "aria-checked"));
        }
      } else if (hasAttr(e, "aria-checked")) {
        checked = parseTriStateBool(getAttr(e, "aria-checked"));
      }
      const selected = parseTriStateBool(getAttr(e, "aria-selected"));
      const curVal =
        tag === "INPUT" || tag === "TEXTAREA" ? safeElementValue(e) : null;

      actionCounter += 1;
      tryPushInteractive(
        {
          id: `e${actionCounter}`,
          kind: "click",
          node_id: nodeId,
          role,
          label: name,
          context,
          ...dialogMeta,
          ...focusMeta,
          value: curVal ?? "",
          current_value: curVal,
          option_value: null,
          checked,
          selected,
          expanded,
          delta_y: null,
          rect: metrics.rect,
        },
        e,
        role,
        name,
        "click",
      );
    }

    const defaultScrollStep = Math.max(100, Math.round(vp.h * 0.78) || 560);
    if (!vp.at_bottom) {
      actions.push({
        id: "scroll_down",
        kind: "scroll_down",
        node_id: null,
        role: null,
        label: "Scroll down",
        context: null,
        value: "",
        current_value: null,
        option_value: null,
        checked: null,
        selected: null,
        expanded: null,
        delta_y: defaultScrollStep,
        rect: null,
      });
      actions.push({
        id: "scroll_bottom",
        kind: "scroll_bottom",
        node_id: null,
        role: null,
        label: "Scroll to bottom",
        context: null,
        value: "",
        current_value: null,
        option_value: null,
        checked: null,
        selected: null,
        expanded: null,
        delta_y: null,
        rect: null,
      });
    }
    if (!vp.at_top) {
      actions.push({
        id: "scroll_up",
        kind: "scroll_up",
        node_id: null,
        role: null,
        label: "Scroll up",
        context: null,
        value: "",
        current_value: null,
        option_value: null,
        checked: null,
        selected: null,
        expanded: null,
        delta_y: -defaultScrollStep,
        rect: null,
      });
      actions.push({
        id: "scroll_top",
        kind: "scroll_top",
        node_id: null,
        role: null,
        label: "Scroll to top",
        context: null,
        value: "",
        current_value: null,
        option_value: null,
        checked: null,
        selected: null,
        expanded: null,
        delta_y: null,
        rect: null,
      });
    }
    actions.push({
      id: "wait",
      kind: "wait",
      node_id: null,
      role: null,
      label: "Wait for the page to update",
      context: null,
      value: "",
      current_value: null,
      option_value: null,
      checked: null,
      selected: null,
      expanded: null,
      delta_y: null,
      rect: null,
    });

    const text = collectVisibleText(textCap, vp);
    const pageKey = computePageKey();
    const semanticsWithoutRects = actions.map((a) => {
      const copy = { ...a };
      delete copy.rect;
      return copy;
    });
    const rawTitle = String(doc.title ?? "");
    // Compact cryptographic marker (~300 bytes instead of duplicating text/actions/forms)
    const marker = [
      Number(perf.timeOrigin ?? 0),
      capStr(String(loc?.href ?? ""), MAX_URL_CHARS),
      vp.scroll_x,
      vp.scroll_y,
      vp.w,
      vp.h,
      sha256Hex(rawTitle),
      sha256Hex(text),
      sha256Hex(JSON.stringify(semanticsWithoutRects)),
      pageKey[6],
    ];

    return {
      url: capStr(String(loc?.href ?? ""), MAX_URL_CHARS),
      origin: String(loc?.origin ?? ""),
      title: capStr(rawTitle, MAX_TITLE_CHARS),
      snapshot_epoch: state.epoch,
      time_origin: Number(perf.timeOrigin ?? 0),
      viewport: vp,
      text,
      omitted_actions: omittedActions,
      actions,
      page_key: pageKey,
      guards: { ...guards },
      marker,
      _badgeCandidates: badgeCandidates,
    };
  }

  function jsonEqual(a, b) {
    return JSON.stringify(a) === JSON.stringify(b);
  }

  function deepElementFromPoint(x, y) {
    if (typeof doc.elementFromPoint !== "function") {
      return null;
    }
    let hit = doc.elementFromPoint(x, y);
    if (isOrcaOverlayHost(hit)) {
      let resolved = null;
      if (typeof doc.elementsFromPoint === "function") {
        try {
          const stack = doc.elementsFromPoint(x, y) || [];
          for (const candidate of stack) {
            if (candidate && !isOrcaOverlayHost(candidate)) {
              resolved = candidate;
              break;
            }
          }
        } catch {
          // fall through to temporary hide fallback
        }
      }
      if (!resolved) {
        const hiddenOverlays = [];
        try {
          let probe = hit;
          let guard = 0;
          while (probe && isOrcaOverlayHost(probe) && guard < 3) {
            const prevDisplay = probe.style ? probe.style.display : "";
            hiddenOverlays.push([probe, prevDisplay]);
            if (probe.style) probe.style.display = "none";
            probe = doc.elementFromPoint(x, y);
            guard += 1;
          }
          resolved = probe && !isOrcaOverlayHost(probe) ? probe : null;
        } finally {
          for (const [el, prevDisplay] of hiddenOverlays) {
            if (el.style) el.style.display = prevDisplay;
          }
        }
      }
      hit = resolved;
    }

    let depth = 0;
    while (
      hit &&
      hit.shadowRoot &&
      typeof hit.shadowRoot.elementFromPoint === "function" &&
      depth < MAX_SHADOW_DEPTH
    ) {
      const inner = hit.shadowRoot.elementFromPoint(x, y);
      if (!inner || inner === hit || isOrcaOverlayHost(inner)) break;
      hit = inner;
      depth += 1;
    }
    return hit && !isOrcaOverlayHost(hit) ? hit : null;
  }

  function containsDeep(target, hit) {
    if (!target || !hit) return false;
    if (target === hit) return true;
    if (typeof target.contains === "function" && target.contains(hit)) return true;
    let cur = hit;
    let hops = 0;
    while (cur && hops < 128) {
      if (cur === target) return true;
      cur = cur.parentNode || cur.host || null;
      hops += 1;
    }
    return false;
  }

  function checkOcclusion(e, metrics) {
    if (typeof doc.elementFromPoint !== "function") {
      return true;
    }
    const hit = deepElementFromPoint(metrics.cx, metrics.cy);
    if (!hit) return false;
    return containsDeep(e, hit);
  }

  function findValidSelectOption(e, optionValue) {
    if (tagOf(e) !== "SELECT") return null;
    if (typeof optionValue !== "string") return null;
    const options = Array.from(e.options || []);
    for (let i = 0; i < options.length; i += 1) {
      const opt = options[i];
      if (!opt) continue;
      if (String(opt.value ?? "") !== optionValue) continue;
      if (opt.disabled) return null;
      if (typeof opt.closest === "function" && opt.closest("optgroup[disabled]")) {
        return null;
      }
      return { opt, index: i };
    }
    return null;
  }

  function computeLiveMarkerWithoutEpochMutation() {
    const current = collectSnapshot({
      maxElements: state.lastSnapshotOptions?.maxElements ?? MAX_ACTIONS_HARD_CAP,
      maxTextChars: state.lastSnapshotOptions?.maxTextChars ?? DEFAULT_MAX_TEXT_CHARS,
      mutateState: false,
    });
    return current.marker;
  }

  function verifyActionRequest(req) {
    if (state.watch?.taken && state.watch.epoch === req?.snapshot_epoch) {
      return {
        ok: false, code: "user_takeover", reason: "user_takeover",
        message: "You took over the tab.", stale: false,
      };
    }
    const kind = req?.kind;
    if (
      kind !== "click" &&
      kind !== "type_text" &&
      kind !== "select" &&
      kind !== "scroll_down" &&
      kind !== "scroll_up" &&
      kind !== "scroll_top" &&
      kind !== "scroll_bottom" &&
      kind !== "wait"
    ) {
      return {
        ok: false,
        code: "invalid_request",
        reason: "invalid_kind",
        message: `Unsupported action kind: ${String(kind)}`,
        stale: false,
      };
    }

    const curOrigin = String(loc?.origin ?? "");
    if (req.origin !== curOrigin) {
      return {
        ok: false,
        code: "stale_snapshot",
        reason: "origin_changed",
        message: "Page origin changed since snapshot",
        stale: true,
      };
    }

    if (req.snapshot_epoch !== state.epoch) {
      return {
        ok: false,
        code: "stale_snapshot",
        reason: "epoch_mismatch",
        message: `Snapshot epoch ${req.snapshot_epoch} does not match current epoch ${state.epoch}`,
        stale: true,
      };
    }

    // Synthetic actions: FAIL CLOSED if marker is missing or mutated
    if (
      kind === "scroll_down" ||
      kind === "scroll_up" ||
      kind === "scroll_top" ||
      kind === "scroll_bottom" ||
      kind === "wait"
    ) {
      if (req.marker == null) {
        return {
          ok: false,
          code: "stale_snapshot",
          reason: "missing_marker",
          message: `Action "${kind}" requires a freshness marker`,
          stale: true,
        };
      }
      if (!jsonEqual(req.marker, computeLiveMarkerWithoutEpochMutation())) {
        return {
          ok: false,
          code: "stale_snapshot",
          reason: "marker_changed",
          message: "Page state changed since snapshot",
          stale: true,
        };
      }
      return { ok: true, kind, node: null, metrics: null, role: null };
    }

    // Element-targeting actions: resolve live DOM node ONLY via WeakMap/Map handle
    const nodeId = req.node_id;
    if (!Number.isInteger(nodeId) || nodeId < 1) {
      return {
        ok: false,
        code: "invalid_request",
        reason: "invalid_node_id",
        message: "Missing or invalid node_id",
        stale: false,
      };
    }

    const e = state.nodes.get(nodeId);
    if (!e || !e.isConnected) {
      return {
        ok: false,
        code: "target_not_found",
        reason: "target_not_found",
        message: `Target node ${nodeId} is no longer connected`,
        stale: true,
      };
    }

    if (!safe(e)) {
      return {
        ok: false,
        code: "permission_denied",
        reason: "unsafe_target",
        message: "Refusing to interact with sensitive input element",
        stale: false,
      };
    }

    // FAIL CLOSED: all element-targeting actions require BOTH page_key and node_guard.
    if (req.page_key == null || req.node_guard == null) {
      return {
        ok: false,
        code: "stale_snapshot",
        reason: "missing_guard",
        message: `Action "${kind}" requires both page_key and node_guard`,
        stale: true,
      };
    }
    if (!jsonEqual(req.page_key, computePageKey())) {
      return {
        ok: false,
        code: "stale_snapshot",
        reason: "page_key_changed",
        message: "Page state changed since snapshot",
        stale: true,
      };
    }
    if (!jsonEqual(req.node_guard, computeGuard(e, nodeId))) {
      return {
        ok: false,
        code: "stale_snapshot",
        reason: "node_guard_changed",
        message: `Target node ${nodeId} changed since snapshot`,
        stale: true,
      };
    }

    // `type_text` MUST also supply and match `marker`.
    // `click`/`select` verify `marker` whenever supplied (e.g. high-risk SPA approvals).
    if (kind === "type_text") {
      if (req.marker == null) {
        return {
          ok: false,
          code: "stale_snapshot",
          reason: "missing_marker",
          message: 'Action "type_text" requires a freshness marker',
          stale: true,
        };
      }
      if (!jsonEqual(req.marker, computeLiveMarkerWithoutEpochMutation())) {
        return {
          ok: false,
          code: "stale_snapshot",
          reason: "marker_changed",
          message: "Page state changed since snapshot",
          stale: true,
        };
      }
    } else if (req.marker != null) {
      if (!jsonEqual(req.marker, computeLiveMarkerWithoutEpochMutation())) {
        return {
          ok: false,
          code: "stale_snapshot",
          reason: "marker_changed",
          message: "Page content changed since snapshot",
          stale: true,
        };
      }
    }

    if (isDisabled(e)) {
      return {
        ok: false,
        code: "target_disabled",
        reason: "target_disabled",
        message: `Target node ${nodeId} is disabled`,
        stale: true,
      };
    }

    const role = getRole(e);
    if (kind === "type_text" && !isEditable(e, role)) {
      return {
        ok: false,
        code: "target_disabled",
        reason: "target_readonly",
        message: `Target node ${nodeId} is read-only or not editable`,
        stale: true,
      };
    }

    if (kind === "select") {
      if (tagOf(e) !== "SELECT") {
        return {
          ok: false,
          code: "invalid_option",
          reason: "not_a_select",
          message: `Target node ${nodeId} is not a <select> element`,
          stale: false,
        };
      }
      if (req.option_value != null && !findValidSelectOption(e, req.option_value)) {
        return {
          ok: false,
          code: "invalid_option",
          reason: "invalid_option",
          message: `Option "${String(req.option_value)}" is missing or disabled`,
          stale: false,
        };
      }
    }

    if (!isVisibleElement(e)) {
      return {
        ok: false,
        code: "target_occluded",
        reason: "target_hidden",
        message: `Target node ${nodeId} is not visible`,
        stale: true,
      };
    }

    const metrics = getRectMetrics(e);
    if (!isCenterInViewport(metrics, viewportDims())) {
      return {
        ok: false,
        code: "target_occluded",
        reason: "target_offscreen",
        message: `Target node ${nodeId} is outside the viewport`,
        stale: true,
      };
    }

    if (!checkOcclusion(e, metrics)) {
      return {
        ok: false,
        code: "target_occluded",
        reason: "target_occluded",
        message: `Target node ${nodeId} is occluded at (${Math.round(metrics.cx)}, ${Math.round(metrics.cy)})`,
        stale: true,
      };
    }

    return { ok: true, kind, node: e, nodeId, metrics, role };
  }

  function makeDomEvent(CtorName, type, init) {
    const Ctor = win[CtorName] ?? globalThis[CtorName];
    if (typeof Ctor === "function") {
      try {
        return new Ctor(type, init);
      } catch {
        // fall through
      }
    }
    const BaseEvent = win.Event ?? globalThis.Event;
    if (typeof BaseEvent === "function") {
      try {
        const ev = new BaseEvent(type, {
          bubbles: Boolean(init?.bubbles),
          cancelable: Boolean(init?.cancelable),
        });
        if (init && typeof init === "object") {
          for (const [k, v] of Object.entries(init)) {
            if (!(k in ev)) {
              try {
                ev[k] = v;
              } catch {
                // ignore read-only properties
              }
            }
          }
        }
        return ev;
      } catch {
        // fall through
      }
    }
    return { type, ...(init || {}) };
  }

  function dispatchPointerClick(e, metrics) {
    try {
      e.focus?.({ preventScroll: true });
    } catch {
      e.focus?.();
    }
    const evInit = {
      bubbles: true,
      cancelable: true,
      clientX: metrics.cx,
      clientY: metrics.cy,
      button: 0,
    };
    if (typeof e.dispatchEvent === "function") {
      e.dispatchEvent(makeDomEvent("PointerEvent", "pointerdown", evInit));
      e.dispatchEvent(makeDomEvent("MouseEvent", "mousedown", evInit));
      e.dispatchEvent(makeDomEvent("PointerEvent", "pointerup", evInit));
      e.dispatchEvent(makeDomEvent("MouseEvent", "mouseup", evInit));
    }
    if (typeof e.click === "function") {
      e.click();
    }
  }

  function applyReactSafeTypeText(e, text) {
    try {
      e.focus?.({ preventScroll: true });
    } catch {
      e.focus?.();
    }
    if (isContentEditableEl(e)) {
      // Give controlled rich-text editors a native editing transaction. Assigning
      // textContent directly can leave the rendered field detached from app state.
      if (isXEditor(e) && typeof doc.execCommand === "function") {
        if (!e.isConnected || !e.matches(":focus")) return;
        const selection = win.getSelection();
        const range = doc.createRange();
        range.selectNodeContents(e);
        selection.removeAllRanges();
        selection.addRange(range);
        doc.execCommand("insertText", false, text);
        return;
      }
      e.textContent = text;
    } else {
      const tag = tagOf(e);
      const ctor =
        tag === "TEXTAREA"
          ? win.HTMLTextAreaElement ?? globalThis.HTMLTextAreaElement
          : win.HTMLInputElement ?? globalThis.HTMLInputElement;
      const desc = ctor?.prototype
        ? Object.getOwnPropertyDescriptor(ctor.prototype, "value")
        : null;
      if (desc && typeof desc.set === "function") {
        desc.set.call(e, text);
      } else {
        e.value = text;
      }
    }
    if (typeof e.dispatchEvent === "function") {
      e.dispatchEvent(
        makeDomEvent("InputEvent", "input", {
          bubbles: true,
          cancelable: true,
          inputType: "insertText",
          data: text,
        }),
      );
      e.dispatchEvent(
        makeDomEvent("Event", "change", {
          bubbles: true,
          cancelable: false,
        }),
      );
    }
  }

  function sleepMs(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function waitTwoRafs(maxMs) {
    const raf = win.requestAnimationFrame ?? globalThis.requestAnimationFrame;
    if (typeof raf !== "function") {
      return sleepMs(Math.min(maxMs, 4));
    }
    const rafPromise = new Promise((resolve) => {
      raf(() => raf(resolve));
    });
    return Promise.race([rafPromise, sleepMs(maxMs)]);
  }

  function waitSmoothScrollSettle(target) {
    const raf = win.requestAnimationFrame ?? globalThis.requestAnimationFrame;
    const GRACE_MS = 80;
    const MAX_MS = 450;
    if (typeof raf !== "function") {
      return sleepMs(GRACE_MS);
    }
    const startPerf = perf.now();
    return new Promise((resolve) => {
      let lastY = readScrollTop(target);
      let stableFrames = 0;
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        clearTimeout(hardTimer);
        resolve();
      };
      const hardTimer = setTimeout(finish, MAX_MS);
      if (hardTimer && typeof hardTimer.unref === "function") {
        hardTimer.unref();
      }
      const tick = () => {
        if (done) return;
        const curY = readScrollTop(target);
        const elapsed = perf.now() - startPerf;
        if (elapsed >= MAX_MS) {
          finish();
          return;
        }
        if (Math.abs(curY - lastY) < 0.5) {
          if (elapsed >= GRACE_MS) {
            stableFrames += 1;
            if (stableFrames >= 2) {
              finish();
              return;
            }
          }
        } else {
          lastY = curY;
          stableFrames = 0;
        }
        raf(tick);
      };
      raf(tick);
    });
  }

  function performSmoothScroll(kind, deltaY) {
    const target = findScrollTarget();
    const vp = viewportDims(target);
    const defaultStep = Math.max(100, Math.round(vp.h * 0.78) || 560);

    if (kind === "scroll_down" || kind === "scroll_up") {
      const dy =
        typeof deltaY === "number" && Number.isFinite(deltaY) && deltaY !== 0
          ? kind === "scroll_up"
            ? -Math.abs(deltaY)
            : Math.abs(deltaY)
          : kind === "scroll_up"
            ? -defaultStep
            : defaultStep;
      if (target.isRoot) {
        if (typeof win.scrollBy === "function") {
          win.scrollBy({ top: dy, behavior: "smooth" });
        } else if (target.element) {
          target.element.scrollTop = Math.max(
            0,
            Number(target.element.scrollTop ?? 0) + dy,
          );
        }
      } else {
        const el = target.element;
        if (typeof el.scrollBy === "function") {
          el.scrollBy({ top: dy, behavior: "smooth" });
        } else {
          const maxTop = Math.max(0, Number(el.scrollHeight ?? 0) - Number(el.clientHeight ?? 0));
          el.scrollTop = Math.max(0, Math.min(maxTop, Number(el.scrollTop ?? 0) + dy));
        }
      }
      return target;
    }

    if (kind === "scroll_top") {
      if (target.isRoot) {
        if (typeof win.scrollTo === "function") {
          win.scrollTo({ top: 0, behavior: "smooth" });
        } else if (typeof win.scrollBy === "function") {
          win.scrollBy({ top: -readScrollTop(target), behavior: "smooth" });
        } else if (target.element) {
          target.element.scrollTop = 0;
        }
      } else {
        const el = target.element;
        if (typeof el.scrollTo === "function") {
          el.scrollTo({ top: 0, behavior: "smooth" });
        } else {
          el.scrollTop = 0;
        }
      }
      return target;
    }

    // scroll_bottom
    const destTop = Math.max(
      0,
      target.isRoot ? vp.scroll_height : Number(target.element?.scrollHeight ?? 0),
    );
    if (target.isRoot) {
      if (typeof win.scrollTo === "function") {
        win.scrollTo({ top: destTop, behavior: "smooth" });
      } else if (typeof win.scrollBy === "function") {
        win.scrollBy({ top: Math.max(0, destTop - readScrollTop(target)), behavior: "smooth" });
      } else if (target.element) {
        target.element.scrollTop = destTop;
      }
    } else {
      const el = target.element;
      if (typeof el.scrollTo === "function") {
        el.scrollTo({ top: destTop, behavior: "smooth" });
      } else {
        const maxTop = Math.max(0, Number(el.scrollHeight ?? 0) - Number(el.clientHeight ?? 0));
        el.scrollTop = maxTop;
      }
    }
    return target;
  }

  async function settleAfterAction(kind, role, scrollTarget = null) {
    if (kind === "wait") {
      await sleepMs(50);
      return;
    }
    if (
      kind === "scroll_down" ||
      kind === "scroll_up" ||
      kind === "scroll_top" ||
      kind === "scroll_bottom"
    ) {
      await waitSmoothScrollSettle(scrollTarget ?? findScrollTarget());
      return;
    }
    if (kind === "type_text" && role === "combobox") {
      await waitTwoRafs(50);
      const deadline = perf.now() + 150;
      while (perf.now() < deadline) {
        const opts = collectElements(doc, MAX_SHADOW_DEPTH).filter(
          (el) => normWs(getAttr(el, "role")).toLowerCase() === "option",
        );
        for (const opt of opts) {
          if (isVisibleElement(opt)) return;
        }
        await sleepMs(20);
      }
      return;
    }
    await waitTwoRafs(50);
  }

  function removeIndicatorInternal() {
    const cur = state.indicator;
    const cancelTimeout = win.clearTimeout ?? globalThis.clearTimeout;
    if (cur) {
      if (cur.watchdogTimer != null) {
        cancelTimeout(cur.watchdogTimer);
      }
      if (typeof cur.cleanup === "function") {
        try {
          cur.cleanup();
        } catch {
          // ignore cleanup errors
        }
      }
      if (cur.host) {
        if (typeof cur.host.remove === "function") {
          cur.host.remove();
        } else if (cur.host.parentNode?.removeChild) {
          cur.host.parentNode.removeChild(cur.host);
        }
      }
    }
    state.indicator = null;
    const existing = doc.getElementById?.(INDICATOR_ROOT_ID);
    if (existing) {
      if (typeof existing.remove === "function") {
        existing.remove();
      } else if (existing.parentNode?.removeChild) {
        existing.parentNode.removeChild(existing);
      }
    }
    return { active: false };
  }

  function setIndicatorInternal(req = {}) {
    if (!req?.active) {
      state.watch?.stop();
      if (state.watch) state.watch.taken = true;
      return removeIndicatorInternal();
    }

    const rawLabel = normWs(req?.label ?? "");
    const labelPart = capStr(rawLabel || "Active", 120);
    const step =
      Number.isInteger(req?.step) && req.step > 0 ? req.step : null;
    const maxSteps =
      Number.isInteger(req?.max_steps) && req.max_steps > 0 ? req.max_steps : null;
    const stepSuffix =
      step !== null && maxSteps !== null ? ` (${step}/${maxSteps})` : "";
    const statusText = `Orca · ${labelPart}${stepSuffix}`;

    let ind = state.indicator;
    if (!ind || !ind.host || !ind.host.isConnected) {
      removeIndicatorInternal();

      const host = doc.createElement("div");
      host.id = INDICATOR_ROOT_ID;
      host.setAttribute?.("aria-hidden", "true");
      if (host.style) {
        host.style.position = "fixed";
        host.style.inset = "0";
        host.style.width = "100vw";
        host.style.height = "100vh";
        if (typeof host.style.setProperty === "function") {
          host.style.setProperty("pointer-events", "none", "important");
        } else {
          host.style.pointerEvents = "none";
        }
        host.style.zIndex = "2147483646";
        host.style.margin = "0";
        host.style.padding = "0";
        host.style.border = "0";
      }

      // SECURITY INVARIANT: Closed Shadow DOM + textContent-only (zero innerHTML)
      const shadowRoot =
        typeof host.attachShadow === "function"
          ? host.attachShadow({ mode: "closed" })
          : host;

      const styleEl = doc.createElement("style");
      styleEl.textContent = INDICATOR_CSS;
      shadowRoot.appendChild(styleEl);

      const glowEl = doc.createElement("div");
      glowEl.className = "orca-indicator-glow";
      shadowRoot.appendChild(glowEl);

      const highlightEl = doc.createElement("div");
      highlightEl.className = "orca-indicator-highlight";
      shadowRoot.appendChild(highlightEl);

      const pillEl = doc.createElement("div");
      pillEl.className = "orca-indicator-pill";
      const dotEl = doc.createElement("span");
      dotEl.className = "orca-indicator-dot";
      const textEl = doc.createElement("span");
      textEl.className = "orca-indicator-text";
      pillEl.appendChild(dotEl);
      pillEl.appendChild(textEl);
      shadowRoot.appendChild(pillEl);

      const container = doc.documentElement ?? doc.body;
      if (container && typeof container.appendChild === "function") {
        container.appendChild(host);
      }

      const onAutoTearDown = () => {
        removeIndicatorInternal();
      };
      const cleanupFns = [];
      if (typeof win.addEventListener === "function") {
        win.addEventListener("pagehide", onAutoTearDown, { once: true });
        win.addEventListener("beforeunload", onAutoTearDown, { once: true });
        cleanupFns.push(() => {
          win.removeEventListener?.("pagehide", onAutoTearDown);
          win.removeEventListener?.("beforeunload", onAutoTearDown);
        });
      }

      ind = {
        host,
        shadowRoot,
        highlightEl,
        textEl,
        watchdogTimer: null,
        cleanup: () => {
          for (const fn of cleanupFns) fn();
        },
      };
      state.indicator = ind;
    }

    // SECURITY INVARIANT: textContent ONLY (never innerHTML)
    ind.textEl.textContent = statusText;

    // Optional target highlight ring over connected, safe, visible handle
    const highlightNodeId = req?.highlight_node_id;
    let highlighted = false;
    if (Number.isInteger(highlightNodeId) && highlightNodeId >= 1) {
      const targetEl = state.nodes.get(highlightNodeId);
      if (targetEl && targetEl.isConnected && safe(targetEl) && isVisibleElement(targetEl)) {
        const m = getRectMetrics(targetEl);
        if (m && ind.highlightEl.style) {
          ind.highlightEl.style.display = "block";
          ind.highlightEl.style.left = `${Math.round(m.x)}px`;
          ind.highlightEl.style.top = `${Math.round(m.y)}px`;
          ind.highlightEl.style.width = `${Math.round(m.w)}px`;
          ind.highlightEl.style.height = `${Math.round(m.h)}px`;
          ind.highlightEl.setAttribute?.("data-highlight-node-id", String(highlightNodeId));
          highlighted = true;
        }
      }
    }
    if (!highlighted && ind.highlightEl.style) {
      ind.highlightEl.style.display = "none";
      ind.highlightEl.removeAttribute?.("data-highlight-node-id");
    }

    // Safety watchdog: reset 15s timeout on every active call
    const scheduleTimeout = win.setTimeout ?? globalThis.setTimeout;
    const cancelTimeout = win.clearTimeout ?? globalThis.clearTimeout;
    if (ind.watchdogTimer != null) {
      cancelTimeout(ind.watchdogTimer);
    }
    const timer = scheduleTimeout(() => {
      removeIndicatorInternal();
    }, INDICATOR_WATCHDOG_MS);
    if (timer && typeof timer.unref === "function") {
      timer.unref();
    }
    ind.watchdogTimer = timer;

    return { active: true };
  }

  function sliceSurrogateSafe(str, maxLen) {
    if (maxLen <= 0 || str.length === 0) return "";
    if (str.length <= maxLen) return str;
    let end = maxLen;
    const code = str.charCodeAt(end - 1);
    if (code >= 0xd800 && code <= 0xdbff) {
      end -= 1;
    }
    return str.slice(0, end);
  }

  function sliceUtf8BytesLocal(str, maxBytes) {
    if (maxBytes <= 0 || str.length === 0) return "";
    if (utf8Encoder.encode(str).byteLength <= maxBytes) return str;
    let lo = 0;
    let hi = str.length;
    while (lo < hi) {
      let mid = (lo + hi + 1) >> 1;
      const code = str.charCodeAt(mid - 1);
      if (code >= 0xd800 && code <= 0xdbff && mid < str.length) {
        mid -= 1;
      }
      if (mid <= lo) break;
      if (utf8Encoder.encode(str.slice(0, mid)).byteLength <= maxBytes) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    }
    return str.slice(0, lo);
  }

  function extractReadableTextInternal(req = {}) {
    const rawMax = req?.max_chars;
    const maxChars =
      rawMax == null
        ? DEFAULT_EXTRACT_MAX_CHARS
        : Math.max(0, Math.min(450000, Math.trunc(Number(rawMax) || 0)));
    const charBudget = maxChars + 4096;
    const MAX_CANDIDATES_PER_TIER = 8;

    function extractFromRoot(rootEl) {
      if (!rootEl) return { text: "", hitBudget: false };
      const parts = [];
      const seen = new Set();
      let collectedChars = 0;
      let hitBudget = false;

      function appendChunk(chunk) {
        if (!chunk || hitBudget) return;
        const remaining = charBudget - collectedChars;
        if (remaining <= 0) {
          hitBudget = true;
          return;
        }
        if (chunk.length > remaining) {
          parts.push(sliceSurrogateSafe(chunk, remaining));
          collectedChars = charBudget;
          hitBudget = true;
          return;
        }
        parts.push(chunk);
        collectedChars += chunk.length;
        if (collectedChars >= charBudget) {
          hitBudget = true;
        }
      }

      function endsWithNewlines(n) {
        let count = 0;
        for (let i = parts.length - 1; i >= 0 && count < n; i -= 1) {
          const s = parts[i];
          for (let j = s.length - 1; j >= 0 && count < n; j -= 1) {
            if (s[j] === "\n") count += 1;
            else return false;
          }
        }
        return count >= n;
      }

      function pushNewline() {
        if (parts.length === 0 || hitBudget) return;
        if (!endsWithNewlines(1)) {
          appendChunk("\n");
        }
      }

      function pushTextSegment(raw, inPre) {
        if (!raw || hitBudget) return;
        if (inPre) {
          const normalized = String(raw).replace(/\r\n?/g, "\n");
          if (normalized.length > 0) appendChunk(normalized);
          return;
        }
        const collapsed = String(raw).replace(/\s+/g, " ");
        if (!collapsed.trim()) {
          if (parts.length > 0 && !endsWithNewlines(1)) {
            const last = parts[parts.length - 1];
            if (last && !last.endsWith(" ") && !last.endsWith("\n")) {
              appendChunk(" ");
            }
          }
          return;
        }
        const atLineStart = parts.length === 0 || endsWithNewlines(1);
        const last = parts.length > 0 ? parts[parts.length - 1] : "";
        let piece = collapsed;
        if (atLineStart || last.endsWith(" ")) {
          piece = piece.replace(/^ +/, "");
        }
        if (piece) appendChunk(piece);
      }

      function walk(node, shadowDepth, inPre) {
        if (!node || hitBudget || seen.has(node)) return;
        if (node.nodeType === 3) {
          seen.add(node);
          pushTextSegment(node.nodeValue ?? node.textContent ?? "", inPre);
          return;
        }
        if (node.nodeType === 1) {
          if (isOrcaOverlayHost(node)) return;
          if (!safe(node)) return;
          const tag = tagOf(node);
          if (EXTRACT_SKIP_TAGS.has(tag)) return;
          if (tag === "INPUT") return;
          if (getAttr(node, "aria-hidden") === "true") return;
          if (hasAttr(node, "hidden") || hasAttr(node, "inert")) return;
          if (!checkVisibilityCompat(node)) return;
          seen.add(node);

          if (tag === "BR") {
            appendChunk("\n");
            return;
          }

          const isBlock = BLOCK_BOUNDARY_TAGS.has(tag);
          const nextInPre = inPre || tag === "PRE";
          if (isBlock) pushNewline();

          if (tag === "SLOT" && typeof node.assignedNodes === "function") {
            for (const assigned of node.assignedNodes({ flatten: true })) {
              if (hitBudget) break;
              walk(assigned, shadowDepth, nextInPre);
            }
          } else {
            if (node.shadowRoot && shadowDepth < MAX_SHADOW_DEPTH && !hitBudget) {
              walk(node.shadowRoot, shadowDepth + 1, nextInPre);
            }
            for (const child of node.childNodes || []) {
              if (hitBudget) break;
              walk(child, shadowDepth, nextInPre);
            }
          }

          if (isBlock) pushNewline();
          return;
        }
        seen.add(node);
        for (const child of node.childNodes || []) {
          if (hitBudget) break;
          walk(child, shadowDepth, inPre);
        }
      }

      walk(rootEl, 0, false);
      return {
        text: parts
          .join("")
          .replace(/[ \t]+\n/g, "\n")
          .replace(/\n{3,}/g, "\n\n")
          .trim(),
        hitBudget,
      };
    }

    const allEls = collectElements(doc.body ?? doc, MAX_SHADOW_DEPTH);
    const tiers = [[], [], [], []];
    for (const el of allEls) {
      if (!el || isOrcaOverlayHost(el) || !safe(el) || !isVisibleElement(el)) continue;
      const tag = tagOf(el);
      if (tag === "DEVSITE-CONTENT") {
        if (tiers[0].length < MAX_CANDIDATES_PER_TIER) tiers[0].push(el);
      } else if (tag === "MAIN") {
        if (tiers[1].length < MAX_CANDIDATES_PER_TIER) tiers[1].push(el);
      } else if (normWs(getAttr(el, "role")).toLowerCase() === "main") {
        if (tiers[2].length < MAX_CANDIDATES_PER_TIER) tiers[2].push(el);
      } else if (tag === "ARTICLE") {
        if (tiers[3].length < MAX_CANDIDATES_PER_TIER) tiers[3].push(el);
      }
    }

    let chosen = null;
    for (const candidates of tiers) {
      let best = { text: "", hitBudget: false };
      for (const cand of candidates) {
        const extracted = extractFromRoot(cand);
        if (extracted.text.length > best.text.length) {
          best = extracted;
        }
      }
      if (best.text.length >= 200) {
        chosen = best;
        break;
      }
    }

    if (chosen === null) {
      chosen = extractFromRoot(doc.body ?? doc.documentElement);
    }

    let text = chosen.text;
    let truncated = Boolean(chosen.hitBudget);
    if (text.length > maxChars) {
      text = sliceSurrogateSafe(text, maxChars);
      truncated = true;
    }
    if (utf8Encoder.encode(text).byteLength > MAX_EXTRACT_TEXT_BYTES) {
      text = sliceUtf8BytesLocal(text, MAX_EXTRACT_TEXT_BYTES);
      truncated = true;
    }

    return {
      url: capStr(String(loc?.href ?? ""), MAX_URL_CHARS),
      origin: String(loc?.origin ?? ""),
      title: capStr(String(doc.title ?? ""), MAX_TITLE_CHARS),
      text,
      char_count: text.length,
      truncated,
    };
  }

  function hideBadgesInternal() {
    if (typeof state.badgesCleanup === "function") {
      try {
        state.badgesCleanup();
      } catch {
        // ignore cleanup errors
      }
    }
    state.badgesCleanup = null;
    state.badgesShadowRoot = null;
    state.badges = null;
    const existing = doc.getElementById?.(BADGE_ROOT_ID);
    if (existing) {
      if (typeof existing.remove === "function") {
        existing.remove();
      } else if (existing.parentNode?.removeChild) {
        existing.parentNode.removeChild(existing);
      }
    }
    return { hidden: true };
  }

  function showBadgesInternal(maxElements = MAX_ACTIONS_HARD_CAP) {
    hideBadgesInternal();

    const snap = collectSnapshot({
      maxElements,
      maxTextChars: 0,
      mutateState: true,
    });
    const vp = snap.viewport;
    const items = new Map();
    const badgesOut = [];

    const host = doc.createElement("div");
    host.id = BADGE_ROOT_ID;
    host.setAttribute?.("aria-hidden", "true");
    if (host.style) {
      host.style.position = "fixed";
      host.style.inset = "0";
      host.style.width = "100vw";
      host.style.height = "100vh";
      if (typeof host.style.setProperty === "function") {
        host.style.setProperty("pointer-events", "none", "important");
      } else {
        host.style.pointerEvents = "none";
      }
      host.style.zIndex = "2147483647";
      host.style.margin = "0";
      host.style.padding = "0";
      host.style.border = "0";
    }

    // Closed Shadow DOM prevents untrusted page JS from reading or tampering with rendered badges.
    const mountRoot =
      typeof host.attachShadow === "function"
        ? host.attachShadow({ mode: "closed" })
        : host;
    state.badgesShadowRoot = mountRoot;

    const styleEl = doc.createElement("style");
    styleEl.textContent = BADGE_CSS;
    mountRoot.appendChild(styleEl);

    const layer = doc.createElement("div");
    layer.className = "orca-badge-layer";
    mountRoot.appendChild(layer);

    let num = 0;
    for (const cand of snap._badgeCandidates) {
      num += 1;
      const nodeGuard = snap.guards[String(cand.node_id)] ?? null;
      const entry = {
        num,
        node_id: cand.node_id,
        kind: cand.kind,
        role: cand.role,
        label: cand.label,
        rect: cand.rect,
        node_guard: nodeGuard,
      };
      items.set(num, entry);
      badgesOut.push({
        num: entry.num,
        node_id: entry.node_id,
        kind: entry.kind,
        role: entry.role,
        label: entry.label,
      });

      const pill = doc.createElement("div");
      pill.className = "orca-badge";
      pill.setAttribute?.("data-orca-badge-num", String(num));
      // SECURITY INVARIANT: textContent ONLY (never innerHTML)
      pill.textContent = String(num);
      const left = Math.max(2, Math.min(Math.max(2, vp.w - 28), Math.round(cand.rect.x)));
      const top = Math.max(2, Math.min(Math.max(2, vp.h - 20), Math.round(cand.rect.y)));
      if (pill.style) {
        pill.style.left = `${left}px`;
        pill.style.top = `${top}px`;
      }
      layer.appendChild(pill);
    }

    const container = doc.documentElement ?? doc.body;
    if (container && typeof container.appendChild === "function") {
      container.appendChild(host);
    }

    const onAutoHide = () => {
      hideBadgesInternal();
    };
    const cleanupFns = [];
    if (typeof win.addEventListener === "function") {
      win.addEventListener("pagehide", onAutoHide, { once: true });
      win.addEventListener("beforeunload", onAutoHide, { once: true });
      win.addEventListener("scroll", onAutoHide, { passive: true, capture: true });
      cleanupFns.push(() => {
        win.removeEventListener?.("pagehide", onAutoHide);
        win.removeEventListener?.("beforeunload", onAutoHide);
        win.removeEventListener?.("scroll", onAutoHide, { capture: true });
      });
    }
    if (typeof doc.addEventListener === "function") {
      doc.addEventListener("scroll", onAutoHide, { passive: true, capture: true });
      cleanupFns.push(() => {
        doc.removeEventListener?.("scroll", onAutoHide, { capture: true });
      });
    }
    state.badgesCleanup = () => {
      for (const fn of cleanupFns) fn();
    };
    state.badges = {
      epoch: snap.snapshot_epoch,
      origin: snap.origin,
      href: snap.url,
      page_key: snap.page_key,
      items,
    };

    return {
      tab_id: payload?.tab_id ?? null,
      origin: snap.origin,
      snapshot_epoch: snap.snapshot_epoch,
      count: badgesOut.length,
      badges: badgesOut,
    };
  }

  function validateBadgeTarget(num, binding = null, requireBinding = false) {
    if (!Number.isInteger(num) || num < 1) {
      return {
        ok: false,
        code: "invalid_request",
        message: `Invalid badge number: ${String(num)}`,
        stale: false,
      };
    }
    if (!state.badges || !(state.badges.items instanceof Map)) {
      return {
        ok: false,
        code: "stale_snapshot",
        message: "No active voice badges on this page",
        stale: true,
      };
    }
    const curOrigin = String(loc?.origin ?? "");
    const curHref = capStr(String(loc?.href ?? ""), MAX_URL_CHARS);
    if (state.badges.origin !== curOrigin || state.badges.href !== curHref) {
      hideBadgesInternal();
      return {
        ok: false,
        code: "stale_snapshot",
        message: "Page URL or origin changed since badges were shown",
        stale: true,
      };
    }
    if (state.badges.epoch !== state.epoch) {
      hideBadgesInternal();
      return {
        ok: false,
        code: "stale_snapshot",
        message: "Snapshot epoch changed since badges were shown",
        stale: true,
      };
    }

    const entry = state.badges.items.get(num);
    if (!entry) {
      return {
        ok: false,
        code: "target_not_found",
        message: `Badge #${num} does not exist`,
        stale: false,
      };
    }

    const e = state.nodes.get(entry.node_id);
    if (!e || !e.isConnected) {
      return {
        ok: false,
        code: "target_not_found",
        message: `Element for badge #${num} is no longer in the DOM`,
        stale: true,
      };
    }
    if (!safe(e)) {
      return {
        ok: false,
        code: "permission_denied",
        message: `Refusing to interact with sensitive input on badge #${num}`,
        stale: false,
      };
    }

    const livePageKey = computePageKey();
    const liveNodeGuard = computeGuard(e, entry.node_id);

    // Verify page_key & node_guard captured when badges were shown
    if (
      state.badges.page_key == null ||
      !jsonEqual(state.badges.page_key, livePageKey)
    ) {
      return {
        ok: false,
        code: "stale_snapshot",
        message: "Page state changed since badges were shown",
        stale: true,
      };
    }
    if (entry.node_guard == null || !jsonEqual(entry.node_guard, liveNodeGuard)) {
      return {
        ok: false,
        code: "stale_snapshot",
        message: `Element for badge #${num} changed since badges were shown`,
        stale: true,
      };
    }

    // Fail-closed caller binding verification (mandatory for click_badge)
    if (requireBinding) {
      if (
        !binding ||
        binding.snapshot_epoch == null ||
        typeof binding.origin !== "string" ||
        binding.page_key == null ||
        binding.node_guard == null
      ) {
        return {
          ok: false,
          code: "stale_snapshot",
          message:
            "click_badge requires snapshot_epoch, origin, page_key, and node_guard from inspect_badge",
          stale: true,
        };
      }
      if (binding.origin !== curOrigin) {
        return {
          ok: false,
          code: "stale_snapshot",
          message: "Bound origin does not match current page origin",
          stale: true,
        };
      }
      if (binding.snapshot_epoch !== state.epoch) {
        return {
          ok: false,
          code: "stale_snapshot",
          message: `Bound snapshot_epoch ${binding.snapshot_epoch} does not match current epoch ${state.epoch}`,
          stale: true,
        };
      }
      if (!jsonEqual(binding.page_key, livePageKey)) {
        return {
          ok: false,
          code: "stale_snapshot",
          message: "Page state mutated since inspect_badge",
          stale: true,
        };
      }
      if (!jsonEqual(binding.node_guard, liveNodeGuard)) {
        return {
          ok: false,
          code: "stale_snapshot",
          message: `Badge #${num} target mutated since inspect_badge`,
          stale: true,
        };
      }
    }

    if (isDisabled(e)) {
      return {
        ok: false,
        code: "target_disabled",
        message: `Element for badge #${num} is disabled`,
        stale: true,
      };
    }
    if (!isVisibleElement(e)) {
      return {
        ok: false,
        code: "target_occluded",
        message: `Element for badge #${num} is no longer visible`,
        stale: true,
      };
    }
    const metrics = getRectMetrics(e);
    if (!isCenterInViewport(metrics, viewportDims())) {
      return {
        ok: false,
        code: "target_occluded",
        message: `Element for badge #${num} is outside the viewport`,
        stale: true,
      };
    }
    if (!checkOcclusion(e, metrics)) {
      return {
        ok: false,
        code: "target_occluded",
        message: `Element for badge #${num} is occluded`,
        stale: true,
      };
    }
    const role = getRole(e) || entry.role;
    const liveLabel = accessibleName(e, role);
    return {
      ok: true,
      entry,
      node: e,
      metrics,
      origin: curOrigin,
      href: curHref,
      role,
      label: liveLabel,
      page_key: livePageKey,
      node_guard: liveNodeGuard,
      editable: entry.kind === "type_text" || isEditable(e, role),
    };
  }

  // A fixed player, even with maximum z-index, stays under YouTube's other
  // stacking contexts. Use the browser top layer without moving the playing
  // node, replacing its controls or changing the page's inline layout.
  function expandYoutubePlayer(player, video) {
    if (player.hasAttribute("popover") || !player.showPopover ||
        !win.CSSStyleSheet || !doc.adoptedStyleSheets) return false;
    const sheet = new win.CSSStyleSheet();
    let observer;
    let disposed = false;
    const onKey = (event) => {
      if (event.key === "Escape" ||
          ((event.key === "f" || event.key === "F") && !event.ctrlKey && !event.metaKey &&
            !event.altKey && !event.target?.isContentEditable &&
            !closestDeep(event.target, "input,textarea"))) restore();
    };
    // Release the popover before the real player's fullscreen gesture.
    const onClick = (event) => {
      if (player.contains(event.target) && closestDeep(event.target, ".ytp-fullscreen-button")) restore();
    };
    const onToggle = (event) => {
      if (event.target === player && !player.matches(":popover-open")) restore();
    };
    function restore() {
      if (disposed) return;
      disposed = true;
      observer?.disconnect();
      doc.removeEventListener("keydown", onKey, true);
      doc.removeEventListener("click", onClick, true);
      doc.removeEventListener("toggle", onToggle, true);
      doc.removeEventListener("yt-navigate-start", restore, true);
      doc.removeEventListener("fullscreenchange", restore, true);
      win.removeEventListener("pagehide", restore);
      win.removeEventListener("popstate", restore);
      const i = doc.adoptedStyleSheets.indexOf(sheet);
      if (i >= 0) doc.adoptedStyleSheets.splice(i, 1);
      if (player.getAttribute("popover") === "manual") player.removeAttribute("popover");
      state.videoExpansion = null;
    }
    function verified() {
      if (!player.matches(":popover-open") || !player.contains(video)) return false;
      for (const el of [player, video]) {
        const r = getRectMetrics(el);
        if (!r || Math.abs(r.x) > 2 || Math.abs(r.y) > 2 ||
            Math.abs(r.w - win.innerWidth) > 2 || Math.abs(r.h - win.innerHeight) > 2) return false;
      }
      // Bounds alone can describe a covered video. The hit must be the
      // player or a descendant (captions, controls, the video itself).
      for (const x of [0.08, 0.5, 0.92]) {
        for (const y of [0.05, 0.5, 0.95]) {
          if (!player.contains(doc.elementFromPoint(x * win.innerWidth, y * win.innerHeight))) return false;
        }
      }
      return true;
    }
    try {
      sheet.replaceSync(`
        #movie_player:popover-open,
        #movie_player:popover-open .html5-video-container,
        #movie_player:popover-open video {
          position: absolute !important;
          inset: 0 !important;
          width: 100vw !important;
          height: 100vh !important;
          max-width: none !important;
          max-height: none !important;
          margin: 0 !important;
          padding: 0 !important;
          border: 0 !important;
          border-radius: 0 !important;
          object-fit: contain !important;
        }
        #movie_player:popover-open {
          position: fixed !important;
          background: black !important;
          color: white !important;
          overflow: hidden !important;
          overscroll-behavior: contain !important;
        }`);
      doc.adoptedStyleSheets.push(sheet);
      player.setAttribute("popover", "manual");
      player.showPopover();
      if (!verified()) {
        restore();
        return false;
      }
      doc.addEventListener("keydown", onKey, true);
      doc.addEventListener("click", onClick, true);
      doc.addEventListener("toggle", onToggle, true);
      doc.addEventListener("yt-navigate-start", restore, true);
      doc.addEventListener("fullscreenchange", restore, true);
      win.addEventListener("pagehide", restore);
      win.addEventListener("popstate", restore);
      // A SPA can swap the playing video or detach its whole column without
      // navigating. Watch direct child changes only along the player path.
      if (win.MutationObserver) {
        observer = new win.MutationObserver(() => {
          if (!player.isConnected || !player.contains(video) || !player.matches(":popover-open")) restore();
        });
        for (let parent = video.parentElement; parent; parent = parent.parentElement) {
          observer.observe(parent, { childList: true });
        }
      }
      state.videoExpansion = { player, video, verified, restore };
      return true;
    } catch {
      restore();
      return false;
    }
  }

  async function setVideoDisplay(action, video, youtube) {
    const player = (youtube && closestDeep(video, "#movie_player")) || video;
    const failed = { ok: false, error: { code: "permission_denied", stale: false } };
    const fullscreen = () => doc.fullscreenElement === video ||
      doc.fullscreenElement === player ||
      (youtube && doc.fullscreenElement?.contains?.(player) === true &&
        player.classList?.contains("ytp-fullscreen") === true);
    if (doc.fullscreenElement && !fullscreen()) return failed;
    const prior = state.videoExpansion;
    if (prior && (prior.player !== player || prior.video !== video)) prior.restore();

    const on = fullscreen() || Boolean(state.videoExpansion);
    const enter = action === "fullscreen" || (action === "toggle_fullscreen" && !on);
    if (enter && state.videoExpansion && !state.videoExpansion.verified()) {
      state.videoExpansion.restore();
      return failed;
    }
    if (enter && !on) {
      const url = loc.href;
      // Chromium can throttle repeated no-gesture failures. After one denial
      // on this player, retry native fullscreen only with fresh activation.
      const blocked = (state.gesturePlayers ??= new WeakSet());
      let denied = blocked.has(player) && win.navigator?.userActivation?.isActive === false;
      if (!denied) {
        try {
          await player.requestFullscreen();
          blocked.delete(player);
        } catch {
          denied = true;
          if (youtube && player !== video) blocked.add(player);
        }
      }
      if (denied) {
        if (loc.href !== url || video.isConnected === false || !player.contains(video) ||
            !youtube || player === video || doc.fullscreenElement ||
            !expandYoutubePlayer(player, video)) return failed;
      }
    } else if (!enter && on) {
      state.videoExpansion?.restore();
      if (fullscreen()) {
        try { await doc.exitFullscreen(); } catch { return failed; }
      }
    }
    const expanded = Boolean(state.videoExpansion);
    if (video.isConnected === false || (fullscreen() || expanded) !== enter) return failed;
    return { fullscreen: fullscreen(), expanded };
  }

  // Closing a video can discard an entire tab. An article with an embedded
  // teaser or a YouTube homepage preview is never enough evidence.
  function canCloseVideo(video, url, youtube) {
    if (!(video.readyState >= 1 && video.videoWidth > 0 && video.videoHeight > 0) ||
        !isVisibleElement(video)) return false;
    const r = getRectMetrics(video);
    if (!r || r.w < 240 || r.h < 135 || r.cx < 0 || r.cx >= win.innerWidth ||
        r.cy < 0 || r.cy >= win.innerHeight) return false;
    const hit = doc.elementFromPoint(r.cx, r.cy);
    const full = doc.fullscreenElement;
    if (!youtube) {
      // No guessing based on a generic site's path, title or active audio.
      if (full?.contains(video) && full !== doc.body && full !== doc.documentElement) {
        return full.contains(hit);
      }
      return doc.contentType?.startsWith("video/") === true && video.currentSrc === url.href &&
        video.contains(hit);
    }
    const shorts = /^\/shorts\/[^/]+\/?$/.test(url.pathname);
    if (!(shorts || (url.pathname === "/watch" && url.searchParams.get("v")?.trim()) ||
          /^\/(live|embed)\/[^/]+\/?$/.test(url.pathname))) return false;
    const player = closestDeep(video, "#movie_player") ||
      (shorts && closestDeep(video, "ytd-reel-video-renderer"));
    return Boolean(player && player.contains(hit));
  }

  async function mediaControlInternal(req = {}) {
    const displayActions = ["fullscreen", "exit_fullscreen", "toggle_fullscreen"];
    const VALID_ACTIONS = new Set([
      ...displayActions,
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
    const VALUE_REQUIRED = new Set([
      "volume_set",
      "volume_adjust",
      "seek_relative",
      "speed",
    ]);

    const action = typeof req?.action === "string" ? req.action.trim() : "";
    if (!VALID_ACTIONS.has(action)) {
      return {
        ok: false,
        error: {
          code: "invalid_request",
          message: `Invalid media_control action: ${String(req?.action)}`,
          stale: false,
        },
      };
    }

    let numVal = null;
    if (VALUE_REQUIRED.has(action)) {
      if (typeof req?.value !== "number" || !Number.isFinite(req.value)) {
        return {
          ok: false,
          error: {
            code: "invalid_request",
            message: `media_control action "${action}" requires a finite numeric value`,
            stale: false,
          },
        };
      }
      numVal = req.value;
    }

    const display = displayActions.includes(action);
    if (req.closing_video && (action !== "fullscreen" || req.check_only !== true || !req.expected_url)) {
      return { ok: false, error: { code: "invalid_request", stale: false } };
    }
    if (display && (!loc?.href || (req.expected_url && req.expected_url !== loc.href))) {
      return { ok: false, error: { code: "stale_snapshot", stale: true } };
    }
    const pageUrl = display ? new URL(loc.href) : null;
    const youtube = display && ["youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"]
      .includes(pageUrl.hostname);
    // YouTube's background previews can be playing while the main video is paused.
    const allEls = youtube ? doc.querySelectorAll("video") : collectElements(doc, MAX_SHADOW_DEPTH);
    const mediaEls = [];
    for (const el of allEls) {
      if (el && (el.tagName === "VIDEO" || el.tagName === "AUDIO")) {
        if (display && el.tagName !== "VIDEO") continue;
        if (youtube && !closestDeep(el, "#movie_player") &&
            !pageUrl.pathname.startsWith("/shorts/")) continue;
        mediaEls.push(el);
      }
    }

    if (mediaEls.length === 0) {
      return {
        ok: false,
        error: {
          code: "target_not_found",
          message: "No playable video or audio element found on this tab.",
          stale: false,
        },
      };
    }

    let target = null;
    let bestPlaying = -1;
    let bestArea = -1;
    let bestReady = -1;
    for (const el of mediaEls) {
      const playing = el.paused === false ? 1 : 0;
      let area = 0;
      if (el.isConnected !== false && checkVisibilityCompat(el)) {
        const metrics = getRectMetrics(el);
        if (metrics) {
          area = metrics.w * metrics.h;
        }
      }
      if (display && area === 0) continue;
      const ready = Number(el.readyState ?? 0) > 0 ? 1 : 0;
      if (
        target === null ||
        playing > bestPlaying ||
        (playing === bestPlaying && area > bestArea) ||
        (playing === bestPlaying && area === bestArea && ready > bestReady)
      ) {
        target = el;
        bestPlaying = playing;
        bestArea = area;
        bestReady = ready;
      }
    }

    let displayState;
    if (display) {
      if (!target || (req.closing_video && !canCloseVideo(target, pageUrl, youtube))) {
        return { ok: false, error: { code: "target_not_found", stale: false } };
      }
      if (req.check_only) return { ok: true, result: { origin: loc.origin, ready: true } };
      displayState = await setVideoDisplay(action, target, youtube);
      if (displayState.ok === false) return displayState;
    } else if (action === "volume_set") {
      const clamped = Math.min(100, Math.max(0, numVal));
      const pct = Math.round(clamped);
      target.volume = pct / 100;
      if (clamped > 0) {
        target.muted = false;
      }
    } else if (action === "volume_adjust") {
      const curPct = Number.isFinite(Number(target.volume))
        ? Number(target.volume) * 100
        : 100;
      const nextClamped = Math.min(100, Math.max(0, curPct + numVal));
      const nextPct = Math.round(nextClamped);
      target.volume = nextPct / 100;
      if (numVal > 0 && nextClamped > 0) {
        target.muted = false;
      }
    } else if (action === "mute") {
      target.muted = true;
    } else if (action === "unmute") {
      target.muted = false;
    } else if (action === "toggle_mute") {
      target.muted = !Boolean(target.muted);
    } else if (action === "play") {
      if (typeof target.play === "function") {
        try {
          await target.play();
        } catch {
          // Catch autoplay rejection cleanly
        }
      }
    } else if (action === "pause") {
      if (typeof target.pause === "function") {
        target.pause();
      }
    } else if (action === "toggle_play") {
      if (Boolean(target.paused)) {
        if (typeof target.play === "function") {
          try {
            await target.play();
          } catch {
            // Catch autoplay rejection cleanly
          }
        }
      } else if (typeof target.pause === "function") {
        target.pause();
      }
    } else if (action === "seek_relative") {
      const curTime = Number(target.currentTime);
      const safeCur = Number.isFinite(curTime) && curTime >= 0 ? curTime : 0;
      const dur = Number(target.duration);
      let nextTime = safeCur + numVal;
      if (nextTime < 0) nextTime = 0;
      if (Number.isFinite(dur) && dur > 0 && nextTime > dur) {
        nextTime = dur;
      }
      target.currentTime = nextTime;
    } else if (action === "speed") {
      const rate = Math.min(4.0, Math.max(0.25, numVal));
      target.playbackRate = rate;
    }

    const rawVol = Number(target.volume);
    const volumePct = Number.isFinite(rawVol)
      ? Math.min(100, Math.max(0, Math.round(rawVol * 100)))
      : 100;
    const rawRate = Number(target.playbackRate);
    const playbackRate =
      Number.isFinite(rawRate) && rawRate > 0 ? rawRate : 1.0;
    const rawTime = Number(target.currentTime);
    const currentTimeSecs =
      Number.isFinite(rawTime) && rawTime >= 0 ? rawTime : 0;
    const rawDur = Number(target.duration);
    const durationSecs =
      Number.isFinite(rawDur) && rawDur > 0 ? rawDur : null;

    return {
      ok: true,
      result: {
        origin: String(loc?.origin ?? ""),
        action,
        volume_pct: volumePct,
        muted: Boolean(target.muted),
        paused: Boolean(target.paused),
        playback_rate: playbackRate,
        current_time_secs: currentTimeSecs,
        duration_secs: durationSecs,
        used_youtube_api: false,
        ...displayState,
      },
    };
  }

  // ---- Command Dispatch ----

  if (command === "snapshot") {
    if (payload?.watch_job) {
      watchAutomation(payload.watch_job);
      if (state.watch?.taken) return { user_takeover: true };
    }
    const snap = collectSnapshot({
      maxElements: payload?.max_elements ?? MAX_ACTIONS_HARD_CAP,
      maxTextChars: payload?.max_text_chars ?? DEFAULT_MAX_TEXT_CHARS,
      mutateState: true,
    });
    if (payload?.watch_job && state.watch) state.watch.epoch = snap.snapshot_epoch;
    delete snap._badgeCandidates;
    return snap;
  }

  if (command === "check_takeover") {
    return { user_takeover: state.watch?.id !== payload.watch_job || state.watch?.taken !== false };
  }

  if (command === "check_fresh") {
    const v = verifyActionRequest(payload);
    return v.ok
      ? { fresh: true, reason: null }
      : { fresh: false, reason: v.reason || v.code };
  }

  if (command === "act") {
    const v = verifyActionRequest(payload);
    if (!v.ok) {
      return {
        ok: false,
        error: { code: v.code, message: v.message, stale: Boolean(v.stale) },
      };
    }

    const t0 = perf.now();
    let scrollTarget = null;
    const composer = payload?.node_guard?.[14];
    const posting = v.kind === "click" && composer?.[0] === "x-compose-v1" &&
      composer[1] === "submit";
    let previousReceipts = null;
    if (v.kind === "click") {
      if (posting) {
        previousReceipts = xReceiptLinks(composer);
        // No focus, pointer handlers or asynchronous gap between validation and click.
        v.node.click();
      } else {
        dispatchPointerClick(v.node, v.metrics);
      }
    } else if (v.kind === "type_text") {
      if (typeof payload?.text !== "string") {
        return {
          ok: false,
          error: {
            code: "invalid_request",
            message: "type_text requires a string `text` field",
            stale: false,
          },
        };
      }
      applyReactSafeTypeText(v.node, payload.text);
    } else if (v.kind === "select") {
      const match = findValidSelectOption(v.node, payload?.option_value);
      if (!match) {
        return {
          ok: false,
          error: {
            code: "invalid_option",
            message: `Option "${String(payload?.option_value)}" is missing or disabled`,
            stale: false,
          },
        };
      }
      try {
        v.node.focus?.({ preventScroll: true });
      } catch {
        v.node.focus?.();
      }
      for (const opt of Array.from(v.node.options || [])) {
        if (opt) opt.selected = opt === match.opt;
      }
      v.node.selectedIndex = match.index;
      v.node.value = payload.option_value;
      if (typeof v.node.dispatchEvent === "function") {
        v.node.dispatchEvent(makeDomEvent("Event", "input", { bubbles: true }));
        v.node.dispatchEvent(makeDomEvent("Event", "change", { bubbles: true }));
      }
    } else if (
      v.kind === "scroll_down" ||
      v.kind === "scroll_up" ||
      v.kind === "scroll_top" ||
      v.kind === "scroll_bottom"
    ) {
      scrollTarget = performSmoothScroll(v.kind, payload?.delta_y);
    }

    await settleAfterAction(v.kind, v.role, scrollTarget);

    if (v.kind === "type_text" && composer?.[0] === "x-compose-v1" &&
        composer[1] === "edit" && (!v.node.isConnected || !isXEditor(v.node) ||
          !isVisibleElement(v.node) || editorText(v.node) !== payload.text)) {
      return {
        ok: false,
        error: {
          code: "invalid_request",
          message: "The X editor changed or did not keep the exact draft. Check the text before continuing.",
          stale: false,
        },
      };
    }
    let postUrl = null;
    if (posting) {
      for (let attempt = 0; attempt < 16; attempt++) {
        if (state.watch?.taken) break;
        const fresh = Array.from(xReceiptLinks(composer)).filter((url) => !previousReceipts.has(url));
        if (fresh.length) {
          if (fresh.length === 1) postUrl = fresh[0];
          break;
        }
        await sleepMs(125);
      }
    }

    return {
      ok: true,
      result: {
        executed_kind: v.kind,
        ...(postUrl ? { post_url: postUrl } : {}),
        node_id: v.nodeId ?? null,
        url: capStr(String(loc?.href ?? ""), MAX_URL_CHARS),
        title: capStr(String(doc.title ?? ""), MAX_TITLE_CHARS),
        settled_ms: Math.max(0, Math.round(perf.now() - t0)),
      },
    };
  }

  if (command === "set_indicator") {
    return setIndicatorInternal(payload);
  }

  if (command === "extract_text") {
    return extractReadableTextInternal(payload);
  }

  if (command === "media_control") {
    return mediaControlInternal(payload);
  }

  // Guide mode returns a status only. It never moves the cursor, scrolls,
  // reads a field value, or dispatches an input event. Keep the marker
  // independent of the handles used for actions and numbered badges.
  function guideControl({ guide_id, label, role }) {
    const result = (status) => ({ guide_id, status });
    if (typeof guide_id !== "string" || !/^[0-9a-f-]{36}$/.test(guide_id) ||
        typeof label !== "string" || !label.trim() || label.length > 192 ||
        (role != null && !INTERACTIVE_ROLES.has(role))) {
      return result("blocked");
    }
    state.guide?.stop();
    if (doc.hidden || !doc.hasFocus?.()) return result("blocked");

    const scope = collectElements(doc, MAX_SHADOW_DEPTH, 12001);
    if (scope.length > 12000) return result("blocked");
    const normalize = (s) => normWs(s).replace(/’/g, "'").toLowerCase();
    const expected = normalize(label);
    const view = () => ({ w: win.innerWidth, h: win.innerHeight });
    const matches = (el, kind) => {
      if (!kind || !safe(el) || !isVisibleElement(el)) return false;
      if (role && role !== kind && !(role === "textbox" && kind === "searchbox")) return false;
      return normalize(accessibleName(el, kind)) === expected;
    };
    let found;
    for (const el of scope) {
      const kind = getRole(el);
      if (!matches(el, kind)) continue;
      const box = getRectMetrics(el);
      if (!isCenterInViewport(box, view())) continue;
      if (found) return result("multiple");
      found = { el, kind, box };
    }
    if (!found) return result("missing");
    const { el, kind, box } = found;
    if (isDisabled(el) || !checkOcclusion(el, box)) return result("blocked");
    const url = loc.href;
    const host = doc.createElement("div");
    host.id = GUIDE_ROOT_ID;
    host.setAttribute("aria-hidden", "true");
    const css = {
      all: "initial", position: "fixed", "pointer-events": "none",
      "z-index": "2147483647", display: "block", visibility: "visible",
      left: box.x - 5 + "px", top: box.y - 5 + "px",
      width: box.w + 10 + "px", height: box.h + 10 + "px",
    };
    for (const [prop, value] of Object.entries(css)) host.style.setProperty(prop, value, "important");
    const shadow = host.attachShadow({ mode: "closed" });
    const ring = doc.createElement("div");
    ring.style.cssText = "position:absolute;inset:0;box-sizing:border-box;pointer-events:none;" +
      "border:3px solid #41efcb;border-radius:10px;box-shadow:0 0 0 2px #102923,0 3px 14px #06251d55";
    shadow.appendChild(ring);

    // A redraw, changed accessible name or occluding dialog invalidates the
    // pointer. Don't chase a replacement across a moving page.
    const events = ["keydown", "pointerdown", "wheel", "scroll", "resize", "blur", "pagehide"];
    let expiry, poll;
    function stop() {
      if (state.guide?.id !== guide_id) return;
      state.guide = null;
      clearTimeout(expiry);
      clearInterval(poll);
      for (const name of events) win.removeEventListener(name, stop, true);
      doc.removeEventListener("visibilitychange", stop, true);
      host.remove();
    }
    function current() {
      const live = getRectMetrics(el);
      const marker = getRectMetrics(host);
      return loc.href === url && host.isConnected && doc.hasFocus() &&
        getRole(el) === kind && matches(el, kind) && !isDisabled(el) &&
        isCenterInViewport(live, view()) && checkOcclusion(el, live) &&
        ["x","y","w","h"].every(k => Math.abs(live[k] - box[k]) < 1) &&
        marker && Math.abs(marker.cx - box.cx) < 1 && Math.abs(marker.cy - box.cy) < 1;
    }
    state.guide = { id: guide_id, stop };
    expiry = setTimeout(stop, 8000);
    (doc.body ?? doc.documentElement).appendChild(host);
    for (const name of events) win.addEventListener(name, stop, true);
    doc.addEventListener("visibilitychange", stop, true);
    if (!current()) {
      stop();
      return result("blocked");
    }
    poll = setInterval(() => { if (!current()) stop(); }, 100);
    return result("shown");
  }

  if (command === "guide_control") {
    return guideControl(payload);
  }
  if (command === "clear_guide") {
    if (state.guide?.id === payload?.guide_id) state.guide?.stop();
    return { cleared: true };
  }

  if (command === "show_badges") {
    const maxEl =
      typeof payload === "number"
        ? payload
        : payload?.max_elements ?? MAX_ACTIONS_HARD_CAP;
    return showBadgesInternal(maxEl);
  }

  if (command === "hide_badges") {
    return hideBadgesInternal();
  }

  if (command === "inspect_badge") {
    const num = typeof payload === "number" ? payload : payload?.num;
    const v = validateBadgeTarget(num, null, false);
    if (!v.ok) {
      return {
        ok: false,
        error: { code: v.code, message: v.message, stale: Boolean(v.stale) },
      };
    }
    return {
      ok: true,
      result: {
        tab_id: payload?.tab_id ?? null,
        origin: v.origin,
        href: v.href,
        snapshot_epoch: state.epoch,
        num: v.entry.num,
        node_id: v.entry.node_id,
        kind: v.entry.kind,
        role: v.role,
        label: v.label,
        page_key: v.page_key,
        node_guard: v.node_guard,
      },
    };
  }

  if (command === "click_badge") {
    const num = typeof payload === "number" ? payload : payload?.num;
    const binding = typeof payload === "object" && payload !== null ? payload : null;
    const v = validateBadgeTarget(num, binding, true);
    if (!v.ok) {
      return {
        ok: false,
        error: { code: v.code, message: v.message, stale: Boolean(v.stale) },
      };
    }

    if (v.editable) {
      try {
        v.node.focus?.({ preventScroll: true });
      } catch {
        v.node.focus?.();
      }
    } else {
      dispatchPointerClick(v.node, v.metrics);
    }

    hideBadgesInternal();
    await waitTwoRafs(50);

    return {
      ok: true,
      result: {
        clicked: true,
        num: v.entry.num,
        node_id: v.entry.node_id,
        label: v.label,
        url: capStr(String(loc?.href ?? ""), MAX_URL_CHARS),
      },
    };
  }

  return {
    ok: false,
    error: {
      code: "invalid_request",
      message: `Unknown page command: ${String(command)}`,
      stale: false,
    },
  };
}

// Convenience exported helpers for Node.js unit testing and local callers.
export async function snapshotPage(options = {}) {
  return executeOrcaPageCommand("snapshot", options);
}

export async function checkFreshInPage(request) {
  return executeOrcaPageCommand("check_fresh", request);
}

export async function actInPage(request) {
  return executeOrcaPageCommand("act", request);
}

export async function showBadges(maxElements = 200) {
  return executeOrcaPageCommand("show_badges", { max_elements: maxElements });
}

export async function hideBadges() {
  return executeOrcaPageCommand("hide_badges", {});
}

export async function inspectBadge(num) {
  return executeOrcaPageCommand("inspect_badge", { num });
}

export async function clickBadge(requestOrNum) {
  const payload =
    typeof requestOrNum === "object" && requestOrNum !== null
      ? requestOrNum
      : { num: requestOrNum };
  return executeOrcaPageCommand("click_badge", payload);
}

export async function setIndicator(options = {}) {
  return executeOrcaPageCommand("set_indicator", options);
}

export async function extractText(options = {}) {
  return executeOrcaPageCommand("extract_text", options);
}

/**
 * Self-contained MV3 `world: "MAIN"` injectable function for YouTube origins.
 *
 * SECURITY INVARIANT:
 * - Synchronous (never `async` / `await`) and returns null-prototype objects so
 *   page-realm `Object.prototype.then` poisoning or hanging thenables can NEVER
 *   hijack the return value or hang the RPC.
 * - Uses explicit `switch` allowlists (zero `Set.prototype.has` lookups).
 * - Zero references to module-scoped bindings (100% self-contained for `func.toString()`).
 * - Zero `eval`, zero `innerHTML`, zero DOM creation.
 * - Accepts ONLY validated primitive arguments `[action, value]`.
 * - Runs strictly on YouTube hostnames and uses YouTube's `#movie_player` API
 *   while syncing the underlying `<video>` element.
 */
export function executeYoutubeMediaControlMain(action, value) {
  const act = typeof action === "string" ? action.trim() : "";
  let requiresValue = false;
  switch (act) {
    case "volume_set":
    case "volume_adjust":
    case "seek_relative":
    case "speed":
      requiresValue = true;
      break;
    case "mute":
    case "unmute":
    case "toggle_mute":
    case "play":
    case "pause":
    case "toggle_play":
    case "status":
      requiresValue = false;
      break;
    default:
      return {
        __proto__: null,
        handled: true,
        ok: false,
        error: {
          __proto__: null,
          code: "invalid_request",
          stale: false,
        },
      };
  }

  let numVal = null;
  if (requiresValue) {
    if (typeof value !== "number" || !Number.isFinite(value)) {
      return {
        __proto__: null,
        handled: true,
        ok: false,
        error: {
          __proto__: null,
          code: "invalid_request",
          stale: false,
        },
      };
    }
    numVal = value;
  }

  const win = globalThis.window ?? globalThis;
  const doc = win.document ?? globalThis.document;
  const loc = win.location ?? globalThis.location;
  if (!doc || typeof doc.getElementById !== "function") {
    return { __proto__: null, handled: false };
  }

  let origin = "";
  let hostname = "";
  if (loc) {
    if (typeof loc.origin === "string" && loc.origin) {
      origin = loc.origin;
    }
    if (typeof loc.hostname === "string" && loc.hostname) {
      hostname = loc.hostname.toLowerCase();
    } else if (typeof loc.href === "string" && loc.href) {
      try {
        const parsed = new URL(loc.href);
        hostname = parsed.hostname.toLowerCase();
        if (!origin) origin = parsed.origin;
      } catch {
        // ignore unparseable href
      }
    } else if (origin) {
      try {
        hostname = new URL(origin).hostname.toLowerCase();
      } catch {
        // ignore unparseable origin
      }
    }
  }

  let isYoutubeHost = false;
  switch (hostname) {
    case "youtube.com":
    case "www.youtube.com":
    case "m.youtube.com":
    case "music.youtube.com":
      isYoutubeHost = true;
      break;
    default:
      isYoutubeHost = false;
      break;
  }
  if (!isYoutubeHost) {
    return { __proto__: null, handled: false };
  }

  const p = doc.getElementById("movie_player");
  if (
    !p ||
    typeof p.getVolume !== "function" ||
    typeof p.setVolume !== "function"
  ) {
    return { __proto__: null, handled: false };
  }

  // On YouTube SPA navigation (/watch -> /shorts), #movie_player can remain hidden & paused
  // while another <video> (e.g. Shorts player) is actively playing; let generic fallback handle it.
  try {
    const isHidden =
      Boolean(p.hidden) ||
      Boolean(typeof p.closest === "function" && p.closest("[hidden]")) ||
      p.style?.display === "none";
    if (isHidden) {
      const st = typeof p.getPlayerState === "function" ? p.getPlayerState() : -1;
      if (st !== 1 && st !== 3 && typeof doc.querySelectorAll === "function") {
        const otherMedia = doc.querySelectorAll("video, audio");
        for (const el of otherMedia) {
          if (el && el.paused === false && (!p.contains || !p.contains(el))) {
            return { __proto__: null, handled: false };
          }
        }
      }
    }
  } catch {
    // ignore visibility check errors
  }

  const video =
    typeof p.querySelector === "function" ? p.querySelector("video") : null;

  function fireAndForgetVideoPlay() {
    if (video && video.paused && typeof video.play === "function") {
      try {
        const playPromise = video.play();
        if (playPromise && typeof playPromise.catch === "function") {
          playPromise.catch(() => {});
        }
      } catch {
        // Catch autoplay rejection cleanly
      }
    }
  }

  function readPaused() {
    if (typeof p.getPlayerState === "function") {
      const st = p.getPlayerState();
      if (typeof st === "number" && Number.isFinite(st)) {
        return st !== 1 && st !== 3;
      }
    }
    return Boolean(video?.paused ?? true);
  }

  function readMuted() {
    if (typeof p.isMuted === "function") {
      return Boolean(p.isMuted());
    }
    return Boolean(video?.muted);
  }

  function readVolumePct() {
    const v = Number(p.getVolume());
    if (Number.isFinite(v)) {
      return Math.min(100, Math.max(0, Math.round(v)));
    }
    if (video && Number.isFinite(Number(video.volume))) {
      return Math.min(100, Math.max(0, Math.round(Number(video.volume) * 100)));
    }
    return 100;
  }

  let requestedRate = null;
  try {
    if (act === "volume_set") {
      const clamped = Math.min(100, Math.max(0, numVal));
      const pct = Math.round(clamped);
      if (clamped > 0) {
        if (typeof p.unMute === "function") p.unMute();
        if (video) {
          try {
            video.muted = false;
          } catch {
            // ignore
          }
        }
      }
      p.setVolume(pct);
      if (video) {
        try {
          video.volume = pct / 100;
        } catch {
          // ignore
        }
      }
    } else if (act === "volume_adjust") {
      const curPct = readVolumePct();
      const nextClamped = Math.min(100, Math.max(0, curPct + numVal));
      const nextPct = Math.round(nextClamped);
      if (numVal > 0 && nextClamped > 0) {
        if (typeof p.unMute === "function") p.unMute();
        if (video) {
          try {
            video.muted = false;
          } catch {
            // ignore
          }
        }
      }
      p.setVolume(nextPct);
      if (video) {
        try {
          video.volume = nextPct / 100;
        } catch {
          // ignore
        }
      }
    } else if (act === "mute") {
      if (typeof p.mute === "function") p.mute();
      if (video) {
        try {
          video.muted = true;
        } catch {
          // ignore
        }
      }
    } else if (act === "unmute") {
      if (typeof p.unMute === "function") p.unMute();
      if (video) {
        try {
          video.muted = false;
        } catch {
          // ignore
        }
      }
    } else if (act === "toggle_mute") {
      if (readMuted()) {
        if (typeof p.unMute === "function") p.unMute();
        if (video) {
          try {
            video.muted = false;
          } catch {
            // ignore
          }
        }
      } else {
        if (typeof p.mute === "function") p.mute();
        if (video) {
          try {
            video.muted = true;
          } catch {
            // ignore
          }
        }
      }
    } else if (act === "play") {
      if (typeof p.playVideo === "function") p.playVideo();
      fireAndForgetVideoPlay();
    } else if (act === "pause") {
      if (typeof p.pauseVideo === "function") p.pauseVideo();
      if (video && !video.paused && typeof video.pause === "function") {
        try {
          video.pause();
        } catch {
          // ignore
        }
      }
    } else if (act === "toggle_play") {
      if (readPaused()) {
        if (typeof p.playVideo === "function") p.playVideo();
        fireAndForgetVideoPlay();
      } else {
        if (typeof p.pauseVideo === "function") p.pauseVideo();
        if (video && !video.paused && typeof video.pause === "function") {
          try {
            video.pause();
          } catch {
            // ignore
          }
        }
      }
    } else if (act === "seek_relative") {
      const rawCur =
        typeof p.getCurrentTime === "function"
          ? Number(p.getCurrentTime())
          : Number(video?.currentTime ?? 0);
      const safeCur = Number.isFinite(rawCur) && rawCur >= 0 ? rawCur : 0;
      const rawDur =
        typeof p.getDuration === "function"
          ? Number(p.getDuration())
          : Number(video?.duration ?? NaN);
      let target = safeCur + numVal;
      if (target < 0) target = 0;
      if (Number.isFinite(rawDur) && rawDur > 0 && target > rawDur) {
        target = rawDur;
      }
      if (typeof p.seekTo === "function") {
        p.seekTo(target, true);
      } else if (video) {
        video.currentTime = target;
      }
    } else if (act === "speed") {
      requestedRate = Math.min(4.0, Math.max(0.25, numVal));
      if (typeof p.setPlaybackRate === "function") {
        p.setPlaybackRate(requestedRate);
      }
      if (video) {
        try {
          video.playbackRate = requestedRate;
        } catch {
          // ignore
        }
      }
    }

    const ytRate =
      typeof p.getPlaybackRate === "function" ? Number(p.getPlaybackRate()) : NaN;
    const vidRate = video ? Number(video.playbackRate) : NaN;
    let playbackRate = 1.0;
    if (
      requestedRate !== null &&
      Number.isFinite(vidRate) &&
      vidRate > 0 &&
      Math.abs(vidRate - requestedRate) < 1e-6 &&
      (!Number.isFinite(ytRate) || Math.abs(ytRate - requestedRate) >= 1e-6)
    ) {
      playbackRate = vidRate;
    } else if (Number.isFinite(ytRate) && ytRate > 0) {
      playbackRate = ytRate;
    } else if (Number.isFinite(vidRate) && vidRate > 0) {
      playbackRate = vidRate;
    }

    const ytTime =
      typeof p.getCurrentTime === "function" ? Number(p.getCurrentTime()) : NaN;
    const vidTime = video ? Number(video.currentTime) : NaN;
    const currentTimeSecs =
      Number.isFinite(ytTime) && ytTime >= 0
        ? ytTime
        : Number.isFinite(vidTime) && vidTime >= 0
          ? vidTime
          : 0;

    const ytDur =
      typeof p.getDuration === "function" ? Number(p.getDuration()) : NaN;
    const vidDur = video ? Number(video.duration) : NaN;
    const durationSecs =
      Number.isFinite(ytDur) && ytDur > 0
        ? ytDur
        : Number.isFinite(vidDur) && vidDur > 0
          ? vidDur
          : null;

    return {
      __proto__: null,
      handled: true,
      ok: true,
      result: {
        __proto__: null,
        origin,
        action: act,
        volume_pct: readVolumePct(),
        muted: readMuted(),
        paused: readPaused(),
        playback_rate: playbackRate,
        current_time_secs: currentTimeSecs,
        duration_secs: durationSecs,
        used_youtube_api: true,
      },
    };
  } catch {
    return { __proto__: null, handled: false };
  }
}

/**
 * Pure testable helper for in-page media control (YouTube `#movie_player` API
 * when on a YouTube origin with player methods, plus generic Shadow-DOM HTML5
 * `<video>` / `<audio>` fallback).
 */
export async function executeMediaControlInPage(doc, req = {}) {
  if (["fullscreen", "exit_fullscreen", "toggle_fullscreen"].includes(req?.action)) {
    return executeOrcaPageCommand("media_control", req, doc);
  }
  const VALID_ACTIONS = new Set([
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
  const VALUE_REQUIRED = new Set([
    "volume_set",
    "volume_adjust",
    "seek_relative",
    "speed",
  ]);
  const YOUTUBE_HOSTS = new Set([
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
  ]);
  const MAX_SHADOW_DEPTH = 8;

  const action = typeof req?.action === "string" ? req.action.trim() : "";
  if (!VALID_ACTIONS.has(action)) {
    return {
      ok: false,
      error: {
        code: "invalid_request",
        message: `Invalid media_control action: ${String(req?.action)}`,
        stale: false,
      },
    };
  }

  let numVal = null;
  if (VALUE_REQUIRED.has(action)) {
    if (typeof req?.value !== "number" || !Number.isFinite(req.value)) {
      return {
        ok: false,
        error: {
          code: "invalid_request",
          message: `media_control action "${action}" requires a finite numeric value`,
          stale: false,
        },
      };
    }
    numVal = req.value;
  }

  const targetDoc = doc ?? globalThis.window?.document ?? globalThis.document;
  if (!targetDoc) {
    return {
      ok: false,
      error: {
        code: "target_not_found",
        message: "No playable video or audio element found on this tab.",
        stale: false,
      },
    };
  }

  const win = targetDoc.defaultView ?? globalThis.window ?? null;
  const docLoc = targetDoc.location ?? targetDoc.defaultView?.location ?? null;
  const globalLoc = globalThis.window?.location ?? globalThis.location ?? null;

  let origin = "";
  let hostname = "";
  function extractLoc(locObj) {
    if (!locObj) return;
    if (typeof locObj.origin === "string" && locObj.origin) {
      origin = locObj.origin;
    }
    if (typeof locObj.hostname === "string" && locObj.hostname) {
      hostname = locObj.hostname.toLowerCase();
    } else if (typeof locObj.href === "string" && locObj.href) {
      try {
        const parsed = new URL(locObj.href);
        hostname = parsed.hostname.toLowerCase();
        if (!origin) origin = parsed.origin;
      } catch {
        // ignore
      }
    } else if (origin) {
      try {
        hostname = new URL(origin).hostname.toLowerCase();
      } catch {
        // ignore
      }
    }
  }

  extractLoc(docLoc);
  if (!origin && typeof req?.origin === "string" && req.origin) {
    origin = req.origin;
    try {
      hostname = new URL(req.origin).hostname.toLowerCase();
    } catch {
      // ignore
    }
  }
  if (!origin && !hostname) {
    extractLoc(globalLoc);
  }

  // 1. YouTube `#movie_player` path when on a YouTube origin
  if (YOUTUBE_HOSTS.has(hostname) && typeof targetDoc.getElementById === "function") {
    const p = targetDoc.getElementById("movie_player");
    if (p && typeof p.getVolume === "function" && typeof p.setVolume === "function") {
      let skipHiddenPlayer = false;
      try {
        const isHidden =
          Boolean(p.hidden) ||
          Boolean(typeof p.closest === "function" && p.closest("[hidden]")) ||
          p.style?.display === "none";
        if (isHidden) {
          const st = typeof p.getPlayerState === "function" ? p.getPlayerState() : -1;
          if (st !== 1 && st !== 3 && typeof targetDoc.querySelectorAll === "function") {
            for (const el of targetDoc.querySelectorAll("video, audio")) {
              if (el && el.paused === false && (!p.contains || !p.contains(el))) {
                skipHiddenPlayer = true;
                break;
              }
            }
          }
        }
      } catch {
        // ignore
      }

      if (!skipHiddenPlayer) {
        const video =
          typeof p.querySelector === "function" ? p.querySelector("video") : null;

        const readPaused = () => {
          if (typeof p.getPlayerState === "function") {
            const st = p.getPlayerState();
            if (typeof st === "number" && Number.isFinite(st)) {
              return st !== 1 && st !== 3;
            }
          }
          return Boolean(video?.paused ?? true);
        };
        const readMuted = () =>
          typeof p.isMuted === "function" ? Boolean(p.isMuted()) : Boolean(video?.muted);
        const readVolumePct = () => {
          const v = Number(p.getVolume());
          if (Number.isFinite(v)) {
            return Math.min(100, Math.max(0, Math.round(v)));
          }
          if (video && Number.isFinite(Number(video.volume))) {
            return Math.min(100, Math.max(0, Math.round(Number(video.volume) * 100)));
          }
          return 100;
        };

        let requestedRate = null;
        try {
          if (action === "volume_set") {
            const clamped = Math.min(100, Math.max(0, numVal));
            const pct = Math.round(clamped);
            if (clamped > 0) {
              if (typeof p.unMute === "function") p.unMute();
              if (video) video.muted = false;
            }
            p.setVolume(pct);
            if (video) video.volume = pct / 100;
          } else if (action === "volume_adjust") {
            const curPct = readVolumePct();
            const nextClamped = Math.min(100, Math.max(0, curPct + numVal));
            const nextPct = Math.round(nextClamped);
            if (numVal > 0 && nextClamped > 0) {
              if (typeof p.unMute === "function") p.unMute();
              if (video) video.muted = false;
            }
            p.setVolume(nextPct);
            if (video) video.volume = nextPct / 100;
          } else if (action === "mute") {
            if (typeof p.mute === "function") p.mute();
            if (video) video.muted = true;
          } else if (action === "unmute") {
            if (typeof p.unMute === "function") p.unMute();
            if (video) video.muted = false;
          } else if (action === "toggle_mute") {
            if (readMuted()) {
              if (typeof p.unMute === "function") p.unMute();
              if (video) video.muted = false;
            } else {
              if (typeof p.mute === "function") p.mute();
              if (video) video.muted = true;
            }
          } else if (action === "play") {
            if (typeof p.playVideo === "function") p.playVideo();
            if (video && video.paused && typeof video.play === "function") {
              try {
                await video.play();
              } catch {
                // Catch autoplay rejection cleanly
              }
            }
          } else if (action === "pause") {
            if (typeof p.pauseVideo === "function") p.pauseVideo();
            if (video && !video.paused && typeof video.pause === "function") {
              try {
                video.pause();
              } catch {
                // ignore
              }
            }
          } else if (action === "toggle_play") {
            if (readPaused()) {
              if (typeof p.playVideo === "function") p.playVideo();
              if (video && video.paused && typeof video.play === "function") {
                try {
                  await video.play();
                } catch {
                  // Catch autoplay rejection cleanly
                }
              }
            } else {
              if (typeof p.pauseVideo === "function") p.pauseVideo();
              if (video && !video.paused && typeof video.pause === "function") {
                try {
                  video.pause();
                } catch {
                  // ignore
                }
              }
            }
          } else if (action === "seek_relative") {
            const rawCur =
              typeof p.getCurrentTime === "function"
                ? Number(p.getCurrentTime())
                : Number(video?.currentTime ?? 0);
            const safeCur = Number.isFinite(rawCur) && rawCur >= 0 ? rawCur : 0;
            const rawDur =
              typeof p.getDuration === "function"
                ? Number(p.getDuration())
                : Number(video?.duration ?? NaN);
            let target = safeCur + numVal;
            if (target < 0) target = 0;
            if (Number.isFinite(rawDur) && rawDur > 0 && target > rawDur) {
              target = rawDur;
            }
            if (typeof p.seekTo === "function") {
              p.seekTo(target, true);
            } else if (video) {
              video.currentTime = target;
            }
          } else if (action === "speed") {
            requestedRate = Math.min(4.0, Math.max(0.25, numVal));
            if (typeof p.setPlaybackRate === "function") {
              p.setPlaybackRate(requestedRate);
            }
            if (video) {
              try {
                video.playbackRate = requestedRate;
              } catch {
                // ignore
              }
            }
          }

          const ytRate =
            typeof p.getPlaybackRate === "function" ? Number(p.getPlaybackRate()) : NaN;
          const vidRate = video ? Number(video.playbackRate) : NaN;
          let playbackRate = 1.0;
          if (
            requestedRate !== null &&
            Number.isFinite(vidRate) &&
            vidRate > 0 &&
            Math.abs(vidRate - requestedRate) < 1e-6 &&
            (!Number.isFinite(ytRate) || Math.abs(ytRate - requestedRate) >= 1e-6)
          ) {
            playbackRate = vidRate;
          } else if (Number.isFinite(ytRate) && ytRate > 0) {
            playbackRate = ytRate;
          } else if (Number.isFinite(vidRate) && vidRate > 0) {
            playbackRate = vidRate;
          }

          const ytTime =
            typeof p.getCurrentTime === "function" ? Number(p.getCurrentTime()) : NaN;
          const vidTime = video ? Number(video.currentTime) : NaN;
          const currentTimeSecs =
            Number.isFinite(ytTime) && ytTime >= 0
              ? ytTime
              : Number.isFinite(vidTime) && vidTime >= 0
                ? vidTime
                : 0;

          const ytDur =
            typeof p.getDuration === "function" ? Number(p.getDuration()) : NaN;
          const vidDur = video ? Number(video.duration) : NaN;
          const durationSecs =
            Number.isFinite(ytDur) && ytDur > 0
              ? ytDur
              : Number.isFinite(vidDur) && vidDur > 0
                ? vidDur
                : null;

          return {
            ok: true,
            result: {
              origin,
              action,
              volume_pct: readVolumePct(),
              muted: readMuted(),
              paused: readPaused(),
              playback_rate: playbackRate,
              current_time_secs: currentTimeSecs,
              duration_secs: durationSecs,
              used_youtube_api: true,
            },
          };
        } catch {
          // Fall through to generic HTML5 <video>/<audio> fallback
        }
      }
    }
  }

  // 2. Generic HTML5 `<video>` / `<audio>` fallback (document + open shadowRoots up to depth 8)
  function isOverlayHost(el) {
    return (
      el?.id === "orca-voice-badges-root" ||
      el?.id === "orca-active-indicator-root"
    );
  }

  function collectMediaElements(root) {
    const out = [];
    const seen = new Set();

    function walkContainer(container, depth) {
      if (!container) return;
      const stack = [];
      const initial = container.children || container.childNodes || [];
      for (let i = initial.length - 1; i >= 0; i -= 1) {
        if (initial[i] && initial[i].nodeType === 1) {
          stack.push(initial[i]);
        }
      }
      while (stack.length > 0) {
        const node = stack.pop();
        if (!node || node.nodeType !== 1) continue;
        if (seen.has(node) || isOverlayHost(node)) continue;
        seen.add(node);
        if (node.tagName === "VIDEO" || node.tagName === "AUDIO") {
          out.push(node);
        }
        const children = node.children || node.childNodes || [];
        for (let i = children.length - 1; i >= 0; i -= 1) {
          if (children[i] && children[i].nodeType === 1) {
            stack.push(children[i]);
          }
        }
        if (node.shadowRoot && depth < MAX_SHADOW_DEPTH) {
          walkContainer(node.shadowRoot, depth + 1);
        }
      }
    }

    const start = root.documentElement ?? root;
    if (start && start.nodeType === 1) {
      if (!isOverlayHost(start)) {
        seen.add(start);
        if (start.tagName === "VIDEO" || start.tagName === "AUDIO") {
          out.push(start);
        }
        if (start.shadowRoot && MAX_SHADOW_DEPTH > 0) {
          walkContainer(start.shadowRoot, 1);
        }
        walkContainer(start, 0);
      }
    } else if (start) {
      walkContainer(start, 0);
    }
    return out;
  }

  function isElementVisible(el) {
    if (!el || el.isConnected === false) return false;
    if (typeof el.checkVisibility === "function") {
      try {
        if (!el.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true })) {
          return false;
        }
      } catch {
        // ignore
      }
    }
    let cur = el;
    let hops = 0;
    while (cur && cur.nodeType === 1 && hops < 128) {
      if (
        (typeof cur.hasAttribute === "function" &&
          (cur.hasAttribute("hidden") || cur.hasAttribute("inert"))) ||
        cur.hidden === true
      ) {
        return false;
      }
      const st =
        typeof win?.getComputedStyle === "function"
          ? win.getComputedStyle(cur)
          : cur.style;
      if (st) {
        if (st.display === "none") return false;
        if (st.visibility === "hidden" || st.visibility === "collapse") return false;
        if (st.opacity !== undefined && st.opacity !== "" && Number(st.opacity) <= 0) {
          return false;
        }
      }
      if (cur.parentElement) {
        cur = cur.parentElement;
      } else if (cur.parentNode && cur.parentNode.host) {
        cur = cur.parentNode.host;
      } else {
        cur = null;
      }
      hops += 1;
    }
    return true;
  }

  const mediaEls = collectMediaElements(targetDoc);
  if (mediaEls.length === 0) {
    return {
      ok: false,
      error: {
        code: "target_not_found",
        message: "No playable video or audio element found on this tab.",
        stale: false,
      },
    };
  }

  let target = null;
  let bestPlaying = -1;
  let bestArea = -1;
  let bestReady = -1;
  for (const el of mediaEls) {
    const playing = el.paused === false ? 1 : 0;
    let area = 0;
    if (isElementVisible(el) && typeof el.getBoundingClientRect === "function") {
      const r = el.getBoundingClientRect();
      const w = Number(r?.width ?? 0);
      const h = Number(r?.height ?? 0);
      if (Number.isFinite(w) && Number.isFinite(h) && w > 0 && h > 0) {
        area = w * h;
      }
    }
    const ready = Number(el.readyState ?? 0) > 0 ? 1 : 0;
    if (
      target === null ||
      playing > bestPlaying ||
      (playing === bestPlaying && area > bestArea) ||
      (playing === bestPlaying && area === bestArea && ready > bestReady)
    ) {
      target = el;
      bestPlaying = playing;
      bestArea = area;
      bestReady = ready;
    }
  }

  if (action === "volume_set") {
    const clamped = Math.min(100, Math.max(0, numVal));
    const pct = Math.round(clamped);
    target.volume = pct / 100;
    if (clamped > 0) {
      target.muted = false;
    }
  } else if (action === "volume_adjust") {
    const curPct = Number.isFinite(Number(target.volume))
      ? Number(target.volume) * 100
      : 100;
    const nextClamped = Math.min(100, Math.max(0, curPct + numVal));
    const nextPct = Math.round(nextClamped);
    target.volume = nextPct / 100;
    if (numVal > 0 && nextClamped > 0) {
      target.muted = false;
    }
  } else if (action === "mute") {
    target.muted = true;
  } else if (action === "unmute") {
    target.muted = false;
  } else if (action === "toggle_mute") {
    target.muted = !Boolean(target.muted);
  } else if (action === "play") {
    if (typeof target.play === "function") {
      try {
        await target.play();
      } catch {
        // Catch autoplay rejection cleanly
      }
    }
  } else if (action === "pause") {
    if (typeof target.pause === "function") {
      target.pause();
    }
  } else if (action === "toggle_play") {
    if (Boolean(target.paused)) {
      if (typeof target.play === "function") {
        try {
          await target.play();
        } catch {
          // Catch autoplay rejection cleanly
        }
      }
    } else if (typeof target.pause === "function") {
      target.pause();
    }
  } else if (action === "seek_relative") {
    const curTime = Number(target.currentTime);
    const safeCur = Number.isFinite(curTime) && curTime >= 0 ? curTime : 0;
    const dur = Number(target.duration);
    let nextTime = safeCur + numVal;
    if (nextTime < 0) nextTime = 0;
    if (Number.isFinite(dur) && dur > 0 && nextTime > dur) {
      nextTime = dur;
    }
    target.currentTime = nextTime;
  } else if (action === "speed") {
    const rate = Math.min(4.0, Math.max(0.25, numVal));
    target.playbackRate = rate;
  }

  const rawVol = Number(target.volume);
  const volumePct = Number.isFinite(rawVol)
    ? Math.min(100, Math.max(0, Math.round(rawVol * 100)))
    : 100;
  const rawRate = Number(target.playbackRate);
  const playbackRate =
    Number.isFinite(rawRate) && rawRate > 0 ? rawRate : 1.0;
  const rawTime = Number(target.currentTime);
  const currentTimeSecs =
    Number.isFinite(rawTime) && rawTime >= 0 ? rawTime : 0;
  const rawDur = Number(target.duration);
  const durationSecs =
    Number.isFinite(rawDur) && rawDur > 0 ? rawDur : null;

  return {
    ok: true,
    result: {
      origin,
      action,
      volume_pct: volumePct,
      muted: Boolean(target.muted),
      paused: Boolean(target.paused),
      playback_rate: playbackRate,
      current_time_secs: currentTimeSecs,
      duration_secs: durationSecs,
      used_youtube_api: false,
    },
  };
}
