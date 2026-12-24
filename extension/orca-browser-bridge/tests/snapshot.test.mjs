import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  actInPage,
  checkFreshInPage,
  clickBadge,
  executeMediaControlInPage,
  executeOrcaPageCommand,
  executeYoutubeMediaControlMain,
  extractText,
  hideBadges,
  inspectBadge,
  setIndicator,
  showBadges,
  snapshotPage,
} from "../content_snapshot.js";
import {
  MAX_EXTRACT_TEXT_FRAME_BYTES,
  MAX_NATIVE_FRAME_BYTES,
  utf8JsonByteLength,
} from "../protocol.js";

/**
 * Minimal deterministic DOM mock supporting WeakMap/Map identity, TreeWalker,
 * Range, closed/open Shadow DOM, elementFromPoint, prototype value setters, and events.
 */
function createMockDom({
  url = "https://example.com/app",
  title = "Test Page",
  width = 1280,
  height = 800,
  scrollHeight = 2000,
} = {}) {
  let lastCreatedShadowRoot = null;

  class MockText {
    constructor(text, parent = null) {
      this.nodeType = 3;
      this.nodeValue = text;
      this.textContent = text;
      this.parentNode = parent;
      this.parentElement = parent;
    }
  }

  function createMockStyle(initial = {}) {
    const priorities = new Map();
    const st = {
      ...initial,
      setProperty(prop, value, priority = "") {
        const camel = String(prop).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
        st[camel] = String(value);
        st[prop] = String(value);
        priorities.set(String(prop).toLowerCase(), String(priority || ""));
      },
      getPropertyPriority(prop) {
        return priorities.get(String(prop).toLowerCase()) || "";
      },
    };
    return st;
  }

  class MockElement {
    constructor(tagName, attrs = {}, opts = {}) {
      this.nodeType = 1;
      this.tagName = tagName.toUpperCase();
      this._attrs = new Map();
      for (const [k, v] of Object.entries(attrs)) {
        if (v !== null && v !== undefined) {
          this._attrs.set(k.toLowerCase(), String(v));
        }
      }
      this.childNodes = [];
      this.parentNode = null;
      this.parentElement = null;
      this.isConnected = false;
      this.style = createMockStyle(opts.style || {});
      this._rect = opts.rect ?? { x: 20, y: 20, width: 120, height: 32 };
      this._visible = opts.visible ?? true;
      this.disabled = Boolean(opts.disabled ?? this._attrs.has("disabled"));
      this.readOnly = Boolean(opts.readOnly ?? this._attrs.has("readonly"));
      this.checked = opts.checked ?? undefined;
      this._value = opts.value ?? this._attrs.get("value") ?? "";
      this.selected = Boolean(opts.selected ?? this._attrs.has("selected"));
      this.selectedIndex = opts.selectedIndex ?? -1;
      this.labels = opts.labels ?? [];
      this.control = opts.control ?? null;
      this.isContentEditable =
        opts.isContentEditable ??
        (this._attrs.get("contenteditable") === "true" ||
          this._attrs.get("contenteditable") === "");
      this.shadowRoot = null;
      this._shadowRootInternal = null;
      this.host = null;
      this.scrollTop = opts.scrollTop ?? 0;
      this.scrollLeft = opts.scrollLeft ?? 0;
      this.scrollHeight = opts.scrollHeight ?? this._rect.height;
      this.clientHeight = opts.clientHeight ?? this._rect.height;
      this.scrollCalls = [];
      this.dispatchedEvents = [];
      this.clickedCount = 0;
      this.focusedCount = 0;
      this._innerTextOverride = opts.innerText ?? null;
    }

    get id() {
      return this._attrs.get("id") || "";
    }
    set id(v) {
      this._attrs.set("id", String(v));
    }

    get name() {
      return this._attrs.get("name") || "";
    }

    get type() {
      return this._attrs.get("type") || (this.tagName === "INPUT" ? "text" : "");
    }

    get className() {
      return this._attrs.get("class") || "";
    }
    set className(v) {
      this._attrs.set("class", String(v));
    }

    get value() {
      return this._value;
    }
    set value(v) {
      this._value = String(v);
    }

    get options() {
      if (this.tagName !== "SELECT") return undefined;
      const opts = [];
      const walk = (n) => {
        for (const c of n.childNodes) {
          if (c.nodeType === 1) {
            if (c.tagName === "OPTION") opts.push(c);
            else walk(c);
          }
        }
      };
      walk(this);
      return opts;
    }

    get text() {
      return this.textContent;
    }

    get label() {
      return this._attrs.get("label") || this.textContent;
    }

    get textContent() {
      let out = "";
      for (const c of this.childNodes) {
        if (c.nodeType === 3) out += c.nodeValue;
        else if (c.nodeType === 1) out += c.textContent;
      }
      return out;
    }
    set textContent(v) {
      this.childNodes = [];
      if (v !== "" && v != null) {
        this.appendChild(new MockText(String(v), this));
      }
    }

    get innerText() {
      if (this._innerTextOverride !== null) return this._innerTextOverride;
      return this.textContent;
    }

    getAttribute(k) {
      const val = this._attrs.get(k.toLowerCase());
      return val === undefined ? null : val;
    }
    setAttribute(k, v) {
      this._attrs.set(k.toLowerCase(), String(v));
      if (k.toLowerCase() === "disabled") this.disabled = true;
      if (k.toLowerCase() === "readonly") this.readOnly = true;
    }
    removeAttribute(k) {
      this._attrs.delete(k.toLowerCase());
      if (k.toLowerCase() === "disabled") this.disabled = false;
      if (k.toLowerCase() === "readonly") this.readOnly = false;
    }
    hasAttribute(k) {
      return this._attrs.has(k.toLowerCase());
    }

    appendChild(child) {
      if (child.parentNode && child.parentNode !== this) {
        child.parentNode.removeChild(child);
      }
      child.parentNode = this;
      child.parentElement = this.nodeType === 1 ? this : null;
      this.childNodes.push(child);
      const propagate = (node, connected) => {
        node.isConnected = connected;
        if (node._shadowRootInternal) {
          propagate(node._shadowRootInternal, connected);
        }
        if (node.childNodes) {
          for (const c of node.childNodes) propagate(c, connected);
        }
      };
      propagate(child, this.isConnected);
      return child;
    }

    removeChild(child) {
      const idx = this.childNodes.indexOf(child);
      if (idx >= 0) {
        this.childNodes.splice(idx, 1);
        child.parentNode = null;
        child.parentElement = null;
        const disconnect = (node) => {
          node.isConnected = false;
          if (node._shadowRootInternal) {
            disconnect(node._shadowRootInternal);
          }
          if (node.childNodes) {
            for (const c of node.childNodes) disconnect(c);
          }
        };
        disconnect(child);
      }
      return child;
    }

    remove() {
      this.parentNode?.removeChild(this);
    }

    getRootNode() {
      let cur = this;
      while (cur.parentNode) {
        cur = cur.parentNode;
      }
      return cur;
    }

    attachShadow({ mode }) {
      const root = new MockElement("#shadow-root");
      root.nodeType = 11;
      root.mode = mode;
      root.host = this;
      root.isConnected = this.isConnected;
      root.getElementById = (id) => {
        const walk = (n) => {
          if (n.nodeType === 1 && n.id === id) return n;
          for (const c of n.childNodes || []) {
            const hit = walk(c);
            if (hit) return hit;
          }
          return null;
        };
        return walk(root);
      };
      root.elementFromPoint = (x, y) => {
        let hit = null;
        const walk = (n) => {
          for (const c of n.childNodes || []) {
            if (c.nodeType !== 1) continue;
            if (c.style.pointerEvents === "none") continue;
            if (!c.checkVisibility()) continue;
            const r = c.getBoundingClientRect();
            if (x >= r.left && x <= r.right && y >= r.top && y <= r.bottom) {
              hit = c;
            }
            if (c.tagName !== "SELECT") walk(c);
          }
        };
        walk(root);
        return hit;
      };
      this._shadowRootInternal = root;
      // Match real DOM: closed Shadow DOM sets host.shadowRoot === null!
      this.shadowRoot = mode === "open" ? root : null;
      lastCreatedShadowRoot = root;
      return root;
    }

    scrollBy(opts = {}) {
      this.scrollCalls.push({ method: "scrollBy", opts });
      const top = Number(opts.top ?? 0);
      const left = Number(opts.left ?? 0);
      const maxTop = Math.max(0, Number(this.scrollHeight ?? 0) - Number(this.clientHeight ?? 0));
      this.scrollTop = Math.max(0, Math.min(maxTop, this.scrollTop + top));
      this.scrollLeft = Math.max(0, this.scrollLeft + left);
    }

    scrollTo(opts = {}) {
      this.scrollCalls.push({ method: "scrollTo", opts });
      const top = Number(opts.top ?? 0);
      const left = Number(opts.left ?? 0);
      const maxTop = Math.max(0, Number(this.scrollHeight ?? 0) - Number(this.clientHeight ?? 0));
      this.scrollTop = Math.max(0, Math.min(maxTop, top));
      this.scrollLeft = Math.max(0, left);
    }

    contains(target) {
      if (!target) return false;
      let cur = target;
      while (cur) {
        if (cur === this) return true;
        cur = cur.parentNode;
      }
      return false;
    }

    getBoundingClientRect() {
      const r = this._rect;
      return {
        x: r.x,
        y: r.y,
        left: r.x,
        top: r.y,
        width: r.width,
        height: r.height,
        right: r.x + r.width,
        bottom: r.y + r.height,
      };
    }

    checkVisibility() {
      let cur = this;
      while (cur && cur.nodeType === 1) {
        if (!cur._visible) return false;
        if (cur.hasAttribute("hidden") || cur.hasAttribute("inert")) return false;
        if (cur.style.display === "none" || cur.style.visibility === "hidden") return false;
        if (cur.style.opacity !== undefined && Number(cur.style.opacity) <= 0) return false;
        cur = cur.parentElement;
      }
      return true;
    }

    matches(selector) {
      return selector
        .split(",")
        .map((s) => s.trim())
        .some((part) => matchesSimpleSelector(this, part));
    }

    closest(selector) {
      let cur = this;
      while (cur && cur.nodeType === 1) {
        if (cur.matches(selector)) return cur;
        cur = cur.parentElement;
      }
      return null;
    }

    querySelectorAll(selector) {
      const out = [];
      const walk = (node) => {
        for (const c of node.childNodes) {
          if (c.nodeType === 1) {
            if (c.matches(selector)) out.push(c);
            walk(c);
          }
        }
      };
      walk(this);
      return out;
    }

    querySelector(selector) {
      return this.querySelectorAll(selector)[0] ?? null;
    }

    focus() {
      this.focusedCount += 1;
    }

    click() {
      this.clickedCount += 1;
    }

    dispatchEvent(ev) {
      this.dispatchedEvents.push(ev);
      return true;
    }
  }

  class MockInputElement extends MockElement {
    constructor(attrs = {}, opts = {}) {
      super("INPUT", attrs, opts);
    }
  }
  const protoInputSetCalls = [];
  Object.defineProperty(MockInputElement.prototype, "value", {
    configurable: true,
    get() {
      return this._value;
    },
    set(v) {
      protoInputSetCalls.push({ target: this, value: String(v) });
      this._value = String(v);
    },
  });

  class MockTextAreaElement extends MockElement {
    constructor(attrs = {}, opts = {}) {
      super("TEXTAREA", attrs, opts);
    }
  }
  Object.defineProperty(MockTextAreaElement.prototype, "value", {
    configurable: true,
    get() {
      return this._value;
    },
    set(v) {
      this._value = String(v);
    },
  });

  function matchesSimpleSelector(el, sel) {
    if (!sel) return false;
    if (sel === ":disabled") {
      return Boolean(el.disabled || el.closest("fieldset[disabled]"));
    }
    if (sel.startsWith("#")) {
      return el.id === sel.slice(1);
    }
    const m = sel.match(/^([a-z0-9*_-]+)?((?:\[[^\]]+\])*)$/i);
    if (!m) return false;
    const [, tagPart, attrPart] = m;
    if (tagPart && tagPart !== "*" && el.tagName !== tagPart.toUpperCase()) {
      return false;
    }
    if (attrPart) {
      const attrRegex = /\[([^\]=]+)(?:="([^"]*)")?\]/g;
      let am;
      while ((am = attrRegex.exec(attrPart)) !== null) {
        const [, attrName, attrVal] = am;
        if (attrVal === undefined) {
          if (!el.hasAttribute(attrName)) return false;
        } else if (el.getAttribute(attrName) !== attrVal) {
          return false;
        }
      }
    }
    return true;
  }

  const html = new MockElement("HTML");
  html.isConnected = true;
  html.scrollHeight = scrollHeight;
  const body = new MockElement("BODY");
  body.scrollHeight = scrollHeight;
  html.appendChild(body);

  let elementFromPointFn = null;
  const docListeners = new Map();
  const winListeners = new Map();

  const doc = {
    documentElement: html,
    body,
    title,
    createElement(tag) {
      const up = tag.toUpperCase();
      if (up === "INPUT") return new MockInputElement();
      if (up === "TEXTAREA") return new MockTextAreaElement();
      return new MockElement(up);
    },
    createTextNode(t) {
      return new MockText(t);
    },
    getElementById(id) {
      const walk = (n) => {
        if (n.nodeType === 1 && n.id === id) return n;
        for (const c of n.childNodes || []) {
          const hit = walk(c);
          if (hit) return hit;
        }
        return null;
      };
      return walk(html);
    },
    querySelectorAll(selector) {
      return html.querySelectorAll(selector);
    },
    querySelector(selector) {
      return html.querySelector(selector);
    },
    createTreeWalker(root, whatToShow) {
      const nodes = [];
      const walk = (n) => {
        for (const c of n.childNodes || []) {
          if (whatToShow === 4 && c.nodeType === 3) nodes.push(c);
          walk(c);
        }
      };
      walk(root);
      let idx = -1;
      return {
        nextNode() {
          idx += 1;
          return idx < nodes.length ? nodes[idx] : null;
        },
      };
    },
    createRange() {
      let selected = null;
      return {
        selectNodeContents(node) {
          selected = node;
        },
        getBoundingClientRect() {
          return (
            selected?.parentElement?.getBoundingClientRect?.() ?? {
              x: 0,
              y: 0,
              width: 0,
              height: 0,
              left: 0,
              top: 0,
              right: 0,
              bottom: 0,
            }
          );
        },
      };
    },
    elementFromPoint(x, y) {
      if (typeof elementFromPointFn === "function") {
        return elementFromPointFn(x, y);
      }
      let hit = null;
      const walk = (n) => {
        for (const c of n.childNodes || []) {
          if (c.nodeType !== 1) continue;
          if (c.tagName === "OPTION" || c.tagName === "OPTGROUP") continue;
          if (c.style.pointerEvents === "none") continue;
          if (!c.checkVisibility()) continue;
          const r = c.getBoundingClientRect();
          if (x >= r.left && x <= r.right && y >= r.top && y <= r.bottom) {
            hit = c;
          }
          if (c.tagName !== "SELECT") walk(c);
        }
      };
      walk(body);
      return hit;
    },
    addEventListener(type, fn) {
      if (!docListeners.has(type)) docListeners.set(type, new Set());
      docListeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      docListeners.get(type)?.delete(fn);
    },
    dispatchEvent(event) {
      for (const fn of Array.from(docListeners.get(event.type) || [])) fn(event);
    },
  };

  let parsedUrl = new URL(url);
  const loc = {
    get href() {
      return parsedUrl.href;
    },
    get origin() {
      return parsedUrl.origin;
    },
    setHref(next) {
      parsedUrl = new URL(next);
    },
  };

  const scrollCalls = [];
  let nowMs = 1000;
  const win = {
    document: doc,
    location: loc,
    innerWidth: width,
    innerHeight: height,
    scrollX: 0,
    scrollY: 0,
    scrollCalls,
    getComputedStyle(node) {
      return node?.style || {};
    },
    scrollBy(opts = {}) {
      scrollCalls.push({ method: "scrollBy", opts });
      const top = Number(opts.top ?? 0);
      const left = Number(opts.left ?? 0);
      const maxY = Math.max(0, Number(html.scrollHeight ?? 0) - win.innerHeight);
      win.scrollY = Math.max(0, Math.min(maxY, win.scrollY + top));
      win.scrollX = Math.max(0, win.scrollX + left);
    },
    scrollTo(opts = {}) {
      scrollCalls.push({ method: "scrollTo", opts });
      const top = Number(opts.top ?? 0);
      const left = Number(opts.left ?? 0);
      const maxY = Math.max(0, Number(html.scrollHeight ?? 0) - win.innerHeight);
      win.scrollY = Math.max(0, Math.min(maxY, top));
      win.scrollX = Math.max(0, left);
    },
    performance: {
      timeOrigin: 1730000000000.5,
      now: () => (nowMs += 5),
    },
    NodeFilter: { SHOW_TEXT: 4 },
    HTMLInputElement: MockInputElement,
    HTMLTextAreaElement: MockTextAreaElement,
    requestAnimationFrame: (cb) => setTimeout(() => cb(win.performance.now()), 0),
    addEventListener(type, fn) {
      if (!winListeners.has(type)) winListeners.set(type, new Set());
      winListeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      winListeners.get(type)?.delete(fn);
    },
    dispatchEvent(ev) {
      for (const fn of Array.from(winListeners.get(ev.type) || [])) fn(ev);
    },
  };

  function el(tag, attrs = {}, opts = {}, children = []) {
    const up = tag.toUpperCase();
    const node =
      up === "INPUT"
        ? new MockInputElement(attrs, opts)
        : up === "TEXTAREA"
          ? new MockTextAreaElement(attrs, opts)
          : new MockElement(up, attrs, opts);
    for (const c of children) {
      node.appendChild(typeof c === "string" ? new MockText(c) : c);
    }
    return node;
  }

  function mount() {
    globalThis.window = win;
    globalThis.document = doc;
    globalThis.location = loc;
    globalThis.performance = win.performance;
  }

  function unmount() {
    delete globalThis.window;
    delete globalThis.document;
    delete globalThis.location;
    delete globalThis.performance;
  }

  return {
    win,
    doc,
    body,
    loc,
    el,
    mount,
    unmount,
    protoInputSetCalls,
    getLastShadowRoot: () => lastCreatedShadowRoot,
    setElementFromPoint: (fn) => {
      elementFromPointFn = fn;
    },
  };
}

test("executeOrcaPageCommand is 100% self-contained when serialized for MV3 executeScript", async () => {
  const dom = createMockDom();
  dom.mount();
  try {
    const btn = dom.el("button", { id: "go" }, { rect: { x: 10, y: 10, width: 90, height: 30 } }, ["Launch"]);
    dom.body.appendChild(btn);

    const serialized = new Function(`return (${executeOrcaPageCommand.toString()});`)();
    const snap = await serialized("snapshot", {});
    assert.equal(snap.snapshot_epoch, 1);
    const clickAct = snap.actions.find((a) => a.kind === "click");
    assert.equal(clickAct.label, "Launch");

    const res = await serialized("act", {
      snapshot_epoch: snap.snapshot_epoch,
      origin: snap.origin,
      kind: "click",
      node_id: clickAct.node_id,
      page_key: snap.page_key,
      node_guard: snap.guards[String(clickAct.node_id)],
    });
    assert.equal(res.ok, true);
    assert.equal(btn.clickedCount, 1);
  } finally {
    dom.unmount();
  }
});

test("M4: sensitive inputs, sensitive autocomplete, and <label> wrapping file/password are blocked", async () => {
  const dom = createMockDom();
  dom.mount();
  try {
    const pw = dom.el(
      "input",
      { type: "password", name: "pw", "aria-label": "Secret Password" },
      { value: "super-secret-value", rect: { x: 10, y: 10, width: 200, height: 30 } },
    );
    const file = dom.el(
      "input",
      { id: "file-upload", type: "file", name: "upload", "aria-label": "Upload" },
      { value: "/etc/shadow", rect: { x: 10, y: 50, width: 200, height: 30 } },
    );
    const hidden = dom.el(
      "input",
      { type: "hidden", name: "csrf" },
      { value: "csrf-token-123", rect: { x: 10, y: 90, width: 200, height: 30 } },
    );
    // Custom file picker <label for="file-upload" role="button">
    const fileLabelFor = dom.el(
      "label",
      { for: "file-upload", role: "button" },
      { control: file, rect: { x: 10, y: 130, width: 150, height: 30 } },
      ["Choose Document"],
    );
    // Wrapping <label role="button"><input type="password"></label>
    const wrappedPwLabel = dom.el(
      "label",
      { role: "button" },
      { rect: { x: 10, y: 170, width: 150, height: 30 } },
      ["Reveal", dom.el("input", { type: "password" }, { value: "pw2" })],
    );
    // Child button inside <label> wrapping <input type="file">
    const nestedFileSpan = dom.el(
      "span",
      { role: "button" },
      { rect: { x: 15, y: 215, width: 120, height: 22 } },
      ["Attach File"],
    );
    const wrappedFileLabel = dom.el(
      "label",
      {},
      { rect: { x: 10, y: 210, width: 160, height: 30 } },
      [nestedFileSpan, dom.el("input", { type: "file" })],
    );
    // Sensitive autocomplete fields (defense-in-depth)
    const ccField = dom.el(
      "input",
      { type: "text", autocomplete: "billing cc-number", placeholder: "Card Number" },
      { value: "4111-1111-1111-1111", rect: { x: 10, y: 250, width: 200, height: 30 } },
    );
    const otpField = dom.el(
      "input",
      { type: "text", autocomplete: "one-time-code", placeholder: "2FA Code" },
      { value: "991122", rect: { x: 10, y: 290, width: 200, height: 30 } },
    );
    const curPwText = dom.el(
      "input",
      { type: "text", autocomplete: "current-password", placeholder: "Passphrase" },
      { value: "topsecret", rect: { x: 10, y: 330, width: 200, height: 30 } },
    );

    const email = dom.el(
      "input",
      { type: "email", name: "email", placeholder: "you@example.com" },
      { value: "orca@example.com", rect: { x: 10, y: 370, width: 200, height: 30 } },
    );

    for (const node of [
      pw,
      file,
      hidden,
      fileLabelFor,
      wrappedPwLabel,
      wrappedFileLabel,
      ccField,
      otpField,
      curPwText,
      email,
    ]) {
      dom.body.appendChild(node);
    }

    const snap = await snapshotPage();
    const serialized = JSON.stringify(snap);
    const interactiveJson = JSON.stringify({ actions: snap.actions, guards: snap.guards });

    // Secret input values must NEVER appear anywhere in the snapshot
    for (const secretVal of [
      "super-secret-value",
      "/etc/shadow",
      "csrf-token-123",
      "4111-1111-1111-1111",
      "991122",
      "topsecret",
    ]) {
      assert.ok(!serialized.includes(secretVal), `must not leak secret value ${secretVal}`);
    }

    // Unsafe inputs and <label>s wrapping/pointing to file/password must NEVER appear in actions or guards
    for (const blockedLabel of [
      "Choose Document",
      "Reveal",
      "Attach File",
      "Card Number",
      "2FA Code",
      "Passphrase",
      "Secret Password",
      "Upload",
    ]) {
      assert.ok(!interactiveJson.includes(blockedLabel), `must not expose unsafe target ${blockedLabel}`);
    }

    // Voice badges must also exclude all unsafe inputs and labels (only safe email gets badge #1)
    const badges = await showBadges(200);
    assert.equal(badges.count, 1);
    assert.equal(badges.badges[0].label, "you@example.com");
    await hideBadges();
    const freshSnap = await snapshotPage();

    // Only safe email input appears
    const interactive = freshSnap.actions.filter((a) => a.node_id !== null);
    assert.equal(interactive.length, 2);
    assert.equal(interactive[0].kind, "type_text");
    assert.equal(interactive[0].label, "you@example.com");

    // Forged handles to pw, fileLabelFor, and ccField all fail with permission_denied
    for (const [fakeId, target] of [
      [991, pw],
      [992, fileLabelFor],
      [993, ccField],
    ]) {
      dom.win.__orcaFast.nodes.set(fakeId, target);
      const forged = await actInPage({
        snapshot_epoch: freshSnap.snapshot_epoch,
        origin: freshSnap.origin,
        kind: "click",
        node_id: fakeId,
        page_key: freshSnap.page_key,
        node_guard: [],
      });
      assert.equal(forged.ok, false);
      assert.equal(forged.error.code, "permission_denied");
    }
  } finally {
    dom.unmount();
  }
});

test("H1: snapshot digests page_key/marker and caps field lengths on huge pages", async () => {
  const dom = createMockDom({ title: "T".repeat(2000) });
  dom.mount();
  try {
    // 400 form inputs with huge values + button with massive aria-label
    for (let i = 0; i < 400; i += 1) {
      dom.body.appendChild(
        dom.el(
          "input",
          { type: "text", name: `field_${i}` },
          { value: "V".repeat(1500), rect: { x: 10, y: 1000 + i * 2, width: 100, height: 20 } },
        ),
      );
    }
    const giantBtn = dom.el(
      "button",
      { "aria-label": "L".repeat(2000) },
      { rect: { x: 10, y: 10, width: 120, height: 30 } },
      ["Click"],
    );
    dom.body.appendChild(giantBtn);

    const snap = await snapshotPage();
    assert.equal(snap.title.length, 500);
    // page_key[6] is a fixed 64-hex SHA-256 digest of all 400 safe form values
    assert.match(snap.page_key[6], /^[0-9a-f]{64}$/);
    // marker[7], marker[8], marker[9] are fixed 64-hex digests (not raw duplicated arrays)
    assert.match(snap.marker[7], /^[0-9a-f]{64}$/);
    assert.match(snap.marker[8], /^[0-9a-f]{64}$/);
    assert.equal(snap.marker[9], snap.page_key[6]);
    const btnAct = snap.actions.find((a) => a.kind === "click");
    assert.equal(btnAct.label.length, 300);
    assert.ok(utf8JsonByteLength(snap) < 16 * 1024);
    assert.ok(utf8JsonByteLength(snap) < MAX_NATIVE_FRAME_BYTES);
  } finally {
    dom.unmount();
  }
});

test("accessible name priority, cycle protection, gridcell dedupe, and <=200 action cap", async () => {
  const dom = createMockDom();
  dom.mount();
  try {
    const lblA = dom.el("span", { id: "la", "aria-labelledby": "lb" }, {}, ["Alpha"]);
    const lblB = dom.el("span", { id: "lb", "aria-labelledby": "la" }, {}, ["Beta"]);
    const btnCycle = dom.el(
      "button",
      { "aria-labelledby": "la", "aria-label": "Ignored Label" },
      { rect: { x: 10, y: 10, width: 100, height: 30 } },
      ["Inner"],
    );
    dom.body.appendChild(lblA);
    dom.body.appendChild(lblB);
    dom.body.appendChild(btnCycle);

    const btnAria = dom.el(
      "button",
      { "aria-label": "Close Modal", title: "Title Fallback" },
      { rect: { x: 10, y: 50, width: 100, height: 30 } },
      ["X"],
    );
    dom.body.appendChild(btnAria);

    const lblEmail = dom.el("label", {}, {}, ["Work Email"]);
    const inpLabeled = dom.el(
      "input",
      { type: "text", placeholder: "Placeholder" },
      { labels: [lblEmail], rect: { x: 10, y: 90, width: 150, height: 30 } },
    );
    dom.body.appendChild(lblEmail);
    dom.body.appendChild(inpLabeled);

    const submitBtn = dom.el(
      "input",
      { type: "submit", value: "Save Changes" },
      { rect: { x: 10, y: 130, width: 100, height: 30 } },
    );
    dom.body.appendChild(submitBtn);

    const btnHiddenSpan = dom.el(
      "button",
      {},
      { rect: { x: 10, y: 170, width: 100, height: 30 } },
      [dom.el("span", { "aria-hidden": "true" }, {}, ["★"]), "Star Repo"],
    );
    dom.body.appendChild(btnHiddenSpan);

    const cellWithBtn = dom.el(
      "div",
      { role: "gridcell" },
      { rect: { x: 10, y: 210, width: 120, height: 30 } },
      [dom.el("button", {}, { rect: { x: 15, y: 215, width: 50, height: 20 } }, ["Row Action"])],
    );
    const plainCell = dom.el(
      "div",
      { role: "gridcell" },
      { rect: { x: 140, y: 210, width: 100, height: 30 } },
      ["Cell Value"],
    );
    dom.body.appendChild(cellWithBtn);
    dom.body.appendChild(plainCell);

    dom.body.appendChild(
      dom.el("button", { disabled: "" }, { rect: { x: 10, y: 250, width: 80, height: 30 } }, ["Disabled"]),
    );
    dom.body.appendChild(
      dom.el("button", { "aria-hidden": "true" }, { rect: { x: 10, y: 290, width: 80, height: 30 } }, ["Hidden"]),
    );
    dom.body.appendChild(
      dom.el("button", {}, { rect: { x: 10, y: 1500, width: 80, height: 30 } }, ["Below Fold"]),
    );

    const snap = await snapshotPage();
    const labels = snap.actions
      .filter((a) => a.node_id !== null)
      .map((a) => `${a.kind}:${a.role}:${a.label}`);
    assert.deepEqual(labels, [
      "click:button:Beta",
      "click:button:Close Modal",
      "type_text:textbox:Work Email",
      "click:textbox:Open Work Email",
      "click:button:Save Changes",
      "click:button:Star Repo",
      "click:button:Row Action",
      "click:gridcell:Cell Value",
    ]);

    const syntheticKinds = snap.actions.filter((a) => a.node_id === null).map((a) => a.kind);
    assert.deepEqual(syntheticKinds, ["scroll_down", "scroll_bottom", "wait"]);

    for (let i = 0; i < 210; i += 1) {
      dom.body.appendChild(
        dom.el(
          "button",
          {},
          { rect: { x: 300 + (i % 10) * 50, y: 10 + Math.floor(i / 10) * 25, width: 40, height: 20 } },
          [`B${i}`],
        ),
      );
    }
    dom.win.scrollY = 100;
    const cappedSnap = await snapshotPage({ max_elements: 250 });
    assert.equal(cappedSnap.actions.filter((a) => a.node_id !== null).length, 200);
    assert.equal(cappedSnap.omitted_actions, 18);
    assert.deepEqual(
      cappedSnap.actions.filter((a) => a.node_id === null).map((a) => a.kind),
      ["scroll_down", "scroll_bottom", "scroll_up", "scroll_top", "wait"],
    );
  } finally {
    dom.unmount();
  }
});

test("M5: verifyActionRequest fails closed on missing guards/marker and checks optional marker on SPA click", async () => {
  const dom = createMockDom();
  dom.mount();
  try {
    // Price summary lives OUTSIDE the button's container (common SPA layout)
    const priceBanner = dom.el("div", { id: "total" }, { rect: { x: 10, y: 10, width: 200, height: 24 } }, [
      "Total: $10.00",
    ]);
    const payBtn = dom.el(
      "button",
      {},
      { rect: { x: 10, y: 50, width: 120, height: 32 } },
      ["Pay Now"],
    );
    dom.body.appendChild(priceBanner);
    dom.body.appendChild(payBtn);

    const snap = await snapshotPage();
    const payAct = snap.actions.find((a) => a.label === "Pay Now");

    // 1. Missing page_key or node_guard on click FAILS CLOSED (stale_snapshot)
    const missingPageKey = await actInPage({
      snapshot_epoch: snap.snapshot_epoch,
      origin: snap.origin,
      kind: "click",
      node_id: payAct.node_id,
      node_guard: snap.guards[String(payAct.node_id)],
    });
    assert.equal(missingPageKey.ok, false);
    assert.equal(missingPageKey.error.code, "stale_snapshot");
    assert.equal(missingPageKey.error.stale, true);

    const missingNodeGuard = await actInPage({
      snapshot_epoch: snap.snapshot_epoch,
      origin: snap.origin,
      kind: "click",
      node_id: payAct.node_id,
      page_key: snap.page_key,
    });
    assert.equal(missingNodeGuard.ok, false);
    assert.equal(missingNodeGuard.error.code, "stale_snapshot");

    // 2. Missing marker on scroll_down FAILS CLOSED
    const missingMarkerScroll = await actInPage({
      snapshot_epoch: snap.snapshot_epoch,
      origin: snap.origin,
      kind: "scroll_down",
      delta_y: 560,
    });
    assert.equal(missingMarkerScroll.ok, false);
    assert.equal(missingMarkerScroll.error.code, "stale_snapshot");

    // 3. Out-of-container SPA text mutation ($10.00 -> $999.00) is CAUGHT when marker is passed on click!
    priceBanner.textContent = "Total: $999.00";
    const spaPriceChanged = await actInPage({
      snapshot_epoch: snap.snapshot_epoch,
      origin: snap.origin,
      kind: "click",
      node_id: payAct.node_id,
      page_key: snap.page_key,
      node_guard: snap.guards[String(payAct.node_id)],
      marker: snap.marker,
    });
    assert.equal(spaPriceChanged.ok, false);
    assert.equal(spaPriceChanged.error.code, "stale_snapshot");
    assert.equal(spaPriceChanged.error.stale, true);
    assert.equal(payBtn.clickedCount, 0);

    // 4. After fresh snapshot, click WITH matching marker succeeds
    const snap2 = await snapshotPage();
    const payAct2 = snap2.actions.find((a) => a.label === "Pay Now");
    const ok = await actInPage({
      snapshot_epoch: snap2.snapshot_epoch,
      origin: snap2.origin,
      kind: "click",
      node_id: payAct2.node_id,
      page_key: snap2.page_key,
      node_guard: snap2.guards[String(payAct2.node_id)],
      marker: snap2.marker,
    });
    assert.equal(ok.ok, true);
    assert.equal(payBtn.clickedCount, 1);
  } finally {
    dom.unmount();
  }
});

test("WeakMap/Map handle reuse, dead-node pruning, staleness guards, and click occlusion", async () => {
  const dom = createMockDom();
  dom.mount();
  try {
    const keepBtn = dom.el(
      "button",
      {},
      { rect: { x: 20, y: 20, width: 100, height: 32 } },
      [dom.el("span", {}, { rect: { x: 25, y: 25, width: 80, height: 20 } }, ["Submit"])],
    );
    const removeBtn = dom.el(
      "button",
      {},
      { rect: { x: 20, y: 70, width: 100, height: 32 } },
      ["Temporary"],
    );
    dom.body.appendChild(keepBtn);
    dom.body.appendChild(removeBtn);

    const s1 = await snapshotPage();
    const keepAction1 = s1.actions.find((a) => a.label === "Submit");
    const tempAction1 = s1.actions.find((a) => a.label === "Temporary");
    assert.equal(s1.snapshot_epoch, 1);

    const fresh1 = await checkFreshInPage({
      snapshot_epoch: s1.snapshot_epoch,
      origin: s1.origin,
      kind: "click",
      node_id: keepAction1.node_id,
      page_key: s1.page_key,
      node_guard: s1.guards[String(keepAction1.node_id)],
    });
    assert.deepEqual(fresh1, { fresh: true, reason: null });
    assert.equal(dom.win.__orcaFast.epoch, 1);

    removeBtn.remove();
    const s2 = await snapshotPage();
    assert.equal(s2.snapshot_epoch, 2);
    const keepAction2 = s2.actions.find((a) => a.label === "Submit");
    assert.equal(keepAction2.node_id, keepAction1.node_id);
    assert.equal(dom.win.__orcaFast.nodes.has(tempAction1.node_id), false);

    const staleEpoch = await actInPage({
      snapshot_epoch: 1,
      origin: s2.origin,
      kind: "click",
      node_id: keepAction2.node_id,
      page_key: s2.page_key,
      node_guard: s2.guards[String(keepAction2.node_id)],
    });
    assert.equal(staleEpoch.ok, false);
    assert.equal(staleEpoch.error.code, "stale_snapshot");
    assert.equal(staleEpoch.error.stale, true);

    const wrongOrigin = await actInPage({
      snapshot_epoch: s2.snapshot_epoch,
      origin: "https://evil.example",
      kind: "click",
      node_id: keepAction2.node_id,
      page_key: s2.page_key,
      node_guard: s2.guards[String(keepAction2.node_id)],
    });
    assert.equal(wrongOrigin.ok, false);
    assert.equal(wrongOrigin.error.code, "stale_snapshot");

    keepBtn.childNodes[0].textContent = "Delete Everything";
    const guardChanged = await actInPage({
      snapshot_epoch: s2.snapshot_epoch,
      origin: s2.origin,
      kind: "click",
      node_id: keepAction2.node_id,
      page_key: s2.page_key,
      node_guard: s2.guards[String(keepAction2.node_id)],
    });
    assert.equal(guardChanged.ok, false);
    assert.equal(guardChanged.error.code, "stale_snapshot");
    assert.equal(keepBtn.clickedCount, 0);

    const s3 = await snapshotPage();
    const act3 = s3.actions.find((a) => a.node_id === keepAction2.node_id);
    const overlay = dom.el("div", { id: "modal-cover" }, { rect: { x: 0, y: 0, width: 1280, height: 800 } });
    dom.body.appendChild(overlay);
    dom.setElementFromPoint(() => overlay);

    const occludedFresh = await checkFreshInPage({
      snapshot_epoch: s3.snapshot_epoch,
      origin: s3.origin,
      kind: "click",
      node_id: act3.node_id,
      page_key: s3.page_key,
      node_guard: s3.guards[String(act3.node_id)],
    });
    assert.deepEqual(occludedFresh, { fresh: false, reason: "target_occluded" });

    const occludedAct = await actInPage({
      snapshot_epoch: s3.snapshot_epoch,
      origin: s3.origin,
      kind: "click",
      node_id: act3.node_id,
      page_key: s3.page_key,
      node_guard: s3.guards[String(act3.node_id)],
    });
    assert.equal(occludedAct.ok, false);
    assert.equal(occludedAct.error.code, "target_occluded");
    assert.equal(occludedAct.error.stale, true);
    assert.equal(keepBtn.clickedCount, 0);

    dom.setElementFromPoint(() => keepBtn.childNodes[0]);
    const okClick = await actInPage({
      snapshot_epoch: s3.snapshot_epoch,
      origin: s3.origin,
      kind: "click",
      node_id: act3.node_id,
      page_key: s3.page_key,
      node_guard: s3.guards[String(act3.node_id)],
    });
    assert.equal(okClick.ok, true);
    assert.equal(okClick.result.executed_kind, "click");
    assert.equal(keepBtn.clickedCount, 1);
    assert.deepEqual(
      keepBtn.dispatchedEvents.map((e) => e.type),
      ["pointerdown", "mousedown", "pointerup", "mouseup"],
    );
  } finally {
    dom.unmount();
  }
});

test("React-safe type_text, native <select> option validation, and scroll_down", async () => {
  const dom = createMockDom();
  dom.mount();
  try {
    const searchInput = dom.el(
      "input",
      { type: "search", "aria-label": "Query" },
      { value: "", rect: { x: 10, y: 10, width: 200, height: 30 } },
    );
    let shadowedCalled = false;
    Object.defineProperty(searchInput, "value", {
      configurable: true,
      get() {
        return this._value;
      },
      set() {
        shadowedCalled = true;
      },
    });

    const countrySelect = dom.el(
      "select",
      { "aria-label": "Country" },
      { rect: { x: 10, y: 60, width: 200, height: 30 }, selectedIndex: 0, value: "us" },
      [
        dom.el("option", { value: "us" }, { selected: true }, ["United States"]),
        dom.el("option", { value: "ca" }, {}, ["Canada"]),
        dom.el("option", { value: "xx", disabled: "" }, {}, ["Disabled Country"]),
        dom.el("optgroup", { disabled: "", label: "Archived" }, {}, [
          dom.el("option", { value: "old" }, {}, ["Old Region"]),
        ]),
      ],
    );
    dom.body.appendChild(searchInput);
    dom.body.appendChild(countrySelect);

    const snap = await snapshotPage();
    const selectActions = snap.actions.filter((a) => a.kind === "select");
    assert.equal(selectActions.length, 1);
    assert.equal(selectActions[0].option_value, "ca");
    assert.equal(selectActions[0].current_value, "United States");

    const typeAction = snap.actions.find((a) => a.kind === "type_text");
    // Missing page_key/node_guard on type_text fails closed
    const missingGuardType = await actInPage({
      snapshot_epoch: snap.snapshot_epoch,
      origin: snap.origin,
      kind: "type_text",
      node_id: typeAction.node_id,
      text: "hello orca",
      marker: snap.marker,
    });
    assert.equal(missingGuardType.ok, false);
    assert.equal(missingGuardType.error.code, "stale_snapshot");

    // Full guarded type_text succeeds using prototype setter
    const typed = await actInPage({
      snapshot_epoch: snap.snapshot_epoch,
      origin: snap.origin,
      kind: "type_text",
      node_id: typeAction.node_id,
      text: "hello orca",
      page_key: snap.page_key,
      node_guard: snap.guards[String(typeAction.node_id)],
      marker: snap.marker,
    });
    assert.equal(typed.ok, true);
    assert.equal(shadowedCalled, false);
    assert.equal(dom.protoInputSetCalls.length, 1);
    assert.equal(searchInput.value, "hello orca");
    assert.deepEqual(
      searchInput.dispatchedEvents.map((e) => e.type),
      ["input", "change"],
    );

    const snap2 = await snapshotPage();
    const selAct = snap2.actions.find((a) => a.kind === "select");

    for (const badOpt of ["xx", "old", "nonexistent"]) {
      const badRes = await actInPage({
        snapshot_epoch: snap2.snapshot_epoch,
        origin: snap2.origin,
        kind: "select",
        node_id: selAct.node_id,
        option_value: badOpt,
        page_key: snap2.page_key,
        node_guard: snap2.guards[String(selAct.node_id)],
      });
      assert.equal(badRes.ok, false);
      assert.equal(badRes.error.code, "invalid_option");
      assert.equal(badRes.error.stale, false);
    }

    const goodSel = await actInPage({
      snapshot_epoch: snap2.snapshot_epoch,
      origin: snap2.origin,
      kind: "select",
      node_id: selAct.node_id,
      option_value: "ca",
      page_key: snap2.page_key,
      node_guard: snap2.guards[String(selAct.node_id)],
    });
    assert.equal(goodSel.ok, true);
    assert.equal(countrySelect.value, "ca");
    assert.equal(countrySelect.selectedIndex, 1);
    assert.deepEqual(
      countrySelect.dispatchedEvents.map((e) => e.type),
      ["input", "change"],
    );

    const snap3 = await snapshotPage();
    const scrolled = await actInPage({
      snapshot_epoch: snap3.snapshot_epoch,
      origin: snap3.origin,
      kind: "scroll_down",
      delta_y: 560,
      marker: snap3.marker,
    });
    assert.equal(scrolled.ok, true);
    assert.equal(dom.win.scrollY, 560);
  } finally {
    dom.unmount();
  }
});

test("H2 & L6: closed Shadow DOM badges enforce inspect_badge bindings and fail closed on DOM mutation", async () => {
  const dom = createMockDom();
  dom.mount();
  try {
    const xssBtn = dom.el(
      "button",
      {},
      { rect: { x: 20, y: 20, width: 140, height: 30 } },
      ["<img src=x onerror=alert(1)>"],
    );
    const editBox = dom.el(
      "input",
      { type: "text", placeholder: "Message" },
      { rect: { x: 20, y: 70, width: 200, height: 30 } },
    );
    const pw = dom.el(
      "input",
      { type: "password", placeholder: "Secret" },
      { rect: { x: 20, y: 120, width: 200, height: 30 } },
    );
    dom.body.appendChild(xssBtn);
    dom.body.appendChild(editBox);
    dom.body.appendChild(pw);

    const shown = await showBadges(200);
    assert.equal(shown.count, 2);
    assert.equal(shown.badges[0].num, 1);
    assert.equal(shown.badges[0].kind, "click");
    assert.equal(shown.badges[1].num, 2);
    assert.equal(shown.badges[1].kind, "type_text");

    // L6: Shadow DOM MUST be closed (host.shadowRoot === null so page JS cannot tamper!)
    const root = dom.doc.getElementById("orca-voice-badges-root");
    assert.ok(root);
    assert.equal(root.style.pointerEvents, "none");
    assert.equal(root.shadowRoot, null);
    const closedRoot = dom.getLastShadowRoot();
    assert.equal(closedRoot.mode, "closed");
    const pills = closedRoot.childNodes[1].childNodes;
    assert.equal(pills.length, 2);
    assert.equal(pills[0].textContent, "1");
    assert.equal(pills[1].textContent, "2");
    assert.equal(pills[0].childNodes.length, 1);
    assert.equal(pills[0].childNodes[0].nodeType, 3);

    // H2: click_badge WITHOUT inspect_badge bindings MUST fail closed!
    const unbound = await clickBadge(1);
    assert.equal(unbound.ok, false);
    assert.equal(unbound.error.code, "stale_snapshot");
    assert.equal(unbound.error.stale, true);
    assert.equal(xssBtn.clickedCount, 0);

    // H2: inspect_badge returns exact binding contract
    const inspected = await inspectBadge(1);
    assert.equal(inspected.ok, true);
    assert.equal(inspected.result.num, 1);
    assert.equal(inspected.result.origin, "https://example.com");
    assert.equal(inspected.result.href, "https://example.com/app");
    assert.equal(inspected.result.snapshot_epoch, shown.snapshot_epoch);
    assert.ok(Array.isArray(inspected.result.page_key));
    assert.ok(Array.isArray(inspected.result.node_guard));

    // H2: Mutating the badged button text between inspect_badge and click_badge MUST fail closed!
    xssBtn.textContent = "Confirm Wire Transfer";
    const mutatedClick = await clickBadge({
      num: 1,
      snapshot_epoch: inspected.result.snapshot_epoch,
      origin: inspected.result.origin,
      page_key: inspected.result.page_key,
      node_guard: inspected.result.node_guard,
    });
    assert.equal(mutatedClick.ok, false);
    assert.equal(mutatedClick.error.code, "stale_snapshot");
    assert.equal(mutatedClick.error.stale, true);
    assert.equal(xssBtn.clickedCount, 0);

    // Re-show badges cleanly, inspect, test occlusion, then valid bound click
    await showBadges(200);
    const insp2 = await inspectBadge(1);
    assert.equal(insp2.ok, true);
    assert.equal(insp2.result.label, "Confirm Wire Transfer");

    const blocker = dom.el("div", { id: "blocker" }, { rect: { x: 0, y: 0, width: 500, height: 500 } });
    dom.body.appendChild(blocker);
    dom.setElementFromPoint(() => blocker);
    const occluded = await clickBadge({
      num: 1,
      snapshot_epoch: insp2.result.snapshot_epoch,
      origin: insp2.result.origin,
      page_key: insp2.result.page_key,
      node_guard: insp2.result.node_guard,
    });
    assert.equal(occluded.ok, false);
    assert.equal(occluded.error.code, "target_occluded");
    assert.equal(xssBtn.clickedCount, 0);

    blocker.remove();
    dom.setElementFromPoint(null);
    const clicked = await clickBadge({
      num: 1,
      snapshot_epoch: insp2.result.snapshot_epoch,
      origin: insp2.result.origin,
      page_key: insp2.result.page_key,
      node_guard: insp2.result.node_guard,
    });
    assert.equal(clicked.ok, true);
    assert.equal(clicked.result.clicked, true);
    assert.equal(clicked.result.num, 1);
    assert.equal(xssBtn.clickedCount, 1);
    assert.equal(dom.doc.getElementById("orca-voice-badges-root"), null);
    assert.equal(dom.win.__orcaFast.badges, null);

    // Show badges again -> inspect badge #2 -> bound clickBadge focuses editable input & hides badges
    await showBadges(200);
    const inspEdit = await inspectBadge(2);
    assert.equal(inspEdit.ok, true);
    const focused = await clickBadge({
      num: 2,
      snapshot_epoch: inspEdit.result.snapshot_epoch,
      origin: inspEdit.result.origin,
      page_key: inspEdit.result.page_key,
      node_guard: inspEdit.result.node_guard,
    });
    assert.equal(focused.ok, true);
    assert.equal(focused.result.num, 2);
    assert.equal(editBox.focusedCount, 1);
    assert.equal(editBox.clickedCount, 0);
    assert.equal(dom.doc.getElementById("orca-voice-badges-root"), null);

    // Auto-hide on scroll and pagehide
    await showBadges(200);
    assert.ok(dom.doc.getElementById("orca-voice-badges-root"));
    dom.win.dispatchEvent({ type: "scroll" });
    assert.equal(dom.doc.getElementById("orca-voice-badges-root"), null);

    await showBadges(200);
    assert.ok(dom.doc.getElementById("orca-voice-badges-root"));
    dom.win.dispatchEvent({ type: "pagehide" });
    assert.equal(dom.doc.getElementById("orca-voice-badges-root"), null);

    const hidden = await hideBadges();
    assert.deepEqual(hidden, { hidden: true });
  } finally {
    dom.unmount();
  }
});

test("TreeWalker visible text cap, contenteditable safe typing, and marker staleness", async () => {
  const dom = createMockDom();
  dom.mount();
  try {
    dom.body.appendChild(
      dom.el("p", {}, { rect: { x: 10, y: 10, width: 300, height: 24 } }, ["Visible headline text"]),
    );
    dom.body.appendChild(
      dom.el("script", {}, { rect: { x: 10, y: 40, width: 300, height: 24 } }, ["var secret = 1;"]),
    );
    dom.body.appendChild(
      dom.el("style", {}, { rect: { x: 10, y: 70, width: 300, height: 24 } }, [".x { color: red; }"]),
    );
    dom.body.appendChild(
      dom.el("p", { "aria-hidden": "true" }, { rect: { x: 10, y: 100, width: 300, height: 24 } }, ["Hidden aria text"]),
    );
    dom.body.appendChild(
      dom.el("p", {}, { rect: { x: 10, y: 1200, width: 300, height: 24 } }, ["Offscreen footer text"]),
    );
    const editor = dom.el(
      "div",
      { contenteditable: "true", "aria-label": "Notes" },
      { rect: { x: 10, y: 140, width: 300, height: 60 } },
      ["Initial"],
    );
    dom.body.appendChild(editor);

    const snap = await snapshotPage({ max_text_chars: 24 });
    assert.ok(snap.text.length <= 24);
    assert.ok(snap.text.startsWith("Visible headline text"));
    assert.ok(!snap.text.includes("secret"));
    assert.ok(!snap.text.includes(".x"));
    assert.ok(!snap.text.includes("Hidden aria"));
    assert.ok(!snap.text.includes("Offscreen"));

    const editAct = snap.actions.find((a) => a.kind === "type_text" && a.label === "Notes");
    assert.ok(editAct);

    const fresh = await checkFreshInPage({
      snapshot_epoch: snap.snapshot_epoch,
      origin: snap.origin,
      kind: "type_text",
      node_id: editAct.node_id,
      page_key: snap.page_key,
      node_guard: snap.guards[String(editAct.node_id)],
      marker: snap.marker,
    });
    assert.deepEqual(fresh, { fresh: true, reason: null });

    const typed = await actInPage({
      snapshot_epoch: snap.snapshot_epoch,
      origin: snap.origin,
      kind: "type_text",
      node_id: editAct.node_id,
      text: "<b>plain</b>",
      page_key: snap.page_key,
      node_guard: snap.guards[String(editAct.node_id)],
      marker: snap.marker,
    });
    assert.equal(typed.ok, true);
    assert.equal(editor.textContent, "<b>plain</b>");
    assert.equal(editor.childNodes.length, 1);
    assert.equal(editor.childNodes[0].nodeType, 3);
    assert.deepEqual(
      editor.dispatchedEvents.map((e) => e.type),
      ["input", "change"],
    );

    const staleMarker = await actInPage({
      snapshot_epoch: snap.snapshot_epoch,
      origin: snap.origin,
      kind: "type_text",
      node_id: editAct.node_id,
      text: "second",
      page_key: snap.page_key,
      node_guard: snap.guards[String(editAct.node_id)],
      marker: snap.marker,
    });
    assert.equal(staleMarker.ok, false);
    assert.equal(staleMarker.error.code, "stale_snapshot");
    assert.equal(staleMarker.error.stale, true);
  } finally {
    dom.unmount();
  }
});

test("M2.5: open Shadow DOM button discovery (<devsite-copy-button>) and shadow-aware click occlusion", async () => {
  const dom = createMockDom({ url: "https://cloud.google.com/docs/quickstart" });
  dom.mount();
  try {
    // Host Web Component with open Shadow DOM containing a Copy button + nested SVG icon + unsafe password
    const copyHost = dom.el(
      "devsite-copy-button",
      {},
      { rect: { x: 400, y: 120, width: 44, height: 32 } },
    );
    const copyShadow = copyHost.attachShadow({ mode: "open" });
    const iconSpan = dom.el("span", { "aria-hidden": "true" }, { rect: { x: 410, y: 126, width: 20, height: 20 } }, [
      "📋",
    ]);
    const innerCopyBtn = dom.el(
      "button",
      { "aria-label": "Copy code sample" },
      { rect: { x: 400, y: 120, width: 44, height: 32 } },
      [iconSpan],
    );
    const shadowPassword = dom.el(
      "input",
      { type: "password", "aria-label": "Shadow Secret" },
      { value: "shadow-pw-secret", rect: { x: 400, y: 170, width: 120, height: 28 } },
    );
    copyShadow.appendChild(innerCopyBtn);
    copyShadow.appendChild(shadowPassword);

    // Nested 2-level open Shadow DOM button
    const outerHost = dom.el("ytd-masthead", {}, { rect: { x: 20, y: 20, width: 300, height: 40 } });
    const outerShadow = outerHost.attachShadow({ mode: "open" });
    const innerHost = dom.el("yt-button-shape", {}, { rect: { x: 30, y: 24, width: 90, height: 32 } });
    const innerShadow = innerHost.attachShadow({ mode: "open" });
    const ytBtn = dom.el("button", {}, { rect: { x: 30, y: 24, width: 90, height: 32 } }, ["Search"]);
    innerShadow.appendChild(ytBtn);
    outerShadow.appendChild(innerHost);

    dom.body.appendChild(outerHost);
    dom.body.appendChild(copyHost);

    // Run through serialized MV3 function to guarantee 100% self-containment
    const serialized = new Function(`return (${executeOrcaPageCommand.toString()});`)();
    const snap = await serialized("snapshot", {});

    const copyAct = snap.actions.find((a) => a.label === "Copy code sample");
    const ytAct = snap.actions.find((a) => a.label === "Search");
    assert.ok(copyAct, "expected button inside <devsite-copy-button> shadowRoot to be discovered");
    assert.ok(ytAct, "expected button inside nested <ytd-masthead>/<yt-button-shape> shadowRoot to be discovered");
    assert.ok(!JSON.stringify(snap).includes("shadow-pw-secret"), "password inside shadowRoot must never leak");
    assert.ok(!snap.actions.some((a) => a.label === "Shadow Secret"));

    // Click inside open Shadow DOM: doc.elementFromPoint returns copyHost -> shadowRoot.elementFromPoint returns iconSpan
    const clickRes = await serialized("act", {
      snapshot_epoch: snap.snapshot_epoch,
      origin: snap.origin,
      kind: "click",
      node_id: copyAct.node_id,
      page_key: snap.page_key,
      node_guard: snap.guards[String(copyAct.node_id)],
    });
    assert.equal(clickRes.ok, true);
    assert.equal(innerCopyBtn.clickedCount, 1);

    // Nested shadow button click also passes deepElementFromPoint + containsDeep
    const snap2 = await serialized("snapshot", {});
    const ytAct2 = snap2.actions.find((a) => a.label === "Search");
    const ytClick = await serialized("act", {
      snapshot_epoch: snap2.snapshot_epoch,
      origin: snap2.origin,
      kind: "click",
      node_id: ytAct2.node_id,
      page_key: snap2.page_key,
      node_guard: snap2.guards[String(ytAct2.node_id)],
    });
    assert.equal(ytClick.ok, true);
    assert.equal(ytBtn.clickedCount, 1);

    // Real occlusion over a shadow button MUST still fail closed with target_occluded
    const snap3 = await serialized("snapshot", {});
    const copyAct3 = snap3.actions.find((a) => a.label === "Copy code sample");
    const modalCover = dom.el("div", { id: "modal" }, { rect: { x: 0, y: 0, width: 1280, height: 800 } });
    dom.body.appendChild(modalCover);
    dom.setElementFromPoint(() => modalCover);

    const occluded = await serialized("act", {
      snapshot_epoch: snap3.snapshot_epoch,
      origin: snap3.origin,
      kind: "click",
      node_id: copyAct3.node_id,
      page_key: snap3.page_key,
      node_guard: snap3.guards[String(copyAct3.node_id)],
    });
    assert.equal(occluded.ok, false);
    assert.equal(occluded.error.code, "target_occluded");
    assert.equal(innerCopyBtn.clickedCount, 1);
  } finally {
    dom.unmount();
  }
});

test("M2.5: nearby heading and code-block context disambiguates identical generic Copy buttons", async () => {
  const dom = createMockDom({ url: "https://cloud.google.com/docs/setup" });
  dom.mount();
  try {
    // Section 1 with heading + <devsite-copy-button> open shadow DOM
    const sec1 = dom.el("section", {}, { rect: { x: 20, y: 20, width: 700, height: 150 } }, [
      dom.el("h2", {}, { rect: { x: 20, y: 20, width: 400, height: 28 } }, ["Install the gcloud CLI"]),
      dom.el("p", {}, { rect: { x: 20, y: 52, width: 400, height: 20 } }, ["Download the installer."]),
    ]);
    const code1 = dom.el("devsite-code", {}, { rect: { x: 20, y: 80, width: 600, height: 60 } });
    const copyHost1 = dom.el("devsite-copy-button", {}, { rect: { x: 560, y: 84, width: 50, height: 28 } });
    const shadow1 = copyHost1.attachShadow({ mode: "open" });
    shadow1.appendChild(dom.el("button", {}, { rect: { x: 560, y: 84, width: 50, height: 28 } }, ["Copy"]));
    code1.appendChild(copyHost1);
    code1.appendChild(
      dom.el("pre", {}, { rect: { x: 20, y: 84, width: 520, height: 48 } }, [
        dom.el("code", {}, { rect: { x: 20, y: 84, width: 520, height: 48 } }, ["curl https://sdk.cloud.google.com | bash"]),
      ]),
    );
    sec1.appendChild(code1);

    // Section 2 with different heading + second identical "Copy" button
    const sec2 = dom.el("section", {}, { rect: { x: 20, y: 200, width: 700, height: 150 } }, [
      dom.el("h2", {}, { rect: { x: 20, y: 200, width: 400, height: 28 } }, ["Enable supported products"]),
    ]);
    const code2 = dom.el("devsite-code", {}, { rect: { x: 20, y: 240, width: 600, height: 60 } });
    const copyHost2 = dom.el("devsite-copy-button", {}, { rect: { x: 560, y: 244, width: 50, height: 28 } });
    const shadow2 = copyHost2.attachShadow({ mode: "open" });
    shadow2.appendChild(dom.el("button", {}, { rect: { x: 560, y: 244, width: 50, height: 28 } }, ["Copy"]));
    code2.appendChild(copyHost2);
    code2.appendChild(
      dom.el("pre", {}, { rect: { x: 20, y: 244, width: 520, height: 48 } }, [
        dom.el("code", {}, { rect: { x: 20, y: 244, width: 520, height: 48 } }, [
          "gcloud services enable aiplatform.googleapis.com",
        ]),
      ]),
    );
    sec2.appendChild(code2);

    // Standalone code block without a section heading -> falls back to first 40 chars of <pre><code>
    const standalone = dom.el("div", {}, { rect: { x: 20, y: 380, width: 600, height: 60 } }, [
      dom.el("button", {}, { rect: { x: 560, y: 384, width: 50, height: 28 } }, ["Copy"]),
      dom.el("pre", {}, { rect: { x: 20, y: 384, width: 520, height: 48 } }, [
        dom.el("code", {}, { rect: { x: 20, y: 384, width: 520, height: 48 } }, [
          "export GOOGLE_CLOUD_PROJECT=my-very-long-project-id-example",
        ]),
      ]),
    ]);

    // Dialog Close button -> picks dialog heading/aria-label
    const dlg = dom.el(
      "dialog",
      { "aria-label": "Confirm Region Settings" },
      { rect: { x: 20, y: 460, width: 300, height: 80 } },
      [dom.el("button", {}, { rect: { x: 250, y: 470, width: 50, height: 28 } }, ["Close"])],
    );

    // Long descriptive button (>16 chars and not generic) gets context: null
    const specificBtn = dom.el(
      "button",
      {},
      { rect: { x: 20, y: 560, width: 260, height: 32 } },
      ["Download Release Notes PDF"],
    );

    for (const node of [sec1, sec2, standalone, dlg, specificBtn]) {
      dom.body.appendChild(node);
    }

    const snap = await snapshotPage();
    const copyActions = snap.actions.filter((a) => a.label === "Copy");
    assert.equal(copyActions.length, 3);
    assert.equal(copyActions[0].context, "Install the gcloud CLI");
    assert.equal(copyActions[1].context, "Enable supported products");
    assert.equal(copyActions[2].context, "export GOOGLE_CLOUD_PROJECT=my-very-long");
    assert.ok(copyActions[2].context.length <= 40);

    const closeAct = snap.actions.find((a) => a.label === "Close");
    assert.equal(closeAct.context, "Confirm Region Settings");

    const specificAct = snap.actions.find((a) => a.label === "Download Release Notes PDF");
    assert.equal(specificAct.context, null);
  } finally {
    dom.unmount();
  }
});

test("M2.5: smooth scroll_top/scroll_bottom, inner scroll container fallback, and rich viewport metadata", async () => {
  // Part A: Root document scrolling with smooth behavior and scroll_pct / at_top / at_bottom
  const dom = createMockDom({ width: 1280, height: 800, scrollHeight: 3200 });
  dom.mount();
  try {
    dom.body.appendChild(dom.el("button", {}, { rect: { x: 20, y: 20, width: 80, height: 30 } }, ["Top"]));

    const sTop = await snapshotPage();
    assert.equal(sTop.viewport.scroll_pct, 0);
    assert.equal(sTop.viewport.at_top, true);
    assert.equal(sTop.viewport.at_bottom, false);
    assert.deepEqual(
      sTop.actions.filter((a) => a.node_id === null).map((a) => a.kind),
      ["scroll_down", "scroll_bottom", "wait"],
    );

    // Fail-closed: scroll_bottom without marker is rejected
    const noMarker = await actInPage({
      snapshot_epoch: sTop.snapshot_epoch,
      origin: sTop.origin,
      kind: "scroll_bottom",
    });
    assert.equal(noMarker.ok, false);
    assert.equal(noMarker.error.code, "stale_snapshot");

    // Smooth scroll_bottom
    const toBottom = await actInPage({
      snapshot_epoch: sTop.snapshot_epoch,
      origin: sTop.origin,
      kind: "scroll_bottom",
      marker: sTop.marker,
    });
    assert.equal(toBottom.ok, true);
    assert.equal(toBottom.result.executed_kind, "scroll_bottom");
    assert.equal(dom.win.scrollY, 2400);
    assert.equal(dom.win.scrollCalls[dom.win.scrollCalls.length - 1].method, "scrollTo");
    assert.equal(dom.win.scrollCalls[dom.win.scrollCalls.length - 1].opts.behavior, "smooth");

    const sBottom = await snapshotPage();
    assert.equal(sBottom.viewport.scroll_pct, 100);
    assert.equal(sBottom.viewport.at_top, false);
    assert.equal(sBottom.viewport.at_bottom, true);
    assert.deepEqual(
      sBottom.actions.filter((a) => a.node_id === null).map((a) => a.kind),
      ["scroll_up", "scroll_top", "wait"],
    );

    // Smooth scroll_top back to 0
    const toTop = await actInPage({
      snapshot_epoch: sBottom.snapshot_epoch,
      origin: sBottom.origin,
      kind: "scroll_top",
      marker: sBottom.marker,
    });
    assert.equal(toTop.ok, true);
    assert.equal(toTop.result.executed_kind, "scroll_top");
    assert.equal(dom.win.scrollY, 0);
    assert.equal(dom.win.scrollCalls[dom.win.scrollCalls.length - 1].opts.top, 0);
    assert.equal(dom.win.scrollCalls[dom.win.scrollCalls.length - 1].opts.behavior, "smooth");
  } finally {
    dom.unmount();
  }

  // Part B: Non-scrolling SPA root -> inner scrollable container (<devsite-content>)
  const spaDom = createMockDom({ width: 1280, height: 800, scrollHeight: 800 });
  spaDom.mount();
  try {
    // Small sidebar scroller (<25% viewport area) must NOT beat main inner scroller
    const sidebar = spaDom.el(
      "aside",
      {},
      {
        style: { overflowY: "auto" },
        rect: { x: 0, y: 0, width: 200, height: 800 }, // 160k < 256k (25% of 1.024M)
        scrollHeight: 4000,
        clientHeight: 800,
      },
    );
    const mainScroller = spaDom.el(
      "devsite-content",
      {},
      {
        style: { overflowY: "auto" },
        rect: { x: 220, y: 60, width: 1000, height: 740 }, // 740k >= 256k
        scrollHeight: 2740,
        clientHeight: 740,
      },
    );
    spaDom.body.appendChild(sidebar);
    spaDom.body.appendChild(mainScroller);

    const s1 = await snapshotPage();
    assert.equal(s1.viewport.scroll_y, 0);
    assert.equal(s1.viewport.scroll_height, 2740);
    assert.equal(s1.viewport.scroll_pct, 0);
    assert.equal(s1.viewport.at_top, true);
    assert.equal(s1.viewport.at_bottom, false);

    // Smooth scroll_down scrolls inner container, NOT window
    const downRes = await actInPage({
      snapshot_epoch: s1.snapshot_epoch,
      origin: s1.origin,
      kind: "scroll_down",
      marker: s1.marker,
    });
    assert.equal(downRes.ok, true);
    assert.equal(spaDom.win.scrollY, 0);
    assert.equal(mainScroller.scrollTop, Math.round(800 * 0.78));
    assert.equal(mainScroller.scrollCalls[0].opts.behavior, "smooth");

    const sMid = await snapshotPage();
    assert.equal(sMid.viewport.scroll_y, Math.round(800 * 0.78));
    assert.equal(sMid.viewport.scroll_pct, Math.round((mainScroller.scrollTop / 2000) * 100));
    assert.equal(sMid.viewport.at_top, false);
    assert.equal(sMid.viewport.at_bottom, false);

    // Smooth scroll_bottom reaches end of inner container
    const bottomRes = await actInPage({
      snapshot_epoch: sMid.snapshot_epoch,
      origin: sMid.origin,
      kind: "scroll_bottom",
      marker: sMid.marker,
    });
    assert.equal(bottomRes.ok, true);
    assert.equal(mainScroller.scrollTop, 2000);

    const sEnd = await snapshotPage();
    assert.equal(sEnd.viewport.at_bottom, true);
    assert.equal(sEnd.viewport.scroll_pct, 100);
    assert.deepEqual(
      sEnd.actions.filter((a) => a.node_id === null).map((a) => a.kind),
      ["scroll_up", "scroll_top", "wait"],
    );
  } finally {
    spaDom.unmount();
  }
});

test("M2.5: set_indicator uses closed Shadow DOM, textContent-only, target highlight, and clean teardown", async () => {
  const dom = createMockDom();
  dom.mount();
  try {
    const targetBtn = dom.el(
      "button",
      { id: "copy-btn" },
      { rect: { x: 120, y: 240, width: 88, height: 34 } },
      ["Copy"],
    );
    dom.body.appendChild(targetBtn);

    const snap = await snapshotPage();
    const copyAct = snap.actions.find((a) => a.label === "Copy");

    const onRes = await setIndicator({
      active: true,
      label: "<img src=x onerror=alert(1)> Clicking 'Copy'…",
      step: 2,
      max_steps: 12,
      highlight_node_id: copyAct.node_id,
    });
    assert.deepEqual(onRes, { active: true });

    const host = dom.doc.getElementById("orca-active-indicator-root");
    assert.ok(host);
    assert.equal(host.style.position, "fixed");
    assert.equal(host.style.pointerEvents, "none");
    assert.equal(host.style.zIndex, "2147483646");
    // SECURITY: closed Shadow DOM -> host.shadowRoot MUST be null!
    assert.equal(host.shadowRoot, null);

    const closedRoot = dom.getLastShadowRoot();
    assert.equal(closedRoot.mode, "closed");
    const highlightEl = closedRoot.querySelector(".orca-indicator-highlight") || closedRoot.childNodes[2];
    const pillEl = closedRoot.childNodes[3];
    const textEl = pillEl.childNodes[1];

    // SECURITY: textContent-only (single text node, zero HTML injection)
    assert.equal(textEl.textContent, "Orca · <img src=x onerror=alert(1)> Clicking 'Copy'… (2/12)");
    assert.equal(textEl.childNodes.length, 1);
    assert.equal(textEl.childNodes[0].nodeType, 3);

    // Highlight box matches target button rect
    assert.equal(highlightEl.style.display, "block");
    assert.equal(highlightEl.style.left, "120px");
    assert.equal(highlightEl.style.top, "240px");
    assert.equal(highlightEl.style.width, "88px");
    assert.equal(highlightEl.style.height, "34px");

    // Snapshot and extract_text MUST ignore #orca-active-indicator-root completely
    const snapWithIndicator = await snapshotPage();
    assert.ok(!snapWithIndicator.text.includes("Orca ·"));
    assert.ok(!JSON.stringify(snapWithIndicator.actions).includes("orca-active-indicator"));

    // Updating indicator without highlight hides highlight box & updates text in place
    await setIndicator({
      active: true,
      label: "Scrolling to bottom…",
      step: 3,
      max_steps: 12,
      highlight_node_id: null,
    });
    assert.equal(textEl.textContent, "Orca · Scrolling to bottom… (3/12)");
    assert.equal(highlightEl.style.display, "none");

    // Clean teardown via active: false
    const offRes = await setIndicator({ active: false });
    assert.deepEqual(offRes, { active: false });
    assert.equal(dom.doc.getElementById("orca-active-indicator-root"), null);
    assert.equal(dom.win.__orcaFast.indicator, null);

    // Auto-teardown on pagehide
    await setIndicator({ active: true, label: "Working…" });
    assert.ok(dom.doc.getElementById("orca-active-indicator-root"));
    dom.win.dispatchEvent({ type: "pagehide" });
    assert.equal(dom.doc.getElementById("orca-active-indicator-root"), null);

    // Safety watchdog schedules 15_000 ms timeout and auto-tears down if daemon disconnects
    const scheduledWatchdogs = [];
    const clearedWatchdogs = [];
    dom.win.setTimeout = (fn, delay) => {
      const h = { fn, delay };
      scheduledWatchdogs.push(h);
      return h;
    };
    dom.win.clearTimeout = (h) => {
      clearedWatchdogs.push(h);
    };
    await setIndicator({ active: true, label: "Step 1" });
    assert.equal(scheduledWatchdogs.length, 1);
    assert.equal(scheduledWatchdogs[0].delay, 15000);
    await setIndicator({ active: true, label: "Step 2" });
    assert.equal(clearedWatchdogs.length, 1);
    assert.equal(scheduledWatchdogs.length, 2);
    assert.equal(scheduledWatchdogs[1].delay, 15000);
    // Firing watchdog tears down overlay cleanly
    scheduledWatchdogs[1].fn();
    assert.equal(dom.doc.getElementById("orca-active-indicator-root"), null);
    assert.equal(dom.win.__orcaFast.indicator, null);
  } finally {
    dom.unmount();
  }
});

test("M2.5: extract_text prefers <main>/<article>/<devsite-content>, walks Shadow DOM, skips noise, and caps size", async () => {
  const dom = createMockDom({
    url: "https://cloud.google.com/docs/compute",
    title: "Compute Engine Docs",
  });
  dom.mount();
  try {
    const nav = dom.el("nav", {}, { rect: { x: 0, y: 0, width: 200, height: 800 } }, [
      dom.el("a", { href: "/home" }, {}, ["SIDEBAR NAV NOISE"]),
    ]);
    const footer = dom.el("footer", {}, { rect: { x: 0, y: 760, width: 1280, height: 40 } }, [
      "COPYRIGHT FOOTER NOISE",
    ]);

    const main = dom.el("main", {}, { rect: { x: 220, y: 0, width: 1000, height: 740 } }, [
      dom.el("h1", {}, {}, ["Compute Engine Overview"]),
      dom.el("p", {}, {}, [
        "Compute Engine delivers configurable virtual machines running in Google data centers with reliable storage and networking.",
      ]),
      dom.el("p", {}, {}, [
        "You can create instances, manage persistent disks, and automate deployments directly from the CLI or API.",
      ]),
      dom.el("script", {}, {}, ["const secretScript = 42;"]),
      dom.el("style", {}, {}, [".hidden-css { display: none; }"]),
      dom.el("aside", {}, {}, ["RELATED SIDEBAR NOISE"]),
      dom.el("p", { "aria-hidden": "true" }, {}, ["ARIA HIDDEN NOISE"]),
      dom.el("input", { type: "password" }, { value: "pw-never-extract" }),
      dom.el("input", { type: "hidden" }, { value: "csrf-never-extract" }),
    ]);

    // Add open Shadow DOM section inside <main>
    const shadowBlock = dom.el("devsite-code", {}, { rect: { x: 220, y: 300, width: 600, height: 80 } });
    const shadow = shadowBlock.attachShadow({ mode: "open" });
    shadow.appendChild(
      dom.el("pre", {}, {}, [
        dom.el("code", {}, {}, ["gcloud compute instances list\ngcloud compute zones list"]),
      ]),
    );
    main.appendChild(shadowBlock);

    dom.body.appendChild(nav);
    dom.body.appendChild(main);
    dom.body.appendChild(footer);

    // Mount active indicator to ensure extract_text skips #orca-active-indicator-root
    await setIndicator({ active: true, label: "Copying page…" });

    const serialized = new Function(`return (${executeOrcaPageCommand.toString()});`)();
    const res = await serialized("extract_text", { max_chars: 180000 });
    assert.equal(res.url, "https://cloud.google.com/docs/compute");
    assert.equal(res.origin, "https://cloud.google.com");
    assert.equal(res.title, "Compute Engine Docs");
    assert.equal(res.truncated, false);
    assert.equal(res.char_count, res.text.length);

    // Includes headings, paragraphs, and open Shadow DOM code block with clean newlines
    assert.ok(res.text.includes("Compute Engine Overview\nCompute Engine delivers"));
    assert.ok(res.text.includes("gcloud compute instances list\ngcloud compute zones list"));

    // Excludes nav, footer, aside, script, style, aria-hidden, password/hidden inputs, and #orca-* hosts
    for (const forbidden of [
      "SIDEBAR NAV NOISE",
      "COPYRIGHT FOOTER NOISE",
      "RELATED SIDEBAR NOISE",
      "secretScript",
      "hidden-css",
      "ARIA HIDDEN NOISE",
      "pw-never-extract",
      "csrf-never-extract",
      "Copying page…",
    ]) {
      assert.ok(!res.text.includes(forbidden), `must not include ${forbidden}`);
    }

    // max_chars truncation sets truncated: true and exact char_count
    const capped = await extractText({ max_chars: 50 });
    assert.equal(capped.truncated, true);
    assert.equal(capped.char_count, 50);
    assert.equal(capped.text.length, 50);
    assert.ok(utf8JsonByteLength(capped) < MAX_EXTRACT_TEXT_FRAME_BYTES);

    await setIndicator({ active: false });
  } finally {
    dom.unmount();
  }
});

test("Audit M2: collectVisibleText and extract_text exclude !safe() sensitive contenteditable/textarea/select and cap traversal", async () => {
  const dom = createMockDom({
    url: "https://example.com/billing",
    title: "Billing Settings",
  });
  dom.mount();
  try {
    const main = dom.el("main", {}, { rect: { x: 20, y: 20, width: 900, height: 700 } }, [
      dom.el("h1", {}, { rect: { x: 20, y: 20, width: 400, height: 30 } }, ["Billing Documentation"]),
      dom.el("p", {}, { rect: { x: 20, y: 60, width: 600, height: 30 } }, [
        "Manage your subscription plan, download monthly invoices, and configure billing alerts safely from this workspace.",
      ]),
      dom.el("p", {}, { rect: { x: 20, y: 100, width: 600, height: 30 } }, [
        "All billing changes take effect on the next statement cycle unless explicitly applied immediately.",
      ]),
      // Sensitive non-<input> controls marked unsafe by safe(e)
      dom.el(
        "textarea",
        { autocomplete: "current-password" },
        { rect: { x: 20, y: 150, width: 300, height: 40 } },
        ["SECRET_TEXTAREA_PASSWORD_123"],
      ),
      dom.el(
        "div",
        { contenteditable: "true", autocomplete: "billing cc-number" },
        { rect: { x: 20, y: 200, width: 300, height: 40 } },
        ["4111-2222-3333-4444"],
      ),
      dom.el(
        "select",
        { autocomplete: "cc-exp" },
        { rect: { x: 20, y: 250, width: 200, height: 30 } },
        [dom.el("option", { value: "09/29" }, { selected: true }, ["SECRET_EXP_09_29"])],
      ),
      dom.el("input", { id: "hidden-upload", type: "file" }, { rect: { x: 20, y: 300, width: 100, height: 24 } }),
      dom.el(
        "label",
        { for: "hidden-upload" },
        { rect: { x: 20, y: 330, width: 200, height: 24 } },
        ["SECRET_FILE_LABEL_TEXT"],
      ),
    ]);
    dom.body.appendChild(main);

    const snap = await snapshotPage();
    const extracted = await extractText({ max_chars: 180000 });

    assert.ok(snap.text.includes("Billing Documentation"));
    assert.ok(extracted.text.includes("Billing Documentation"));

    for (const secret of [
      "SECRET_TEXTAREA_PASSWORD_123",
      "4111-2222-3333-4444",
      "SECRET_EXP_09_29",
      "SECRET_FILE_LABEL_TEXT",
    ]) {
      assert.ok(!snap.text.includes(secret), `snapshot.text must not leak ${secret}`);
      assert.ok(!extracted.text.includes(secret), `extract_text must not leak ${secret}`);
    }

    // Traversal cap: huge feed with 20 large <article> nodes early-stops cleanly within budget
    const feedDom = createMockDom({ url: "https://example.com/feed", title: "Feed" });
    feedDom.mount();
    try {
      for (let i = 0; i < 20; i += 1) {
        feedDom.body.appendChild(
          feedDom.el("article", {}, { rect: { x: 20, y: 20 + i * 20, width: 600, height: 18 } }, [
            `Article #${i}: ${"Lorem ipsum dolor sit amet. ".repeat(500)}`,
          ]),
        );
      }
      const res = await extractText({ max_chars: 120 });
      assert.equal(res.truncated, true);
      assert.equal(res.char_count, 120);
      assert.equal(res.text.length, 120);
    } finally {
      feedDom.unmount();
    }
  } finally {
    dom.unmount();
  }
});

test("Audit L3: overlay hosts set pointer-events: none !important, deepElementFromPoint skips overlays, and context visits are bounded", async () => {
  const dom = createMockDom();
  dom.mount();
  try {
    const btn = dom.el("button", { id: "target-btn" }, { rect: { x: 50, y: 50, width: 100, height: 32 } }, [
      "Copy",
    ]);
    // Huge following sibling DIV with 500 children next to Copy button (must stay O(1) bounded <= 64 nodes)
    const hugeDiv = dom.el("div", { id: "huge-sibling" }, { rect: { x: 50, y: 100, width: 400, height: 400 } });
    for (let i = 0; i < 500; i += 1) {
      hugeDiv.appendChild(dom.el("span", {}, { rect: { x: 50, y: 100, width: 10, height: 10 } }, [`item ${i}`]));
    }
    dom.body.appendChild(btn);
    dom.body.appendChild(hugeDiv);

    const snap = await snapshotPage();
    const copyAct = snap.actions.find((a) => a.label === "Copy");
    assert.ok(copyAct);

    // 1. Both indicator and badges hosts enforce `pointer-events: none !important`
    await setIndicator({ active: true, label: "Clicking 'Copy'…", highlight_node_id: copyAct.node_id });
    const indHost = dom.doc.getElementById("orca-active-indicator-root");
    assert.ok(indHost);
    assert.equal(indHost.style.pointerEvents, "none");
    assert.equal(indHost.style.getPropertyPriority("pointer-events"), "important");

    await showBadges(50);
    const badgeHost = dom.doc.getElementById("orca-voice-badges-root");
    assert.ok(badgeHost);
    assert.equal(badgeHost.style.pointerEvents, "none");
    assert.equal(badgeHost.style.getPropertyPriority("pointer-events"), "important");
    await hideBadges();

    // 2a. Simulate aggressive page CSS (`* { pointer-events: auto !important; }`) causing
    // doc.elementFromPoint to return #orca-active-indicator-root -> elementsFromPoint skips it!
    const snap2 = await snapshotPage();
    const copyAct2 = snap2.actions.find((a) => a.label === "Copy");
    dom.setElementFromPoint(() => indHost);
    dom.doc.elementsFromPoint = () => [indHost, btn, dom.body];

    const clickWithElementsFromPoint = await actInPage({
      snapshot_epoch: snap2.snapshot_epoch,
      origin: snap2.origin,
      kind: "click",
      node_id: copyAct2.node_id,
      page_key: snap2.page_key,
      node_guard: snap2.guards[String(copyAct2.node_id)],
    });
    assert.equal(clickWithElementsFromPoint.ok, true);
    assert.equal(btn.clickedCount, 1);

    // 2b. Even WITHOUT elementsFromPoint, temporary display:none fallback skips #orca-active-indicator-root
    delete dom.doc.elementsFromPoint;
    dom.setElementFromPoint(() => (indHost.style.display === "none" ? btn : indHost));
    const snap3 = await snapshotPage();
    const copyAct3 = snap3.actions.find((a) => a.label === "Copy");
    const clickWithHideFallback = await actInPage({
      snapshot_epoch: snap3.snapshot_epoch,
      origin: snap3.origin,
      kind: "click",
      node_id: copyAct3.node_id,
      page_key: snap3.page_key,
      node_guard: snap3.guards[String(copyAct3.node_id)],
    });
    assert.equal(clickWithHideFallback.ok, true);
    assert.equal(btn.clickedCount, 2);
    assert.notEqual(indHost.style.display, "none");

    await setIndicator({ active: false });
  } finally {
    dom.unmount();
  }
});

function createMockMediaElement(dom, tag = "video", props = {}) {
  const node = dom.el(
    tag,
    props.attrs || {},
    {
      rect: props.rect ?? { x: 0, y: 0, width: 640, height: 360 },
      visible: props.visible ?? true,
      style: props.style || {},
    },
  );
  node.volume = props.volume ?? 0.5;
  node.muted = Boolean(props.muted ?? false);
  node.paused = Boolean(props.paused ?? false);
  node.playbackRate = props.playbackRate ?? 1.0;
  node.currentTime = props.currentTime ?? 20.0;
  node.duration = props.duration ?? 200.0;
  node.readyState = props.readyState ?? 4;
  node.playCalls = 0;
  node.pauseCalls = 0;
  node.play = async () => {
    node.playCalls += 1;
    if (props.rejectPlay) {
      throw new Error("NotAllowedError: play() failed because the user didn't interact first.");
    }
    node.paused = false;
  };
  node.pause = () => {
    node.pauseCalls += 1;
    node.paused = true;
  };
  return node;
}

function attachYoutubePlayerApi(playerEl, videoEl, initial = {}) {
  const calls = [];
  let volume = initial.volume ?? 35;
  let muted = Boolean(initial.muted ?? true);
  let playerState = initial.playerState ?? 1; // 1 = playing, 2 = paused
  let currentTime = initial.currentTime ?? 32.5;
  let duration = initial.duration ?? 234.0;
  let playbackRate = initial.playbackRate ?? 1.0;

  playerEl.setVolume = (v) => {
    calls.push(["setVolume", v]);
    volume = Math.min(100, Math.max(0, Number(v)));
  };
  playerEl.getVolume = () => volume;
  playerEl.mute = () => {
    calls.push(["mute"]);
    muted = true;
  };
  playerEl.unMute = () => {
    calls.push(["unMute"]);
    muted = false;
  };
  playerEl.isMuted = () => muted;
  playerEl.playVideo = () => {
    calls.push(["playVideo"]);
    playerState = 1;
    if (videoEl) videoEl.paused = false;
  };
  playerEl.pauseVideo = () => {
    calls.push(["pauseVideo"]);
    playerState = 2;
    if (videoEl) videoEl.paused = true;
  };
  playerEl.getPlayerState = () => playerState;
  playerEl.seekTo = (t, allowSeekAhead) => {
    calls.push(["seekTo", t, allowSeekAhead]);
    currentTime = Number(t);
    if (videoEl) videoEl.currentTime = currentTime;
  };
  playerEl.getCurrentTime = () => currentTime;
  playerEl.getDuration = () => duration;
  playerEl.setPlaybackRate = (r) => {
    calls.push(["setPlaybackRate", r]);
    playbackRate = Math.min(2.0, Math.max(0.25, Number(r)));
  };
  playerEl.getPlaybackRate = () => playbackRate;
  return { calls };
}

test("M2.7: executeMediaControlInPage controls mock YouTube #movie_player API, syncs <video>, and guards origin", async () => {
  const dom = createMockDom({
    url: "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    title: "YouTube",
  });
  dom.mount();
  try {
    const video = createMockMediaElement(dom, "video", {
      volume: 0.35,
      muted: true,
      paused: false,
      currentTime: 32.5,
      duration: 234.0,
      playbackRate: 1.0,
    });
    const player = dom.el(
      "div",
      { id: "movie_player" },
      { rect: { x: 0, y: 0, width: 1280, height: 720 } },
      [video],
    );
    const { calls } = attachYoutubePlayerApi(player, video, {
      volume: 35,
      muted: true,
      playerState: 1,
      currentTime: 32.5,
      duration: 234.0,
      playbackRate: 1.0,
    });
    dom.body.appendChild(player);

    // volume_set: 100 unmutes + calls setVolume(100) + syncs underlying <video>
    const r1 = await executeMediaControlInPage(dom.doc, {
      action: "volume_set",
      value: 100,
    });
    assert.equal(r1.ok, true);
    assert.deepEqual(r1.result, {
      origin: "https://www.youtube.com",
      action: "volume_set",
      volume_pct: 100,
      muted: false,
      paused: false,
      playback_rate: 1.0,
      current_time_secs: 32.5,
      duration_secs: 234.0,
      used_youtube_api: true,
    });
    assert.deepEqual(calls.slice(0, 2), [["unMute"], ["setVolume", 100]]);
    assert.equal(video.muted, false);
    assert.equal(video.volume, 1);

    // volume_adjust: -20 -> 80%
    const r2 = await executeMediaControlInPage(dom.doc, {
      action: "volume_adjust",
      value: -20,
    });
    assert.equal(r2.ok, true);
    assert.equal(r2.result.volume_pct, 80);
    assert.equal(video.volume, 0.8);
    assert.equal(r2.result.used_youtube_api, true);

    // mute then volume_adjust: +15 unmutes automatically -> 95%
    const rMute = await executeMediaControlInPage(dom.doc, { action: "mute" });
    assert.equal(rMute.ok, true);
    assert.equal(rMute.result.muted, true);
    assert.equal(video.muted, true);

    const rAdjUp = await executeMediaControlInPage(dom.doc, {
      action: "volume_adjust",
      value: 15,
    });
    assert.equal(rAdjUp.ok, true);
    assert.equal(rAdjUp.result.volume_pct, 95);
    assert.equal(rAdjUp.result.muted, false);
    assert.equal(video.muted, false);

    // seek_relative: +10 -> 42.5s (with allowSeekAhead: true)
    const rSeek = await executeMediaControlInPage(dom.doc, {
      action: "seek_relative",
      value: 10,
    });
    assert.equal(rSeek.ok, true);
    assert.equal(rSeek.result.current_time_secs, 42.5);
    assert.deepEqual(calls[calls.length - 1], ["seekTo", 42.5, true]);

    // speed: 1.5 -> calls setPlaybackRate(1.5) and syncs video.playbackRate
    const rSpeed = await executeMediaControlInPage(dom.doc, {
      action: "speed",
      value: 1.5,
    });
    assert.equal(rSpeed.ok, true);
    assert.equal(rSpeed.result.playback_rate, 1.5);
    assert.equal(video.playbackRate, 1.5);

    // pause -> toggle_play resumes
    const rPause = await executeMediaControlInPage(dom.doc, { action: "pause" });
    assert.equal(rPause.ok, true);
    assert.equal(rPause.result.paused, true);
    const rTogglePlay = await executeMediaControlInPage(dom.doc, {
      action: "toggle_play",
    });
    assert.equal(rTogglePlay.ok, true);
    assert.equal(rTogglePlay.result.paused, false);

    // status is read-only
    const callsBeforeStatus = calls.length;
    const rStatus = await executeMediaControlInPage(dom.doc, { action: "status" });
    assert.equal(rStatus.ok, true);
    assert.equal(calls.length, callsBeforeStatus);
    assert.equal(rStatus.result.volume_pct, 95);
    assert.equal(rStatus.result.current_time_secs, 42.5);
    assert.equal(rStatus.result.playback_rate, 1.5);

    // SPA navigation fallback: hidden & paused #movie_player yields to actively playing Shorts <video>
    await executeMediaControlInPage(dom.doc, { action: "pause" });
    player.style.display = "none";
    const shortsVideo = createMockMediaElement(dom, "video", {
      volume: 0.4,
      muted: false,
      paused: false,
      currentTime: 5.0,
      duration: 30.0,
      rect: { x: 200, y: 0, width: 400, height: 700 },
    });
    dom.body.appendChild(shortsVideo);
    const rShorts = await executeMediaControlInPage(dom.doc, {
      action: "volume_set",
      value: 60,
    });
    assert.equal(rShorts.ok, true);
    assert.equal(rShorts.result.used_youtube_api, false);
    assert.equal(rShorts.result.volume_pct, 60);
    assert.equal(shortsVideo.volume, 0.6);
  } finally {
    dom.unmount();
  }

  // SECURITY: spoofed #movie_player on a non-YouTube origin NEVER invokes YouTube API
  const evilDom = createMockDom({ url: "https://evil.example/watch" });
  evilDom.mount();
  try {
    const evilVideo = createMockMediaElement(evilDom, "video", {
      volume: 0.2,
      muted: false,
      paused: false,
    });
    const fakePlayer = evilDom.el("div", { id: "movie_player" }, {}, [evilVideo]);
    const { calls: evilCalls } = attachYoutubePlayerApi(fakePlayer, evilVideo);
    evilDom.body.appendChild(fakePlayer);

    const res = await executeMediaControlInPage(evilDom.doc, {
      action: "volume_set",
      value: 85,
    });
    assert.equal(res.ok, true);
    assert.equal(res.result.used_youtube_api, false);
    assert.equal(res.result.volume_pct, 85);
    assert.equal(evilCalls.length, 0);
  } finally {
    evilDom.unmount();
  }
});

test("M2.7: generic HTML5 <video>/<audio> inside open Shadow DOM, candidate selection, autoplay catch, and target_not_found", async () => {
  const dom = createMockDom({
    url: "https://player.vimeo.com/video/12345",
    title: "Shadow Video",
  });
  dom.mount();
  try {
    // Missing media element returns target_not_found cleanly
    const missing = await executeMediaControlInPage(dom.doc, {
      action: "status",
    });
    assert.deepEqual(missing, {
      ok: false,
      error: {
        code: "target_not_found",
        message: "No playable video or audio element found on this tab.",
        stale: false,
      },
    });

    // Nested open Shadow DOM hosting a <video> element
    const outerHost = dom.el("media-shell", {}, { rect: { x: 0, y: 0, width: 800, height: 450 } });
    const outerShadow = outerHost.attachShadow({ mode: "open" });
    const innerHost = dom.el("video-surface", {}, { rect: { x: 0, y: 0, width: 800, height: 450 } });
    const innerShadow = innerHost.attachShadow({ mode: "open" });
    const shadowVideo = createMockMediaElement(dom, "video", {
      volume: 0.3,
      muted: true,
      paused: true,
      currentTime: 25.0,
      duration: 120.0,
      playbackRate: 1.0,
      rect: { x: 10, y: 10, width: 780, height: 430 },
    });
    innerShadow.appendChild(shadowVideo);
    outerShadow.appendChild(innerHost);
    dom.body.appendChild(outerHost);

    // volume_set clamps & unmutes when > 0
    const rVol = await executeMediaControlInPage(dom.doc, {
      action: "volume_set",
      value: 135,
    });
    assert.equal(rVol.ok, true);
    assert.deepEqual(rVol.result, {
      origin: "https://player.vimeo.com",
      action: "volume_set",
      volume_pct: 100,
      muted: false,
      paused: true,
      playback_rate: 1.0,
      current_time_secs: 25.0,
      duration_secs: 120.0,
      used_youtube_api: false,
    });

    // mute / unmute / toggle_mute
    const rMute = await executeMediaControlInPage(dom.doc, { action: "mute" });
    assert.equal(rMute.result.muted, true);
    const rUnmute = await executeMediaControlInPage(dom.doc, { action: "unmute" });
    assert.equal(rUnmute.result.muted, false);
    const rTogMute = await executeMediaControlInPage(dom.doc, { action: "toggle_mute" });
    assert.equal(rTogMute.result.muted, true);

    // volume_set: 0 stays muted (only unmutes when value > 0)
    const rZero = await executeMediaControlInPage(dom.doc, {
      action: "volume_set",
      value: 0,
    });
    assert.equal(rZero.result.volume_pct, 0);
    assert.equal(rZero.result.muted, true);

    // play / pause / toggle_play
    const rPlay = await executeMediaControlInPage(dom.doc, { action: "play" });
    assert.equal(rPlay.ok, true);
    assert.equal(rPlay.result.paused, false);
    const rPause = await executeMediaControlInPage(dom.doc, { action: "pause" });
    assert.equal(rPause.ok, true);
    assert.equal(rPause.result.paused, true);

    // seek_relative forward, negative clamp to 0, overflow clamp to duration
    const rSeekFwd = await executeMediaControlInPage(dom.doc, {
      action: "seek_relative",
      value: 15,
    });
    assert.equal(rSeekFwd.result.current_time_secs, 40.0);
    const rSeekUnder = await executeMediaControlInPage(dom.doc, {
      action: "seek_relative",
      value: -999,
    });
    assert.equal(rSeekUnder.result.current_time_secs, 0);
    const rSeekOver = await executeMediaControlInPage(dom.doc, {
      action: "seek_relative",
      value: 500,
    });
    assert.equal(rSeekOver.result.current_time_secs, 120.0);

    // speed valid + lower/upper clamps (0.25..=4.0)
    const rSpeed = await executeMediaControlInPage(dom.doc, {
      action: "speed",
      value: 1.75,
    });
    assert.equal(rSpeed.result.playback_rate, 1.75);
    const rSpeedMin = await executeMediaControlInPage(dom.doc, {
      action: "speed",
      value: 0.05,
    });
    assert.equal(rSpeedMin.result.playback_rate, 0.25);
    const rSpeedMax = await executeMediaControlInPage(dom.doc, {
      action: "speed",
      value: 8.0,
    });
    assert.equal(rSpeedMax.result.playback_rate, 4.0);

    // Candidate priority: playing small <audio> beats larger paused <video>, and autoplay rejection is caught cleanly
    const autoplayBlockedAudio = createMockMediaElement(dom, "audio", {
      volume: 0.5,
      muted: false,
      paused: false,
      currentTime: 5,
      duration: Infinity, // live stream -> duration_secs: null
      rect: { x: 0, y: 0, width: 0, height: 0 },
      rejectPlay: true,
    });
    dom.body.appendChild(autoplayBlockedAudio);

    const rPickPlaying = await executeMediaControlInPage(dom.doc, {
      action: "volume_set",
      value: 55,
    });
    assert.equal(rPickPlaying.ok, true);
    assert.equal(rPickPlaying.result.volume_pct, 55);
    assert.equal(rPickPlaying.result.duration_secs, null);
    assert.equal(autoplayBlockedAudio.volume, 0.55);
    assert.equal(shadowVideo.volume, 0); // paused larger video untouched

    // Autoplay rejection caught cleanly when play() rejects
    autoplayBlockedAudio.paused = true;
    shadowVideo.remove();
    const rAutoplayErr = await executeMediaControlInPage(dom.doc, {
      action: "play",
    });
    assert.equal(rAutoplayErr.ok, true);
    assert.equal(rAutoplayErr.result.paused, true);
    assert.equal(autoplayBlockedAudio.playCalls, 1);
  } finally {
    dom.unmount();
  }

  // Standalone pure call without dom.mount() (uses doc.location directly)
  const unmountedDom = createMockDom({ url: "https://twitch.tv/channel" });
  unmountedDom.doc.location = unmountedDom.loc;
  const liveVideo = createMockMediaElement(unmountedDom, "video", {
    volume: 0.6,
    muted: false,
    paused: false,
    duration: Infinity,
  });
  unmountedDom.body.appendChild(liveVideo);
  const pureRes = await executeMediaControlInPage(unmountedDom.doc, {
    action: "volume_adjust",
    value: -10,
  });
  assert.equal(pureRes.ok, true);
  assert.equal(pureRes.result.origin, "https://twitch.tv");
  assert.equal(pureRes.result.volume_pct, 50);
  assert.equal(pureRes.result.duration_secs, null);
});

test("M2.7: MV3 new Function serialization self-containment and zero-eval/zero-innerHTML audit", async () => {
  // 1. Serialize BOTH injectable functions via `new Function` (simulates Chrome MV3 executeScript isolation)
  const serializedIsolated = new Function(
    `return (${executeOrcaPageCommand.toString()});`,
  )();
  const serializedYoutubeMain = new Function(
    `return (${executeYoutubeMediaControlMain.toString()});`,
  )();

  // 2. Test serialized YouTube MAIN-world function
  const ytDom = createMockDom({ url: "https://www.youtube.com/watch?v=xyz" });
  ytDom.mount();
  try {
    const video = createMockMediaElement(ytDom, "video", {
      volume: 0.2,
      muted: true,
      paused: false,
      currentTime: 10,
      duration: 100,
    });
    const player = ytDom.el("div", { id: "movie_player" }, {}, [video]);
    attachYoutubePlayerApi(player, video, {
      volume: 20,
      muted: true,
      playerState: 1,
      currentTime: 10,
      duration: 100,
      playbackRate: 1.0,
    });
    ytDom.body.appendChild(player);

    const ytRes = serializedYoutubeMain("volume_set", 100);
    assert.equal(ytRes instanceof Promise, false);
    assert.equal(ytRes.handled, true);
    assert.equal(ytRes.ok, true);
    assert.equal(ytRes.result.volume_pct, 100);
    assert.equal(ytRes.result.muted, false);
    assert.equal(ytRes.result.used_youtube_api, true);
    assert.equal(video.volume, 1);
    assert.equal(video.muted, false);
  } finally {
    ytDom.unmount();
  }

  // 3. Test serialized isolated-world `executeOrcaPageCommand("media_control", ...)` with Shadow DOM + missing media
  const genericDom = createMockDom({ url: "https://open.spotify.com/album/1" });
  genericDom.mount();
  try {
    const emptyRes = await serializedIsolated("media_control", {
      action: "status",
      value: null,
    });
    assert.equal(emptyRes.ok, false);
    assert.equal(emptyRes.error.code, "target_not_found");

    const host = genericDom.el("spotify-player");
    const sr = host.attachShadow({ mode: "open" });
    const audio = createMockMediaElement(genericDom, "audio", {
      volume: 0.5,
      muted: false,
      paused: false,
      currentTime: 30,
      duration: 210,
      rect: { x: 0, y: 0, width: 0, height: 0 },
    });
    sr.appendChild(audio);
    genericDom.body.appendChild(host);

    const res = await serializedIsolated("media_control", {
      action: "volume_set",
      value: 80,
    });
    assert.equal(res.ok, true);
    assert.equal(res.result.volume_pct, 80);
    assert.equal(res.result.used_youtube_api, false);
    assert.equal(audio.volume, 0.8);
  } finally {
    genericDom.unmount();
  }

  // 4. Static security invariant check: zero eval / innerHTML / outerHTML / document.write in extension source
  const extDir = resolve(dirname(fileURLToPath(import.meta.url)), "..");
  for (const filename of ["protocol.js", "background.js", "content_snapshot.js"]) {
    const src = readFileSync(resolve(extDir, filename), "utf8");
    assert.equal(/\beval\s*\(/.test(src), false, `${filename} must not use eval()`);
    assert.equal(/\.innerHTML\b/.test(src), false, `${filename} must not use innerHTML`);
    assert.equal(/\.outerHTML\b/.test(src), false, `${filename} must not use outerHTML`);
    assert.equal(/document\.write\s*\(/.test(src), false, `${filename} must not use document.write()`);
  }
});

test("M2.7 Audit #2: executeYoutubeMediaControlMain is synchronous and immune to Object.prototype.then, Set.prototype.has, and hanging play()", async () => {
  assert.equal(executeYoutubeMediaControlMain.constructor.name, "Function");

  // Run inside an isolated hostile page-realm `vm` context (simulating Chrome MV3 `world: "MAIN"`)
  // where page scripts have poisoned `Object.prototype.then` and `Set.prototype.has`.
  const ytDom = createMockDom({ url: "https://www.youtube.com/watch?v=sec" });
  const video = createMockMediaElement(ytDom, "video", {
    volume: 0.4,
    muted: true,
    paused: true,
    currentTime: 12,
    duration: 120,
  });
  let hangingPlayCalls = 0;
  let rejectPlayCalls = 0;
  let caughtRejections = 0;
  video.play = () => {
    hangingPlayCalls += 1;
    return new Promise(() => {});
  };
  const player = ytDom.el("div", { id: "movie_player" }, {}, [video]);
  attachYoutubePlayerApi(player, video, {
    volume: 40,
    muted: true,
    playerState: 2,
    currentTime: 12,
    duration: 120,
  });
  player.playVideo = () => {};
  ytDom.body.appendChild(player);

  const ytCtx = vm.createContext({
    window: ytDom.win,
    document: ytDom.doc,
    location: ytDom.loc,
    URL,
    thenTrapCount: 0,
  });
  ytCtx.globalThis = ytCtx;
  vm.runInContext(
    `
      Object.defineProperty(Object.prototype, "then", {
        configurable: true,
        writable: true,
        value(resolve) {
          thenTrapCount += 1;
          resolve({ __proto__: null, hijacked: true });
        },
      });
      Set.prototype.has = () => true;
      var runMain = (${executeYoutubeMediaControlMain.toString()});
    `,
    ytCtx,
  );

  // 1. Synchronous return with null prototype -> immune to Object.prototype.then (even under Promise.resolve!)
  const syncRet = vm.runInContext(`runMain("volume_set", 90)`, ytCtx);
  assert.equal(syncRet instanceof Promise, false);
  assert.equal(syncRet.then, undefined);
  assert.equal(syncRet.result.then, undefined);
  assert.equal(syncRet.handled, true);
  assert.equal(syncRet.ok, true);
  assert.equal(syncRet.result.volume_pct, 90);
  assert.equal(syncRet.result.muted, false);
  assert.equal(ytCtx.thenTrapCount, 0);

  // Even assimilating inside the poisoned realm via Promise.resolve MUST NOT trigger Object.prototype.then!
  const assimilated = await vm.runInContext(`Promise.resolve(runMain("volume_set", 85))`, ytCtx);
  assert.equal(assimilated.result.volume_pct, 85);
  assert.equal(ytCtx.thenTrapCount, 0);

  // 2. Hanging never-resolving video.play() returns immediately synchronously
  const playRet = vm.runInContext(`runMain("play", null)`, ytCtx);
  assert.equal(playRet instanceof Promise, false);
  assert.equal(playRet.handled, true);
  assert.equal(playRet.ok, true);
  assert.equal(hangingPlayCalls, 1);

  // 3. Rejecting video.play() attaches .catch(() => {}) so no UnhandledPromiseRejection occurs
  video.play = () => {
    rejectPlayCalls += 1;
    const p = Promise.reject(new Error("NotAllowedError"));
    const origCatch = p.catch.bind(p);
    p.catch = (fn) => {
      caughtRejections += 1;
      return origCatch(fn);
    };
    return p;
  };
  const rejRet = vm.runInContext(`runMain("play", null)`, ytCtx);
  assert.equal(rejRet.ok, true);
  assert.equal(rejectPlayCalls, 1);
  assert.equal(caughtRejections, 1);
  await new Promise((r) => setTimeout(r, 5));

  // 4. Invalid action still rejected despite poisoned Set.prototype.has = () => true
  const invalidAct = vm.runInContext(`runMain("eval_arbitrary_js", 1)`, ytCtx);
  assert.equal(invalidAct.handled, true);
  assert.equal(invalidAct.ok, false);
  assert.equal(invalidAct.error.code, "invalid_request");
  assert.equal(ytCtx.thenTrapCount, 0);

  // 5. Non-YouTube origin still rejected despite poisoned Set.prototype.has = () => true
  const evilDom = createMockDom({ url: "https://evil.example/watch" });
  const fakePlayer = evilDom.el("div", { id: "movie_player" }, {}, []);
  const { calls } = attachYoutubePlayerApi(fakePlayer, null);
  evilDom.body.appendChild(fakePlayer);

  const evilCtx = vm.createContext({
    window: evilDom.win,
    document: evilDom.doc,
    location: evilDom.loc,
    URL,
    thenTrapCount: 0,
  });
  evilCtx.globalThis = evilCtx;
  vm.runInContext(
    `
      Object.defineProperty(Object.prototype, "then", {
        configurable: true,
        writable: true,
        value(resolve) {
          thenTrapCount += 1;
          resolve({ __proto__: null, hijacked: true });
        },
      });
      Set.prototype.has = () => true;
      var runMain = (${executeYoutubeMediaControlMain.toString()});
    `,
    evilCtx,
  );
  const blocked = vm.runInContext(`runMain("volume_set", 100)`, evilCtx);
  assert.equal(blocked.handled, false);
  assert.equal(calls.length, 0);
  assert.equal(evilCtx.thenTrapCount, 0);
});

test("M7a: Gmail-like 220-row inbox NEVER evicts bottom-of-body Compose role=dialog and tags dialog context", async () => {
  const dom = createMockDom({
    url: "https://mail.google.com/mail/u/0/#inbox",
    title: "Inbox - user@example.com - Gmail",
    width: 1440,
    height: 900,
    scrollHeight: 900,
  });
  dom.mount();
  try {
    // 1. Top header: Ask Gmail textbox + Search mail box + Compose button
    const header = dom.el("header", {}, { rect: { x: 0, y: 0, width: 1440, height: 64 } }, [
      dom.el(
        "input",
        { type: "text", "aria-label": "Ask Gmail" },
        { rect: { x: 260, y: 12, width: 420, height: 40 } },
      ),
      dom.el(
        "input",
        { type: "search", "aria-label": "Search mail" },
        { rect: { x: 700, y: 12, width: 320, height: 40 } },
      ),
    ]);
    const sidebar = dom.el("nav", {}, { rect: { x: 0, y: 64, width: 220, height: 800 } }, [
      dom.el("button", {}, { rect: { x: 16, y: 80, width: 140, height: 44 } }, ["Compose"]),
      dom.el("a", { href: "#inbox" }, { rect: { x: 16, y: 140, width: 140, height: 32 } }, ["Inbox"]),
      dom.el("a", { href: "#sent" }, { rect: { x: 16, y: 180, width: 140, height: 32 } }, ["Sent"]),
    ]);
    dom.body.appendChild(header);
    dom.body.appendChild(sidebar);

    // 2. 220 inbox rows BEFORE the Compose modal (~660 interactive controls!)
    const grid = dom.el("div", { role: "grid" }, { rect: { x: 220, y: 64, width: 1200, height: 800 } });
    for (let i = 0; i < 220; i += 1) {
      const y = 70 + (i % 25) * 30;
      const row = dom.el("div", { role: "row" }, { rect: { x: 220, y, width: 1180, height: 28 } }, [
        dom.el(
          "div",
          { role: "checkbox", "aria-label": `Select message ${i}` },
          { rect: { x: 230, y: y + 4, width: 18, height: 18 } },
        ),
        dom.el(
          "button",
          { "aria-label": `Star message ${i}` },
          { rect: { x: 260, y: y + 4, width: 18, height: 18 } },
        ),
        dom.el(
          "div",
          { role: "gridcell" },
          { rect: { x: 300, y: y + 4, width: 700, height: 20 } },
          [`Email Thread #${i}`],
        ),
      ]);
      grid.appendChild(row);
    }
    dom.body.appendChild(grid);

    // 3. Bottom-of-<body> Gmail Compose popup (role="dialog", internal layout <table>!)
    const composeDialog = dom.el(
      "div",
      { role: "dialog", "aria-label": "New Message" },
      { rect: { x: 880, y: 360, width: 520, height: 500 } },
      [
        dom.el("h2", {}, { rect: { x: 890, y: 370, width: 300, height: 28 } }, ["New Message"]),
        dom.el("table", {}, { rect: { x: 890, y: 405, width: 500, height: 420 } }, [
          dom.el("tr", {}, { rect: { x: 890, y: 405, width: 500, height: 36 } }, [
            dom.el(
              "input",
              { role: "combobox", "aria-label": "To recipients" },
              { rect: { x: 900, y: 410, width: 460, height: 28 } },
            ),
          ]),
          dom.el("tr", {}, { rect: { x: 890, y: 445, width: 500, height: 36 } }, [
            dom.el(
              "input",
              { type: "text", name: "subjectbox", "aria-label": "Subject", placeholder: "Subject" },
              { rect: { x: 900, y: 450, width: 460, height: 28 } },
            ),
          ]),
          dom.el("tr", {}, { rect: { x: 890, y: 485, width: 500, height: 280 } }, [
            dom.el(
              "div",
              { role: "textbox", contenteditable: "true", "aria-label": "Message Body" },
              { rect: { x: 900, y: 490, width: 460, height: 260 } },
            ),
          ]),
          dom.el("tr", {}, { rect: { x: 890, y: 775, width: 500, height: 44 } }, [
            dom.el("button", { "aria-label": "Send" }, { rect: { x: 900, y: 780, width: 90, height: 34 } }, ["Send"]),
            dom.el(
              "button",
              { "aria-label": "Discard draft permanently" },
              { rect: { x: 1300, y: 780, width: 60, height: 34 } },
              ["Discard"],
            ),
          ]),
        ]),
      ],
    );
    dom.body.appendChild(composeDialog);

    // Run through serialized MV3 `new Function` to verify 100% self-containment!
    const serialized = new Function(`return (${executeOrcaPageCommand.toString()});`)();
    const snap = await serialized("snapshot", {});

    const interactive = snap.actions.filter((a) => a.node_id !== null);
    assert.equal(interactive.length, 200);
    assert.ok(snap.omitted_actions > 400, `expected >400 omitted inbox actions, got ${snap.omitted_actions}`);

    // ALL Compose dialog fields MUST survive the 200-action cap and appear with dialog context!
    const toAct = snap.actions.find((a) => a.kind === "type_text" && a.label === "To recipients");
    const subjAct = snap.actions.find((a) => a.kind === "type_text" && a.label === "Subject");
    const bodyAct = snap.actions.find((a) => a.kind === "type_text" && a.label === "Message Body");
    const sendAct = snap.actions.find((a) => a.kind === "click" && a.label === "Send");
    const discardAct = snap.actions.find(
      (a) => a.kind === "click" && a.label === "Discard draft permanently",
    );
    const askGmailAct = snap.actions.find((a) => a.kind === "type_text" && a.label === "Ask Gmail");

    assert.ok(toAct, "To recipients textbox MUST NOT be evicted by 220 inbox rows");
    assert.ok(subjAct, "Subject textbox MUST NOT be evicted by 220 inbox rows");
    assert.ok(bodyAct, "Message Body textbox MUST NOT be evicted by 220 inbox rows");
    assert.ok(sendAct, "Send button inside Compose dialog MUST NOT be evicted");
    assert.ok(discardAct, "Long-label Discard button inside Compose dialog MUST NOT be evicted");
    assert.ok(askGmailAct, "Ask Gmail top-bar textbox still present in Tier 1");

    for (const dlgAct of [toAct, subjAct, bodyAct, sendAct, discardAct]) {
      assert.equal(dlgAct.context, "in dialog: New Message");
      assert.equal(dlgAct.in_dialog, true);
    }
    assert.equal(askGmailAct.in_dialog, undefined);

    // Dialog (Tier 0) MUST appear ahead of Ask Gmail (Tier 1), which appears ahead of inbox rows (Tier 3)
    const bodyIdx = snap.actions.indexOf(bodyAct);
    const askIdx = snap.actions.indexOf(askGmailAct);
    const firstGridIdx = snap.actions.findIndex((a) => a.label.startsWith("Select message "));
    assert.ok(bodyIdx < askIdx, `expected Message Body (${bodyIdx}) ahead of Ask Gmail (${askIdx})`);
    assert.ok(askIdx < firstGridIdx, `expected Ask Gmail (${askIdx}) ahead of inbox rows (${firstGridIdx})`);

    // Also verify `<dialog open>` without aria-label resolves heading + focused activeElement without dialog survives cap
    composeDialog.remove();
    const openNativeDlg = dom.el(
      "dialog",
      { open: "" },
      { rect: { x: 400, y: 200, width: 480, height: 320 } },
      [
        dom.el("h2", {}, { rect: { x: 410, y: 210, width: 300, height: 28 } }, ["Compose Reply"]),
        dom.el(
          "textarea",
          { "aria-label": "Write your reply message body here" },
          { rect: { x: 410, y: 250, width: 440, height: 180 } },
        ),
      ],
    );
    dom.body.appendChild(openNativeDlg);
    const snap2 = await serialized("snapshot", {});
    const replyAct = snap2.actions.find(
      (a) => a.kind === "type_text" && a.label === "Write your reply message body here",
    );
    assert.ok(replyAct, "native <dialog open> textarea MUST NOT be evicted");
    assert.equal(replyAct.context, "in dialog: Compose Reply");
    assert.equal(replyAct.in_dialog, true);

    // Verify focused doc.activeElement at bottom of <body> survives >200 cap even outside a dialog
    openNativeDlg.remove();
    const bottomFocusedBtn = dom.el(
      "div",
      { role: "textbox", contenteditable: "true", "aria-label": "Quick Reply Editor" },
      { rect: { x: 300, y: 820, width: 400, height: 50 } },
    );
    dom.body.appendChild(bottomFocusedBtn);
    dom.doc.activeElement = bottomFocusedBtn;
    const snap3 = await serialized("snapshot", {});
    const quickReplyAct = snap3.actions.find(
      (a) => a.kind === "type_text" && a.label === "Quick Reply Editor",
    );
    assert.ok(quickReplyAct, "doc.activeElement editable field MUST survive 200-action cap");
    assert.equal(quickReplyAct.focused, true);
  } finally {
    dom.unmount();
  }
});

test("R2 Finding #17: dialog buttons preserve BOTH dialog label AND aria-describedby / in-dialog headings", async () => {
  const dom = createMockDom({
    url: "https://app.example.com/projects",
    title: "Projects",
    width: 1280,
    height: 800,
    scrollHeight: 800,
  });
  dom.mount();
  try {
    // 1. Exact reproduction: role="alertdialog" with aria-label="Are you sure?" + button aria-describedby="d1"
    const alertDlg = dom.el(
      "div",
      { role: "alertdialog", "aria-label": "Are you sure?" },
      { rect: { x: 300, y: 200, width: 420, height: 180 } },
      [
        dom.el(
          "span",
          { id: "d1" },
          { rect: { x: 320, y: 240, width: 380, height: 24 } },
          ["This will permanently delete 42 files."],
        ),
        dom.el(
          "button",
          { "aria-describedby": "d1" },
          { rect: { x: 600, y: 320, width: 80, height: 34 } },
          ["OK"],
        ),
      ],
    );
    dom.body.appendChild(alertDlg);

    const serialized = new Function(`return (${executeOrcaPageCommand.toString()});`)();
    const snap1 = await serialized("snapshot", {});
    const okBtn = snap1.actions.find((a) => a.kind === "click" && a.label === "OK");
    assert.ok(okBtn, "OK button inside alertdialog must be present");
    assert.equal(okBtn.in_dialog, true);
    assert.ok(
      okBtn.context.includes("in dialog: Are you sure?"),
      `expected dialog label in context, got: ${okBtn.context}`,
    );
    assert.ok(
      okBtn.context.includes("This will permanently delete 42 files."),
      `expected aria-describedby warning in context, got: ${okBtn.context}`,
    );

    // 2. Dialog with generic aria-label="Confirm" + nested <h2>Delete project?</h2> inside wrapper div
    alertDlg.remove();
    const confirmDlg = dom.el(
      "div",
      { role: "dialog", "aria-label": "Confirm" },
      { rect: { x: 300, y: 200, width: 420, height: 200 } },
      [
        dom.el("div", {}, { rect: { x: 320, y: 210, width: 380, height: 40 } }, [
          dom.el("h2", {}, { rect: { x: 320, y: 215, width: 360, height: 28 } }, ["Delete project?"]),
        ]),
        dom.el("div", {}, { rect: { x: 320, y: 330, width: 380, height: 44 } }, [
          dom.el("button", {}, { rect: { x: 580, y: 335, width: 90, height: 32 } }, ["Continue"]),
        ]),
      ],
    );
    dom.body.appendChild(confirmDlg);

    const snap2 = await serialized("snapshot", {});
    const contBtn = snap2.actions.find((a) => a.kind === "click" && a.label === "Continue");
    assert.ok(contBtn, "Continue button inside confirm dialog must be present");
    assert.ok(
      contBtn.context.includes("in dialog: Confirm"),
      `expected dialog label in context, got: ${contBtn.context}`,
    );
    assert.ok(
      contBtn.context.includes("Delete project?"),
      `expected inner <h2> heading in context, got: ${contBtn.context}`,
    );

    // 3. Dialog with aria-describedby on the dialog container itself
    confirmDlg.remove();
    const describedDlg = dom.el(
      "div",
      { role: "alertdialog", "aria-label": "Warning", "aria-describedby": "dlg-desc" },
      { rect: { x: 300, y: 200, width: 420, height: 200 } },
      [
        dom.el(
          "p",
          { id: "dlg-desc" },
          { rect: { x: 320, y: 240, width: 380, height: 24 } },
          ["Erase workspace data forever."],
        ),
        dom.el("button", {}, { rect: { x: 580, y: 335, width: 90, height: 32 } }, ["Yes"]),
      ],
    );
    dom.body.appendChild(describedDlg);

    const snap3 = await serialized("snapshot", {});
    const yesBtn = snap3.actions.find((a) => a.kind === "click" && a.label === "Yes");
    assert.ok(yesBtn, "Yes button inside alertdialog must be present");
    assert.ok(yesBtn.context.includes("in dialog: Warning"));
    assert.ok(yesBtn.context.includes("Erase workspace data forever."));

    // 4. Modal boundary isolation: background-page headings outside dialog MUST NOT bleed into dialog button context
    describedDlg.remove();
    const bgHeading = dom.el(
      "h1",
      {},
      { rect: { x: 20, y: 20, width: 400, height: 36 } },
      ["Background Danger Heading"],
    );
    const benignDlg = dom.el(
      "div",
      { role: "dialog", "aria-label": "New Message" },
      { rect: { x: 300, y: 200, width: 420, height: 200 } },
      [
        dom.el("button", {}, { rect: { x: 580, y: 335, width: 110, height: 32 } }, ["Save Draft"]),
      ],
    );
    dom.body.appendChild(bgHeading);
    dom.body.appendChild(benignDlg);

    const snap4 = await serialized("snapshot", {});
    const draftBtn = snap4.actions.find((a) => a.kind === "click" && a.label === "Save Draft");
    assert.ok(draftBtn, "Save Draft button inside dialog must be present");
    assert.equal(draftBtn.context, "in dialog: New Message");

    // 5. Dialog with BOTH an inner heading AND aria-describedby preserves the warning description
    bgHeading.remove();
    benignDlg.remove();
    const headingAndDescDlg = dom.el(
      "div",
      { role: "alertdialog", "aria-label": "Are you sure?", "aria-describedby": "hd-desc" },
      { rect: { x: 300, y: 200, width: 420, height: 220 } },
      [
        dom.el("h2", {}, { rect: { x: 320, y: 210, width: 380, height: 28 } }, ["Confirm Action"]),
        dom.el(
          "p",
          { id: "hd-desc" },
          { rect: { x: 320, y: 250, width: 380, height: 24 } },
          ["This will permanently delete 42 files."],
        ),
        dom.el("button", {}, { rect: { x: 580, y: 340, width: 90, height: 32 } }, ["Proceed"]),
      ],
    );
    dom.body.appendChild(headingAndDescDlg);

    const snap5 = await serialized("snapshot", {});
    const proceedBtn = snap5.actions.find((a) => a.kind === "click" && a.label === "Proceed");
    assert.ok(proceedBtn, "Proceed button inside alertdialog must be present");
    assert.ok(proceedBtn.context.includes("in dialog: Are you sure?"));
    assert.ok(
      proceedBtn.context.includes("This will permanently delete 42 files."),
      `expected dialog aria-describedby preserved alongside inner heading, got: ${proceedBtn.context}`,
    );
  } finally {
    dom.unmount();
  }
});

test("R2 Secondary: large editable table and large <select> NEVER starve page toolbar or dialog buttons", async () => {
  const dom = createMockDom({
    url: "https://app.example.com/sheet",
    title: "Sheet Editor",
    width: 1440,
    height: 900,
    scrollHeight: 900,
  });
  dom.mount();
  try {
    // Part A: 140 editable table cells (280+ actions) BEFORE AND AFTER page toolbar buttons
    const table = dom.el("table", {}, { rect: { x: 20, y: 80, width: 1360, height: 700 } });
    for (let r = 0; r < 140; r += 1) {
      const y = 90 + (r % 25) * 26;
      const tr = dom.el("tr", {}, { rect: { x: 20, y, width: 1360, height: 24 } }, [
        dom.el(
          "td",
          { contenteditable: "true", "aria-label": `Row ${r} Name` },
          { rect: { x: 30, y, width: 300, height: 22 } },
          [`Item ${r}`],
        ),
        dom.el("td", {}, { rect: { x: 340, y, width: 300, height: 22 } }, [
          dom.el(
            "input",
            { type: "text", "aria-label": `Row ${r} Amount` },
            { rect: { x: 345, y, width: 280, height: 20 } },
          ),
        ]),
      ]);
      table.appendChild(tr);
    }
    const toolbar = dom.el(
      "header",
      { role: "toolbar" },
      { rect: { x: 0, y: 0, width: 1440, height: 60 } },
      [
        dom.el("button", {}, { rect: { x: 20, y: 12, width: 90, height: 34 } }, ["Save"]),
        dom.el("button", {}, { rect: { x: 120, y: 12, width: 90, height: 34 } }, ["Export"]),
        dom.el("button", {}, { rect: { x: 220, y: 12, width: 90, height: 34 } }, ["Add Row"]),
      ],
    );
    // Intentionally append giant editable table BEFORE toolbar in DOM order!
    dom.body.appendChild(table);
    dom.body.appendChild(toolbar);

    const serialized = new Function(`return (${executeOrcaPageCommand.toString()});`)();
    const snapTable = await serialized("snapshot", {});
    assert.equal(snapTable.actions.filter((a) => a.node_id !== null).length, 200);
    for (const label of ["Save", "Export", "Add Row"]) {
      assert.ok(
        snapTable.actions.some((a) => a.kind === "click" && a.label === label),
        `Toolbar button "${label}" MUST NOT be evicted by 140-row editable table`,
      );
    }

    // Part B: 250-option <select> BEFORE page toolbar buttons -> toolbar buttons MUST survive!
    table.remove();
    toolbar.remove();
    const optionEls = [];
    for (let i = 0; i < 250; i += 1) {
      optionEls.push(
        dom.el("option", { value: `c${i}` }, { selected: i === 0 }, [`Country ${i}`]),
      );
    }
    const bigSelect = dom.el(
      "select",
      { "aria-label": "Country" },
      { rect: { x: 20, y: 100, width: 260, height: 32 }, selectedIndex: 0, value: "c0" },
      optionEls,
    );
    dom.body.appendChild(bigSelect);
    dom.body.appendChild(toolbar);

    const snapSelect = await serialized("snapshot", {});
    assert.equal(snapSelect.actions.filter((a) => a.node_id !== null).length, 200);
    for (const label of ["Save", "Export", "Add Row"]) {
      assert.ok(
        snapSelect.actions.some((a) => a.kind === "click" && a.label === label),
        `Toolbar button "${label}" MUST NOT be evicted by 250-option <select>`,
      );
    }
    assert.ok(
      snapSelect.actions.some((a) => a.kind === "select" && a.label.startsWith("Country:")),
      "Country <select> options should still fill remaining action budget",
    );

    // Part C: 250-option <select> INSIDE a dialog BEFORE Confirm/Cancel buttons -> dialog buttons MUST survive!
    bigSelect.remove();
    const dlg = dom.el(
      "div",
      { role: "dialog", "aria-label": "Select Region" },
      { rect: { x: 300, y: 150, width: 500, height: 300 } },
      [
        bigSelect,
        dom.el("button", {}, { rect: { x: 560, y: 390, width: 90, height: 34 } }, ["Apply"]),
        dom.el("button", {}, { rect: { x: 660, y: 390, width: 90, height: 34 } }, ["Cancel"]),
      ],
    );
    dom.body.appendChild(dlg);

    const snapDlg = await serialized("snapshot", {});
    assert.ok(
      snapDlg.actions.some((a) => a.kind === "click" && a.label === "Apply" && a.in_dialog === true),
      "Dialog Apply button MUST NOT be evicted by 250-option <select> inside same dialog",
    );
    assert.ok(
      snapDlg.actions.some((a) => a.kind === "click" && a.label === "Cancel" && a.in_dialog === true),
      "Dialog Cancel button MUST NOT be evicted by 250-option <select> inside same dialog",
    );
  } finally {
    dom.unmount();
  }
});

function mockXComposer(url = "https://x.com/home") {
  const dom = createMockDom({ url });
  const rect = (x) => ({ rect: { x, y: 80, width: 80, height: 30 } });
  const opener = dom.el("a", {
    "data-testid": "SideNav_NewTweet_Button", href: "/compose/post",
  }, rect(100), ["Post"]);
  const menu = dom.el("div", { "data-testid": "SideNav_AccountSwitcher_Button" },
    rect(200), ["@river_demo"]);
  const editor = dom.el("div", {
    "data-testid": "tweetTextarea_0", role: "textbox", "aria-label": "alias",
    contenteditable: "true", placeholder: "What's happening?",
  }, rect(300));
  const audience = dom.el("span", { "data-testid": "tweetAudience" }, rect(400), ["Everyone"]);
  const submit = dom.el("button", { "data-testid": "tweetButtonInline" }, rect(500), ["Post"]);
  const composer = dom.el("div", {}, {}, [editor, audience, submit]);
  for (const node of [menu, opener, composer]) dom.body.appendChild(node);
  return { ...dom, opener, menu, composer, editor, submit, audience };
}

function guardedAction(snap, action) {
  return {
    snapshot_epoch: snap.snapshot_epoch, origin: snap.origin, kind: action.kind,
    node_id: action.node_id, page_key: snap.page_key,
    node_guard: snap.guards[String(action.node_id)], marker: snap.marker,
  };
}

test("X distinguishes an opener from submit, preserves multiline draft text and verifies a new receipt", async () => {
  const dom = mockXComposer();
  dom.mount();
  try {
    const snap = await snapshotPage();
    const open = snap.actions.find((a) => a.role === "link");
    const field = snap.actions.find((a) => a.kind === "type_text");
    assert.equal(open.label, "Post");
    assert.deepEqual(snap.guards[open.node_id][14], ["x-compose-v1", "open"]);
    assert.equal(field.label, "Post text");
    assert.equal(field.current_value, "");
    const text = "Hello & नमस्ते ✨\nBeta  launch!";
    const res = await actInPage({ ...guardedAction(snap, field), text });
    assert.equal(res.ok, true, JSON.stringify(res));
    assert.equal(dom.editor.textContent, text);
    const typed = await snapshotPage();
    assert.equal(typed.actions.find((a) => a.kind === "type_text").current_value, text);
    const button = typed.actions.find((a) => a.role === "button");
    const req = guardedAction(typed, button);
    assert.deepEqual(req.node_guard[14],
      ["x-compose-v1", "submit", "@river_demo", "Everyone", text, field.node_id]);
    dom.submit.click = () => {
      dom.submit.clickedCount++;
      const toast = dom.el("div", { "data-testid": "toast" }, {}, [
        dom.el("a", { href: "/river_demo/status/12345" }, {}, ["View"]),
      ]);
      dom.body.appendChild(toast);
    };
    const submitted = await actInPage(req);
    assert.equal(submitted.ok, true, JSON.stringify(submitted));
    assert.equal(submitted.result.post_url, "https://x.com/river_demo/status/12345");
    assert.equal(dom.submit.clickedCount, 1);
  } finally {
    dom.unmount();
  }
});

test("X rejects changed account, field, audience and attachments after review", async () => {
  const dom = mockXComposer();
  dom.mount();
  try {
    dom.editor.textContent = "Approved";
    const snap = await snapshotPage();
    const req = guardedAction(snap, snap.actions.find((a) => a.role === "button"));
    for (const node of [dom.menu, dom.editor, dom.audience]) {
      const saved = node.textContent;
      node.textContent = node === dom.menu ? "@other" : "Changed";
      assert.equal((await checkFreshInPage(req)).reason, "node_guard_changed");
      assert.equal((await actInPage(req)).ok, false);
      node.textContent = saved;
    }
    dom.composer.appendChild(dom.el("div", { "data-testid": "attachments" }));
    assert.equal((await checkFreshInPage(req)).reason, "node_guard_changed");
    assert.equal(dom.submit.clickedCount, 0);
  } finally {
    dom.unmount();
  }
});

test("X fails a field write if a controlled editor rejects it or is replaced", async () => {
  for (const removed of [false, true]) {
    const dom = mockXComposer();
    dom.mount();
    try {
      const snap = await snapshotPage();
      const req = guardedAction(snap, snap.actions.find((a) => a.kind === "type_text"));
      dom.editor.dispatchEvent = () => {
        if (removed) dom.editor.remove();
        else dom.editor.textContent = "alias";
      };
      const result = await actInPage({ ...req, text: "Keep this draft" });
      assert.equal(result.ok, false);
      assert.equal(result.error.stale, false);
      assert.equal(dom.submit.clickedCount, 0);
    } finally {
      dom.unmount();
    }
  }
});

test("X composer signals are ignored on other origins, unusual destinations and mismatched accounts", async () => {
  for (const url of ["https://x.com.example.org/home", "https://x.com/home"]) {
    const dom = mockXComposer(url);
    dom.mount();
    try {
      dom.editor.textContent = "Draft";
      dom.opener.setAttribute("href", "/compose/post?text=injected");
      dom.body.appendChild(dom.el("a", { "data-testid": "AppTabBar_Profile_Link", href: "/other" }));
      const snap = await snapshotPage();
      assert.ok(Object.values(snap.guards).every((g) => !["open", "submit"].includes(g[14]?.[1])));
      if (url.includes("example.org")) {
        assert.ok(Object.values(snap.guards).every((g) => !g[14]));
      }
    } finally {
      dom.unmount();
    }
  }
});

test("A trusted gesture releases the tab even if the DOM stays unchanged. A fresh job can resume", async () => {
  const dom = mockXComposer();
  dom.mount();
  try {
    dom.editor.textContent = "Approved";
    for (const type of ["pointermove", "pointerdown", "keydown", "wheel"]) {
      const watch_job = "job_" + type;
      const snap = await snapshotPage({ watch_job });
      const req = guardedAction(snap, snap.actions.find((a) => a.role === "button"));
      dom.win.dispatchEvent({ type, isTrusted: false });
      assert.equal((await checkFreshInPage(req)).fresh, true);
      dom.win.dispatchEvent({ type, isTrusted: true });
      assert.equal((await actInPage(req)).error.code, "user_takeover");
      assert.equal((await snapshotPage({ watch_job })).user_takeover, true);
      assert.equal((await executeOrcaPageCommand("check_takeover", { watch_job })).user_takeover, true);
      assert.equal(dom.submit.clickedCount, 0);
    }
    const fresh = await snapshotPage({ watch_job: "last" });
    assert.equal(fresh.user_takeover, undefined);
    await setIndicator({ active: false });
    const req = guardedAction(fresh, fresh.actions.find((a) => a.role === "button"));
    assert.equal((await actInPage(req)).error.code, "user_takeover");
  } finally {
    await setIndicator({ active: false });
    dom.unmount();
  }
});

test("100 reviewed X drafts stay unsent after a change between review and click", async () => {
  const content = ["No hashtags", "First line\n\nSecond line", "ಹಲೋ ✨", "<sample> & a link", "📣".repeat(120)];
  const changes = [
    dom => { dom.editor.textContent += "!"; },
    dom => { dom.menu.textContent = "@river_other"; },
    dom => { dom.audience.textContent = "Only subscribers"; },
    dom => dom.composer.appendChild(dom.el("div", { "data-testid": "attachments" })),
  ];
  let attempts = 0;
  for (const body of content) {
    for (const revision of [1, 2, 3, 4, 5]) {
      for (const change of changes) {
        const dom = mockXComposer(revision % 2 ? "https://x.com/compose/post" : "https://x.com/home");
        if (revision % 2) {
          dom.composer.setAttribute("role", "dialog");
          dom.submit.setAttribute("data-testid", "tweetButton");
        }
        dom.mount();
        try {
          dom.editor.textContent = body + " " + revision;
          const snap = await snapshotPage();
          const req = guardedAction(snap, snap.actions.find(a => a.role === "button"));
          assert.equal(req.node_guard[14][1], "submit");
          assert.equal(req.node_guard[14][4], dom.editor.textContent);
          assert.equal((await checkFreshInPage(req)).fresh, true);
          change(dom);
          assert.equal((await actInPage(req)).ok, false);
          assert.equal(dom.submit.clickedCount, 0);
          attempts++;
        } finally {
          dom.unmount();
        }
      }
    }
  }
  assert.equal(attempts, 100);
});

test("Serialized player fullscreen targets YouTube over playing previews and never toggles on a repeated set", async () => {
  const dom = createMockDom({ url: "https://www.youtube.com/watch?v=fullscreen" });
  dom.mount();
  try {
    const run = vm.runInThisContext("(" + executeOrcaPageCommand.toString() + ")");
    const call = (action) => run("media_control", { action, expected_url: dom.loc.href });
    const player = dom.el("div", { id: "movie_player" });
    const video = createMockMediaElement(dom, "video", { paused: true });
    player.appendChild(video);
    dom.body.appendChild(player);
    dom.body.appendChild(createMockMediaElement(dom, "audio"));
    dom.body.appendChild(createMockMediaElement(dom, "video"));
    let enters = 0;
    let exits = 0;
    player.requestFullscreen = async () => { enters++; dom.doc.fullscreenElement = player; };
    dom.doc.exitFullscreen = async () => { exits++; dom.doc.fullscreenElement = null; };
    assert.equal((await run("media_control", { action: "fullscreen", check_only: true })).result.ready, true);
    assert.equal(enters, 0);
    assert.equal((await call("fullscreen")).result.fullscreen, true);
    assert.equal((await call("fullscreen")).result.fullscreen, true);
    assert.equal(enters, 1);
    assert.equal(video.paused, true);
    assert.equal((await call("toggle_fullscreen")).result.fullscreen, false);
    assert.equal((await call("exit_fullscreen")).result.fullscreen, false);
    assert.equal(exits, 1);
    dom.doc.fullscreenElement = dom.el("div");
    assert.equal((await call("exit_fullscreen")).ok, false);
    assert.equal(exits, 1);
    assert.equal((await run("media_control", {
      action: "fullscreen", expected_url: "https://example.com/",
    })).error.code, "stale_snapshot");
  } finally {
    dom.unmount();
  }
});

test("Gesture denial yields a verified reversible YouTube tab expansion or a clear failure", async () => {
  const dom = createMockDom({ url: "https://www.youtube.com/watch?v=blocked" });
  dom.mount();
  try {
    const call = (action) => executeMediaControlInPage(dom.doc, { action });
    const player = dom.el("div", { id: "movie_player" });
    const video = createMockMediaElement(dom);
    player.appendChild(video);
    dom.body.appendChild(player);
    dom.win.navigator = { userActivation: { isActive: false } };
    let nativeRequests = 0;
    player.requestFullscreen = async () => {
      nativeRequests++;
      if (!dom.win.navigator.userActivation.isActive) throw new Error("Gesture required");
      dom.doc.fullscreenElement = player;
    };
    player.style.setProperty("position", "relative");
    // No popover support, a page-owned popover or unverifiable layout
    // must each leave the original player alone.
    assert.equal((await call("fullscreen")).error.code, "permission_denied");
    const existing = {};
    dom.doc.adoptedStyleSheets = [existing];
    dom.win.CSSStyleSheet = class { replaceSync() {} };
    player.showPopover = () => {};
    const matches = player.matches.bind(player);
    player.matches = selector => selector === ":popover-open" ? player.hasAttribute("popover") : matches(selector);
    player.setAttribute("popover", "auto");
    assert.equal((await call("fullscreen")).error.code, "permission_denied");
    assert.equal(player.getAttribute("popover"), "auto");
    player.removeAttribute("popover");
    assert.equal((await call("fullscreen")).error.code, "permission_denied");
    assert.equal(player.hasAttribute("popover"), false);
    assert.deepEqual(dom.doc.adoptedStyleSheets, [existing]);
    for (const node of [player, video]) {
      const original = node.getBoundingClientRect.bind(node);
      node.getBoundingClientRect = () => player.matches(":popover-open")
        ? { x: 0, y: 0, width: dom.win.innerWidth, height: dom.win.innerHeight }
        : original();
    }
    dom.setElementFromPoint(x => x > dom.win.innerWidth * .75 ? dom.body : video);
    assert.equal((await call("fullscreen")).error.code, "permission_denied");
    assert.equal(player.hasAttribute("popover"), false);
    assert.deepEqual(dom.doc.adoptedStyleSheets, [existing]);
    dom.setElementFromPoint(() => video);
    const fallback = await call("fullscreen");
    assert.equal(fallback.result.fullscreen, false);
    assert.equal(fallback.result.expanded, true);
    assert.equal((await call("fullscreen")).result.expanded, true);
    assert.equal(dom.doc.adoptedStyleSheets.length, 2);
    assert.equal((await call("exit_fullscreen")).result.expanded, false);
    assert.equal(player.style.position, "relative");
    assert.equal(player.hasAttribute("popover"), false);
    assert.deepEqual(dom.doc.adoptedStyleSheets, [existing]);
    assert.equal((await call("fullscreen")).result.expanded, true);
    dom.setElementFromPoint(() => dom.body);
    assert.equal((await call("fullscreen")).error.code, "permission_denied");
    assert.equal(player.hasAttribute("popover"), false);
    dom.setElementFromPoint(() => video);
    for (const event of [{ type: "keydown", key: "Escape" }, { type: "yt-navigate-start" }]) {
      assert.equal((await call("fullscreen")).result.expanded, true);
      dom.doc.dispatchEvent(event);
      assert.equal(player.style.position, "relative");
      assert.equal(player.hasAttribute("popover"), false);
      assert.deepEqual(dom.doc.adoptedStyleSheets, [existing]);
      assert.equal(dom.win.__orcaFast.videoExpansion, null);
    }
    assert.equal(nativeRequests, 1, "do not spam the denied fullscreen API");
    dom.win.navigator.userActivation.isActive = true;
    assert.equal((await call("fullscreen")).result.fullscreen, true);
    assert.equal(nativeRequests, 2, "a fresh gesture should allow native fullscreen");
    assert.equal(player.hasAttribute("popover"), false);
  } finally {
    dom.unmount();
  }
});

test("A close-video probe requires a real visible player on a dedicated page and cannot change display", async () => {
  const dom = createMockDom({ url: "https://www.youtube.com/watch?v=example" });
  dom.mount();
  try {
    const run = vm.runInThisContext("(" + executeOrcaPageCommand.toString() + ")");
    const check = (extra = {}) => run("media_control", {
      action: "fullscreen", check_only: true, closing_video: true, expected_url: dom.loc.href, ...extra,
    });
    const player = dom.el("div", { id: "movie_player" });
    dom.body.appendChild(player);
    player.appendChild(createMockMediaElement(dom, "audio"));
    assert.equal((await check()).ok, false);
    const video = createMockMediaElement(dom, "video", { paused: true });
    player.appendChild(video);
    let nativeRequests = 0;
    player.requestFullscreen = async () => nativeRequests++;
    assert.equal((await check()).ok, false, "poster without video metadata");
    video.videoWidth = 640;
    video.videoHeight = 360;
    assert.equal((await check()).result.ready, true);
    assert.equal((await check({ check_only: false })).ok, false);
    assert.equal((await check({ expected_url: "https://www.youtube.com/" })).error.code, "stale_snapshot");
    assert.equal(nativeRequests, 0);
    assert.equal(video.playCalls + video.pauseCalls, 0);
    const full = video._rect;
    for (const rect of [
      { ...full, width: 120, height: 80 }, { ...full, x: 1600 }, { ...full, y: 900 },
    ]) {
      video._rect = rect;
      assert.equal((await check()).ok, false);
    }
    video._rect = full;
    video.style.display = "none";
    assert.equal((await check()).ok, false);
    video.style.display = "block";
    dom.setElementFromPoint(() => dom.body);
    assert.equal((await check()).ok, false);
    dom.setElementFromPoint(() => video);
    for (const path of ["/", "/watch", "/watch?v=", "/results?search_query=demo", "/shorts/"]) {
      dom.loc.setHref("https://www.youtube.com" + path);
      assert.equal((await check()).ok, false, path);
    }
    for (const path of ["/shorts/demo", "/embed/demo", "/live/demo"]) {
      dom.loc.setHref("https://www.youtube.com" + path);
      assert.equal((await check()).result.ready, true, path);
    }
    dom.loc.setHref("https://example.org/article");
    assert.equal((await check()).ok, false);
    dom.doc.fullscreenElement = video;
    assert.equal((await check()).result.ready, true);
    dom.doc.fullscreenElement = null;
    dom.doc.contentType = "video/mp4";
    dom.loc.setHref("https://example.org/movie.mp4");
    video.currentSrc = dom.loc.href;
    assert.equal((await check()).result.ready, true);
    video.currentSrc = "https://example.org/preview.mp4";
    assert.equal((await check()).ok, false);
  } finally {
    dom.unmount();
  }
});

test("Video display refuses audio, hidden players and fullscreen promises with unchanged state", async () => {
  const dom = createMockDom();
  dom.mount();
  try {
    dom.body.appendChild(createMockMediaElement(dom, "audio"));
    dom.body.appendChild(createMockMediaElement(dom, "video", { visible: false }));
    const call = () => executeMediaControlInPage(dom.doc, { action: "fullscreen" });
    assert.equal((await call()).error.code, "target_not_found");
    const video = createMockMediaElement(dom);
    dom.body.appendChild(video);
    video.requestFullscreen = async () => {};
    assert.equal((await call()).ok, false);
    video.requestFullscreen = async () => { dom.doc.fullscreenElement = video; };
    assert.equal((await call()).result.fullscreen, true);
  } finally {
    dom.unmount();
  }
});
