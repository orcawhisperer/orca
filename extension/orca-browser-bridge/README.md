# Orca Browser Bridge (MV3 Extension)

Local Native Messaging Manifest V3 extension connecting Brave Origin / Chromium to the `orcad` browser control daemon (`com.orca.browser_bridge`).

- **Deterministic Extension ID:** `impkpchfibifmcehmadlbcgchiaccean`
- **Native Messaging Host:** `com.orca.browser_bridge`
- **Toolbar & Extension Icons:** Bundled crisp PNG brand icons (`icons/icon16.png`, `icon32.png`, `icon48.png`, `icon128.png`) wired to `manifest.json` (`icons` and `action.default_icon`)
- **Dependencies:** Zero npm dependencies (pure ES2022 JS + Node built-in `node --test`)

## Setup

### 1. Install the Native Messaging Host Manifest

Run the Orca CLI to register `com.orca.browser_bridge.json` in your user browser profile directories (`~/.config/BraveSoftware/Brave-Origin/NativeMessagingHosts/`, `~/.config/BraveSoftware/Brave-Browser/NativeMessagingHosts/`, and `~/.config/chromium/NativeMessagingHosts/`):

```bash
orca-ctl browser install-host
```

### 2. Load Unpacked in Brave Origin or Chromium

**Option A — Interactive (one-time):**
1. Open `brave://extensions` (or `chrome://extensions` in Chromium).
2. Enable **Developer mode** (top right).
3. Click **Load unpacked** and select:
   `<path-to-orca>/extension/orca-browser-bridge`
4. Confirm the loaded extension ID is `impkpchfibifmcehmadlbcgchiaccean`.

**Option B — Persistent flag (Omarchy / Brave Origin):**
Append `<path-to-orca>/extension/orca-browser-bridge` to `--load-extension=...` in `~/.config/brave-origin-flags.conf`, then restart Brave Origin.

### 3. Verify Connectivity

After pulling updated files, reload the unpacked extension on the Extensions page. A live native connection alone does not establish that a previously loaded service worker has picked up new scripts.

During an automated job, a trusted pointer press, keypress or wheel event in the tab marks the page as taken over. The extension records a flag without retaining keys or locations. Starting a new job establishes a new watch. For a recognized X composer, Orca compares the reviewed account, text, editor and audience before clicking. A new same-account status link in a confirmation toast provides evidence of submission. A missing receipt leaves the result unverified.

```bash
orca-ctl browser status
orca-ctl browser tabs
```

### 4. Check video controls

Check for both `youtube_player_fullscreen` and `focused_video_close` with `orca-ctl browser status`. Reload Orca Browser Bridge on the browser’s extensions page after an upgrade. Refresh any player left expanded by the earlier version once.

With a YouTube video open, say “Make the YouTube video full screen” and then “Exit video full screen.” Orca targets the player and leaves the desktop window controls alone. If the browser [requires a recent user gesture](https://developer.mozilla.org/en-US/docs/Web/API/Element/requestFullscreen#security), Orca tries to fill the tab with the YouTube player and says when it has done so. Press **F** in the player for native fullscreen. **Escape** or navigating to a new video restores the usual layout.

When native fullscreen is unavailable, the YouTube fallback places the existing player in the browser’s top layer. It checks whether the player is visible at nine points and restores the prior layout on exit, navigation or failure. “Close the video” checks for an actual visible player before closing the current tab. An ordinary article with an embedded preview, a YouTube results page, a pinned tab or a changed target should stay open.

## Security Invariants

- **Strict URL allowlist:** Only `http://` and `https://` URLs are accepted for navigation, opening tabs, and script injection. All internal/privileged schemes (`chrome://`, `brave://`, `edge://`, `about:`, `file://`, `chrome-extension://`, `devtools://`, `javascript:`, `data:`) are rejected.
- **Sensitive input exclusion:** `input[type=password]`, `input[type=file]`, `input[type=hidden]`, sensitive `autocomplete` fields (`current-password`, `new-password`, `cc-number`, `cc-csc`, `cc-exp`, `one-time-code`), and `<label>` controls wrapping or targeting them are never snapshotted, read, clicked, or typed into.
- **Handle-only DOM targeting:** No model-authored CSS selectors or raw screen coordinates are ever executed. Targets resolve strictly through isolated-world `WeakMap`/`Map` handles with fail-closed verification against `origin`, `snapshot_epoch`, `page_key`, `node_guard`, optional/required `marker`, visibility, disabled state, and `document.elementFromPoint(x, y)` click-occlusion checks.
- **Safe voice badges:** Numbered overlay badges render inside a closed `pointer-events: none` Shadow DOM root using `textContent` only (never `innerHTML`), automatically clear on scroll, `pagehide`, or `beforeunload`, and require live `inspect_badge` freshness bindings (`snapshot_epoch`, `origin`, `page_key`, `node_guard`) before `click_badge` executes.

## Local Tests

```bash
node scripts/derive-extension-id.mjs
node --test tests/*.test.mjs
```
