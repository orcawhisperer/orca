.pragma library

var VALID_STATES = {
  idle: true,
  listening: true,
  transcribing: true,
  thinking: true,
  tool_running: true,
  speaking: true,
  done: true,
  job_done: true,
  cancelled: true,
  error: true
}

var VALID_TRIGGERS = {
  ptt: true,
  toggle: true,
  wake: true,
  cli: true
}

var VALID_ROUTES = {
  t0_fixed: true,
  brain: true,
  gemini_flash: true,
  cancelled: true,
  error: true
}

function normalizeRoute(raw) {
  if (typeof raw !== "string") return ""
  if (raw === "gemini_flash" || raw === "local_brain") return "brain"
  return VALID_ROUTES[raw] ? raw : ""
}

var VALID_LOCALITIES = {
  local: true,
  cloud: true
}

var VALID_DISCOURSE_MODES = {
  new_topic: true,
  continue_thread: true,
  job_followup: true,
  ephemeral_t0: true
}

var VALID_GLOW_MODES = {
  pill: true,
  edge: true,
  off: true
}

var GLOW_MODES = ["pill", "edge", "off"]

var VALID_RUNTIME_MODES = {
  local: true,
  hybrid: true,
  cloud: true
}

var RUNTIME_MODES = ["local", "hybrid", "cloud"]

var VALID_JOB_MODES = {
  plan: true,
  execute: true
}

var VALID_JOB_EFFORTS = {
  low: true,
  medium: true,
  high: true
}

var VALID_JOB_STATUSES = {
  queued: true,
  running: true,
  completed: true,
  failed: true,
  cancelled: true
}

var VALID_WORKTREE_STATES = {
  none: true,
  pending_review: true,
  applied: true,
  discarded: true
}

var VALID_A2UI_PLACEMENTS = {
  overlay: true,
  drawer: true,
  glance: true
}

var VALID_A2UI_CATEGORIES = {
  approval: true,
  job_diff: true,
  crash_triage: true,
  info: true,
  info_card: true,
  usage_metrics: true,
  quick_control: true,
  timer: true,
  memory: true
}

var VALID_A2UI_RISKS = {
  low: true,
  medium: true,
  high: true
}

var VALID_A2UI_TEXT_TONES = {
  "default": true,
  muted: true,
  accent: true,
  medium: true,
  error: true,
  success: true
}

var VALID_A2UI_TONES = {
  "default": true,
  muted: true,
  accent: true,
  success: true,
  medium: true,
  error: true,
  low: true,
  high: true
}

var VALID_A2UI_BADGE_TONES = {
  "default": true,
  muted: true,
  accent: true,
  error: true,
  success: true,
  low: true,
  medium: true,
  high: true
}

var VALID_A2UI_TEXT_WEIGHTS = {
  normal: true,
  bold: true
}

var VALID_A2UI_BUTTON_STYLES = {
  primary: true,
  secondary: true,
  danger: true,
  ghost: true
}

var VALID_A2UI_COPY_BUTTON_STYLES = {
  secondary: true,
  ghost: true
}

var VALID_A2UI_HOTKEYS = {
  enter: true,
  escape: true,
  "1": true,
  "2": true,
  "3": true
}

var MAX_TRANSCRIPT = 400
var MAX_FULL_TRANSCRIPT = 4096
var PRIVACY_REDACTED_SENTINEL = "[redacted in privacy mode]"
var MAX_REPLY = 600
var MAX_ERROR = 240
var MAX_MODEL_ID = 80
var MAX_BRAIN_PROVIDER = 32
var MAX_BRAIN_MODEL = 128
var MAX_BRAIN_LABEL = 64
var MAX_BRAIN_SHORT_LABEL = 32
var MAX_BRAIN_OPTIONS = 8
var MAX_RUNTIME_MODE_LABEL = 96
var MAX_TOOL_NAME = 64
var MAX_TTS_ENGINE = 40
var MAX_FEEDBACK = 32
var MAX_RECENT_TURNS = 8
var MAX_TOOLS_PER_TURN = 6
var MAX_ACTIVE_JOBS = 10
var MAX_RECENT_JOBS = 6
var MAX_JOB_TITLE = 96
var MAX_JOB_STEP = 160
var MAX_JOB_SUMMARY = 240
var MAX_JOB_DIFF_STAT = 160
var MAX_JOB_HARNESS = 32
var MAX_JOB_WORKDIR = 512
var MAX_JOB_DURATION_MS = 86400000
var MAX_BROWSER_ACTIVITY = 160
var MAX_PROCESS_ERROR = 200
var MAX_PAYLOAD_BYTES = 262144

var A2UI_MAX_DEPTH = 6
var A2UI_MAX_COMPONENTS = 64
var MAX_DRAWER_SURFACES = 6
var MAX_SURFACE_TITLE = 96
var MAX_SURFACE_SUBTITLE = 160
var MAX_A2UI_TEXT = 320
var MAX_A2UI_BADGE = 32
var MAX_A2UI_KV_KEY = 48
var MAX_A2UI_KV_VALUE = 240
var MAX_A2UI_CODE = 4096
var MAX_A2UI_CODE_LINES = 64
var MAX_A2UI_BUTTON_LABEL = 48
var MAX_A2UI_PROGRESS_LABEL = 120
var MAX_A2UI_PROGRESS_VALUE_TEXT = 40
var MAX_A2UI_METRIC_LABEL = 60
var MAX_A2UI_METRIC_VALUE = 40
var MAX_A2UI_METRIC_SUBLABEL = 60
var MAX_A2UI_LIST_LABEL = 160
var MAX_A2UI_LIST_SUBLABEL = 160
var MAX_A2UI_LIST_VALUE = 80
var MAX_A2UI_LIST_BADGE = 32
var MAX_A2UI_COPY_TEXT = 4096

function isListLike(value) {
  return Array.isArray(value)
    || (value !== null && value !== undefined && typeof value === "object" && typeof value.length === "number")
}

// Convert JS Arrays and Qt 6 QVariantList / V4Sequence objects (for which
// Array.isArray returns false inside QML Repeater delegates) into a plain JS Array.
function asList(value) {
  if (Array.isArray(value)) return value
  if (value !== null && value !== undefined && typeof value === "object" && typeof value.length === "number") {
    var len = Math.max(0, Math.floor(value.length))
    var out = []
    for (var i = 0; i < len; i++) {
      out.push(value[i])
    }
    return out
  }
  return []
}

function isSameSurface(a, b) {
  if (a === b) return true
  if (!a || !b || typeof a !== "object" || typeof b !== "object") return false
  return a.surface_id === b.surface_id
    && a.nonce === b.nonce
    && a.expires_at_ms === b.expires_at_ms
}

function areSameSurfaceLists(listA, listB) {
  var a = asList(listA)
  var b = asList(listB)
  if (a.length !== b.length) return false
  for (var i = 0; i < a.length; i++) {
    if (!isSameSurface(a[i], b[i])) return false
  }
  return true
}

function stripControlChars(value) {
  return String(value === undefined || value === null ? "" : value)
    .replace(/[\r\n\t]+/g, " ")
    .replace(/[\x00-\x1f\x7f-\x9f\u061C\u200E\u200F\u202A-\u202E\u2066-\u2069]/g, "")
    .trim()
}

function boundedString(value, maxLen) {
  if (typeof value !== "string") return ""
  var clean = stripControlChars(value)
  if (maxLen > 0 && clean.length > maxLen) {
    return clean.slice(0, maxLen)
  }
  return clean
}

// Approval text may be an exact multiline draft. Keep line breaks and count
// Unicode scalar values like the daemon, so an emoji never splits in half.
function reviewText(value, maxLen) {
  if (typeof value !== "string") return ""
  var clean = value.replace(/\r\n?/g, "\n")
    .replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u061C\u200E\u200F\u202A-\u202E\u2066-\u2069]/g, "")
  if (clean.length <= maxLen) return clean
  var chars = Array.from(clean.slice(0, maxLen * 2 + 1))
  return chars.length > maxLen ? chars.slice(0, maxLen - 1).join("") + "…" : clean
}

// Sanitize untrusted display text: strips control/bidi characters, neutralizes
// HTML/Qt-RichText angle brackets, trims, and enforces a character cap.
function cleanText(value, maxLen) {
  if (typeof value !== "string") return ""
  var clean = stripControlChars(value)
    .replace(/</g, "\u2039")
    .replace(/>/g, "\u203A")
  if (maxLen > 0 && clean.length > maxLen) {
    return clean.slice(0, maxLen)
  }
  return clean
}

function isSafeBrainProvider(provider) {
  return typeof provider === "string"
    && provider.length <= MAX_BRAIN_PROVIDER
    && /^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$/.test(provider)
    && provider.indexOf("..") === -1
}

function isSafeBrainModel(model) {
  return typeof model === "string"
    && model.length <= MAX_BRAIN_MODEL
    && /^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}$/.test(model)
    && model.indexOf("..") === -1
}

function parseBrainProviderField(raw) {
  if (typeof raw !== "string") return ""
  var trimmed = raw.trim()
  if (trimmed.length === 0 || trimmed.length > MAX_BRAIN_PROVIDER) return ""
  var cleaned = cleanText(trimmed, 0)
  return isSafeBrainProvider(cleaned) ? cleaned : ""
}

function parseBrainModelField(raw) {
  if (typeof raw !== "string") return ""
  var trimmed = raw.trim()
  if (trimmed.length === 0 || trimmed.length > MAX_BRAIN_MODEL) return ""
  var cleaned = cleanText(trimmed, 0)
  return isSafeBrainModel(cleaned) ? cleaned : ""
}

function isSafeGlowMode(mode) {
  return typeof mode === "string" && VALID_GLOW_MODES[mode] === true
}

function glowModeIndex(mode) {
  if (mode === "edge") return 1
  if (mode === "off") return 2
  return 0
}

function glowModeAt(index) {
  var idx = Math.floor(Number(index))
  if (!isFinite(idx) || idx < 0 || idx >= GLOW_MODES.length) return ""
  return GLOW_MODES[idx]
}

function nextGlowMode(mode) {
  if (mode === "pill") return "edge"
  if (mode === "edge") return "off"
  return "pill"
}

function glowModeLabelKey(mode) {
  if (mode === "edge") return "label.glowEdge"
  if (mode === "off") return "label.glowOff"
  return "label.glowPill"
}

function normalizeRuntimeMode(raw) {
  return typeof raw === "string" && VALID_RUNTIME_MODES[raw] === true ? raw : "hybrid"
}

function isSafeRuntimeMode(mode) {
  return typeof mode === "string" && VALID_RUNTIME_MODES[mode] === true
}

function runtimeModeIndex(mode) {
  if (mode === "local") return 0
  if (mode === "cloud") return 2
  return 1
}

function runtimeModeAt(index) {
  var idx = Math.floor(Number(index))
  if (!isFinite(idx) || idx < 0 || idx >= RUNTIME_MODES.length) return ""
  return RUNTIME_MODES[idx]
}

function nextRuntimeMode(mode, localAvailable, cloudAvailable) {
  if (mode === "local") return "hybrid"
  if (mode === "hybrid" && cloudAvailable !== false) return "cloud"
  return localAvailable === false ? "hybrid" : "local"
}

function runtimeModeLabelKey(mode) {
  if (mode === "local") return "mode.local"
  if (mode === "cloud") return "mode.cloud"
  return "mode.hybrid"
}

function runtimeModeSubtitleKey(mode) {
  if (mode === "local") return "mode.subtitle.local"
  if (mode === "cloud") return "mode.subtitle.cloud"
  return "mode.subtitle.hybrid"
}

function runtimeModeDisplayLabel(snapshot) {
  if (snapshot && typeof snapshot === "object") {
    var label = cleanText(snapshot.runtime_mode_label, MAX_RUNTIME_MODE_LABEL)
    if (label !== "") return label
    var mode = normalizeRuntimeMode(snapshot.runtime_mode)
    if (mode === "local") return "Local"
    if (mode === "cloud") return "Cloud"
    return "Hybrid"
  }
  return "Hybrid"
}

function parseBrainOption(raw) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null
  if (typeof raw.provider !== "string" || typeof raw.model !== "string") return null
  var provider = raw.provider.trim()
  var model = raw.model.trim()
  if (provider.length === 0 || provider.length > MAX_BRAIN_PROVIDER) return null
  if (model.length === 0 || model.length > MAX_BRAIN_MODEL) return null
  if (!isSafeBrainProvider(provider) || !isSafeBrainModel(model)) return null

  var label = cleanText(raw.label, MAX_BRAIN_LABEL)
  var shortLabel = cleanText(raw.short_label, MAX_BRAIN_SHORT_LABEL)
  if (label === "") label = shortLabel !== "" ? shortLabel : cleanText(model, MAX_BRAIN_LABEL)
  if (shortLabel === "") shortLabel = cleanText(label, MAX_BRAIN_SHORT_LABEL)

  return {
    provider: provider,
    model: model,
    label: label,
    short_label: shortLabel,
    available: raw.available === true
  }
}

function isSameBrainOption(a, b) {
  if (a === b) return true
  if (!a || !b || typeof a !== "object" || typeof b !== "object") return false
  return a.provider === b.provider
    && a.model === b.model
    && a.label === b.label
    && a.short_label === b.short_label
    && (a.available === true) === (b.available === true)
}

function isSameBrainOptions(listA, listB) {
  var a = asList(listA)
  var b = asList(listB)
  if (a.length !== b.length) return false
  for (var i = 0; i < a.length; i++) {
    if (!isSameBrainOption(a[i], b[i])) return false
  }
  return true
}

function brainDisplayLabel(snapshot) {
  if (!snapshot || typeof snapshot !== "object") return "Default"
  var label = cleanText(snapshot.brain_label, MAX_BRAIN_LABEL)
  if (label !== "") return label
  var model = cleanText(snapshot.brain_model, MAX_BRAIN_MODEL)
  if (model !== "") return model
  return "Default"
}

function isBrainOptionActive(opt, activeProvider, activeModel) {
  if (!opt || typeof opt !== "object") return false
  var p = typeof activeProvider === "string" ? activeProvider.trim() : ""
  var m = typeof activeModel === "string" ? activeModel.trim() : ""
  if (m === "") return false
  if (p !== "") {
    return opt.provider === p && opt.model === m
  }
  return opt.model === m
}

function findInitialBrainCursorCol(options, activeProvider, activeModel) {
  var list = asList(options)
  var firstAvail = -1
  for (var i = 0; i < list.length; i++) {
    var opt = list[i]
    if (!opt || opt.available !== true) continue
    if (firstAvail < 0) firstAvail = i
    if (isBrainOptionActive(opt, activeProvider, activeModel)) return i
  }
  return firstAvail >= 0 ? firstAvail : 0
}

function stepAvailableBrainOption(options, currentCol, dx) {
  var list = asList(options)
  if (list.length === 0) return 0
  var dir = dx < 0 ? -1 : (dx > 0 ? 1 : 0)
  if (dir === 0) return Math.max(0, Math.min(list.length - 1, currentCol))
  var idx = currentCol + dir
  while (idx >= 0 && idx < list.length) {
    if (list[idx] && list[idx].available === true) return idx
    idx += dir
  }
  if (currentCol >= 0 && currentCol < list.length && list[currentCol] && list[currentCol].available === true) {
    return currentCol
  }
  return findInitialBrainCursorCol(list, "", "")
}

// Sanitize multi-line code / diff text for CodeBlock components:
// preserves newlines, expands tabs, strips disallowed control & bidi chars,
// preserves literal '<' and '>' for Text.PlainText rendering, and enforces
// line and character caps.
function sanitizeCodeText(value, maxLen, maxLines) {
  if (typeof value !== "string") return ""
  var charCap = maxLen > 0 ? maxLen : MAX_A2UI_CODE
  var lineCap = maxLines > 0 ? maxLines : MAX_A2UI_CODE_LINES
  var normalized = value.replace(/\r\n/g, "\n").replace(/\r/g, "\n")
  var rawLines = normalized.split("\n")
  var outLines = []
  var truncatedLines = rawLines.length > lineCap
  var limit = Math.min(rawLines.length, lineCap)

  for (var i = 0; i < limit; i++) {
    var cleanLine = rawLines[i]
      .replace(/\t/g, "  ")
      .replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u061C\u200E\u200F\u202A-\u202E\u2066-\u2069]/g, "")
    outLines.push(cleanLine)
  }

  var joined = outLines.join("\n")
  if (truncatedLines) {
    joined = joined.length > 0 ? (joined + "\n… (truncated)") : "… (truncated)"
  }
  joined = joined.replace(/\n+$/, "")
  if (joined.length > charCap) {
    return charCap > 1 ? (joined.slice(0, charCap - 1) + "…") : "…"
  }
  return joined
}

// Sanitize clipboard copy text for CopyButton components: preserves newlines
// and tabs while stripping NUL, other control chars, and Unicode bidi overrides.
function sanitizeCopyText(value, maxLen) {
  if (typeof value !== "string") return ""
  var cap = maxLen > 0 ? maxLen : MAX_A2UI_COPY_TEXT
  var clean = value
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n")
    .replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u061C\u200E\u200F\u202A-\u202E\u2066-\u2069]/g, "")
  if (clean.length > cap) {
    clean = clean.slice(0, cap)
  }
  return clean
}

// Called only by a user-initiated copy. Never place the text in a process
// argument. Reject truncated or ambiguous Unicode as a unit.
function validCopyText(value) {
  if (typeof value !== "string" || value.length > 65536 || !value.trim()) return false
  if (sanitizeCopyText(value, 65536) !== value || /[\u2028\u2029]/.test(value)) return false
  for (var i = 0; i < value.length; i++) {
    var code = value.charCodeAt(i)
    if (code < 0xD800 || code > 0xDFFF) continue
    if (code >= 0xDC00 || i + 1 >= value.length) return false
    var low = value.charCodeAt(++i)
    if (low < 0xDC00 || low > 0xDFFF) return false
  }
  return true
}

// Neutralize HTML/Qt-RichText markup characters before passing any dynamic
// text into an Omarchy-owned component or tooltip whose internal Text format
// this plugin does not own directly.
function sanitizeForSharedUi(value, maxLen) {
  var clean = stripControlChars(value)
    .replace(/</g, "\u2039")
    .replace(/>/g, "\u203A")
  var limit = maxLen > 0 ? maxLen : 180
  if (clean.length > limit) {
    return clean.slice(0, Math.max(1, limit - 1)) + "…"
  }
  return clean
}

function isSafeTurnId(id) {
  return typeof id === "string" && /^[A-Za-z0-9][A-Za-z0-9_-]{5,63}$/.test(id)
}

function isSafeJobId(id) {
  return typeof id === "string" && /^[A-Za-z0-9][A-Za-z0-9_-]{5,63}$/.test(id)
}

function isSafeConversationId(id) {
  return typeof id === "string" && /^[A-Za-z0-9][A-Za-z0-9_-]{3,127}$/.test(id)
}

function isSafeSurfaceId(id) {
  return typeof id === "string" && /^[a-z0-9][a-z0-9_-]{0,63}$/.test(id)
}

function isSafeActionId(id) {
  return typeof id === "string" && /^[a-z0-9][a-z0-9_-]{0,63}$/.test(id)
}

function isSafeNonce(nonce) {
  return typeof nonce === "string" && /^[0-9a-f]{32}$/.test(nonce)
}

function buildUiActionArgv(surfaceId, actionId, nonce) {
  if (!isSafeSurfaceId(surfaceId) || !isSafeActionId(actionId) || !isSafeNonce(nonce)) {
    return null
  }
  return ["orca-ctl", "ui-action", surfaceId, actionId, nonce]
}

function isPrivacyRedactedText(value) {
  if (typeof value !== "string") return false
  var clean = stripControlChars(value).toLowerCase()
  return clean === PRIVACY_REDACTED_SENTINEL || clean === "[redacted]" || clean === "[private request]"
}

function replayTranscriptForTurn(turn) {
  if (!turn || typeof turn !== "object") return ""
  var rawFull = (typeof turn.full_transcript === "string" && turn.full_transcript !== "")
    ? turn.full_transcript
    : turn.fullTranscript
  var full = boundedString(rawFull, MAX_FULL_TRANSCRIPT)
  if (full !== "") {
    if (isPrivacyRedactedText(full)) return ""
    return full
  }
  var display = boundedString(turn.transcript, MAX_TRANSCRIPT)
  if (display === "" || isPrivacyRedactedText(display)) return ""
  // Guard legacy or privacy-suppressed truncated snapshots: never silently
  // replay a 400-char ellipsized transcript when full_transcript is absent.
  if (display.charAt(display.length - 1) === "…") return ""
  return display
}

function canAskTurnAgain(turn) {
  return replayTranscriptForTurn(turn) !== ""
}

function copyTextForTurn(turn) {
  if (!turn || typeof turn !== "object" || turn.transcript === "[private request]") return ""
  if (typeof turn.reply === "string" && turn.reply.trim() !== "") return turn.reply
  var rawFull = (typeof turn.full_transcript === "string" && turn.full_transcript !== "")
    ? turn.full_transcript
    : turn.fullTranscript
  if (typeof rawFull === "string" && rawFull.trim() !== "") return rawFull
  return typeof turn.transcript === "string" ? turn.transcript : ""
}

function buildAskAgainArgv(transcript) {
  var clean = boundedString(transcript, MAX_FULL_TRANSCRIPT)
  if (clean === "" || isPrivacyRedactedText(clean)) return null
  return ["orca-ctl", "ask", "--", clean]
}

function turnCardKey(turn, index) {
  if (turn && typeof turn === "object") {
    if (typeof turn.id === "string" && turn.id !== "") return turn.id
    if (typeof turn.ts_utc === "string" && turn.ts_utc !== "") {
      return turn.ts_utc + ":" + String(index)
    }
  }
  return "turn:" + String(index)
}

function canOpenJob(job) {
  if (!job || typeof job !== "object") return false
  return isSafeJobId(job.id)
}

function hasResumableSession(job) {
  if (!job || typeof job !== "object") return false
  return isSafeConversationId(job.conversation_id)
}

function jobOpenActionLabelKey(job) {
  return hasResumableSession(job) ? "job.action.open" : "job.action.openFolder"
}

function jobOpenTooltipKey(job) {
  var active = !!(job && typeof job === "object" && isJobActiveStatus(job.status))
  if (hasResumableSession(job)) {
    return active ? "tooltip.jobTakeOver" : "tooltip.jobOpen"
  }
  return active ? "tooltip.jobOpenFolderStarting" : "tooltip.jobOpenFolder"
}

function selectedActivityTurnIndex(activeTab, cursorActive, cursorRow, jobCount, turnCount) {
  if (activeTab !== "activity" || cursorActive !== true) return -1
  var jobsLen = Math.max(0, Math.floor(Number(jobCount) || 0))
  var turnsLen = Math.max(0, Math.floor(Number(turnCount) || 0))
  var row = Math.floor(Number(cursorRow))
  if (!isFinite(row) || row < jobsLen) return -1
  var idx = row - jobsLen
  return (idx >= 0 && idx < turnsLen) ? idx : -1
}

function activityTurnActionForKey(key, activeTab, cursorActive, cursorRow, jobCount, turnCount) {
  var idx = selectedActivityTurnIndex(activeTab, cursorActive, cursorRow, jobCount, turnCount)
  if (idx < 0 || typeof key !== "string") return null
  if (key === "y" || key === "Y") return { action: "copy", index: idx }
  if (key === "r" || key === "R") return { action: "ask_again", index: idx }
  return null
}

function extractProcessError(stderrText, stdoutText) {
  var candidates = [stderrText, stdoutText]
  for (var c = 0; c < candidates.length; c++) {
    var raw = candidates[c]
    if (typeof raw !== "string") continue
    var lines = raw.replace(/\r\n/g, "\n").replace(/\r/g, "\n").split("\n")
    for (var i = 0; i < lines.length; i++) {
      var line = stripControlChars(lines[i])
      if (line === "") continue
      line = line.replace(/^error:\s*/i, "").trim()
      if (line === "") continue
      if (line.length > MAX_PROCESS_ERROR) {
        return line.slice(0, Math.max(1, MAX_PROCESS_ERROR - 1)) + "…"
      }
      return line
    }
  }
  return ""
}

function clampNullableInt(value, minVal, maxVal) {
  if (value === null || value === undefined || value === "") return null
  var n = Number(value)
  if (!isFinite(n)) return null
  var rounded = Math.round(n)
  if (rounded < minVal) return minVal
  if (rounded > maxVal) return maxVal
  return rounded
}

function clampNumber(value, minVal, maxVal, fallback) {
  var n = Number(value)
  if (!isFinite(n)) return fallback
  if (n < minVal) return minVal
  if (n > maxVal) return maxVal
  return n
}

function defaultUsageSummary() {
  return {
    today_turns: 0,
    today_local_pct: 0,
    today_est_cost_usd: 0.0,
    cost_note: null,
    today_tokens: 0,
    active_timers: 0
  }
}

function parseUsageSummary(raw) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return defaultUsageSummary()
  return {
    today_turns: typeof raw.today_turns === "number"
      ? Math.round(clampNumber(raw.today_turns, 0, 100000000, 0))
      : 0,
    today_local_pct: typeof raw.today_local_pct === "number"
      ? Math.round(clampNumber(raw.today_local_pct, 0, 100, 0))
      : 0,
    today_est_cost_usd: typeof raw.today_est_cost_usd === "number"
      ? clampNumber(raw.today_est_cost_usd, 0.0, 100000.0, 0.0)
      : 0.0,
    cost_note: raw.cost_note === "partial" || raw.cost_note === "live_audio_rate" ? raw.cost_note : null,
    today_tokens: typeof raw.today_tokens === "number"
      ? Math.round(clampNumber(raw.today_tokens, 0, 1000000000000, 0))
      : 0,
    active_timers: typeof raw.active_timers === "number"
      ? Math.round(clampNumber(raw.active_timers, 0, 999, 0))
      : 0
  }
}

function isSameUsageSummary(a, b) {
  if (a === b) return true
  if (!a || !b || typeof a !== "object" || typeof b !== "object") return false
  return a.today_turns === b.today_turns
    && a.today_local_pct === b.today_local_pct
    && a.today_est_cost_usd === b.today_est_cost_usd
    && a.cost_note === b.cost_note
    && a.today_tokens === b.today_tokens
    && a.active_timers === b.active_timers
}

function formatUsdCost(usd) {
  var n = Number(usd)
  if (!isFinite(n) || n <= 0) return "0.00"
  if (n < 0.01) return n.toFixed(3)
  return n.toFixed(2)
}

var VALID_FILE_INDEX_STATES = {
  idle: true,
  scanning: true,
  ready: true
}

var MAX_FILE_INDEX_LABEL = 48

function parseFileIndexSummary(raw) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null
  var state = typeof raw.state === "string" && VALID_FILE_INDEX_STATES[raw.state]
    ? raw.state
    : "idle"
  return {
    state: state,
    roots_done: typeof raw.roots_done === "number"
      ? Math.round(clampNumber(raw.roots_done, 0, 100000, 0))
      : 0,
    roots_total: typeof raw.roots_total === "number"
      ? Math.round(clampNumber(raw.roots_total, 0, 100000, 0))
      : 0,
    total_files: typeof raw.total_files === "number"
      ? Math.round(clampNumber(raw.total_files, 0, 100000000, 0))
      : 0,
    total_folders: typeof raw.total_folders === "number"
      ? Math.round(clampNumber(raw.total_folders, 0, 100000000, 0))
      : 0,
    total_snippets: typeof raw.total_snippets === "number"
      ? Math.round(clampNumber(raw.total_snippets, 0, 100000000, 0))
      : 0,
    watched_dirs: typeof raw.watched_dirs === "number"
      ? Math.round(clampNumber(raw.watched_dirs, 0, 1000000, 0))
      : 0,
    degraded_dirs: typeof raw.degraded_dirs === "number"
      ? Math.round(clampNumber(raw.degraded_dirs, 0, 1000000, 0))
      : 0,
    last_scan_label: boundedString(raw.last_scan_label, MAX_FILE_INDEX_LABEL)
  }
}

function isSameFileIndexSummary(a, b) {
  if (a === b) return true
  if (!a || !b || typeof a !== "object" || typeof b !== "object") return false
  return a.state === b.state
    && a.roots_done === b.roots_done
    && a.roots_total === b.roots_total
    && a.total_files === b.total_files
    && a.total_folders === b.total_folders
    && a.total_snippets === b.total_snippets
    && a.watched_dirs === b.watched_dirs
    && a.degraded_dirs === b.degraded_dirs
    && a.last_scan_label === b.last_scan_label
}

function decomposeFileIndexSummary(summary) {
  if (!summary || typeof summary !== "object") return null
  var state = typeof summary.state === "string" && VALID_FILE_INDEX_STATES[summary.state]
    ? summary.state
    : "idle"
  if (state === "scanning") {
    var totalRoots = Math.max(0, Math.round(Number(summary.roots_total) || 0))
    var doneRoots = Math.max(0, Math.round(Number(summary.roots_done) || 0))
    if (totalRoots > 0) {
      return {
        kind: "scanningProgress",
        key: "fileIndex.scanningProgress",
        doneRoots: Math.min(doneRoots, totalRoots),
        totalRoots: totalRoots
      }
    }
    return {
      kind: "scanning",
      key: "fileIndex.scanning"
    }
  }
  var totalFiles = Math.max(0, Math.round(Number(summary.total_files) || 0))
  var totalFolders = Math.max(0, Math.round(Number(summary.total_folders) || 0))
  var totalItems = totalFiles + totalFolders
  if (state === "ready") {
    var watched = Math.max(0, Math.round(Number(summary.watched_dirs) || 0))
    return {
      kind: "ready",
      key: "fileIndex.ready",
      totalItems: totalItems,
      watchedDirs: watched
    }
  }
  if (totalItems > 0) {
    return {
      kind: "idleCount",
      key: "fileIndex.idleCount",
      totalItems: totalItems
    }
  }
  return {
    kind: "idle",
    key: "fileIndex.idle"
  }
}

function _formatPlaceholders(template, args) {
  return String(template || "").replace(/%([1-9])/g, function(match, idx) {
    var val = args[Number(idx) - 1]
    return val !== undefined ? String(val) : match
  })
}

function formatFileIndexSummary(summary, strings, formatNumber) {
  var parts = decomposeFileIndexSummary(summary)
  if (!parts) return ""
  var fmtNum = typeof formatNumber === "function"
    ? formatNumber
    : function(n) { return String(n) }
  var hasT = !!strings && typeof strings.t === "function"
  var hasTn = !!strings && typeof strings.tn === "function"

  if (parts.kind === "scanningProgress") {
    var scanTmpl = hasT ? strings.t(parts.key) : "Indexing %1/%2…"
    return _formatPlaceholders(scanTmpl, [fmtNum(parts.doneRoots), fmtNum(parts.totalRoots)])
  }
  if (parts.kind === "scanning") {
    return hasT ? strings.t(parts.key) : "Indexing…"
  }
  if (parts.kind === "ready") {
    var readyTmpl = hasTn
      ? strings.tn(parts.key, parts.totalItems)
      : (parts.totalItems === 1 ? "Ready · %1 item · %2 watched" : "Ready · %1 items · %2 watched")
    return _formatPlaceholders(readyTmpl, [fmtNum(parts.totalItems), fmtNum(parts.watchedDirs)])
  }
  if (parts.kind === "idleCount") {
    var idleCountTmpl = hasTn
      ? strings.tn(parts.key, parts.totalItems)
      : (parts.totalItems === 1 ? "Idle · %1 item" : "Idle · %1 items")
    return _formatPlaceholders(idleCountTmpl, [fmtNum(parts.totalItems)])
  }
  return hasT ? strings.t(parts.key) : "Idle"
}

// Accept geometry only. Avoid retaining arbitrary text, unknown fields or
// off-screen rectangles in the non-interactive control marker.
function parseControlGuide(value) {
  if (!value || typeof value.screen !== "string" ||
      !/^[a-zA-Z0-9._-]{1,100}$/.test(value.screen)) return null;
  const keys = ["id", "screen_width", "screen_height", "x", "y", "width", "height", "expires_at_ms"];
  const item = { screen: value.screen };
  for (const key of keys) {
    if (!Number.isSafeInteger(value[key]) || value[key] < 0) return null;
    item[key] = value[key];
  }
  if (item.id === 0 || item.width < 1 || item.height < 1 ||
      item.screen_width > 65536 || item.screen_height > 65536 ||
      item.x + item.width > item.screen_width || item.y + item.height > item.screen_height ||
      item.expires_at_ms <= Date.now() || item.expires_at_ms > Date.now() + 8000) return null;
  return item;
}

function defaultState() {
  return {
    version: 1,
    state: "idle",
    trigger_mode: "",
    transcript: "",
    reply: "",
    route: "",
    locality: "",
    model_id: "",
    tool_name: "",
    error_message: "",
    ttfa_ms: null,
    total_ms: null,
    tts_engine: "",
    wake_enabled: false,
    wake_available: false,
    wake_phrase: null,
    wake_full_assistant: false,
    stats_turns_total: 0,
    stats_t0_hit_rate_pct: 0.0,
    stats_p50_ttfa_ms: null,
    updated_at_ms: 0,
    seq: 0,
    draft_epoch: 0,
    control_guide: null,
    memory_epoch: 0,
    recent_turns: [],
    active_jobs: [],
    recent_jobs: [],
    job_announcement: null,
    active_overlay: null,
    active_glance: null,
    drawer_surfaces: [],
    usage_summary: defaultUsageSummary(),
    file_index_summary: null,
    active_thread_turns: 0,
    discourse_mode: null,
    browser_connected: false,
    browser_activity: "",
    conversation_mode: false,
    duplex_barge_in_armed: false,
    live_mic_open: false,
    capture_deadline_ms: 0,
    awaiting_followup: false,
    brain_provider: "",
    brain_model: "",
    brain_label: "",
    brain_options: [],
    glow_mode: "pill",
    runtime_mode: "hybrid",
    runtime_mode_label: "",
    local_available: false,
    cloud_live_available: false
  }
}

function shouldApplySnapshot(prev, next, stateLoaded) {
  if (!next || typeof next !== "object") return false
  if (!stateLoaded || !prev || typeof prev !== "object") return true

  var prevTs = Number(prev.updated_at_ms) || 0
  var nextTs = Number(next.updated_at_ms) || 0
  var prevSeq = Number(prev.seq) || 0
  var nextSeq = Number(next.seq) || 0

  if (nextTs <= 0 && nextSeq <= 0 && (prevTs > 0 || prevSeq > 0)) {
    return false
  }

  // Prefer strictly monotonic `seq` on the same daemon run so NTP / wall-clock
  // backward jitter never drops newer snapshots. On daemon restart `seq` resets
  // while `updated_at_ms` advances strictly past `prevTs`.
  if (prevSeq > 0 && nextSeq > 0) {
    if (nextSeq > prevSeq) return true
    if (nextSeq < prevSeq) {
      return prevTs > 0 && nextTs > prevTs
    }
    if (prevTs > 0 && nextTs > 0 && nextTs < prevTs) return false
    return true
  }

  if (prevTs > 0) {
    if (nextTs <= 0) return false
    if (nextTs < prevTs) return false
  }
  return true
}

function parseTurn(raw) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null
  var id = boundedString(raw.id, 64)
  if (!isSafeTurnId(id)) id = ""

  var route = normalizeRoute(raw.route)
  var locality = typeof raw.locality === "string" && VALID_LOCALITIES[raw.locality] ? raw.locality : ""
  var trigger = typeof raw.trigger_mode === "string" && VALID_TRIGGERS[raw.trigger_mode] ? raw.trigger_mode : ""

  var tools = []
  if (Array.isArray(raw.tool_names)) {
    var limit = Math.min(raw.tool_names.length, MAX_TOOLS_PER_TURN)
    for (var i = 0; i < limit; i++) {
      var tool = boundedString(raw.tool_names[i], MAX_TOOL_NAME)
      if (tool !== "") tools.push(tool)
    }
  }

  return {
    id: id,
    ts_utc: boundedString(raw.ts_utc, 40),
    trigger_mode: trigger,
    route: route,
    locality: locality,
    transcript: boundedString(raw.transcript, MAX_TRANSCRIPT),
    full_transcript: boundedString(raw.full_transcript, MAX_FULL_TRANSCRIPT),
    reply: boundedString(raw.reply, MAX_REPLY),
    tool_names: tools,
    ttfa_ms: clampNullableInt(raw.ttfa_ms, 0, 600000),
    total_ms: clampNullableInt(raw.total_ms, 0, 600000),
    ok: raw.ok === true,
    user_feedback: boundedString(raw.user_feedback, MAX_FEEDBACK)
  }
}

function parseJob(raw) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null
  var id = boundedString(raw.id, 64)
  if (!isSafeJobId(id)) id = ""

  var convId = boundedString(raw.conversation_id, 128)
  if (!isSafeConversationId(convId)) convId = ""

  var harness = boundedString(raw.harness, MAX_JOB_HARNESS)
  var mode = typeof raw.mode === "string" && VALID_JOB_MODES[raw.mode] ? raw.mode : "plan"
  var effort = typeof raw.effort === "string" && VALID_JOB_EFFORTS[raw.effort] ? raw.effort : "medium"
  var status = typeof raw.status === "string" && VALID_JOB_STATUSES[raw.status] ? raw.status : "queued"
  var wtState = typeof raw.worktree_state === "string" && VALID_WORKTREE_STATES[raw.worktree_state]
    ? raw.worktree_state
    : ""

  return {
    id: id,
    harness: harness,
    conversation_id: convId,
    workdir: boundedString(raw.workdir, MAX_JOB_WORKDIR),
    title: boundedString(raw.title, MAX_JOB_TITLE),
    mode: mode,
    effort: effort,
    status: status,
    current_step: boundedString(raw.current_step, MAX_JOB_STEP),
    summary: boundedString(raw.summary, MAX_JOB_SUMMARY),
    error_text: boundedString(raw.error_text, MAX_JOB_SUMMARY),
    created_at_utc: boundedString(raw.created_at_utc, 40),
    started_at_utc: boundedString(raw.started_at_utc, 40),
    finished_at_utc: boundedString(raw.finished_at_utc, 40),
    duration_ms: clampNullableInt(raw.duration_ms, 0, MAX_JOB_DURATION_MS),
    worktree_state: wtState,
    diff_stat: boundedString(raw.diff_stat, MAX_JOB_DIFF_STAT)
  }
}

function parseJobAnnouncement(raw) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null
  var jobId = boundedString(raw.job_id, 64)
  if (!isSafeJobId(jobId)) jobId = ""
  var title = boundedString(raw.title, MAX_JOB_TITLE)
  var message = boundedString(raw.message, MAX_REPLY)
  if (title === "" && message === "") return null
  var status = raw.status === "failed" ? "failed" : "completed"

  return {
    job_id: jobId,
    title: title,
    status: status,
    message: message
  }
}

function normalizeA2UiChildren(rawChildren, nextDepth, budget) {
  var out = []
  if (!Array.isArray(rawChildren) || nextDepth > A2UI_MAX_DEPTH || budget.remaining <= 0) {
    return out
  }
  for (var i = 0; i < rawChildren.length; i++) {
    if (budget.remaining <= 0) break
    var child = normalizeA2UiComponent(rawChildren[i], nextDepth, budget)
    if (child !== null) out.push(child)
  }
  return out
}

function normalizeA2UiComponent(raw, depth, budget) {
  if (depth > A2UI_MAX_DEPTH || budget.remaining <= 0) return null
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null
  var t = raw.type
  if (typeof t !== "string") return null

  if (t === "card") {
    budget.remaining -= 1
    return {
      type: "card",
      title: boundedString(raw.title, MAX_SURFACE_TITLE),
      children: normalizeA2UiChildren(raw.children, depth + 1, budget)
    }
  }

  if (t === "column" || t === "row") {
    budget.remaining -= 1
    return {
      type: t,
      spacing: clampNullableInt(raw.spacing, 0, 32),
      children: normalizeA2UiChildren(raw.children, depth + 1, budget)
    }
  }

  if (t === "text") {
    budget.remaining -= 1
    var tone = typeof raw.tone === "string" && VALID_A2UI_TEXT_TONES[raw.tone] ? raw.tone : "default"
    var weight = typeof raw.weight === "string" && VALID_A2UI_TEXT_WEIGHTS[raw.weight] ? raw.weight : "normal"
    return {
      type: "text",
      text: budget.review ? reviewText(raw.text, MAX_A2UI_TEXT) : boundedString(raw.text, MAX_A2UI_TEXT),
      tone: tone,
      weight: weight
    }
  }

  if (t === "badge") {
    var badgeLabel = boundedString(raw.label, MAX_A2UI_BADGE)
    if (badgeLabel === "") return null
    budget.remaining -= 1
    var badgeTone = typeof raw.tone === "string" && VALID_A2UI_BADGE_TONES[raw.tone] ? raw.tone : "default"
    return {
      type: "badge",
      label: badgeLabel,
      tone: badgeTone
    }
  }

  if (t === "key_value") {
    var kvKey = boundedString(raw.key, MAX_A2UI_KV_KEY)
    if (kvKey === "") return null
    budget.remaining -= 1
    return {
      type: "key_value",
      key: kvKey,
      value: budget.review ? reviewText(raw.value, MAX_A2UI_KV_VALUE) : boundedString(raw.value, MAX_A2UI_KV_VALUE)
    }
  }

  if (t === "code_block") {
    budget.remaining -= 1
    var maxLines = clampNullableInt(raw.max_lines, 1, MAX_A2UI_CODE_LINES)
    return {
      type: "code_block",
      text: sanitizeCodeText(raw.text, MAX_A2UI_CODE, MAX_A2UI_CODE_LINES),
      max_lines: maxLines
    }
  }

  if (t === "divider") {
    budget.remaining -= 1
    return { type: "divider" }
  }

  if (t === "button") {
    var actionId = typeof raw.action_id === "string" ? raw.action_id.trim() : ""
    if (!isSafeActionId(actionId) || budget.seenActions[actionId]) return null
    var btnLabel = boundedString(raw.label, MAX_A2UI_BUTTON_LABEL)
    if (btnLabel === "") return null
    budget.remaining -= 1
    budget.seenActions[actionId] = true
    var btnStyle = typeof raw.style === "string" && VALID_A2UI_BUTTON_STYLES[raw.style] ? raw.style : "secondary"
    var hotkey = typeof raw.hotkey === "string" && VALID_A2UI_HOTKEYS[raw.hotkey] && !budget.seenHotkeys[raw.hotkey]
      ? raw.hotkey
      : ""
    if (hotkey !== "") {
      budget.seenHotkeys[hotkey] = actionId
    }
    return {
      type: "button",
      action_id: actionId,
      label: btnLabel,
      style: btnStyle,
      hotkey: hotkey
    }
  }

  if (t === "progress_bar") {
    var pbLabel = boundedString(raw.label, MAX_A2UI_PROGRESS_LABEL)
    if (pbLabel === "") return null
    budget.remaining -= 1
    var pbTone = typeof raw.tone === "string" && VALID_A2UI_TONES[raw.tone] ? raw.tone : "default"
    var pbValue = typeof raw.value === "number" ? clampNumber(raw.value, 0, 100, 0) : 0
    return {
      type: "progress_bar",
      label: pbLabel,
      value: pbValue,
      value_text: boundedString(raw.value_text, MAX_A2UI_PROGRESS_VALUE_TEXT),
      tone: pbTone
    }
  }

  if (t === "metric_tile") {
    var mtLabel = boundedString(raw.label, MAX_A2UI_METRIC_LABEL)
    var mtValue = boundedString(raw.value, MAX_A2UI_METRIC_VALUE)
    if (mtLabel === "" || mtValue === "") return null
    budget.remaining -= 1
    var mtTone = typeof raw.tone === "string" && VALID_A2UI_TONES[raw.tone] ? raw.tone : "default"
    return {
      type: "metric_tile",
      label: mtLabel,
      value: mtValue,
      sublabel: boundedString(raw.sublabel, MAX_A2UI_METRIC_SUBLABEL),
      tone: mtTone
    }
  }

  if (t === "list_row") {
    var lrLabel = boundedString(raw.label, MAX_A2UI_LIST_LABEL)
    if (lrLabel === "") return null
    budget.remaining -= 1
    var lrTone = typeof raw.tone === "string" && VALID_A2UI_TONES[raw.tone] ? raw.tone : "default"
    return {
      type: "list_row",
      label: lrLabel,
      sublabel: boundedString(raw.sublabel, MAX_A2UI_LIST_SUBLABEL),
      value: boundedString(raw.value, MAX_A2UI_LIST_VALUE),
      badge: boundedString(raw.badge, MAX_A2UI_LIST_BADGE),
      tone: lrTone
    }
  }

  if (t === "copy_button") {
    var cbLabel = boundedString(raw.label, MAX_A2UI_BUTTON_LABEL)
    var cbText = sanitizeCopyText(raw.copy_text, MAX_A2UI_COPY_TEXT)
    if (cbLabel === "" || cbText.trim() === "") return null
    budget.remaining -= 1
    var cbStyle = typeof raw.style === "string" && VALID_A2UI_COPY_BUTTON_STYLES[raw.style]
      ? raw.style
      : "secondary"
    return {
      type: "copy_button",
      label: cbLabel,
      copy_text: cbText,
      style: cbStyle
    }
  }

  // Unknown component types are safely ignored.
  return null
}

function parseA2UiSurface(raw, expectedPlacement) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null
  if (raw.version !== undefined && raw.version !== 1) return null

  var surfaceId = typeof raw.surface_id === "string" ? raw.surface_id.trim() : ""
  if (!isSafeSurfaceId(surfaceId)) return null

  var nonce = typeof raw.nonce === "string" ? raw.nonce.trim() : ""
  if (!isSafeNonce(nonce)) return null

  var placement = typeof raw.placement === "string" && VALID_A2UI_PLACEMENTS[raw.placement] ? raw.placement : ""
  if (placement === "") return null
  if (expectedPlacement && placement !== expectedPlacement) return null

  var category = typeof raw.category === "string" && VALID_A2UI_CATEGORIES[raw.category] ? raw.category : "info"
  var title = boundedString(raw.title, MAX_SURFACE_TITLE)
  if (title === "") return null
  var subtitle = boundedString(raw.subtitle, MAX_SURFACE_SUBTITLE)
  var risk = typeof raw.risk === "string" && VALID_A2UI_RISKS[raw.risk] ? raw.risk : ""

  var budget = {
    review: placement === "overlay",
    remaining: A2UI_MAX_COMPONENTS,
    seenActions: {},
    seenHotkeys: {}
  }
  var components = normalizeA2UiChildren(raw.components, 1, budget)
  if (components.length === 0) return null

  return {
    version: 1,
    surface_id: surfaceId,
    placement: placement,
    category: category,
    nonce: nonce,
    title: title,
    subtitle: subtitle,
    risk: risk,
    components: components,
    created_at_ms: Math.round(clampNumber(raw.created_at_ms, 0, 9999999999999, 0)),
    expires_at_ms: clampNullableInt(raw.expires_at_ms, 0, 9999999999999),
    hotkey_map: budget.seenHotkeys,
    component_count: A2UI_MAX_COMPONENTS - budget.remaining
  }
}

function findHotkeyAction(surface, hotkey) {
  if (!surface || typeof surface !== "object") return ""
  if (typeof hotkey !== "string" || !VALID_A2UI_HOTKEYS[hotkey]) return ""
  if (surface.hotkey_map && typeof surface.hotkey_map[hotkey] === "string") {
    var mapped = surface.hotkey_map[hotkey]
    return isSafeActionId(mapped) ? mapped : ""
  }

  function walk(list, depth) {
    var items = asList(list)
    if (items.length === 0 || depth > A2UI_MAX_DEPTH) return ""
    for (var i = 0; i < items.length; i++) {
      var c = items[i]
      if (!c || typeof c !== "object") continue
      if (c.type === "button" && c.hotkey === hotkey && isSafeActionId(c.action_id)) {
        return c.action_id
      }
      if (isListLike(c.children)) {
        var found = walk(c.children, depth + 1)
        if (found !== "") return found
      }
    }
    return ""
  }

  return walk(surface.components, 1)
}

function isSurfaceExpired(surface, nowMs) {
  if (!surface || typeof surface !== "object") return false
  if (surface.expires_at_ms === null || surface.expires_at_ms === undefined) return false
  var exp = Number(surface.expires_at_ms)
  var now = Number(nowMs)
  if (!isFinite(exp) || !isFinite(now)) return false
  return now >= exp
}

function a2uiRiskLabelKey(risk) {
  if (risk === "high") return "a2ui.risk.high"
  if (risk === "medium") return "a2ui.risk.medium"
  if (risk === "low") return "a2ui.risk.low"
  return ""
}

function a2uiCategoryLabelKey(category) {
  if (category === "approval") return "a2ui.category.approval"
  if (category === "job_diff") return "a2ui.category.jobDiff"
  if (category === "crash_triage") return "a2ui.category.crashTriage"
  if (category === "info_card" || category === "info") return "a2ui.category.infoCard"
  if (category === "usage_metrics") return "a2ui.category.usageMetrics"
  if (category === "quick_control") return "a2ui.category.quickControl"
  if (category === "timer") return "a2ui.category.timer"
  if (category === "memory") return "a2ui.category.memory"
  return ""
}

function a2uiCategoryGlyph(category) {
  if (category === "job_diff") return "󰦓"
  if (category === "crash_triage") return "󰀪"
  if (category === "approval") return "󰒃"
  if (category === "usage_metrics") return "󰄨"
  if (category === "quick_control") return "󰒓"
  if (category === "timer") return "󰔛"
  if (category === "memory") return "󰧑"
  return "󰋽"
}

function isDismissibleSurfaceCategory(category) {
  return category === "info"
    || category === "info_card"
    || category === "usage_metrics"
    || category === "quick_control"
    || category === "timer"
    || category === "memory"
}

function surfaceHasAction(surface, actionId) {
  if (!surface || typeof surface !== "object" || !isSafeActionId(actionId)) return false
  function walk(list, depth) {
    var items = asList(list)
    if (items.length === 0 || depth > A2UI_MAX_DEPTH) return false
    for (var i = 0; i < items.length; i++) {
      var c = items[i]
      if (!c || typeof c !== "object") continue
      if (c.type === "button" && c.action_id === actionId) return true
      if (isListLike(c.children) && walk(c.children, depth + 1)) return true
    }
    return false
  }
  return walk(surface.components, 1)
}

function a2uiHotkeyLabel(hotkey) {
  if (hotkey === "enter") return "↵"
  if (hotkey === "escape") return "Esc"
  if (hotkey === "1" || hotkey === "2" || hotkey === "3") return hotkey
  return ""
}

function worktreeStateLabelKey(wtState) {
  if (wtState === "pending_review") return "job.worktree.pendingReview"
  if (wtState === "applied") return "job.worktree.applied"
  if (wtState === "discarded") return "job.worktree.discarded"
  return ""
}

function discourseModeLabelKey(mode) {
  if (mode === "new_topic") return "discourse.newTopic"
  if (mode === "continue_thread") return "discourse.continueThread"
  if (mode === "job_followup") return "discourse.jobFollowup"
  if (mode === "ephemeral_t0") return "discourse.ephemeralT0"
  return ""
}

function parseUiState(rawText) {
  var fallback = defaultState()
  if (typeof rawText !== "string") return fallback
  var trimmed = rawText.trim()
  if (!trimmed || trimmed.length > MAX_PAYLOAD_BYTES) return fallback

  var obj
  try {
    obj = JSON.parse(trimmed)
  } catch (e) {
    return fallback
  }

  if (!obj || typeof obj !== "object" || Array.isArray(obj)) return fallback
  if (obj.version !== undefined && obj.version !== 1) return fallback

  var state = typeof obj.state === "string" && VALID_STATES[obj.state] ? obj.state : "idle"
  var trigger = typeof obj.trigger_mode === "string" && VALID_TRIGGERS[obj.trigger_mode] ? obj.trigger_mode : ""
  var route = normalizeRoute(obj.route)
  var locality = typeof obj.locality === "string" && VALID_LOCALITIES[obj.locality] ? obj.locality : ""

  var recent = []
  if (Array.isArray(obj.recent_turns)) {
    var count = Math.min(obj.recent_turns.length, MAX_RECENT_TURNS)
    for (var i = 0; i < count; i++) {
      var parsedTurn = parseTurn(obj.recent_turns[i])
      if (parsedTurn) recent.push(parsedTurn)
    }
  }

  var activeJobs = []
  if (Array.isArray(obj.active_jobs)) {
    var activeCount = Math.min(obj.active_jobs.length, MAX_ACTIVE_JOBS)
    for (var j = 0; j < activeCount; j++) {
      var parsedActive = parseJob(obj.active_jobs[j])
      if (parsedActive) activeJobs.push(parsedActive)
    }
  }

  var recentJobs = []
  if (Array.isArray(obj.recent_jobs)) {
    var recentJobCount = Math.min(obj.recent_jobs.length, MAX_RECENT_JOBS)
    for (var k = 0; k < recentJobCount; k++) {
      var parsedRecent = parseJob(obj.recent_jobs[k])
      if (parsedRecent) recentJobs.push(parsedRecent)
    }
  }

  var activeOverlay = parseA2UiSurface(obj.active_overlay, "overlay")

  var activeGlance = parseA2UiSurface(obj.active_glance)
  if (activeGlance && activeGlance.placement === "overlay") {
    activeGlance = null
  }

  var drawerSurfaces = []
  if (Array.isArray(obj.drawer_surfaces)) {
    for (var m = 0; m < obj.drawer_surfaces.length; m++) {
      if (drawerSurfaces.length >= MAX_DRAWER_SURFACES) break
      var parsedSurface = parseA2UiSurface(obj.drawer_surfaces[m], "drawer")
      if (parsedSurface) drawerSurfaces.push(parsedSurface)
    }
  }

  var usageSummary = parseUsageSummary(obj.usage_summary)
  var fileIndexSummary = parseFileIndexSummary(obj.file_index_summary)

  var activeThreadTurns = typeof obj.active_thread_turns === "number"
    ? Math.round(clampNumber(obj.active_thread_turns, 0, 100000, 0))
    : 0
  var discourseMode = typeof obj.discourse_mode === "string" && VALID_DISCOURSE_MODES[obj.discourse_mode]
    ? obj.discourse_mode
    : null
  var glowMode = typeof obj.glow_mode === "string" && VALID_GLOW_MODES[obj.glow_mode] === true
    ? obj.glow_mode
    : "pill"

  var brainOptions = []
  var seenBrainKeys = {}
  if (Array.isArray(obj.brain_options)) {
    for (var b = 0; b < obj.brain_options.length; b++) {
      if (brainOptions.length >= MAX_BRAIN_OPTIONS) break
      var parsedBrain = parseBrainOption(obj.brain_options[b])
      if (parsedBrain) {
        var brainKey = parsedBrain.provider + "\0" + parsedBrain.model
        if (!seenBrainKeys[brainKey]) {
          seenBrainKeys[brainKey] = true
          brainOptions.push(parsedBrain)
        }
      }
    }
  }

  return {
    version: 1,
    state: state,
    trigger_mode: trigger,
    transcript: boundedString(obj.transcript, MAX_TRANSCRIPT),
    reply: boundedString(obj.reply, MAX_REPLY),
    route: route,
    locality: locality,
    model_id: boundedString(obj.model_id, MAX_MODEL_ID),
    tool_name: boundedString(obj.tool_name, MAX_TOOL_NAME),
    error_message: boundedString(obj.error_message, MAX_ERROR),
    ttfa_ms: clampNullableInt(obj.ttfa_ms, 0, 600000),
    total_ms: clampNullableInt(obj.total_ms, 0, 600000),
    tts_engine: boundedString(obj.tts_engine, MAX_TTS_ENGINE),
    wake_enabled: obj.wake_enabled === true,
    wake_full_assistant: obj.wake_full_assistant === true,
    wake_available: obj.wake_available === true,
    wake_phrase: obj.wake_phrase === "hey_orca" || obj.wake_phrase === "hey_jarvis" ? obj.wake_phrase : null,
    stats_turns_total: Math.round(clampNumber(obj.stats_turns_total, 0, 100000000, 0)),
    stats_t0_hit_rate_pct: clampNumber(obj.stats_t0_hit_rate_pct, 0.0, 100.0, 0.0),
    stats_p50_ttfa_ms: clampNullableInt(obj.stats_p50_ttfa_ms, 0, 600000),
    updated_at_ms: Math.round(clampNumber(obj.updated_at_ms, 0, 9999999999999, 0)),
    seq: Math.round(clampNumber(obj.seq, 0, 9007199254740991, 0)),
    memory_epoch: Math.round(clampNumber(obj.memory_epoch, 0, 9007199254740991, 0)),
    control_guide: parseControlGuide(obj.control_guide),
    draft_epoch: Math.round(clampNumber(obj.draft_epoch, 0, 9007199254740991, 0)),
    recent_turns: recent,
    active_jobs: activeJobs,
    recent_jobs: recentJobs,
    job_announcement: parseJobAnnouncement(obj.job_announcement),
    active_overlay: activeOverlay,
    active_glance: activeGlance,
    drawer_surfaces: drawerSurfaces,
    usage_summary: usageSummary,
    file_index_summary: fileIndexSummary,
    active_thread_turns: activeThreadTurns,
    discourse_mode: discourseMode,
    browser_connected: obj.browser_connected === true,
    browser_activity: boundedString(obj.browser_activity, MAX_BROWSER_ACTIVITY),
    conversation_mode: obj.conversation_mode === true,
    duplex_barge_in_armed: obj.duplex_barge_in_armed === true,
    live_mic_open: obj.live_mic_open === true,
    capture_deadline_ms: Math.round(clampNumber(obj.capture_deadline_ms, 0, 9999999999999, 0)),
    awaiting_followup: obj.awaiting_followup === true,
    brain_provider: parseBrainProviderField(obj.brain_provider),
    brain_model: parseBrainModelField(obj.brain_model),
    brain_label: cleanText(obj.brain_label, MAX_BRAIN_LABEL),
    brain_options: brainOptions,
    glow_mode: glowMode,
    runtime_mode: normalizeRuntimeMode(obj.runtime_mode),
    runtime_mode_label: cleanText(obj.runtime_mode_label, MAX_RUNTIME_MODE_LABEL),
    local_available: obj.local_available === true,
    cloud_live_available: obj.cloud_live_available === true
  }
}

function parseLevel(rawText) {
  if (typeof rawText !== "string") return 0.0
  var trimmed = rawText.trim()
  if (!trimmed || trimmed.length > 32) return 0.0
  var n = Number(trimmed)
  if (!isFinite(n)) return 0.0
  if (n < 0.0) return 0.0
  if (n > 1.0) return 1.0
  return n
}

function isBusyState(state) {
  return state === "listening"
    || state === "transcribing"
    || state === "thinking"
    || state === "tool_running"
    || state === "speaking"
}

function isProcessingState(state) {
  return state === "transcribing"
    || state === "thinking"
    || state === "tool_running"
}

function isBrowserActive(state) {
  if (!state || typeof state !== "object") return false
  return typeof state.browser_activity === "string" && state.browser_activity.trim().length > 0
}

// Keep wake listening and an open Live microphone free of the PTT countdown.
// The recorder uses monotonic time. A stale display never opens or closes it.
function manualCaptureSeconds(state, now) {
  if (!state || state.state !== "listening" || !state.capture_deadline_ms
    || state.awaiting_followup || state.live_mic_open
    || (state.trigger_mode !== "ptt" && state.trigger_mode !== "toggle")) return -1
  return Math.max(0, Math.ceil((state.capture_deadline_ms - now) / 1000))
}

function pillVisible(state) {
  if (!state || typeof state !== "object") return false
  if (typeof state.state === "string" && VALID_STATES[state.state] === true && state.state !== "idle") {
    return true
  }
  if (state.awaiting_followup === true) {
    return true
  }
  return isBrowserActive(state)
}

function pillGlowActive(snapshot) {
  if (!snapshot || typeof snapshot !== "object") return false
  return snapshot.glow_mode !== "off" && pillVisible(snapshot)
}

function edgeGlowActive(snapshot) {
  if (!snapshot || typeof snapshot !== "object") return false
  if (snapshot.glow_mode !== "edge") return false
  if (snapshot.active_overlay !== null && snapshot.active_overlay !== undefined) return false
  return pillVisible(snapshot)
}

// Browser element names can be placeholders, aliases or page-authored text.
// Show the operation here. The approval view has the exact, separate payload.
function voiceBrowserKey(activity) {
  if (typeof activity !== "string") return "pill.browser"
  if (/^(Opening the X composer|Focusing the X editor)/.test(activity)) return "pill.composer"
  if (/^Writing your draft on X/.test(activity)) return "pill.drafting"
  if (/^Posting from @/.test(activity)) return "pill.posting"
  if (/^Opening /.test(activity)) return "pill.opening"
  if (/^Typing /.test(activity)) return "pill.typing"
  if (/^Scrolling /.test(activity)) return "pill.scrolling"
  if (/^Selecting /.test(activity)) return "pill.selecting"
  return "pill.browser"
}

function isJobActiveStatus(status) {
  return status === "queued" || status === "running"
}

function combineJobs(activeJobs, recentJobs) {
  var out = []
  var seen = {}
  var i, item
  var active = asList(activeJobs)
  for (i = 0; i < active.length; i++) {
    item = active[i]
    if (!item) continue
    if (item.id !== "") seen[item.id] = true
    out.push(item)
  }
  var recent = asList(recentJobs)
  for (i = 0; i < recent.length; i++) {
    item = recent[i]
    if (!item) continue
    if (item.id !== "" && seen[item.id]) continue
    if (item.id !== "") seen[item.id] = true
    out.push(item)
  }
  return out
}

// Leave a stable reading window while a long spoken transcript streams in.
function voiceCaption(reply) {
  if (typeof reply !== "string") return ""
  var text = reply.replace(/\s+/g, " ").trim()
  if (text.length <= 88) return text
  var tail = Array.from(text).slice(-84).join("")
  var start = tail.indexOf(" ")
  return "…" + (start >= 0 && start < 22 ? tail.slice(start) : tail)
}

function voiceActionKey(tool) {
  if (typeof tool !== "string") return "state.toolRunning"
  if (tool === "project_open") return "pill.project"
  if (tool === "browser_media" || tool === "close_video_player") return "pill.player"
  if (tool === "focused_control") return "pill.focusedControl"
  if (tool.indexOf("browser_") === 0 || tool === "open_url") return "pill.browser"
  if (tool.indexOf("file_") === 0) return "pill.files"
  if (tool.indexOf("window_") === 0 || tool.indexOf("workspace_") === 0) return "pill.desktop"
  if (tool === "system_inspect") return "pill.inspect"
  return "state.toolRunning"
}

function stateLabelKey(state) {
  switch (state) {
    case "listening": return "state.listening"
    case "transcribing": return "state.transcribing"
    case "thinking": return "state.thinking"
    case "tool_running": return "state.toolRunning"
    case "speaking": return "state.speaking"
    case "done": return "state.done"
    case "job_done": return "state.jobDone"
    case "cancelled": return "state.cancelled"
    case "error": return "state.error"
    default: return "state.idle"
  }
}

function jobStatusLabelKey(status) {
  switch (status) {
    case "queued": return "job.status.queued"
    case "running": return "job.status.running"
    case "completed": return "job.status.done"
    case "failed": return "job.status.failed"
    case "cancelled": return "job.status.cancelled"
    default: return "job.status.running"
  }
}

function jobModeLabelKey(mode) {
  return mode === "execute" ? "job.mode.edit" : "job.mode.plan"
}

function formatHarnessName(harness) {
  var key = boundedString(harness, MAX_JOB_HARNESS).toLowerCase()
  if (key === "" || key === "agy") return "AGY"
  if (key === "claude") return "Claude"
  if (key === "codex") return "Codex"
  if (key === "ollama") return "Ollama"
  if (key === "opencode") return "OpenCode"
  return boundedString(harness, MAX_JOB_HARNESS).toUpperCase()
}

function computeJobElapsedMs(job, nowMs) {
  if (!job || typeof job !== "object") return null
  var active = isJobActiveStatus(job.status)
  if (!active && job.duration_ms !== null && job.duration_ms !== undefined) {
    return job.duration_ms
  }
  var refIso = job.started_at_utc || job.created_at_utc
  if (typeof refIso === "string" && refIso.length >= 10) {
    var startMs = Date.parse(refIso)
    var now = Number(nowMs)
    if (isFinite(startMs) && isFinite(now)) {
      return Math.max(0, Math.min(MAX_JOB_DURATION_MS, Math.round(now - startMs)))
    }
  }
  if (job.duration_ms !== null && job.duration_ms !== undefined) {
    return job.duration_ms
  }
  return null
}

function decomposeDuration(ms, preferSeconds) {
  if (ms === null || ms === undefined) return null
  var n = Number(ms)
  if (!isFinite(n) || n < 0) return null
  var clamped = Math.round(n)
  if (clamped < 1000) {
    if (preferSeconds) return { kind: "sec", primary: 0, secondary: 0 }
    return { kind: "ms", primary: clamped, secondary: 0 }
  }
  var totalSec = Math.floor(clamped / 1000)
  if (totalSec < 60) {
    return { kind: "sec", primary: totalSec, secondary: 0 }
  }
  var totalMin = Math.floor(totalSec / 60)
  var remSec = totalSec % 60
  if (totalMin < 60) {
    return { kind: "minSec", primary: totalMin, secondary: remSec }
  }
  var hrs = Math.floor(totalMin / 60)
  var remMin = totalMin % 60
  return { kind: "hrMin", primary: hrs, secondary: remMin }
}

function engineLabelKey(ttsEngine) {
  var key = String(ttsEngine || "").toLowerCase()
  if (key === "kokoro") return "engine.kokoro"
  if (key === "piper") return "engine.piper"
  if (key === "noop") return "engine.noop"
  return ""
}

var VALID_DRAWER_TABS = {
  now: true,
  activity: true,
  system: true
}

function normalizeDrawerTab(tab) {
  return typeof tab === "string" && VALID_DRAWER_TABS[tab] ? tab : "now"
}

function surfaceSignature(surface) {
  if (!surface || typeof surface !== "object") return ""
  var id = typeof surface.surface_id === "string" ? surface.surface_id.trim() : ""
  if (id === "") return ""
  var nonce = typeof surface.nonce === "string" ? surface.nonce.trim() : ""
  return id + ":" + nonce
}

function surfaceSignatureList(surfaces) {
  var items = asList(surfaces)
  var seen = {}
  var out = []
  for (var i = 0; i < items.length; i++) {
    var sig = surfaceSignature(items[i])
    if (sig !== "" && !seen[sig]) {
      seen[sig] = true
      out.push(sig)
    }
  }
  out.sort()
  return out
}

function _signatureMapFrom(sigSet) {
  var map = {}
  var count = 0
  if (typeof sigSet === "string") {
    if (sigSet !== "") {
      var parts = sigSet.split("\n")
      for (var p = 0; p < parts.length; p++) {
        if (parts[p] !== "" && !map[parts[p]]) {
          map[parts[p]] = true
          count += 1
        }
      }
    }
  } else if (sigSet && typeof sigSet.has === "function" && typeof sigSet.forEach === "function") {
    sigSet.forEach(function(k) {
      if (typeof k === "string" && k !== "" && !map[k]) {
        map[k] = true
        count += 1
      }
    })
  } else if (isListLike(sigSet)) {
    var list = asList(sigSet)
    for (var i = 0; i < list.length; i++) {
      var s = list[i]
      if (typeof s === "string" && s !== "" && !map[s]) {
        map[s] = true
        count += 1
      }
    }
  } else if (sigSet && typeof sigSet === "object") {
    for (var key in sigSet) {
      if (Object.prototype.hasOwnProperty.call(sigSet, key) && sigSet[key] && !map[key]) {
        map[key] = true
        count += 1
      }
    }
  }
  return { map: map, count: count }
}

function hasNewSurfaceArrival(prevSigSet, nextSurfaces) {
  var nextSigs = surfaceSignatureList(nextSurfaces)
  if (nextSigs.length === 0) return false
  var prev = _signatureMapFrom(prevSigSet)
  for (var i = 0; i < nextSigs.length; i++) {
    if (!prev.map[nextSigs[i]]) return true
  }
  return false
}

function shouldAutoFocusNowTab(panelOpen, prevSigSet, nextSurfaces, awaitingCard) {
  if (panelOpen !== true) return false
  var nextSigs = surfaceSignatureList(nextSurfaces)
  if (nextSigs.length === 0) return false
  if (hasNewSurfaceArrival(prevSigSet, nextSurfaces)) return true
  var prev = _signatureMapFrom(prevSigSet)
  return awaitingCard === true && nextSigs.length >= prev.count
}

function shouldCloseDrawerAfterUiAction(actionId) {
  if (typeof actionId !== "string" || actionId === "") return false
  return actionId.indexOf("open_") === 0 || actionId.indexOf("reveal_") === 0
}

function formatTurnTime(tsUtc, locale) {
  if (typeof tsUtc !== "string" || tsUtc.length < 10) return ""
  var parsed = new Date(tsUtc)
  if (isNaN(parsed.getTime())) return ""
  if (locale && typeof parsed.toLocaleTimeString === "function") {
    try {
      return parsed.toLocaleTimeString(locale, "HH:mm")
    } catch (e) {
      // Fall through to UTC-safe HH:mm formatting below.
    }
  }
  var hh = String(parsed.getHours())
  var mm = String(parsed.getMinutes())
  return (hh.length < 2 ? "0" + hh : hh) + ":" + (mm.length < 2 ? "0" + mm : mm)
}

// Reject a malformed or truncated draft as a unit. Copy preserves the same
// Unicode and line breaks the user sees, including non-BMP characters.
function readLiveThread(data, started, now) {
  if (typeof data !== "string" || data.length > 8192) return null
  var parsed
  try { parsed = JSON.parse(data) } catch (e) { return null }
  if (!parsed || parsed.kind !== "thread") return null
  var ms = parsed.remaining_ms
  if (typeof ms !== "number" || !isFinite(ms) || ms <= 0 || ms > 86400000
      || started + ms <= now || now < started) return null
  var draft = parsed.post_draft
  if (draft !== null && (typeof draft !== "string" || draft.length > 1200
      || /[\u0000-\u0009\u000b-\u001f\u007f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]/.test(draft))) return null
  return { draft: draft || "", until: started + ms }
}

function formatThreadTime(seconds) {
  var mins = Math.floor(seconds / 60)
  return mins + ":" + ("0" + (seconds % 60)).slice(-2)
}

function parseSetupChecks(data) {
  if (typeof data !== "string" || data.length > 16384) return []
  var result
  try { result = JSON.parse(data) } catch (e) { return [] }
  if (!result || !Array.isArray(result.checks) || result.checks.length > 16) return []
  var list = []
  for (var i = 0; i < result.checks.length; i++) {
    var item = result.checks[i]
    if (!item || !/^(pass|info|warn|fail)$/.test(item.status)
        || typeof item.name !== "string" || typeof item.summary !== "string") return []
    var tip = Array.isArray(item.issues) ? item.issues[0] : ""
    list.push({ label: boundedString(item.name, 48), summary: boundedString(item.summary, 128),
      issue: boundedString(tip, 180), index: i, failed: item.status === "fail", warning: item.status === "warn" || item.status === "fail" })
  }
  // Put problems first so fixes are visible even when the drawer scrolls.
  return list.sort(function(a, b) {
    return Number(b.failed) - Number(a.failed) || Number(b.warning) - Number(a.warning) || a.index - b.index
  })
}
