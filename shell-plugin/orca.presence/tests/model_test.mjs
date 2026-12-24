import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

const pluginDir = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
const modelSrc = fs
  .readFileSync(path.join(pluginDir, "Model.js"), "utf8")
  .replace(/^\s*\.pragma\s+library\s*$/m, "");

const ctx = vm.createContext({});
vm.runInContext(modelSrc, ctx);

{
  const marker = {id: 5, screen: "HEADLESS-1", screen_width: 1280, screen_height: 900,
    x:110, y:105, width:144, height:40, expires_at_ms:Date.now()+7000};
  const state = patch => ctx.parseUiState(JSON.stringify({...ctx.defaultState(),
    control_guide: {...marker, ...patch}})).control_guide;
  assert.deepEqual(JSON.parse(JSON.stringify(state({label:"Private label"}))),marker);
  for (const invalid of [{x:-1},{width:1200},{height:0},{screen:"wrong/name"},
                         {expires_at_ms:10},{expires_at_ms:Date.now()+12000},{id:0}]) {
    assert.equal(state(invalid),null);
  }
}

for (const trigger_mode of ["ptt", "toggle"]) {
  const manual = ctx.parseUiState(JSON.stringify({
    ...ctx.defaultState(), state: "listening", trigger_mode, capture_deadline_ms: 32001
  }));
  assert.equal(ctx.manualCaptureSeconds(manual, 23001), 9);
  assert.equal(ctx.manualCaptureSeconds(manual, 31100), 1);
  assert.equal(ctx.manualCaptureSeconds(manual, 32100), 0);
  for (const next of [{ state: "speaking" }, { trigger_mode: "wake" }, { live_mic_open: true },
      { capture_deadline_ms: 0 }, { awaiting_followup: true }]) {
    assert.equal(ctx.manualCaptureSeconds({ ...manual, ...next }, 2000), -1);
  }
}

const draft = "Beta on Friday 👋\nTwo lines, one draft.";
const threadWire = (post_draft, remaining_ms = 60000) =>
  JSON.stringify({kind: "thread", post_draft, remaining_ms, turns: 2});
assert.equal(ctx.readLiveThread(threadWire(draft), 1000, 1250).draft, draft);
assert.equal(ctx.readLiveThread(threadWire(draft), 1000, 1250).until, 61000);
assert.equal(ctx.readLiveThread(threadWire(null), 1000, 1250).draft, "");
for (const bad of ["{", threadWire(draft, 0), threadWire("a".repeat(1201)), threadWire("bad\u202etext"),
    threadWire("two\rparts"), threadWire(["unexpected"]), threadWire(draft, 150)]) {
  assert.equal(ctx.readLiveThread(bad, 1000, 1250), null);
}
assert.equal(ctx.formatThreadTime(301), "5:01");
assert.equal(ctx.formatThreadTime(6), "0:06");
const check = (name, status) => ({name, status, summary: name, issues: []});
const checks = ctx.parseSetupChecks(JSON.stringify({checks: [
  check("OK", "pass"), check("Outdated", "warn"), check("Disconnected", "fail")
]}));
assert.equal(checks.map(row => row.label).join(","), "Disconnected,Outdated,OK");
assert.equal(ctx.parseSetupChecks('{"checks":[{"status":"unknown"}]}').length, 0);
assert.equal(ctx.parseSetupChecks("not json").length, 0);
// 1. Markup neutralization for shared Omarchy components & tooltips
const malicious = '<img src="https://example.invalid/x"><b>bold</b>';
const sanitized = ctx.sanitizeForSharedUi(malicious, 180);
assert.equal(sanitized.includes("<"), false, "must neutralize '<'");
assert.equal(sanitized.includes(">"), false, "must neutralize '>'");
assert.equal(
  sanitized,
  '\u2039img src="https://example.invalid/x"\u203A\u2039b\u203Abold\u2039/b\u203A',
);

// 2. isSafeJobId, isSafeConversationId, isSafeSurfaceId, isSafeActionId, isSafeNonce
assert.equal(ctx.isSafeJobId("357da612-e935-4e04-bfcc-7ba8bfe1207c"), true);
assert.equal(ctx.isSafeJobId("job_abc123"), true);
assert.equal(ctx.isSafeJobId("--help"), false, "must reject leading hyphen flag");
assert.equal(ctx.isSafeJobId("-r"), false);
assert.equal(ctx.isSafeJobId("$(rm -rf /)"), false);
assert.equal(ctx.isSafeJobId("../etc/passwd"), false);
assert.equal(ctx.isSafeJobId("job id with spaces"), false);
assert.equal(ctx.isSafeJobId("short"), false, "must reject IDs shorter than 6 chars");
assert.equal(ctx.isSafeJobId("a".repeat(65)), false, "must reject IDs longer than 64 chars");
assert.equal(ctx.isSafeJobId(null), false);

assert.equal(ctx.isSafeConversationId("conv-1234_ABCD"), true);
assert.equal(ctx.isSafeConversationId("abcd"), true);
assert.equal(ctx.isSafeConversationId("--resume"), false, "must reject leading hyphen");
assert.equal(ctx.isSafeConversationId("abc"), false, "must reject IDs shorter than 4 chars");
assert.equal(ctx.isSafeConversationId("a;echo pwn"), false);
assert.equal(ctx.isSafeConversationId("a".repeat(129)), false);

assert.equal(ctx.isSafeSurfaceId("approval_0123456789ab"), true);
assert.equal(ctx.isSafeSurfaceId("diff-abc123"), true);
assert.equal(ctx.isSafeSurfaceId("a"), true);
assert.equal(ctx.isSafeSurfaceId("Approval_Upper"), false, "must reject uppercase in surface_id");
assert.equal(ctx.isSafeSurfaceId("-flag"), false, "must reject leading hyphen surface_id");
assert.equal(ctx.isSafeSurfaceId("_under"), false, "must reject leading underscore surface_id");
assert.equal(ctx.isSafeSurfaceId("bad/path"), false);
assert.equal(ctx.isSafeSurfaceId("$(id)"), false);
assert.equal(ctx.isSafeSurfaceId("a".repeat(65)), false);
assert.equal(ctx.isSafeSurfaceId(""), false);

assert.equal(ctx.isSafeActionId("approve_execute"), true);
assert.equal(ctx.isSafeActionId("run_plan_only"), true);
assert.equal(ctx.isSafeActionId("deny"), true);
assert.equal(ctx.isSafeActionId("Deny"), false, "must reject uppercase in action_id");
assert.equal(ctx.isSafeActionId("--force"), false);
assert.equal(ctx.isSafeActionId("bad action"), false);
assert.equal(ctx.isSafeActionId("a".repeat(65)), false);

const validNonce = "0123456789abcdef0123456789abcdef";
assert.equal(ctx.isSafeNonce(validNonce), true);
assert.equal(ctx.isSafeNonce("0123456789ABCDEF0123456789ABCDEF"), false, "must reject uppercase hex nonce");
assert.equal(ctx.isSafeNonce("0123456789abcdef"), false, "must reject short nonce");
assert.equal(ctx.isSafeNonce(validNonce + "0"), false, "must reject 33-char nonce");
assert.equal(ctx.isSafeNonce("0123456789abcdef0123456789abcdeg"), false, "must reject non-hex char");
assert.equal(ctx.isSafeNonce("--nonce-injection-00000000000000"), false);
assert.equal(ctx.isSafeNonce(null), false);

assert.deepEqual(
  Array.from(ctx.buildUiActionArgv("approval_123", "approve_execute", validNonce)),
  ["orca-ctl", "ui-action", "approval_123", "approve_execute", validNonce],
);
assert.equal(ctx.buildUiActionArgv("--evil", "approve_execute", validNonce), null);
assert.equal(ctx.buildUiActionArgv("approval_123", "$(evil)", validNonce), null);
assert.equal(ctx.buildUiActionArgv("approval_123", "approve_execute", "short"), null);

// 2b. Drawer job-open, turn-key, ask-again argv, and process error helpers
assert.equal(ctx.canOpenJob({ id: "job-done-001", conversation_id: "conv-1234" }), true);
assert.equal(ctx.canOpenJob({ id: "job-done-001", conversation_id: "", workdir: "/home/user/Work/orca" }), true, "jobs without conversation_id must still be openable in their workdir");
assert.equal(ctx.canOpenJob({ id: "job-done-001", conversation_id: "", workdir: "" }), true, "persisted jobs with safe id are openable even when ui_state omits raw workdir");
assert.equal(ctx.canOpenJob({ id: "--evil-flag", conversation_id: "conv-1234" }), false);
assert.equal(ctx.canOpenJob(null), false);
assert.equal(ctx.hasResumableSession({ id: "job-done-001", conversation_id: "conv-1234" }), true);
assert.equal(ctx.hasResumableSession({ id: "job-done-001", conversation_id: "" }), false);

assert.equal(ctx.turnCardKey({ id: "turn-123456", ts_utc: "2026-11-29T00:00:00Z" }, 0), "turn-123456");
assert.equal(ctx.turnCardKey({ id: "", ts_utc: "2026-11-29T00:00:00Z" }, 2), "2026-11-29T00:00:00Z:2");
assert.equal(ctx.turnCardKey({ id: "", ts_utc: "" }, 3), "turn:3");

assert.deepEqual(
  Array.from(ctx.buildAskAgainArgv("  --flag-like prompt\n\u202Eplease  ")),
  ["orca-ctl", "ask", "--", "--flag-like prompt please"],
);
assert.equal(ctx.buildAskAgainArgv("   \n\t  "), null);
assert.equal(ctx.buildAskAgainArgv(null), null);

assert.equal(
  ctx.extractProcessError("error: failed to launch terminal\nextra line", "stdout fallback"),
  "failed to launch terminal",
);
assert.equal(
  ctx.extractProcessError("   \n  ", "Error: job workdir missing\u202E"),
  "job workdir missing",
);
assert.equal(ctx.extractProcessError("", ""), "");
assert.equal(ctx.extractProcessError("error: " + "x".repeat(300), "").length, 200);

// 3. parseUiState parses turns, jobs (including worktree fields), seq, job_announcement,
// active_overlay, and drawer_surfaces cleanly while stripping control/bidi chars and preserving
// literal markup for Text.PlainText.
const approvalOverlayPayload = {
  version: 1,
  surface_id: "approval_aabbccddeeff",
  placement: "overlay",
  category: "approval",
  nonce: validNonce,
  title: `Approve ${malicious}\n\u202EEdits`,
  subtitle: `Sub ${malicious}\x07desc`,
  risk: "medium",
  components: [
    {
      type: "column",
      spacing: 8,
      children: [
        {
          type: "card",
          title: `Card ${malicious}`,
          children: [
            { type: "key_value", key: `Goal ${malicious}`, value: `Edit ${malicious}\u202E` },
            { type: "text", text: `Note ${malicious}\x00`, tone: "muted", weight: "bold" },
            { type: "badge", label: malicious, tone: "medium" },
          ],
        },
        {
          type: "code_block",
          text: `+ ${malicious}\r\n-\t\x00\u202Eline2\nline3`,
          max_lines: 12,
        },
        { type: "divider" },
        {
          type: "row",
          spacing: 8,
          children: [
            { type: "button", action_id: "approve_execute", label: `Approve ${malicious}`, style: "primary", hotkey: "enter" },
            { type: "button", action_id: "run_plan_only", label: "Run Plan Only", style: "secondary", hotkey: "2" },
            { type: "button", action_id: "deny", label: "Deny", style: "danger", hotkey: "escape" },
          ],
        },
      ],
    },
  ],
  created_at_ms: 1764354600000,
  expires_at_ms: 1764354690000,
};

const drawerSurfaceFactory = (idx) => ({
  version: 1,
  surface_id: idx === 0 ? "diff_112233445566" : `crash_${idx}12233445566`,
  placement: "drawer",
  category: idx === 0 ? "job_diff" : "crash_triage",
  nonce: `${idx}`.repeat(32),
  title: idx === 0 ? `Review Changes: ${malicious}` : `demo-app crashed (SIGSEGV) ${idx}`,
  subtitle: "agy · 12345678",
  risk: idx === 0 ? "medium" : "low",
  components: [
    {
      type: "column",
      spacing: 8,
      children: [
        { type: "badge", label: "SIGSEGV", tone: "error" },
        { type: "key_value", key: "Executable", value: `/usr/bin/${malicious}` },
        { type: "code_block", text: `diff --git a/README.md\n+${malicious}`, max_lines: 14 },
        {
          type: "row",
          spacing: 6,
          children: [
            { type: "button", action_id: idx === 0 ? "apply_changes" : "diagnose_crash", label: idx === 0 ? "Apply Changes" : "Diagnose (AGY Plan)", style: "primary" },
            { type: "button", action_id: "dismiss", label: "Dismiss", style: "secondary" },
          ],
        },
      ],
    },
  ],
  created_at_ms: 1764354600000 + idx,
  expires_at_ms: null,
});

const payload = JSON.stringify({
  version: 1,
  state: "job_done",
  trigger_mode: "toggle",
  transcript: malicious + "\n\t\x00\u202E" + "a".repeat(500),
  reply: malicious + "r".repeat(700),
  route: "t0_fixed",
  locality: "local",
  model_id: "gemini-3.5-flash-lite",
  tool_name: "delegate_task",
  error_message: "e".repeat(300),
  ttfa_ms: 329,
  total_ms: 1410,
  tts_engine: "kokoro",
  wake_enabled: false,
  wake_available: true,
  stats_turns_total: 12,
  stats_t0_hit_rate_pct: 140.5,
  stats_p50_ttfa_ms: -5,
  updated_at_ms: 1764354600000,
  seq: 42,
  recent_turns: Array.from({ length: 12 }, (_, idx) => ({
    id: idx === 0 ? "abc12345-dead-beef" : "$(rm -rf /)",
    ts_utc: "2026-11-28T18:20:00Z",
    trigger_mode: "ptt",
    route: "t0_fixed",
    locality: "local",
    transcript: malicious,
    reply: malicious,
    tool_names: ["t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8"],
    ttfa_ms: 284,
    total_ms: 900,
    ok: true,
    user_feedback: null,
  })),
  active_jobs: Array.from({ length: 14 }, (_, idx) => ({
    id: idx === 0 ? "job-active-001" : (idx === 1 ? "--evil-flag" : `job-active-00${idx}`),
    harness: "agy",
    conversation_id: idx === 0 ? "conv-aaaa-1111" : "$(evil)",
    title: malicious + "\u202E" + "T".repeat(120),
    mode: idx % 2 === 0 ? "plan" : "execute",
    effort: idx === 0 ? "low" : "invalid_effort",
    status: idx === 0 ? "running" : "bogus_status",
    current_step: malicious + "\n\x00" + "S".repeat(200),
    summary: null,
    error_text: null,
    created_at_utc: "2026-11-28T18:20:00Z",
    started_at_utc: "2026-11-28T18:20:01Z",
    finished_at_utc: null,
    duration_ms: null,
    worktree_state: idx === 0 ? "none" : "bogus",
    diff_stat: null,
  })),
  recent_jobs: Array.from({ length: 10 }, (_, idx) => ({
    id: idx === 0 ? "job-done-001" : (idx === 1 ? "../escape" : `job-done-00${idx}`),
    harness: idx === 0 ? "agy" : "claude",
    conversation_id: idx === 0 ? "conv-bbbb-2222" : "--bad-conv",
    title: malicious + " title",
    mode: idx === 0 ? "execute" : "bogus_mode",
    effort: "high",
    status: idx === 0 ? "completed" : (idx === 1 ? "failed" : "cancelled"),
    current_step: null,
    summary: malicious + "M".repeat(300),
    error_text: malicious + "E".repeat(300),
    created_at_utc: "2026-11-28T18:10:00Z",
    started_at_utc: "2026-11-28T18:10:01Z",
    finished_at_utc: "2026-11-28T18:10:15Z",
    duration_ms: idx === 0 ? 14200 : 999999999,
    worktree_state: idx === 0 ? "pending_review" : "applied",
    diff_stat: idx === 0 ? "2 files changed, 14 insertions(+)" : null,
  })),
  job_announcement: {
    job_id: "job-done-001",
    title: malicious + " done",
    status: "completed",
    message: "Your task " + malicious + " is done — results are ready.",
  },
  active_overlay: approvalOverlayPayload,
  drawer_surfaces: Array.from({ length: 9 }, (_, idx) => drawerSurfaceFactory(idx)),
  active_thread_turns: 3,
  discourse_mode: "continue_thread",
});

const parsed = ctx.parseUiState(payload);
assert.equal(parsed.state, "job_done");
assert.equal(parsed.wake_phrase, null);
assert.equal(parsed.wake_full_assistant, false);
for (const wake_full_assistant of [true, false, "true", 1, null]) {
  const state = ctx.parseUiState(JSON.stringify({ ...JSON.parse(payload), wake_full_assistant }));
  assert.equal(state.wake_full_assistant, wake_full_assistant === true);
}
for (const wake_phrase of ["hey_orca", "hey_jarvis", malicious, "../secret", 3]) {
  const snapshot = ctx.parseUiState(JSON.stringify({ ...JSON.parse(payload), wake_phrase }));
  assert.equal(snapshot.wake_phrase, ["hey_orca", "hey_jarvis"].includes(wake_phrase) ? wake_phrase : null);
}
assert.equal(parsed.seq, 42);
assert.equal(parsed.trigger_mode, "toggle");
assert.equal(parsed.locality, "local");
assert.equal(parsed.transcript.length, 400);
assert.equal(parsed.transcript.includes("\n"), false);
assert.equal(parsed.transcript.includes("\x00"), false);
assert.equal(parsed.transcript.includes("\u202E"), false, "must strip bidi override chars");
assert.equal(parsed.transcript.startsWith(malicious), true);
assert.equal(parsed.reply.length, 600);
assert.equal(parsed.error_message.length, 240);
assert.equal(parsed.stats_t0_hit_rate_pct, 100.0);
assert.equal(parsed.stats_p50_ttfa_ms, 0);
assert.equal(parsed.recent_turns.length, 8);
assert.equal(parsed.recent_turns[0].id, "abc12345-dead-beef");
assert.equal(parsed.recent_turns[0].tool_names.length, 6);
assert.equal(parsed.recent_turns[1].id, "", "unsafe shell-like turn id must be rejected");

// Active & recent jobs bounds, worktree fields & sanitization
assert.equal(parsed.active_jobs.length, 10, "active_jobs must cap at 10");
assert.equal(parsed.active_jobs[0].worktree_state, "none");
assert.equal(parsed.active_jobs[1].worktree_state, "", "bogus worktree_state clamps to empty");
assert.equal(parsed.recent_jobs.length, 6, "recent_jobs must cap at 6");
assert.equal(parsed.recent_jobs[0].worktree_state, "pending_review");
assert.equal(parsed.recent_jobs[0].diff_stat, "2 files changed, 14 insertions(+)");
assert.equal(parsed.recent_jobs[1].worktree_state, "applied");

// Active overlay & drawer surfaces normalization + markup-injection checks across every A2UI field
assert.notEqual(parsed.active_overlay, null);
assert.equal(parsed.active_overlay.surface_id, "approval_aabbccddeeff");
assert.equal(parsed.active_overlay.nonce, validNonce);
assert.equal(parsed.active_overlay.risk, "medium");
assert.equal(parsed.active_overlay.title.includes("\u202E"), false, "A2UI title must strip bidi chars");
assert.equal(parsed.active_overlay.title.includes("\n"), false, "A2UI title must strip newlines");
assert.equal(parsed.active_overlay.title.includes("<img src="), true, "A2UI title keeps literal markup for Text.PlainText");
assert.equal(parsed.active_overlay.subtitle.includes("\x07"), false, "A2UI subtitle must strip control chars");
assert.equal(parsed.active_overlay.subtitle.includes("<img src="), true);

const rootCol = parsed.active_overlay.components[0];
assert.equal(rootCol.type, "column");
const cardNode = rootCol.children[0];
assert.equal(cardNode.type, "card");
assert.equal(cardNode.title.includes("<img src="), true);
const kvNode = cardNode.children[0];
assert.equal(kvNode.type, "key_value");
assert.equal(kvNode.key.includes("<img src="), true);
assert.equal(kvNode.value.includes("\u202E"), false);
assert.equal(kvNode.value.includes("<img src="), true);
const textNode = cardNode.children[1];
assert.equal(textNode.type, "text");
assert.equal(textNode.text.includes("\x00"), false);
assert.equal(textNode.text.includes("<img src="), true);
const badgeNode = cardNode.children[2];
assert.equal(badgeNode.type, "badge");
assert.equal(badgeNode.label.length, 32, "badge label caps at 32 chars");
assert.equal(badgeNode.label.includes("<img src="), true);

// A browser approval shows the actual payload, including literal markup,
// line breaks, emoji, long unbroken words and mixed scripts.
const reviewPayload = "Beta & <b>news</b> 🌊\r\nनमस्ते\n" + "x".repeat(274);
const parsedReview = ctx.parseA2UiSurface({
  ...approvalOverlayPayload,
  components: [
    { type: "text", text: reviewPayload + "\u202e\x00" },
    { type: "text", text: "🚀".repeat(320) },
    { type: "text", text: "🚀".repeat(321) },
    { type: "key_value", key: "Account", value: "@" + "🍃".repeat(239) }
  ],
}, "overlay");
assert.equal(parsedReview.components[0].text, reviewPayload.replace("\r\n", "\n"));
assert.equal(parsedReview.components[1].text, "🚀".repeat(320));
assert.equal(parsedReview.components[2].text, "🚀".repeat(319) + "…");
assert.equal(parsedReview.components[3].value, "@" + "🍃".repeat(239));

const codeNode = rootCol.children[1];
assert.equal(codeNode.type, "code_block");
assert.equal(codeNode.text.includes("\n"), true, "code_block must preserve newlines");
assert.equal(codeNode.text.includes("\r"), false, "code_block must normalize CR");
assert.equal(codeNode.text.includes("\x00"), false, "code_block must strip NUL");
assert.equal(codeNode.text.includes("\u202E"), false, "code_block must strip bidi chars");
assert.equal(codeNode.text.includes("<img src="), true, "code_block keeps literal markup for PlainText");
assert.equal(codeNode.text.includes("-  line2"), true, "code_block expands tabs cleanly");

const btnRow = rootCol.children[3];
assert.equal(btnRow.type, "row");
assert.equal(btnRow.children[0].label.length, 48, "button label caps at 48 chars");
assert.equal(btnRow.children[0].label.includes("<img src="), true);
assert.equal(ctx.findHotkeyAction(parsed.active_overlay, "enter"), "approve_execute");
assert.equal(ctx.findHotkeyAction(parsed.active_overlay, "2"), "run_plan_only");
assert.equal(ctx.findHotkeyAction(parsed.active_overlay, "escape"), "deny");
assert.equal(ctx.findHotkeyAction(parsed.active_overlay, "3"), "");
assert.equal(ctx.isSurfaceExpired(parsed.active_overlay, 1764354650000), false);
assert.equal(ctx.isSurfaceExpired(parsed.active_overlay, 1764354690000), true);

assert.equal(parsed.drawer_surfaces.length, 6, "drawer_surfaces must cap at 6");
assert.equal(parsed.drawer_surfaces[0].surface_id, "diff_112233445566");
assert.equal(parsed.drawer_surfaces[1].category, "crash_triage");
assert.equal(parsed.active_thread_turns, 3, "active_thread_turns must parse valid positive int");
assert.equal(parsed.discourse_mode, "continue_thread", "discourse_mode must parse valid enum");
assert.equal(ctx.discourseModeLabelKey("new_topic"), "discourse.newTopic");
assert.equal(ctx.discourseModeLabelKey("continue_thread"), "discourse.continueThread");
assert.equal(ctx.discourseModeLabelKey("job_followup"), "discourse.jobFollowup");
assert.equal(ctx.discourseModeLabelKey("ephemeral_t0"), "discourse.ephemeralT0");
assert.equal(ctx.discourseModeLabelKey(null), "");
assert.equal(ctx.discourseModeLabelKey("bogus"), "");

// Neutralization of untrusted A2UI / job strings when passed to shared UI/tooltips
for (const untrusted of [
  parsed.active_jobs[0].title,
  parsed.active_jobs[0].current_step,
  parsed.recent_jobs[0].summary,
  parsed.recent_jobs[0].error_text,
  parsed.job_announcement.title,
  parsed.job_announcement.message,
  parsed.active_overlay.title,
  parsed.active_overlay.subtitle,
  kvNode.value,
  textNode.text,
  codeNode.text,
  btnRow.children[0].label,
]) {
  const safeTip = ctx.sanitizeForSharedUi(untrusted, 180);
  assert.equal(safeTip.includes("<"), false, "shared tooltip/UI must neutralize '<'");
  assert.equal(safeTip.includes(">"), false, "shared tooltip/UI must neutralize '>'");
  assert.equal(safeTip.includes("\u2039"), true, "expected angle bracket neutralization marker");
}

// 4. A2UI security & stability edge cases:
//    (a) Depth > 6 truncation
function buildNestedColumns(depth) {
  if (depth === 1) {
    return { type: "text", text: "deep-leaf" };
  }
  return {
    type: "column",
    children: [buildNestedColumns(depth - 1)],
  };
}
const deepSurface = ctx.parseA2UiSurface({
  version: 1,
  surface_id: "deep_test",
  placement: "drawer",
  category: "info",
  nonce: validNonce,
  title: "Depth Test",
  components: [buildNestedColumns(8)], // depths 1..7 columns + depth 8 leaf text
}, "drawer");
assert.notEqual(deepSurface, null);
function measureMaxDepth(list, currentDepth) {
  let maxD = 0;
  for (const node of list) {
    maxD = Math.max(maxD, currentDepth);
    if (Array.isArray(node.children) && node.children.length > 0) {
      maxD = Math.max(maxD, measureMaxDepth(node.children, currentDepth + 1));
    }
  }
  return maxD;
}
assert.equal(measureMaxDepth(deepSurface.components, 1), 6, "depth > 6 must be truncated cleanly at depth 6");

//    (b) > 64 component count cap (A2UI v1.1 raised limit from 48 -> 64)
const hugeSurface = ctx.parseA2UiSurface({
  version: 1,
  surface_id: "huge_test",
  placement: "drawer",
  category: "info",
  nonce: validNonce,
  title: "Component Cap Test",
  components: [
    {
      type: "column",
      children: Array.from({ length: 80 }, (_, idx) => ({ type: "text", text: `item ${idx}` })),
    },
  ],
}, "drawer");
assert.notEqual(hugeSurface, null);
function countComponents(list) {
  let n = 0;
  for (const node of list) {
    n += 1;
    if (Array.isArray(node.children)) n += countComponents(node.children);
  }
  return n;
}
assert.equal(ctx.A2UI_MAX_COMPONENTS, 64, "A2UI v1.1 must raise A2UI_MAX_COMPONENTS to 64");
assert.equal(countComponents(hugeSurface.components), 64, "total components must cap strictly at 64");
assert.equal(hugeSurface.component_count, 64);

//    (b2) A2UI v1.1 new primitives: progress_bar, metric_tile, list_row, copy_button + categories
const v11Surface = ctx.parseA2UiSurface({
  version: 1,
  surface_id: "usage_metrics_001",
  placement: "drawer",
  category: "usage_metrics",
  nonce: validNonce,
  title: "Usage Metrics",
  subtitle: "Today",
  components: [
    {
      type: "row",
      spacing: 6,
      children: [
        {
          type: "metric_tile",
          label: "Turns\u202E" + "L".repeat(80),
          value: "42\x00" + "V".repeat(60),
          sublabel: "Today\n\u2066" + "S".repeat(80),
          tone: "accent",
        },
        {
          type: "metric_tile",
          label: "Cost",
          value: "$0.01",
          tone: "bogus_tone",
        },
        { type: "metric_tile", label: "", value: "ignored" },
        { type: "metric_tile", label: "EmptyVal", value: "   " },
      ],
    },
    {
      type: "progress_bar",
      label: `Local routing ${malicious}\u202E` + "P".repeat(140),
      value: 145,
      value_text: "78% local\x07" + "X".repeat(60),
      tone: "success",
    },
    {
      type: "progress_bar",
      label: "Negative clamp",
      value: -25,
      tone: "medium",
    },
    {
      type: "progress_bar",
      label: "Non-number clamp",
      value: "99",
      tone: "invalid_tone",
    },
    {
      type: "progress_bar",
      label: "   ",
      value: 50,
    },
    {
      type: "list_row",
      label: `ASR stage ${malicious}\u202E` + "R".repeat(180),
      sublabel: "Whisper local\n\x00" + "B".repeat(180),
      value: "184 ms\u2067" + "Q".repeat(100),
      badge: "FAST\x00" + "Z".repeat(40),
      tone: "accent",
    },
    {
      type: "list_row",
      label: "Minimal row",
    },
    {
      type: "list_row",
      label: "",
      value: "dropped",
    },
    {
      type: "copy_button",
      label: "Copy summary\u202E" + "C".repeat(60),
      copy_text: `--flag line1\r\nline2\x00\u202E${malicious}\n` + "K".repeat(5000),
      style: "ghost",
    },
    {
      type: "copy_button",
      label: "Copy fallback style",
      copy_text: "hello",
      style: "danger",
    },
    {
      type: "copy_button",
      label: "Empty copy text",
      copy_text: "   \n\t ",
    },
    {
      type: "button",
      action_id: "dismiss",
      label: "Dismiss",
      style: "ghost",
    },
  ],
}, "drawer");
assert.notEqual(v11Surface, null, "A2UI v1.1 surface must parse");
assert.equal(v11Surface.category, "usage_metrics");
assert.equal(ctx.surfaceHasAction(v11Surface, "dismiss"), true);
assert.equal(ctx.surfaceHasAction(v11Surface, "nonexistent"), false);

const tileRow = v11Surface.components[0];
assert.equal(tileRow.children.length, 2, "invalid metric_tiles with empty label/value must be dropped");
assert.equal(tileRow.children[0].type, "metric_tile");
assert.equal(tileRow.children[0].label.length, 60, "metric_tile label caps at 60");
assert.equal(tileRow.children[0].label.includes("\u202E"), false);
assert.equal(tileRow.children[0].value.length, 40, "metric_tile value caps at 40");
assert.equal(tileRow.children[0].value.includes("\x00"), false);
assert.equal(tileRow.children[0].sublabel.length, 60, "metric_tile sublabel caps at 60");
assert.equal(tileRow.children[0].sublabel.includes("\n"), false);
assert.equal(tileRow.children[0].tone, "accent");
assert.equal(tileRow.children[1].tone, "default", "invalid metric_tile tone clamps to default");
assert.equal(tileRow.children[1].sublabel, "");

const pbHigh = v11Surface.components[1];
assert.equal(pbHigh.type, "progress_bar");
assert.equal(pbHigh.label.length, 120, "progress_bar label caps at 120");
assert.equal(pbHigh.label.includes("\u202E"), false);
assert.equal(pbHigh.label.includes("<img src="), true, "progress_bar keeps literal markup for PlainText");
assert.equal(pbHigh.value, 100, "progress_bar value > 100 clamps to 100");
assert.equal(pbHigh.value_text.length, 40, "progress_bar value_text caps at 40");
assert.equal(pbHigh.value_text.includes("\x07"), false);
assert.equal(pbHigh.tone, "success");

const pbNeg = v11Surface.components[2];
assert.equal(pbNeg.value, 0, "progress_bar value < 0 clamps to 0");
assert.equal(pbNeg.tone, "medium");

const pbNan = v11Surface.components[3];
assert.equal(pbNan.value, 0, "non-number progress_bar value clamps to 0");
assert.equal(pbNan.tone, "default");

const lrFull = v11Surface.components[4];
assert.equal(lrFull.type, "list_row");
assert.equal(lrFull.label.length, 160, "list_row label caps at 160");
assert.equal(lrFull.label.includes("\u202E"), false);
assert.equal(lrFull.sublabel.length, 160, "list_row sublabel caps at 160");
assert.equal(lrFull.sublabel.includes("\x00"), false);
assert.equal(lrFull.value.length, 80, "list_row value caps at 80");
assert.equal(lrFull.value.includes("\u2067"), false);
assert.equal(lrFull.badge.length, 32, "list_row badge caps at 32");
assert.equal(lrFull.badge.includes("\x00"), false);
assert.equal(lrFull.tone, "accent");

const lrMin = v11Surface.components[5];
assert.equal(lrMin.type, "list_row");
assert.equal(lrMin.label, "Minimal row");
assert.equal(lrMin.sublabel, "");
assert.equal(lrMin.value, "");
assert.equal(lrMin.badge, "");
assert.equal(lrMin.tone, "default");

const cbGhost = v11Surface.components[6];
assert.equal(cbGhost.type, "copy_button");
assert.equal(cbGhost.label.length, 48, "copy_button label caps at 48");
assert.equal(cbGhost.label.includes("\u202E"), false);
assert.equal(cbGhost.copy_text.length, 4096, "copy_button copy_text caps at 4096");
assert.equal(cbGhost.copy_text.includes("\n"), true, "copy_button copy_text preserves newlines");
assert.equal(cbGhost.copy_text.includes("\r"), false, "copy_button copy_text normalizes CR");
assert.equal(cbGhost.copy_text.includes("\x00"), false, "copy_button copy_text strips NUL");
assert.equal(cbGhost.copy_text.includes("\u202E"), false, "copy_button copy_text strips bidi");
assert.equal(cbGhost.copy_text.includes("<img src="), true, "copy_button preserves literal text");
assert.equal(cbGhost.style, "ghost");

const cbFallback = v11Surface.components[7];
assert.equal(cbFallback.type, "copy_button");
assert.equal(cbFallback.style, "secondary", "copy_button rejects non-secondary/ghost style and clamps to secondary");

const visibleText = "--leading-flag\n€30\t• 🐋\n" + "π".repeat(4097);
assert.equal(ctx.validCopyText(visibleText), true);
for (const bad of ["  \n\t ", "x\0y", "x\u202Ey", "\ud800", "\udc00", "a".repeat(65537), null]) {
  assert.equal(ctx.validCopyText(bad), false);
}

// All A2UI v1.1 categories accepted cleanly
for (const cat of [
  "approval",
  "job_diff",
  "crash_triage",
  "info",
  "info_card",
  "usage_metrics",
  "quick_control",
  "timer",
  "memory",
]) {
  const catSurf = ctx.parseA2UiSurface({
    version: 1,
    surface_id: `cat_${cat}`,
    placement: "drawer",
    category: cat,
    nonce: validNonce,
    title: `Category ${cat}`,
    components: [{ type: "text", text: "ok" }],
  }, "drawer");
  assert.notEqual(catSurf, null, `category ${cat} must be accepted`);
  assert.equal(catSurf.category, cat);
  assert.notEqual(ctx.a2uiCategoryLabelKey(cat), "", `a2uiCategoryLabelKey(${cat}) must be non-empty`);
  assert.notEqual(ctx.a2uiCategoryGlyph(cat), "", `a2uiCategoryGlyph(${cat}) must be non-empty`);
}
const bogusCatSurf = ctx.parseA2UiSurface({
  version: 1,
  surface_id: "cat_bogus",
  placement: "drawer",
  category: "malicious_cat",
  nonce: validNonce,
  title: "Fallback",
  components: [{ type: "text", text: "ok" }],
}, "drawer");
assert.equal(bogusCatSurf.category, "info", "unknown category must clamp to info");
assert.equal(ctx.isDismissibleSurfaceCategory("info_card"), true);
assert.equal(ctx.isDismissibleSurfaceCategory("usage_metrics"), true);
assert.equal(ctx.isDismissibleSurfaceCategory("quick_control"), true);
assert.equal(ctx.isDismissibleSurfaceCategory("timer"), true);
assert.equal(ctx.isDismissibleSurfaceCategory("memory"), true);
assert.equal(ctx.isDismissibleSurfaceCategory("job_diff"), false);

//    (b3) active_glance & usage_summary parsing in parseUiState
const glancePayload = {
  version: 1,
  surface_id: "glance_weather_01",
  placement: "glance",
  category: "info_card",
  nonce: validNonce,
  title: "Seattle Weather",
  subtitle: "Updated just now",
  components: [
    {
      type: "row",
      children: [
        { type: "metric_tile", label: "Temp", value: "18°C", tone: "accent" },
        { type: "metric_tile", label: "Wind", value: "8 km/h" },
      ],
    },
    { type: "copy_button", label: "Copy", copy_text: "Seattle 18°C", style: "secondary" },
  ],
  created_at_ms: 1764354600000,
  expires_at_ms: 1764354612000,
};
const stateWithGlanceAndUsage = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  active_glance: glancePayload,
  usage_summary: {
    today_turns: 24,
    today_local_pct: 42,
    today_est_cost_usd: 0.014,
    today_tokens: 88120,
    active_timers: 2,
  },
}));
assert.notEqual(stateWithGlanceAndUsage.active_glance, null, "active_glance with placement=glance must parse");
assert.equal(stateWithGlanceAndUsage.active_glance.surface_id, "glance_weather_01");
assert.equal(stateWithGlanceAndUsage.active_glance.category, "info_card");
assert.equal(stateWithGlanceAndUsage.usage_summary.today_turns, 24);
assert.equal(stateWithGlanceAndUsage.usage_summary.today_local_pct, 42);
assert.equal(stateWithGlanceAndUsage.usage_summary.today_est_cost_usd, 0.014);
assert.equal(stateWithGlanceAndUsage.usage_summary.cost_note, null);
for (const cost_note of ["partial", "live_audio_rate"]) {
  const withNote = ctx.parseUsageSummary({cost_note});
  assert.equal(withNote.cost_note, cost_note);
  assert.equal(ctx.isSameUsageSummary(withNote, ctx.defaultUsageSummary()), false);
}
assert.equal(ctx.parseUsageSummary({cost_note: malicious}).cost_note, null);
assert.equal(stateWithGlanceAndUsage.usage_summary.today_tokens, 88120);
assert.equal(stateWithGlanceAndUsage.usage_summary.active_timers, 2);

const stateWithDrawerPlacementGlance = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  active_glance: { ...glancePayload, placement: "drawer" },
}));
assert.notEqual(stateWithDrawerPlacementGlance.active_glance, null, "active_glance with placement=drawer must also parse");

const stateWithOverlayInGlance = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  active_glance: { ...glancePayload, placement: "overlay" },
}));
assert.equal(stateWithOverlayInGlance.active_glance, null, "active_glance must reject overlay placement");

const stateMissingUsage = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  usage_summary: { today_turns: -5, today_local_pct: 150, today_est_cost_usd: "bad", today_tokens: null, active_timers: 9999 },
}));
assert.equal(stateMissingUsage.active_glance, null);
assert.equal(stateMissingUsage.usage_summary.today_turns, 0);
assert.equal(stateMissingUsage.usage_summary.today_local_pct, 100);
assert.equal(stateMissingUsage.usage_summary.today_est_cost_usd, 0.0);
assert.equal(stateMissingUsage.usage_summary.today_tokens, 0);
assert.equal(stateMissingUsage.usage_summary.active_timers, 999);
assert.equal(ctx.isSameUsageSummary(stateWithGlanceAndUsage.usage_summary, { ...stateWithGlanceAndUsage.usage_summary }), true);
assert.equal(ctx.isSameUsageSummary(stateWithGlanceAndUsage.usage_summary, stateMissingUsage.usage_summary), false);
assert.equal(ctx.formatUsdCost(0), "0.00");
assert.equal(ctx.formatUsdCost(0.004), "0.004");
assert.equal(ctx.formatUsdCost(0.014), "0.01");
assert.equal(ctx.formatUsdCost(1.5), "1.50");

//    (c) Unknown component drop without crashing or dropping valid siblings
const unknownCompSurface = ctx.parseA2UiSurface({
  version: 1,
  surface_id: "unknown_test",
  placement: "drawer",
  category: "info",
  nonce: validNonce,
  title: "Unknown Drop Test",
  components: [
    { type: "script", code: "alert(1)" },
    { type: "webview", url: "https://evil.invalid" },
    { type: "text", text: "Safe sibling" },
    { type: "button", action_id: "--evil-flag", label: "Evil Flag", style: "danger" },
    { type: "button", action_id: "dismiss", label: "Dismiss", style: "secondary" },
    { type: "button", action_id: "dismiss", label: "Duplicate", style: "primary" },
  ],
}, "drawer");
assert.notEqual(unknownCompSurface, null);
assert.equal(unknownCompSurface.components.length, 2, "must drop unknown types, unsafe action_id, and duplicate action_id");
assert.equal(unknownCompSurface.components[0].type, "text");
assert.equal(unknownCompSurface.components[1].action_id, "dismiss");

//    (d) Invalid nonce, invalid surface_id, placement mismatch, and empty component tree rejected
assert.equal(ctx.parseA2UiSurface({ ...approvalOverlayPayload, nonce: "not-a-valid-nonce" }, "overlay"), null, "invalid nonce must reject surface");
assert.equal(ctx.parseA2UiSurface({ ...approvalOverlayPayload, surface_id: "../escape" }, "overlay"), null, "invalid surface_id must reject surface");
assert.equal(ctx.parseA2UiSurface({ ...approvalOverlayPayload, placement: "drawer" }, "overlay"), null, "placement mismatch must reject surface");
assert.equal(ctx.parseA2UiSurface({ ...approvalOverlayPayload, components: [{ type: "unknown_only" }] }, "overlay"), null, "surface with zero valid components must reject");

//    (e) Qt 6 V4Sequence / QVariantList array-like objects (Array.isArray === false) & surface identity
const qtVariantList = { 0: { type: "text", text: "from-qvariantlist" }, 1: { type: "divider" }, length: 2 };
assert.equal(Array.isArray(qtVariantList), false, "sanity check: Qt V4Sequence-like object fails Array.isArray");
const convertedList = ctx.asList(qtVariantList);
assert.equal(convertedList.length, 2, "asList must convert Qt V4Sequence-like objects");
assert.equal(convertedList[0].text, "from-qvariantlist");
assert.equal(ctx.asList(null).length, 0);
assert.equal(ctx.asList(undefined).length, 0);
assert.equal(ctx.asList("not-a-list").length, 0);

const qtWrappedSurface = {
  surface_id: "approval_qt",
  nonce: validNonce,
  components: {
    0: {
      type: "column",
      children: {
        0: {
          type: "row",
          children: {
            0: { type: "button", action_id: "approve_execute", label: "Approve", hotkey: "enter" },
            1: { type: "button", action_id: "deny", label: "Deny", hotkey: "escape" },
            length: 2,
          },
        },
        length: 1,
      },
    },
    length: 1,
  },
};
assert.equal(ctx.findHotkeyAction(qtWrappedSurface, "enter"), "approve_execute", "findHotkeyAction must traverse Qt V4Sequence-like child lists");
assert.equal(ctx.findHotkeyAction(qtWrappedSurface, "escape"), "deny");

const qtActiveJobs = { 0: { id: "job-111111", status: "running" }, length: 1 };
const qtRecentJobs = { 0: { id: "job-222222", status: "completed" }, length: 1 };
assert.equal(ctx.combineJobs(qtActiveJobs, qtRecentJobs).length, 2, "combineJobs must handle Qt V4Sequence-like lists");

const sA1 = { surface_id: "approval_1", nonce: validNonce, expires_at_ms: 1764354690000 };
const sA2 = { surface_id: "approval_1", nonce: validNonce, expires_at_ms: 1764354690000 };
const sADiffNonce = { surface_id: "approval_1", nonce: "fedcba9876543210fedcba9876543210", expires_at_ms: 1764354690000 };
assert.equal(ctx.isSameSurface(sA1, sA2), true, "same surface_id + nonce + expires_at_ms must preserve identity");
assert.equal(ctx.isSameSurface(sA1, sADiffNonce), false, "new nonce must break surface identity");
assert.equal(ctx.isSameSurface(null, null), true);
assert.equal(ctx.isSameSurface(sA1, null), false);
assert.equal(ctx.areSameSurfaceLists({ 0: sA1, length: 1 }, [sA2]), true, "areSameSurfaceLists must handle Qt list equality");
assert.equal(ctx.areSameSurfaceLists([sA1], [sADiffNonce]), false);

// 5. Stale snapshot rejection (prefers monotonic seq over wall-clock jitter on same run)
const s1 = { updated_at_ms: 1764354600500, seq: 10 };
const sOlderTsOlderSeq = { updated_at_ms: 1764354600400, seq: 9 };
const sOlderTsHigherSeq = { updated_at_ms: 1764354600400, seq: 11 };
const sSameTsOlderSeq = { updated_at_ms: 1764354600500, seq: 9 };
const sSameTsNewerSeq = { updated_at_ms: 1764354600500, seq: 11 };
const sDaemonRestart = { updated_at_ms: 1764354605000, seq: 1 };
const sLegacyPrev = { updated_at_ms: 1764354600500, seq: 0 };
const sLegacyOlder = { updated_at_ms: 1764354600400, seq: 0 };
const sCorruptFallback = { updated_at_ms: 0, seq: 0 };

assert.equal(ctx.shouldApplySnapshot(null, s1, false), true, "initial load always applies");
assert.equal(ctx.shouldApplySnapshot(s1, sOlderTsOlderSeq, true), false, "must ignore stale lower seq + ts");
assert.equal(ctx.shouldApplySnapshot(s1, sOlderTsHigherSeq, true), true, "monotonic seq must override wall-clock backward jitter");
assert.equal(ctx.shouldApplySnapshot(s1, sSameTsOlderSeq, true), false, "must ignore stale lower seq at same ts");
assert.equal(ctx.shouldApplySnapshot(s1, sSameTsNewerSeq, true), true, "must accept higher seq at same ts");
assert.equal(ctx.shouldApplySnapshot(s1, sDaemonRestart, true), true, "must accept newer ts after daemon restart");
assert.equal(ctx.shouldApplySnapshot(sLegacyPrev, sLegacyOlder, true), false, "legacy snapshots without seq reject lower updated_at_ms");
assert.equal(ctx.shouldApplySnapshot(s1, sCorruptFallback, true), false, "must ignore zero-ts/zero-seq fallback over loaded state");

// 6. Job helper coverage (combineJobs dedup, harness/mode labels, elapsed & duration formatting)
const combined = ctx.combineJobs(
  [{ id: "job-111111", status: "running" }],
  [{ id: "job-111111", status: "completed" }, { id: "job-222222", status: "completed" }],
);
assert.equal(combined.length, 2, "combineJobs must deduplicate by job id");
assert.equal(combined[0].status, "running", "active job takes precedence during transition");
assert.equal(ctx.formatHarnessName("agy"), "AGY");
assert.equal(ctx.formatHarnessName("claude"), "Claude");
assert.equal(ctx.formatHarnessName("codex"), "Codex");
assert.equal(ctx.jobModeLabelKey("plan"), "job.mode.plan");
assert.equal(ctx.jobModeLabelKey("execute"), "job.mode.edit");
assert.equal(ctx.jobStatusLabelKey("running"), "job.status.running");
assert.equal(ctx.jobStatusLabelKey("completed"), "job.status.done");
assert.equal(ctx.jobStatusLabelKey("failed"), "job.status.failed");
assert.equal(ctx.jobStatusLabelKey("cancelled"), "job.status.cancelled");
assert.equal(ctx.stateLabelKey("job_done"), "state.jobDone");
assert.equal(ctx.worktreeStateLabelKey("pending_review"), "job.worktree.pendingReview");
assert.equal(ctx.a2uiRiskLabelKey("high"), "a2ui.risk.high");
assert.equal(ctx.a2uiHotkeyLabel("enter"), "↵");
assert.equal(ctx.a2uiHotkeyLabel("escape"), "Esc");

const elapsedLive = ctx.computeJobElapsedMs(
  { status: "running", started_at_utc: "2026-11-28T18:20:00Z", duration_ms: null },
  Date.parse("2026-11-28T18:21:24Z"),
);
assert.equal(elapsedLive, 84000);
assert.deepEqual({ ...ctx.decomposeDuration(84000, true) }, { kind: "minSec", primary: 1, secondary: 24 });
assert.deepEqual({ ...ctx.decomposeDuration(420, false) }, { kind: "ms", primary: 420, secondary: 0 });
assert.deepEqual({ ...ctx.decomposeDuration(420, true) }, { kind: "sec", primary: 0, secondary: 0 });
assert.deepEqual({ ...ctx.decomposeDuration(3665000, false) }, { kind: "hrMin", primary: 1, secondary: 1 });

// 7. Invalid / malformed JSON & unknown enum values clamp safely to defaults
const invalid = ctx.parseUiState("{not json");
assert.equal(invalid.state, "idle");
assert.equal(invalid.recent_turns.length, 0);
assert.equal(invalid.active_jobs.length, 0);
assert.equal(invalid.recent_jobs.length, 0);
assert.equal(invalid.job_announcement, null);
assert.equal(invalid.active_overlay, null);
assert.equal(invalid.drawer_surfaces.length, 0);
assert.equal(invalid.active_thread_turns, 0);
assert.equal(invalid.discourse_mode, null);

const unknownEnums = ctx.parseUiState(
  JSON.stringify({
    version: 1,
    state: "hacked",
    trigger_mode: "bogus",
    route: "evil",
    locality: "mars",
    active_thread_turns: -7,
    discourse_mode: "invalid_mode",
  }),
);
assert.equal(unknownEnums.state, "idle");
assert.equal(unknownEnums.trigger_mode, "");
assert.equal(unknownEnums.route, "");
assert.equal(unknownEnums.locality, "");
assert.equal(unknownEnums.active_thread_turns, 0, "negative active_thread_turns clamps to 0");
assert.equal(unknownEnums.discourse_mode, null, "unknown discourse_mode clamps to null");

const missingDiscourse = ctx.parseUiState(JSON.stringify({ version: 1, state: "idle", active_thread_turns: true }));
assert.equal(missingDiscourse.active_thread_turns, 0, "non-number active_thread_turns defaults to 0");
assert.equal(missingDiscourse.discourse_mode, null, "missing discourse_mode defaults to null");
assert.equal(missingDiscourse.browser_connected, false, "absent browser_connected defaults to false");
assert.equal(missingDiscourse.browser_activity, "", "absent browser_activity defaults to empty string");

// 7b. Browser control activity & connection parsing + pill visibility helpers
const browserNull = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  browser_connected: null,
  browser_activity: null,
}));
assert.equal(browserNull.browser_connected, false, "null browser_connected defaults to false");
assert.equal(browserNull.browser_activity, "", "null browser_activity defaults to empty string");
assert.equal(ctx.isBrowserActive(browserNull), false);
assert.equal(ctx.pillVisible(browserNull), false, "idle + empty browser_activity must hide pill");

const browserBlank = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  browser_connected: true,
  browser_activity: "   \n\t  ",
}));
assert.equal(browserBlank.browser_connected, true, "true browser_connected must parse");
assert.equal(browserBlank.browser_activity, "", "whitespace-only browser_activity clamps to empty string");
assert.equal(ctx.isBrowserActive(browserBlank), false);
assert.equal(ctx.pillVisible(browserBlank), false, "idle + connected without activity must hide pill");

const browserActiveIdle = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  browser_connected: true,
  browser_activity: "  Clicking 'Copy'…\n\u202E  ",
}));
assert.equal(browserActiveIdle.browser_connected, true);
assert.equal(browserActiveIdle.browser_activity, "Clicking 'Copy'…", "browser_activity must trim and strip control/bidi chars");
assert.equal(ctx.isBrowserActive(browserActiveIdle), true);
assert.equal(ctx.pillVisible(browserActiveIdle), true, "idle + active browser_activity must show floating pill");

const browserActiveLong = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "tool_running",
  browser_connected: true,
  browser_activity: `Scrolling ${malicious} ` + "x".repeat(300),
}));
assert.equal(browserActiveLong.browser_activity.length, 160, "browser_activity caps at 160 chars");
assert.equal(browserActiveLong.browser_activity.includes("<img src="), true, "browser_activity keeps literal markup for PlainText");
assert.equal(ctx.isBrowserActive(browserActiveLong), true);
assert.equal(ctx.pillVisible(browserActiveLong), true);

const browserNonBoolean = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "listening",
  browser_connected: "yes",
  browser_activity: 12345,
}));
assert.equal(browserNonBoolean.browser_connected, false, "non-boolean browser_connected clamps to false");
assert.equal(browserNonBoolean.browser_activity, "", "non-string browser_activity clamps to empty string");
assert.equal(ctx.isBrowserActive(browserNonBoolean), false);
assert.equal(ctx.pillVisible(browserNonBoolean), true, "active voice state must show pill even without browser_activity");

assert.equal(ctx.isBrowserActive(null), false);
assert.equal(ctx.isBrowserActive({ browser_activity: "   " }), false);
assert.equal(ctx.isBrowserActive({ browser_activity: "Scrolling to bottom…" }), true);
assert.equal(ctx.pillVisible(null), false);
assert.equal(ctx.pillVisible({ state: "idle", browser_activity: "" }), false);
assert.equal(ctx.pillVisible({ state: "idle", browser_activity: "Scrolling to bottom…" }), true);
assert.equal(ctx.pillVisible({ state: "thinking", browser_activity: "" }), true);
assert.equal(ctx.pillVisible({ state: "speaking", browser_activity: "" }), true);
assert.equal(ctx.pillVisible({ state: "transcribing", browser_activity: "" }), true);
assert.equal(ctx.pillVisible({ state: "bogus", browser_activity: "" }), false);

assert.equal(ctx.voiceCaption(null), "");
assert.equal(ctx.voiceCaption(" Hello   there. "), "Hello there.");
const longReply = "Something worth saying. ".repeat(12) + "The final idea.";
assert.match(ctx.voiceCaption(longReply), /^….*The final idea\.$/);
assert.ok(ctx.voiceCaption(longReply).length <= 85);
assert.equal(ctx.voiceActionKey("project_open"), "pill.project");
assert.equal(ctx.voiceActionKey("browser_media"), "pill.player");
assert.equal(ctx.voiceActionKey("close_video_player"), "pill.player");
assert.equal(ctx.voiceActionKey("focused_control"), "pill.focusedControl");
assert.equal(ctx.voiceActionKey("browser_act"), "pill.browser");
for (const [activity, key] of [
  ["Typing in 'alias'…", "pill.typing"], ["Clicking 'Publish now'…", "pill.browser"],
  ["Selecting 'alias'…", "pill.selecting"], ["Opening example.com…", "pill.opening"],
  ["Opening the X composer…", "pill.composer"], ["Writing your draft on X…", "pill.drafting"],
  ["Posting from @demo…", "pill.posting"],
  ["Scrolling up…", "pill.scrolling"], ["alias", "pill.browser"], [null, "pill.browser"]
]) {
  assert.equal(ctx.voiceBrowserKey(activity), key);
}

assert.equal(ctx.voiceActionKey("system_inspect"), "pill.inspect");
assert.equal(ctx.voiceActionKey("window_focus_app"), "pill.desktop");
assert.equal(ctx.voiceActionKey("file_find"), "pill.files");
assert.equal(ctx.voiceActionKey("other"), "state.toolRunning");

// 7c. Full-duplex conversation mode fields (absent / false / true / non-boolean) + pillVisible
const duplexAbsent = ctx.parseUiState(JSON.stringify({ version: 1, state: "idle" }));
assert.equal(duplexAbsent.conversation_mode, false, "absent conversation_mode defaults to false");
assert.equal(duplexAbsent.duplex_barge_in_armed, false, "absent duplex_barge_in_armed defaults to false");
assert.equal(duplexAbsent.awaiting_followup, false, "absent awaiting_followup defaults to false");
assert.equal(ctx.pillVisible(duplexAbsent), false, "idle without awaiting_followup or browser_activity hides pill");

const duplexFalse = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  conversation_mode: false,
  duplex_barge_in_armed: false,
  awaiting_followup: false,
}));
assert.equal(duplexFalse.conversation_mode, false);
assert.equal(duplexFalse.duplex_barge_in_armed, false);
assert.equal(duplexFalse.awaiting_followup, false);
assert.equal(ctx.pillVisible(duplexFalse), false);

const duplexTrueIdle = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  conversation_mode: true,
  duplex_barge_in_armed: true,
  awaiting_followup: true,
}));
assert.equal(duplexTrueIdle.conversation_mode, true, "true conversation_mode must parse");
assert.equal(duplexTrueIdle.duplex_barge_in_armed, true, "true duplex_barge_in_armed must parse");
assert.equal(duplexTrueIdle.awaiting_followup, true, "true awaiting_followup must parse");
assert.equal(ctx.pillVisible(duplexTrueIdle), true, "idle + awaiting_followup: true must show pill");

const duplexNonBool = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  conversation_mode: "yes",
  duplex_barge_in_armed: 1,
  awaiting_followup: null,
}));
assert.equal(duplexNonBool.conversation_mode, false, "non-boolean conversation_mode clamps to false");
assert.equal(duplexNonBool.duplex_barge_in_armed, false, "non-boolean duplex_barge_in_armed clamps to false");
assert.equal(duplexNonBool.awaiting_followup, false, "null awaiting_followup clamps to false");
assert.equal(ctx.pillVisible(duplexNonBool), false);
assert.equal(ctx.pillVisible({ state: "idle", awaiting_followup: true }), true, "pillVisible returns true when awaiting_followup is true");
assert.equal(ctx.pillVisible({ state: "listening", awaiting_followup: true }), true);
assert.equal(ctx.pillVisible({ state: "idle", awaiting_followup: false }), false);

// 8. parseLevel clamps cleanly
assert.equal(ctx.parseLevel("0.42\n"), 0.42);
assert.equal(ctx.parseLevel("5.0"), 1.0);
assert.equal(ctx.parseLevel("-1.0"), 0.0);
assert.equal(ctx.parseLevel("NaN"), 0.0);
assert.equal(ctx.parseLevel(""), 0.0);

// 9. Validate i18n/en.json parses cleanly and contains required job & A2UI keys
const enCatalog = JSON.parse(fs.readFileSync(path.join(pluginDir, "i18n", "en.json"), "utf8"));
for (const key of [
  "state.jobDone",
  "pill.jobDone",
  "pill.jobFailed",
  "section.actions",
  "section.jobs",
  "label.actionCount",
  "job.status.running",
  "job.status.done",
  "job.status.failed",
  "job.status.cancelled",
  "job.mode.plan",
  "job.mode.edit",
  "job.harnessMode",
  "job.action.open",
  "job.action.opening",
  "job.action.cancel",
  "job.openFailed",
  "job.openTimedOut",
  "job.worktree.pendingReview",
  "job.worktree.applied",
  "job.worktree.discarded",
  "turn.action.copy",
  "turn.action.askAgain",
  "turn.action.asking",
  "turn.badge.sent",
  "turn.askFailed",
  "turn.askTimedOut",
  "a2ui.risk.low",
  "a2ui.risk.medium",
  "a2ui.risk.high",
  "a2ui.overlay.expiresIn",
  "tooltip.barApproval",
  "tooltip.barIdleActions",
  "tooltip.barIdleJobs",
  "tooltip.barWithActions",
  "tooltip.barWithJobs",
  "tooltip.expandTurn",
  "tooltip.collapseTurn",
  "tooltip.askAgain",
  "tooltip.dismiss",
  "tooltip.jobOpen",
  "tooltip.jobOpenFolder",
  "tooltip.jobCancel",
  "action.newTopic",
  "thread.activeTurns",
  "discourse.newTopic",
  "discourse.continueThread",
  "discourse.jobFollowup",
  "discourse.ephemeralT0",
  "tooltip.newTopic",
  "browser.connected",
  "browser.activity",
  "tooltip.barBrowserActive",
  "pill.awaitingFollowup",
  "pill.interruptible",
  "hint.followupListening",
  "action.conversationOn",
  "action.conversationOff",
  "badge.fullDuplexAec",
  "tooltip.conversationToggle",
  "action.usage",
  "tooltip.usageCard",
  "usage.todaySummary",
  "usage.activeTimers",
  "section.cards",
  "section.actionsAndCards",
  "label.cardCount",
  "a2ui.copy.copied",
  "a2ui.category.approval",
  "a2ui.category.jobDiff",
  "a2ui.category.crashTriage",
  "a2ui.category.infoCard",
  "a2ui.category.usageMetrics",
  "a2ui.category.quickControl",
  "a2ui.category.timer",
  "a2ui.category.memory",
]) {
  assert.ok(key in enCatalog, `i18n/en.json missing required key: ${key}`);
}
assert.equal(enCatalog["pill.awaitingFollowup"], "Your turn");
assert.equal(enCatalog["pill.interruptible"], "Speak to interrupt");
assert.equal(enCatalog["action.conversationOn"], "Conversation: On");
assert.equal(enCatalog["action.conversationOff"], "Conversation: Off");
assert.equal(enCatalog["badge.fullDuplexAec"], "Voice interruption ready");
assert.equal(enCatalog["action.usage"], "Usage");
assert.equal(enCatalog["a2ui.copy.copied"], "Copied!");

// 10. Static safety audit across every QML file in pluginDir
const qmlFiles = fs
  .readdirSync(pluginDir)
  .filter((name) => name.endsWith(".qml"));

assert.equal(qmlFiles.includes("SurfaceRenderer.qml"), true, "SurfaceRenderer.qml must exist");
assert.equal(qmlFiles.includes("ApprovalOverlay.qml"), true, "ApprovalOverlay.qml must exist");
assert.equal(qmlFiles.includes("GlanceCard.qml"), true, "GlanceCard.qml must exist");
assert.equal(qmlFiles.includes("OrcaCtlRunner.qml"), true, "OrcaCtlRunner.qml must exist");
assert.equal(qmlFiles.includes("NowTab.qml"), true, "NowTab.qml must exist");
assert.equal(qmlFiles.includes("ActivityTab.qml"), true, "ActivityTab.qml must exist");
assert.equal(qmlFiles.includes("SystemTab.qml"), true, "SystemTab.qml must exist");

for (const file of qmlFiles) {
  const src = fs.readFileSync(path.join(pluginDir, file), "utf8");
  assert.equal(src.includes("Qt.createQmlObject"), false, `${file}: must not use Qt.createQmlObject`);
  assert.equal(/\beval\s*\(/.test(src), false, `${file}: must not use eval()`);
  if (file !== "PlainText.qml") {
    assert.equal(/(^|[^\w.])Text\s*\{/m.test(src), false, `${file}: must use PlainText instead of raw Text`);
  } else {
    assert.equal(src.includes("textFormat: Text.PlainText"), true, "PlainText.qml must enforce Text.PlainText");
  }
  const bareDuration = src.match(/duration\s*:\s*\d+/g);
  assert.equal(bareDuration, null, `${file}: found hardcoded animation duration ${bareDuration}`);
  assert.equal(/\bconsole\.log\s*\(/.test(src), false, `${file}: must not call console.log`);
}

// Ensure SurfaceRenderer.qml validates IDs/nonce, avoids Qt 6 V4Sequence Array.isArray bug,
// invokes argv-only ui-action via Process, and renders all 13 A2UI v1.1 primitives cleanly.
const rendererSrc = fs.readFileSync(path.join(pluginDir, "SurfaceRenderer.qml"), "utf8");
assert.equal(rendererSrc.includes("Array.isArray("), false, "SurfaceRenderer must use Model.asList() instead of Array.isArray() for Qt 6 QVariantList/V4Sequence compatibility");
assert.equal(rendererSrc.includes("Model.asList("), true, "SurfaceRenderer must use Model.asList() for component/children lists");
assert.equal(rendererSrc.includes("Model.isSafeSurfaceId(surfaceId)"), true, "SurfaceRenderer must validate surfaceId");
assert.equal(rendererSrc.includes("Model.isSafeActionId(actionId)"), true, "SurfaceRenderer must validate actionId");
assert.equal(rendererSrc.includes("Model.isSafeNonce(nonce)"), true, "SurfaceRenderer must validate nonce");
assert.equal(rendererSrc.includes('["orca-ctl", "ui-action", surfaceId, actionId, nonce]'), true, "SurfaceRenderer must use argv-only ui-action");
assert.equal(rendererSrc.includes("exitCode !== 0"), true, "SurfaceRenderer must reset guard on non-zero exit");
assert.equal(rendererSrc.includes('nodeType === "progress_bar"'), true, "SurfaceRenderer must render progress_bar");
assert.equal(rendererSrc.includes('nodeType === "metric_tile"'), true, "SurfaceRenderer must render metric_tile");
assert.equal(rendererSrc.includes('nodeType === "list_row"'), true, "SurfaceRenderer must render list_row");
assert.equal(rendererSrc.includes('nodeType === "copy_button"'), true, "SurfaceRenderer must render copy_button");
assert.equal(rendererSrc.includes("Ui.Button"), true, "SurfaceRenderer copy_button must use themed Ui.Button");
const writerSrc = fs.readFileSync(path.join(pluginDir, "ClipboardWriter.qml"), "utf8");
assert.match(writerSrc, /command: \["wl-copy", "--type", "text\/plain;charset=utf-8"\]\s*stdinEnabled: true/);
assert.match(writerSrc, /write\(worker[.]job[.]text\)/);
assert.match(writerSrc, /code === 0/);
assert.match(writerSrc, /interval: 3000/);
assert.doesNotMatch(writerSrc, /execDetached|execArgv|console[.]/);
assert.match(rendererSrc, /writer[.]copy\(copyWrap[.]copyText, "surface"\)/);
assert.doesNotMatch(rendererSrc, /wl-copy|execDetached/);
assert.match(rendererSrc, /component ReviewText: TextEdit\s*\{\s*textFormat: TextEdit.PlainText\s*readOnly: true/);
assert.match(rendererSrc, /selectByMouse: root.reviewing/);
assert.match(rendererSrc, /Keys.forwardTo: root.reviewKeys/, "selection keeps hotkeys and Escape active");
assert.match(rendererSrc, /ReviewText\s*\{\s*id: kvVal/, "review details must be readable without elision");
assert.equal(rendererSrc.includes("interval: 1800"), true, "SurfaceRenderer copy_button must show Copied! for 1.8s");

// Ensure GlanceCard.qml is strictly non-blocking (WlrKeyboardFocus.None), never steals focus,
// pauses auto-hide on hover, respects activeOverlay/panelOpen/expiry, and renders via SurfaceRenderer.
const glanceSrc = fs.readFileSync(path.join(pluginDir, "GlanceCard.qml"), "utf8");
assert.equal(glanceSrc.includes("Ui.OverlayWindow"), true, "GlanceCard must use Ui.OverlayWindow");
assert.equal(/\bPanelWindow\s*\{/.test(glanceSrc), false, "GlanceCard must NOT use bare PanelWindow");
assert.equal(glanceSrc.includes("shownKeyboardFocus: WlrKeyboardFocus.None"), true, "GlanceCard MUST use WlrKeyboardFocus.None");
assert.equal(glanceSrc.includes("WlrKeyboardFocus.Exclusive"), false, "GlanceCard MUST NEVER claim Exclusive keyboard focus");
assert.equal(glanceSrc.includes("shownLayer: WlrLayer.Overlay"), true, "GlanceCard must render on WlrLayer.Overlay");
assert.equal(glanceSrc.includes("Model.isSurfaceExpired"), true, "GlanceCard must check Model.isSurfaceExpired");
assert.equal(glanceSrc.includes("store.activeGlance"), true, "GlanceCard must bind store.activeGlance");
assert.equal(glanceSrc.includes("store.activeOverlay"), true, "GlanceCard must hide when activeOverlay is active");
assert.equal(glanceSrc.includes("store.panelOpen"), true, "GlanceCard must hide when Drawer is open");
assert.equal(glanceSrc.includes("HoverHandler"), true, "GlanceCard must pause auto-hide while hovered via HoverHandler");
assert.equal(glanceSrc.includes("SurfaceRenderer"), true, "GlanceCard must render body via SurfaceRenderer");
assert.equal(glanceSrc.includes("Style.space(380)"), true, "GlanceCard must enforce 380px max width");
assert.equal(glanceSrc.includes("Style.space(340)"), true, "GlanceCard must enforce 340px max height");
assert.equal(glanceSrc.includes("dismissGlance"), true, "GlanceCard must provide header dismiss button");
assert.equal(glanceSrc.includes('"orca-ctl", "ui-action"'), true, "GlanceCard dismiss must invoke argv-only ui-action");
assert.equal(glanceSrc.includes("onHasActiveOverlayChanged"), true, "GlanceCard must cancel exit animation immediately when ApprovalOverlay opens (#8)");
assert.equal(glanceSrc.includes("onPanelOpenChanged"), true, "GlanceCard must cancel exit animation immediately when Drawer opens (#8)");
assert.equal(glanceSrc.includes("cancelImmediately"), true, "GlanceCard must immediately clear exitAnimating & displayGlance when preempted (#8)");
assert.equal(
  glanceSrc.includes('actionId === "open_workdir" || actionId === "open_terminal"'),
  true,
  "GlanceCard must dismissLocally on open_workdir/open_terminal completion even while hovered (#8)",
);
assert.equal(glanceSrc.includes("Array.isArray("), false, "GlanceCard must use Model.asList() instead of Array.isArray()");

// Ensure ApprovalOverlay.qml uses Ui.OverlayWindow (not bare PanelWindow) for
// focused-monitor + live-scale tracking, WlrLayer.Overlay, conditional
// WlrKeyboardFocus.Exclusive, 500ms anti-accidental-approval arming after
// contentRevealed + isAutoRepeat filter (H4), local Escape fallback (H6),
// and identity preservation without flicker (M1).
const approvalSrc = fs.readFileSync(path.join(pluginDir, "ApprovalOverlay.qml"), "utf8");
assert.equal(approvalSrc.includes("Ui.OverlayWindow"), true, "ApprovalOverlay must use Ui.OverlayWindow");
assert.equal(/\bPanelWindow\s*\{/.test(approvalSrc), false, "ApprovalOverlay must NOT use bare PanelWindow");
assert.equal(approvalSrc.includes("shown: root.overlayActive || root.exitAnimating"), true, "ApprovalOverlay must drive Ui.OverlayWindow.shown");
assert.equal(approvalSrc.includes("shownLayer: WlrLayer.Overlay"), true, "ApprovalOverlay must set shownLayer: WlrLayer.Overlay");
assert.equal(
  approvalSrc.includes("shownKeyboardFocus: root.overlayActive ? WlrKeyboardFocus.Exclusive : WlrKeyboardFocus.None"),
  true,
  "ApprovalOverlay must claim Exclusive keyboard focus ONLY when activeOverlay is live",
);
assert.equal(approvalSrc.includes("mask: root.overlayActive ? null : emptyMask"), true, "ApprovalOverlay must release input mask immediately when inactive");
assert.equal(approvalSrc.includes('WlrLayershell.namespace: "orca-approval-overlay"'), true, "ApprovalOverlay must keep orca-approval-overlay namespace");
assert.equal(approvalSrc.includes("overlay.contentRevealed"), true, "ApprovalOverlay must gate reveal & confirm arming on overlay.contentRevealed");
assert.equal(approvalSrc.includes("event.isAutoRepeat"), true, "ApprovalOverlay must ignore auto-repeated key events (H4)");
assert.equal(approvalSrc.includes("confirmArmTimer"), true, "ApprovalOverlay must gate confirm hotkeys behind post-reveal arming timer (H4)");
assert.equal(approvalSrc.includes("confirmArmed"), true, "ApprovalOverlay must gate Enter/1/2/3 on confirmArmed (H4)");
assert.equal(approvalSrc.includes("onActionCompleted"), true, "ApprovalOverlay must handle failed Escape/deny to prevent focus traps (H6)");
assert.equal(approvalSrc.includes("dismissLocally"), true, "ApprovalOverlay must provide local Escape fallback when orcad fails/hangs (H6)");
assert.equal(approvalSrc.includes("Qt.Key_Return"), true, "ApprovalOverlay must bind Enter/Return");
assert.equal(approvalSrc.includes("Qt.Key_Escape"), true, "ApprovalOverlay must bind Escape");
assert.equal(approvalSrc.includes("Qt.Key_1"), true, "ApprovalOverlay must bind hotkey 1");
assert.equal(approvalSrc.includes("Qt.Key_2"), true, "ApprovalOverlay must bind hotkey 2");
assert.equal(approvalSrc.includes("Qt.Key_3"), true, "ApprovalOverlay must bind hotkey 3");
assert.equal(approvalSrc.includes("SurfaceRenderer"), true, "ApprovalOverlay must render via SurfaceRenderer");
assert.match(approvalSrc, /Model.surfaceHasAction\(displayOverlay, "approve_browser"\)/);
assert.match(approvalSrc, /reviewKeys: keyCatcher/);
assert.match(approvalSrc, /Qt.Key_PageDown/);
assert.match(approvalSrc, /card.scrollable \? ScrollBar.AlwaysOn/);
assert.match(approvalSrc, /root.browserReview \? parent.bottom : undefined/);
assert.match(approvalSrc, /bar.position !== "bottom"/);
for (const key of [
  "pill.composer", "pill.drafting", "pill.posting", "pill.project", "pill.player",
  "pill.escape", "pill.hold", "pill.toggle", "pill.followup", "pill.opening", "pill.typing",
  "pill.scrolling", "pill.selecting", "a2ui.overlay.reviewTime", "a2ui.overlay.scrollUp", "a2ui.overlay.scrollDown"
]) {
  assert.ok(enCatalog[key], `Missing native overlay translation ${key}`);
}

// Ensure StateStore.qml preserves surface identity across unrelated ui_state.json snapshots (M1)
// and exposes activeGlance, usageSummary, panelOpen, activeThreadTurns + discourseMode.
const storeSrc = fs.readFileSync(path.join(pluginDir, "StateStore.qml"), "utf8");
assert.equal(storeSrc.includes("Model.isSameSurface"), true, "StateStore must preserve overlay/glance identity across unrelated snapshots");
assert.equal(storeSrc.includes("Model.areSameSurfaceLists"), true, "StateStore must preserve drawerSurfaces identity across unrelated snapshots");
assert.equal(storeSrc.includes("property var activeGlance: null"), true, "StateStore must expose activeGlance");
assert.equal(storeSrc.includes("property var usageSummary:"), true, "StateStore must expose usageSummary");
assert.equal(storeSrc.includes("Model.isSameUsageSummary"), true, "StateStore must diff usageSummary cleanly");
assert.equal(storeSrc.includes("panelOpen"), true, "StateStore must expose panelOpen for GlanceCard gating");
assert.equal(storeSrc.includes("activeThreadTurns"), true, "StateStore must expose activeThreadTurns");
assert.equal(storeSrc.includes("discourseMode"), true, "StateStore must expose discourseMode");
assert.equal(storeSrc.includes("browserConnected"), true, "StateStore must expose browserConnected");
assert.equal(storeSrc.includes("browserActivity"), true, "StateStore must expose browserActivity");
assert.equal(storeSrc.includes("conversationMode"), true, "StateStore must expose conversationMode");
assert.equal(storeSrc.includes("duplexBargeInArmed"), true, "StateStore must expose duplexBargeInArmed");
assert.equal(storeSrc.includes("awaitingFollowup"), true, "StateStore must expose awaitingFollowup");
assert.equal(storeSrc.includes("Model.isBrowserActive"), true, "StateStore must wire Model.isBrowserActive");
assert.equal(storeSrc.includes("Model.pillVisible"), true, "StateStore must wire Model.pillVisible");

// Ensure Service.qml hosts ApprovalOverlay and GlanceCard
const serviceSrc = fs.readFileSync(path.join(pluginDir, "Service.qml"), "utf8");
assert.equal(serviceSrc.includes("ApprovalOverlay"), true, "Service.qml must host ApprovalOverlay");
assert.equal(serviceSrc.includes("GlanceCard"), true, "Service.qml must host GlanceCard");

// Ensure modular Drawer components (Panel.qml + OrcaCtlRunner.qml + NowTab.qml + ActivityTab.qml + SystemTab.qml)
// preserve every behavioral, Process/Timer consolidation, and security invariant.
const panelSrc = fs.readFileSync(path.join(pluginDir, "Panel.qml"), "utf8");
const runnerSrc = fs.readFileSync(path.join(pluginDir, "OrcaCtlRunner.qml"), "utf8");
const nowTabSrc = fs.readFileSync(path.join(pluginDir, "NowTab.qml"), "utf8");
const activityTabSrc = fs.readFileSync(path.join(pluginDir, "ActivityTab.qml"), "utf8");
const systemTabSrc = fs.readFileSync(path.join(pluginDir, "SystemTab.qml"), "utf8");
const assistantDesk = fs.readFileSync(path.join(pluginDir, "AssistantDesk.qml"), "utf8");
const memoryDesk = fs.readFileSync(path.join(pluginDir, "MemoryDesk.qml"), "utf8");
const privateRequest = fs.readFileSync(path.join(pluginDir, "PrivateRequest.qml"), "utf8");
const privateEditors = new Set(["AssistantDesk.qml", "MemoryDesk.qml"]);
const drawerModules = [
  ["AssistantDesk.qml", assistantDesk],
  ["MemoryDesk.qml", memoryDesk],
  ["PrivateRequest.qml", privateRequest],
  ["Panel.qml", panelSrc],
  ["OrcaCtlRunner.qml", runnerSrc],
  ["NowTab.qml", nowTabSrc],
  ["ActivityTab.qml", activityTabSrc],
  ["SystemTab.qml", systemTabSrc],
];

// OrcaCtlRunner consolidates all tracked Process execution + timeout/error/success-hold timers.
assert.equal((runnerSrc.match(/\bProcess\s*\{/g) || []).length, 1, "OrcaCtlRunner.qml must encapsulate exactly 1 Process");
assert.equal(runnerSrc.includes('var cmd = ["orca-ctl"]'), true, "OrcaCtlRunner must enforce argv-only orca-ctl prefix");
assert.equal(runnerSrc.includes('list[0] !== "orca-ctl"'), true, "OrcaCtlRunner.runArgv must validate leading orca-ctl binary");
assert.equal(runnerSrc.includes("if (proc.running) return false"), true, "OrcaCtlRunner must guard against overlapping double-clicks");
assert.equal(runnerSrc.includes("id: stderrCollector"), true, "OrcaCtlRunner must capture stderr via StdioCollector");
assert.equal(runnerSrc.includes("id: stdoutCollector"), true, "OrcaCtlRunner must capture stdout via StdioCollector");
assert.equal(runnerSrc.includes("id: timeoutTimer"), true, "OrcaCtlRunner must enforce watchdog timeout");
assert.equal(runnerSrc.includes("id: errorClearTimer"), true, "OrcaCtlRunner must auto-clear inline error banner state");
assert.equal(runnerSrc.includes("id: successHoldTimer"), true, "OrcaCtlRunner must manage post-success hold/badge state");
assert.equal(runnerSrc.includes("_timedOutPending"), true, "OrcaCtlRunner must track _timedOutPending so SIGTERM does not overwrite timeout banner");
assert.equal(runnerSrc.includes("Model.extractProcessError"), true, "OrcaCtlRunner must sanitize process error output via Model.extractProcessError");

// Zero raw Process {} declarations in Panel.qml or any tab component
for (const [modName, modSrc] of [
  ["Panel.qml", panelSrc],
  ["NowTab.qml", nowTabSrc],
  ["ActivityTab.qml", activityTabSrc],
  ["SystemTab.qml", systemTabSrc],
]) {
  assert.equal(/\bProcess\s*\{/.test(modSrc), false, `${modName} must delegate tracked Process execution to OrcaCtlRunner`);
}
assert.equal((panelSrc.match(/\bTimer\s*\{/g) || []).length, 1, "Panel.qml must retain only focusNowArrivalTimer");
assert.equal(panelSrc.includes("NowTab {"), true, "Panel.qml must compose NowTab");
assert.equal(panelSrc.includes("ActivityTab {"), true, "Panel.qml must compose ActivityTab");
assert.equal(panelSrc.includes("SystemTab {"), true, "Panel.qml must compose SystemTab");

// ActivityTab.qml invariants: jobs + turns + OrcaCtlRunner banners
assert.equal(activityTabSrc.includes('["orca-ctl", "job-cancel", job.id]'), true, "ActivityTab.qml must wire job-cancel argv");
assert.equal(activityTabSrc.includes('["orca-ctl", "job-open", job.id]'), true, "ActivityTab.qml must wire job-open argv");
assert.equal(activityTabSrc.includes('Util.execArgv(["orca-ctl", "job-open"'), false, "ActivityTab.qml must NOT fire-and-forget job-open via Util.execArgv");
assert.equal(activityTabSrc.includes("id: openJobRunner"), true, "ActivityTab.qml must host openJobRunner via OrcaCtlRunner");
assert.equal(activityTabSrc.includes("id: openJobErrorBanner"), true, "ActivityTab.qml must display inline job-open error banner");
assert.equal(activityTabSrc.includes("errorClearMs: 5000"), true, "ActivityTab.qml must auto-clear error banners after 5s");
assert.equal(activityTabSrc.includes('root.strings.t("job.openTimedOut")'), true, "ActivityTab.qml must configure job.openTimedOut on openJobRunner");
assert.equal(activityTabSrc.includes('root.strings.t("turn.askTimedOut")'), true, "ActivityTab.qml must configure turn.askTimedOut on askAgainRunner");
assert.equal(activityTabSrc.includes("job.action.opening"), true, "ActivityTab.qml must show inline Opening… state while launching");
assert.equal(activityTabSrc.includes("tooltip.jobOpenFolder"), true, "ActivityTab.qml must show distinct tooltip when opening project folder");
assert.equal(activityTabSrc.includes("expandedTurnKey"), true, "ActivityTab.qml must support expanding/collapsing recent turns");
assert.equal(activityTabSrc.includes("toggleTurnExpanded"), true, "ActivityTab.qml must toggle expand/collapse when clicking a recent turn");
assert.equal(activityTabSrc.includes("id: askAgainRunner"), true, "ActivityTab.qml must host askAgainRunner via OrcaCtlRunner");
assert.equal(activityTabSrc.includes("Model.buildAskAgainArgv"), true, "ActivityTab.qml must build argv-only Ask Again command");
assert.equal(activityTabSrc.includes("Model.turnCardKey"), true, "ActivityTab.qml must key turns via Model.turnCardKey");
assert.equal(activityTabSrc.includes("Model.asList(turn.tool_names)"), true, "ActivityTab.qml must normalize turn.tool_names via Model.asList()");
assert.equal(activityTabSrc.includes("Model.isSafeJobId(job.id)"), true, "ActivityTab.qml must guard job actions with isSafeJobId");
assert.equal(activityTabSrc.includes("Model.isSafeConversationId(job.conversation_id)"), true, "ActivityTab.qml must validate conversation_id");
assert.equal(activityTabSrc.includes("clearCancellingId"), true, "ActivityTab.qml must clear localCancellingIds on cancel failure");
assert.equal(activityTabSrc.includes("pruneCancellingIds"), true, "ActivityTab.qml must expire localCancellingIds on timeout/state change");

// NowTab.qml invariants: A2UI drawer surfaces, long-lived uiActionRunner outside Repeater, New Topic
assert.equal(nowTabSrc.includes('["orca-ctl", "ui-action", surfaceId, actionId, nonce]'), true, "NowTab.qml must dispatch drawer ui-action via long-lived uiActionRunner outside Repeater");
assert.equal(nowTabSrc.includes("id: uiActionRunner"), true, "NowTab.qml must host uiActionRunner outside drawerSurfaces Repeater");
assert.equal(nowTabSrc.includes('["orca-ctl", "new-topic"]'), true, "NowTab.qml must wire argv-only new-topic reset via OrcaCtlRunner");
assert.equal(nowTabSrc.includes("id: newTopicRunner"), true, "NowTab.qml must host newTopicRunner via OrcaCtlRunner");
assert.equal(nowTabSrc.includes("id: surfaceDismissButton"), true, "NowTab.qml must render crisp dismiss icon on dismissible drawer cards");
assert.equal(nowTabSrc.includes("activeThreadTurns"), true, "NowTab.qml must display thread indicator when activeThreadTurns > 0");
assert.equal(nowTabSrc.includes("SurfaceRenderer"), true, "NowTab.qml must render drawer_surfaces via SurfaceRenderer");
assert.equal(panelSrc.includes("syncPanelOpenToStore"), true, "Panel.qml must sync open state to StateStore for GlanceCard gating");

// SystemTab.qml invariants: Usage strip + Usage button + timers pill
assert.equal(systemTabSrc.includes('["orca-ctl", "usage", "--card"]'), true, "SystemTab.qml must wire argv-only usage --card trigger");
assert.equal(systemTabSrc.includes("id: usageCardRunner"), true, "SystemTab.qml must host usageCardRunner via OrcaCtlRunner");
assert.equal(systemTabSrc.includes("id: usageSummaryStrip"), true, "SystemTab.qml must render compact usageSummaryStrip");
assert.equal(systemTabSrc.includes("id: usageCardButton"), true, "SystemTab.qml must render compact Usage button");
assert.equal(systemTabSrc.includes("id: activeTimersPill"), true, "SystemTab.qml must render optional activeTimersPill");

// Only the enabled stop button can receive clicks. All other overlay pixels pass through.
const pillSrc = fs.readFileSync(path.join(pluginDir, "OverlayPill.qml"), "utf8");
assert.equal(pillSrc.includes("WlrKeyboardFocus.None"), true, "OverlayPill.qml must never steal focus");
assert.match(pillSrc, /mask: Region \{ item: cancelButton.enabled \? cancelButton : null \}/);
assert.match(pillSrc, /enabled: root.visualShown && root.canCancel && pillCard.opacity > 0.9/);
assert.match(pillSrc, /Util.execArgv\(\["orca-ctl", "cancel"\]\)/);
assert.match(pillSrc, /!store.activeOverlay/, "Approvals replace the pill");
assert.match(pillSrc, /anchors.bottomMargin: root.bottomInset/, "Both glow and card clear a bottom bar");
assert.equal(pillSrc.includes("store.pillVisible"), true, "OverlayPill.qml must drive pillActive via store.pillVisible");
assert.equal(pillSrc.includes("display.awaiting_followup"), true, "OverlayPill.qml must track store.awaitingFollowup");
assert.equal(pillSrc.includes("display.duplex_barge_in_armed"), true, "OverlayPill.qml must track store.duplexBargeInArmed");
assert.equal(pillSrc.includes("pill.awaitingFollowup"), true, "OverlayPill.qml must display pill.awaitingFollowup");
assert.equal(pillSrc.includes("pill.interruptible"), true, "OverlayPill.qml must display pill.interruptible");
assert.match(pillSrc, /Model.voiceBrowserKey\(display.browser_activity\)/, "Use the friendly browser action, never the DOM alias");
assert.equal(pillSrc.includes("elide: Text.ElideRight"), true, "OverlayPill.qml must elide long browser activity text");

// Ensure BarWidget.qml reflects browser activity accent state & sanitizes browser tooltip
const barSrc = fs.readFileSync(path.join(pluginDir, "BarWidget.qml"), "utf8");
assert.equal(barSrc.includes("isBrowserActive"), true, "BarWidget.qml must reflect browser activity state");
assert.equal(barSrc.includes("tooltip.barBrowserActive"), true, "BarWidget.qml must show sanitized browser activity tooltip");

// Ensure SystemTab.qml renders compact read-only browser status line & Full-Duplex controls
assert.equal(systemTabSrc.includes("browserStatusRow"), true, "SystemTab.qml must render read-only browser status indicator");
assert.equal(systemTabSrc.includes("browser.connected"), true, "SystemTab.qml must show browser.connected label");
assert.equal(systemTabSrc.includes("browser.activity"), true, "SystemTab.qml must show live browser.activity label");
assert.equal(systemTabSrc.includes('["orca-ctl", "duplex", "toggle"]'), true, "SystemTab.qml must wire argv-only duplex toggle");
assert.equal(systemTabSrc.includes("conversationModeButton"), true, "SystemTab.qml must render conversationModeButton");
assert.equal(systemTabSrc.includes("duplexAecBadge"), true, "SystemTab.qml must render duplexAecBadge");
assert.equal(systemTabSrc.includes("action.conversationOn"), true, "SystemTab.qml must use action.conversationOn");
assert.equal(systemTabSrc.includes("action.conversationOff"), true, "SystemTab.qml must use action.conversationOff");
assert.equal(systemTabSrc.includes("badge.fullDuplexAec"), true, "SystemTab.qml must use badge.fullDuplexAec");

// 11. Milestone 7B: file_index_summary parsing, formatting, and Panel.qml status strip safety checks
const stateWithoutFileIndex = ctx.parseUiState(JSON.stringify({ version: 1, state: "idle" }));
assert.equal(stateWithoutFileIndex.file_index_summary, null, "absent file_index_summary must default to null without crashing");
assert.equal(ctx.formatFileIndexSummary(null), "");
assert.equal(ctx.formatFileIndexSummary(undefined), "");

const stateReadyFileIndex = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  file_index_summary: {
    state: "ready",
    roots_done: 6,
    roots_total: 6,
    total_files: 120,
    total_folders: 30,
    total_snippets: 42,
    watched_dirs: 6,
    degraded_dirs: 0,
    last_scan_label: "  just now\n\u202E  ",
  },
}));
assert.notEqual(stateReadyFileIndex.file_index_summary, null, "ready file_index_summary must parse");
assert.equal(stateReadyFileIndex.file_index_summary.state, "ready");
assert.equal(stateReadyFileIndex.file_index_summary.roots_done, 6);
assert.equal(stateReadyFileIndex.file_index_summary.roots_total, 6);
assert.equal(stateReadyFileIndex.file_index_summary.total_files, 120);
assert.equal(stateReadyFileIndex.file_index_summary.total_folders, 30);
assert.equal(stateReadyFileIndex.file_index_summary.total_snippets, 42);
assert.equal(stateReadyFileIndex.file_index_summary.watched_dirs, 6);
assert.equal(stateReadyFileIndex.file_index_summary.degraded_dirs, 0);
assert.equal(stateReadyFileIndex.file_index_summary.last_scan_label, "just now", "last_scan_label must strip control & bidi chars");
assert.equal(
  ctx.formatFileIndexSummary(stateReadyFileIndex.file_index_summary),
  "Ready · 150 items · 6 watched",
);

const stateScanningFileIndex = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  file_index_summary: {
    state: "scanning",
    roots_done: 3,
    roots_total: 6,
    total_files: 55,
    total_folders: 10,
    total_snippets: 12,
    watched_dirs: 3,
    degraded_dirs: 1,
    last_scan_label: "scanning...",
  },
}));
assert.notEqual(stateScanningFileIndex.file_index_summary, null, "scanning file_index_summary must parse");
assert.equal(stateScanningFileIndex.file_index_summary.state, "scanning");
assert.equal(stateScanningFileIndex.file_index_summary.degraded_dirs, 1);
assert.equal(
  ctx.formatFileIndexSummary(stateScanningFileIndex.file_index_summary),
  "Indexing 3/6…",
);

const stateBogusFileIndex = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  file_index_summary: {
    state: "bogus_state",
    roots_done: -4,
    roots_total: "bad",
    total_files: null,
    total_folders: -1,
    total_snippets: "nan",
    watched_dirs: -9,
    degraded_dirs: -2,
    last_scan_label: "x".repeat(120),
  },
}));
assert.notEqual(stateBogusFileIndex.file_index_summary, null);
assert.equal(stateBogusFileIndex.file_index_summary.state, "idle", "unknown state must clamp to idle");
assert.equal(stateBogusFileIndex.file_index_summary.roots_done, 0);
assert.equal(stateBogusFileIndex.file_index_summary.roots_total, 0);
assert.equal(stateBogusFileIndex.file_index_summary.total_files, 0);
assert.equal(stateBogusFileIndex.file_index_summary.watched_dirs, 0);
assert.equal(stateBogusFileIndex.file_index_summary.last_scan_label.length, 48, "last_scan_label caps at 48 chars");
assert.equal(ctx.formatFileIndexSummary(stateBogusFileIndex.file_index_summary), "Idle");
assert.equal(ctx.isSameFileIndexSummary(stateReadyFileIndex.file_index_summary, { ...stateReadyFileIndex.file_index_summary }), true);
assert.equal(ctx.isSameFileIndexSummary(stateReadyFileIndex.file_index_summary, stateScanningFileIndex.file_index_summary), false);
assert.equal(ctx.isSameFileIndexSummary(null, null), true);
assert.equal(ctx.isSameFileIndexSummary(stateReadyFileIndex.file_index_summary, null), false);

// i18n-backed formatFileIndexSummary using en.json keys + singular/plural + custom catalog verification
const enStringsMock = {
  t: (key) => (typeof enCatalog[key] === "string" ? enCatalog[key] : key),
  tn: (key, count) => {
    const entry = enCatalog[key];
    if (entry && typeof entry === "object") {
      return count === 1 ? entry.one : entry.other;
    }
    return key;
  },
};
const fmtNumMock = (n) => Number(n).toLocaleString("en-US");
assert.equal(
  ctx.formatFileIndexSummary(stateReadyFileIndex.file_index_summary, enStringsMock, fmtNumMock),
  "Ready · 150 items · 6 watched",
);
assert.equal(
  ctx.formatFileIndexSummary(
    { state: "ready", total_files: 1, total_folders: 0, watched_dirs: 1 },
    enStringsMock,
    fmtNumMock,
  ),
  "Ready · 1 item · 1 watched",
);
assert.equal(
  ctx.formatFileIndexSummary(stateScanningFileIndex.file_index_summary, enStringsMock, fmtNumMock),
  "Indexing 3/6…",
);
assert.equal(
  ctx.formatFileIndexSummary({ state: "scanning", roots_done: 0, roots_total: 0 }, enStringsMock, fmtNumMock),
  "Indexing…",
);
assert.equal(
  ctx.formatFileIndexSummary({ state: "idle", total_files: 1, total_folders: 0 }, enStringsMock, fmtNumMock),
  "Idle · 1 item",
);
assert.equal(
  ctx.formatFileIndexSummary({ state: "idle", total_files: 1200, total_folders: 5 }, enStringsMock, fmtNumMock),
  "Idle · 1,205 items",
);
assert.equal(
  ctx.formatFileIndexSummary({ state: "idle", total_files: 0, total_folders: 0 }, enStringsMock, fmtNumMock),
  "Idle",
);
const customStringsMock = {
  t: (key) => ({ "fileIndex.scanning": "Scan…", "fileIndex.scanningProgress": "Scan %1/%2", "fileIndex.idle": "Inactif" }[key] || key),
  tn: (key, n) => ({ "fileIndex.ready": n === 1 ? "Prêt %1/%2" : "Prêts %1/%2", "fileIndex.idleCount": "Inactif %1" }[key] || key),
};
assert.equal(
  ctx.formatFileIndexSummary(stateReadyFileIndex.file_index_summary, customStringsMock),
  "Prêts 150/6",
  "formatFileIndexSummary must resolve labels strictly from provided i18n strings object",
);
assert.equal(
  ctx.formatFileIndexSummary(stateScanningFileIndex.file_index_summary, customStringsMock),
  "Scan 3/6",
);

// Ensure StateStore.qml deduplicates fileIndexSummary via Model.isSameFileIndexSummary
assert.equal(storeSrc.includes("property var fileIndexSummary: null"), true, "StateStore must expose fileIndexSummary");
assert.equal(storeSrc.includes("Model.isSameFileIndexSummary"), true, "StateStore must diff fileIndexSummary cleanly");

// Ensure modular Drawer files wire the compact File Index status strip cleanly with Quickshell safety invariants
assert.ok(privateRequest.includes('["orca-ctl", "--json"].concat(job.pending ? job.pending.args : [])'));
assert.ok(privateRequest.includes("write(job.pending.input)"));
assert.doesNotMatch(privateRequest, /console\.|clipboardText|execArgv/);
assert.ok(assistantDesk.includes('["ask", "--no-tts", "--stdin"], prompt.text'));
assert.ok(memoryDesk.includes('["memory", "ask", review.approval], question.text'));
assert.ok(memoryDesk.includes('["memory", "forget", selected.id, "--if-updated", selected.updated_ts_utc]'));
assert.ok(memoryDesk.includes("if (!confirming)"));
assert.ok(memoryDesk.includes("onEpochChanged"));
assert.ok(assistantDesk.includes("active: root.memoryOpen"));
assert.ok(panelSrc.includes("blocked: nowTab.typing"));
for (const [modName, modSrc] of drawerModules) {
  assert.equal(modSrc.includes("#34d399"), false, `${modName} must use theme color tokens instead of hardcoded #34d399`);
  assert.equal(/#[0-9A-Fa-f]{3,8}\b/.test(modSrc), false, `${modName} must contain zero hardcoded hex colors`);
  assert.equal(/\bqsTr\s*\(/.test(modSrc), false, `${modName} must use strings.t()/tn() instead of hardcoded qsTr()`);
}
assert.equal(panelSrc.includes("store ? store.fileIndexSummary : null"), true, "Panel.qml must read deduplicated store.fileIndexSummary");
assert.equal(systemTabSrc.includes("store ? store.fileIndexSummary : null"), true, "SystemTab.qml must read deduplicated store.fileIndexSummary");
assert.equal(systemTabSrc.includes("id: fileIndexStatusStrip"), true, "SystemTab.qml must render compact fileIndexStatusStrip");
assert.equal(systemTabSrc.includes("visible: root.hasFileIndexSummary"), true, "fileIndexStatusStrip must be shown ONLY when file_index_summary is present");
assert.equal(systemTabSrc.includes("id: fileIndexCardButton"), true, "SystemTab.qml must render compact Details button on fileIndexStatusStrip");
assert.equal(systemTabSrc.includes('root.strings.t("action.details")'), true, "SystemTab.qml must use i18n key action.details for File Index button");
assert.equal(systemTabSrc.includes('root.strings.t("tooltip.fileIndexCard")'), true, "SystemTab.qml must use i18n key tooltip.fileIndexCard");
assert.equal(systemTabSrc.includes("id: fileIndexCardRunner"), true, "SystemTab.qml must host fileIndexCardRunner via OrcaCtlRunner");
assert.equal(systemTabSrc.includes('["orca-ctl", "files", "stats", "--card"]'), true, "SystemTab.qml must invoke argv-only orca-ctl files stats --card");
assert.equal(systemTabSrc.includes("Model.formatFileIndexSummary("), true, "SystemTab.qml must format File Index strip via Model.formatFileIndexSummary with root.strings");
assert.equal(systemTabSrc.includes("root.formatFileIndexSummaryText()"), true, "SystemTab.qml must bind fileIndexSummaryText through i18n formatFileIndexSummaryText()");
const runtimeHelpersIdx = panelSrc.indexOf("id: runtimeHelpers");
const focusNowTimerIdx = panelSrc.indexOf("id: focusNowArrivalTimer");
const contentAnchorIdx = panelSrc.indexOf("content: Ui.PanelKeyCatcher");
assert.equal(
  runtimeHelpersIdx > 0 && focusNowTimerIdx > runtimeHelpersIdx && focusNowTimerIdx < contentAnchorIdx,
  true,
  "focusNowArrivalTimer must live inside runtimeHelpers (never a direct non-Item child of Ui.KeyboardPanel)",
);

// 12. Milestone 7C: 3-tab drawer helpers, i18n keys, pinned chrome above ScrollView, and signature-based auto-focus
assert.equal(ctx.normalizeDrawerTab("now"), "now");
assert.equal(ctx.normalizeDrawerTab("activity"), "activity");
assert.equal(ctx.normalizeDrawerTab("system"), "system");
assert.equal(ctx.normalizeDrawerTab("bogus"), "now", "unknown drawer tab must clamp to now");
assert.equal(ctx.normalizeDrawerTab(""), "now");
assert.equal(ctx.normalizeDrawerTab(null), "now");
assert.equal(ctx.normalizeDrawerTab(undefined), "now");
assert.equal(ctx.normalizeDrawerTab(42), "now");

// Surface signature list & arrival detection (including cap-6 replacement and dedup re-mint!)
const mkSurf = (id, nonceSeed) => ({ surface_id: id, nonce: String(nonceSeed).repeat(32).slice(0, 32) });
const surfA1 = mkSurf("card_a", "a");
const surfA2 = mkSurf("card_a", "b"); // same surface_id, re-minted nonce
const surfB1 = mkSurf("card_b", "1");
const surfC1 = mkSurf("card_c", "2");
const capSixPrev = [
  mkSurf("s1", "1"),
  mkSurf("s2", "2"),
  mkSurf("s3", "3"),
  mkSurf("s4", "4"),
  mkSurf("s5", "5"),
  mkSurf("s6", "6"),
];
const capSixEvictAndAdd = [
  mkSurf("s2", "2"),
  mkSurf("s3", "3"),
  mkSurf("s4", "4"),
  mkSurf("s5", "5"),
  mkSurf("s6", "6"),
  mkSurf("s7", "7"),
];
const capSixDedupRemint = [
  mkSurf("s1", "1"),
  mkSurf("s2", "2"),
  mkSurf("s3", "3"),
  mkSurf("s4", "4"),
  mkSurf("s5", "5"),
  mkSurf("s6", "f"), // s6 re-minted with new nonce at cap 6
];

const sigList = Array.from(ctx.surfaceSignatureList([surfB1, surfA1, surfB1]));
assert.deepEqual(
  sigList,
  [`card_a:${surfA1.nonce}`, `card_b:${surfB1.nonce}`],
  "surfaceSignatureList must deduplicate and sort surface_id:nonce signatures",
);
assert.equal(ctx.hasNewSurfaceArrival([], [surfA1]), true, "first card arrival must be detected");
assert.equal(ctx.hasNewSurfaceArrival([`card_a:${surfA1.nonce}`], [surfA1]), false, "identical signature must not count as new arrival");
assert.equal(
  ctx.hasNewSurfaceArrival([`card_a:${surfA1.nonce}`, `card_b:${surfB1.nonce}`], [surfB1, surfA1]),
  false,
  "reordering identical signatures must not count as new arrival",
);
assert.equal(
  ctx.hasNewSurfaceArrival([`card_a:${surfA1.nonce}`], [surfA2]),
  true,
  "deduped card replaced with new nonce (same count 1 -> 1) must detect new arrival",
);
const prevCapSixSigs = ctx.surfaceSignatureList(capSixPrev);
assert.equal(
  ctx.hasNewSurfaceArrival(prevCapSixSigs, capSixEvictAndAdd),
  true,
  "new card arriving at cap 6 (count stays 6 -> 6) must detect new arrival",
);
assert.equal(
  ctx.hasNewSurfaceArrival(prevCapSixSigs, capSixDedupRemint),
  true,
  "re-minted card nonce at cap 6 (count stays 6 -> 6) must detect new arrival",
);
assert.equal(
  ctx.hasNewSurfaceArrival({ 0: `card_a:${surfA1.nonce}`, length: 1 }, { 0: surfA2, length: 1 }),
  true,
  "hasNewSurfaceArrival must support Qt V4Sequence-like prev/next lists",
);
assert.equal(
  ctx.hasNewSurfaceArrival([`card_a:${surfA1.nonce}`, `card_b:${surfB1.nonce}`], [surfA1]),
  false,
  "dismissing a card must not count as new arrival",
);

assert.equal(ctx.shouldAutoFocusNowTab(false, [], [surfA1], false), false, "closed panel must never auto-focus");
assert.equal(ctx.shouldAutoFocusNowTab(true, [], [surfA1], false), true, "new drawer surface added while open must auto-focus Now");
assert.equal(ctx.shouldAutoFocusNowTab(true, [`card_a:${surfA1.nonce}`], [surfA1, surfB1], false), true, "additional drawer surface added while open must auto-focus Now");
assert.equal(ctx.shouldAutoFocusNowTab(true, prevCapSixSigs, capSixEvictAndAdd, false), true, "new card arriving at cap 6 must auto-focus Now even without awaitingCard");
assert.equal(ctx.shouldAutoFocusNowTab(true, prevCapSixSigs, capSixDedupRemint, false), true, "deduped card re-minted with new nonce at cap 6 must auto-focus Now");
assert.equal(ctx.shouldAutoFocusNowTab(true, [`card_a:${surfA1.nonce}`], [surfA2], false), true, "deduped card re-minted with new nonce (1 -> 1) must auto-focus Now");
assert.equal(ctx.shouldAutoFocusNowTab(true, [`card_a:${surfA1.nonce}`, `card_b:${surfB1.nonce}`], [surfA1, surfB1], false), false, "unchanged signatures without pending card request must not switch tab");
assert.equal(ctx.shouldAutoFocusNowTab(true, [`card_a:${surfA1.nonce}`, `card_b:${surfB1.nonce}`], [surfA1], false), false, "dismissing a card must not auto-switch tab");
assert.equal(ctx.shouldAutoFocusNowTab(true, [`card_a:${surfA1.nonce}`, `card_b:${surfB1.nonce}`], [surfA1], true), false, "unrelated dismissal while awaitingCard is true must not falsely yank tab");
assert.equal(ctx.shouldAutoFocusNowTab(true, [`card_a:${surfA1.nonce}`], [surfA1], true), true, "same-nonce TTL refresh while awaitingCard is true still focuses Now");
assert.equal(ctx.shouldAutoFocusNowTab(true, [`card_a:${surfA1.nonce}`, `card_b:${surfB1.nonce}`], [surfC1], true), true, "requested new card arriving as others expire (2 -> 1) must auto-focus Now");
assert.equal(ctx.shouldAutoFocusNowTab(true, [], [], true), false, "zero surfaces must not trigger auto-focus");

// Drawer close-after-action policy: close on open_* and reveal_*, keep open for preview_*, dismiss, reindex, etc.
assert.equal(ctx.shouldCloseDrawerAfterUiAction("open_terminal"), true);
assert.equal(ctx.shouldCloseDrawerAfterUiAction("open_workdir"), true);
assert.equal(ctx.shouldCloseDrawerAfterUiAction("open_0"), true);
assert.equal(ctx.shouldCloseDrawerAfterUiAction("open_file"), true);
assert.equal(ctx.shouldCloseDrawerAfterUiAction("reveal_0"), true);
assert.equal(ctx.shouldCloseDrawerAfterUiAction("reveal_folder"), true);
assert.equal(ctx.shouldCloseDrawerAfterUiAction("preview_0"), false, "preview_* must keep drawer open");
assert.equal(ctx.shouldCloseDrawerAfterUiAction("dismiss"), false, "dismiss must keep drawer open");
assert.equal(ctx.shouldCloseDrawerAfterUiAction("reindex"), false, "reindex must keep drawer open");
assert.equal(ctx.shouldCloseDrawerAfterUiAction("reindex_now"), false, "reindex_now must keep drawer open");
assert.equal(ctx.shouldCloseDrawerAfterUiAction("apply_changes"), false);
assert.equal(ctx.shouldCloseDrawerAfterUiAction(""), false);
assert.equal(ctx.shouldCloseDrawerAfterUiAction(null), false);

for (const key of [
  "tab.now",
  "tab.activity",
  "tab.system",
  "action.stopShort",
  "action.details",
  "section.voiceAndPresence",
  "section.fileIndex",
  "section.usageAndTelemetry",
  "browser.disconnected",
  "tooltip.fileIndexCard",
  "tooltip.cancel",
  "tooltip.activeJobsGlance",
  "now.activeJobsGlance",
  "whisper.conversationOn",
  "whisper.conversationOff",
  "whisper.pair",
  "whisper.triple",
  "empty.activity",
  "fileIndex.scanning",
  "fileIndex.scanningProgress",
  "fileIndex.ready",
  "fileIndex.idleCount",
  "fileIndex.idle",
]) {
  assert.ok(key in enCatalog, `i18n/en.json missing 3-tab drawer/file-index key: ${key}`);
}

const pinnedHeaderIdx = panelSrc.indexOf("id: pinnedHeader");
const tabBarIdx = panelSrc.indexOf("id: tabBarContainer");
const scrollAreaIdx = panelSrc.indexOf("id: scrollArea");
assert.equal(
  pinnedHeaderIdx > 0 && tabBarIdx > pinnedHeaderIdx && scrollAreaIdx > tabBarIdx,
  true,
  "Panel.qml must pin header + segmented 3-tab bar ABOVE ScrollView",
);
assert.equal(panelSrc.includes('property string activeTab: "now"'), true, "Panel.qml must define activeTab defaulting to now");
assert.equal(panelSrc.includes("property var _lastDrawerSurfaceSigs: []"), true, "Panel.qml must track _lastDrawerSurfaceSigs by surface_id:nonce");
assert.equal(panelSrc.includes("Model.surfaceSignatureList"), true, "Panel.qml must compute surface signatures via Model.surfaceSignatureList");
assert.equal(panelSrc.includes("Model.shouldAutoFocusNowTab"), true, "Panel.qml must auto-focus Now tab on drawer surface arrival");
assert.equal(panelSrc.includes("clearFocusNowPending"), true, "Panel.qml must clear _focusNowOnCardArrival cleanly on arrival/timeout/close/tab-switch");
assert.equal(nowTabSrc.includes("Model.shouldCloseDrawerAfterUiAction(aid)"), true, "NowTab.qml must close drawer on open_* and reveal_* ui-actions while keeping preview_*/dismiss/reindex open");
assert.equal(panelSrc.includes("readonly property int headerCursorRow: -1"), true, "Panel.qml must scope pinned header cursor cleanly to headerCursorRow across all tabs");
assert.equal(panelSrc.includes("if (cursorRow === headerCursorRow)"), true, "Panel.qml activateCursor must dispatch headerCursorRow before tab-specific rows");
assert.equal(panelSrc.includes('if (t === "1") root.selectTab("now")'), true, "Panel.qml must bind hotkey 1 to Now tab");
assert.equal(panelSrc.includes('else if (t === "2") root.selectTab("activity")'), true, "Panel.qml must bind hotkey 2 to Activity tab");
assert.equal(panelSrc.includes('else if (t === "3") root.selectTab("system")'), true, "Panel.qml must bind hotkey 3 to System tab");
assert.equal(panelSrc.includes('else if (t === "t" || t === "T" || t === "L") root.triggerListenToggle()'), true, "Panel.qml must bind unambiguous lowercase t/T alongside Shift+L for Listen");
assert.equal(panelSrc.includes('else if (t === "f" || t === "F") root.triggerFileIndexCard()'), true, "Panel.qml must bind hotkey f/F to triggerFileIndexCard()");
assert.equal(nowTabSrc.includes("id: activeJobsGlanceChip"), true, "NowTab.qml must include activeJobsGlanceChip linking to Activity");
assert.equal(nowTabSrc.includes("id: nowEmptyState"), true, "NowTab.qml must include serene nowEmptyState");
assert.equal(activityTabSrc.includes("id: activityEmptyState"), true, "ActivityTab.qml must include activityEmptyState");
assert.equal(activityTabSrc.includes("model: Model.asList(root.jobs)"), true, "ActivityTab.qml jobs Repeater must normalize model via Model.asList()");
assert.equal(activityTabSrc.includes("model: Model.asList(root.turns)"), true, "ActivityTab.qml turns Repeater must normalize model via Model.asList()");
assert.equal(nowTabSrc.includes("model: Model.asList(root.drawerSurfaces)"), true, "NowTab.qml drawerSurfaces Repeater must normalize model via Model.asList()");

// 13. M4 Drawer UI fixes: K22 (non-destructive Open Folder label/tooltip), K26 (untruncated Ask Again),
//     and K39 (keyboard Copy `y` & Ask Again `r` on selected Activity turn rows).
assert.equal(ctx.jobOpenActionLabelKey({ id: "job-000001", conversation_id: "conv-1234", status: "running" }), "job.action.open");
assert.equal(ctx.jobOpenActionLabelKey({ id: "job-000001", conversation_id: "", status: "running" }), "job.action.openFolder");
assert.equal(ctx.jobOpenActionLabelKey({ id: "job-000001", conversation_id: "", status: "failed" }), "job.action.openFolder");
assert.equal(ctx.jobOpenTooltipKey({ id: "job-000001", conversation_id: "conv-1234", status: "running" }), "tooltip.jobTakeOver");
assert.equal(ctx.jobOpenTooltipKey({ id: "job-000001", conversation_id: "conv-1234", status: "completed" }), "tooltip.jobOpen");
assert.equal(ctx.jobOpenTooltipKey({ id: "job-000001", conversation_id: "", status: "running" }), "tooltip.jobOpenFolderStarting");
assert.equal(ctx.jobOpenTooltipKey({ id: "job-000001", conversation_id: "", status: "queued" }), "tooltip.jobOpenFolderStarting");
assert.equal(ctx.jobOpenTooltipKey({ id: "job-000001", conversation_id: "", status: "failed" }), "tooltip.jobOpenFolder");

// K26: parseUiState preserves full_transcript up to 4096 chars; Ask Again replays untruncated prompt
//      and refuses to silently replay legacy/privacy-truncated 400-char ellipsized prompts.
const longPrompt900 = "Explain every step of the kernel scheduling pipeline ".repeat(18).trim();
assert.ok(longPrompt900.length > 600 && longPrompt900.length < 4096);
const overCapPrompt5000 = "z".repeat(5000);
const k26State = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  updated_at_ms: 1764354700000,
  recent_turns: [
    {
      id: "turn-long-001",
      ts_utc: "2026-12-01T10:00:00Z",
      trigger_mode: "cli",
      route: "gemini_flash",
      locality: "cloud",
      transcript: longPrompt900.slice(0, 399) + "…",
      full_transcript: longPrompt900 + "\n\x00\u202E",
      reply: "Here is the breakdown.",
      tool_names: [],
      ok: true,
    },
    {
      id: "turn-legacy-trunc",
      ts_utc: "2026-12-01T09:59:00Z",
      trigger_mode: "cli",
      route: "gemini_flash",
      locality: "cloud",
      transcript: "x".repeat(399) + "…",
      reply: "Truncated legacy turn.",
      tool_names: [],
      ok: true,
    },
    {
      id: "turn-redacted-001",
      ts_utc: "2026-12-01T09:58:00Z",
      trigger_mode: "ptt",
      route: "gemini_flash",
      locality: "cloud",
      transcript: "[redacted in privacy mode]",
      reply: "[redacted in privacy mode]",
      tool_names: ["read_clipboard"],
      ok: true,
    },
    {
      id: "turn-short-001",
      ts_utc: "2026-12-01T09:57:00Z",
      trigger_mode: "ptt",
      route: "t0_fixed",
      locality: "local",
      transcript: "What time is it?",
      reply: "It is 10:00.",
      tool_names: [],
      ok: true,
    },
    {
      id: "turn-overcap-001",
      ts_utc: "2026-12-01T09:56:00Z",
      trigger_mode: "cli",
      route: "gemini_flash",
      locality: "cloud",
      transcript: "z".repeat(399) + "…",
      full_transcript: overCapPrompt5000,
      reply: "",
      tool_names: [],
      ok: true,
    },
  ],
}));

assert.equal(k26State.recent_turns[0].full_transcript, longPrompt900, "full_transcript must survive parseTurn without 400-char truncation and strip control/bidi chars");
assert.equal(ctx.replayTranscriptForTurn(k26State.recent_turns[0]), longPrompt900);
assert.equal(ctx.canAskTurnAgain(k26State.recent_turns[0]), true);
assert.deepEqual(
  Array.from(ctx.buildAskAgainArgv(ctx.replayTranscriptForTurn(k26State.recent_turns[0]))),
  ["orca-ctl", "ask", "--", longPrompt900],
  "buildAskAgainArgv must not re-truncate >400 char full_transcript",
);

assert.equal(k26State.recent_turns[1].full_transcript, "");
assert.equal(ctx.replayTranscriptForTurn(k26State.recent_turns[1]), "", "must refuse to replay truncated transcript when full_transcript is absent");
assert.equal(ctx.canAskTurnAgain(k26State.recent_turns[1]), false);

assert.equal(ctx.replayTranscriptForTurn(k26State.recent_turns[2]), "", "must refuse to replay privacy-redacted transcript");
assert.equal(ctx.canAskTurnAgain(k26State.recent_turns[2]), false);
assert.equal(ctx.buildAskAgainArgv("[redacted in privacy mode]"), null);
assert.equal(ctx.buildAskAgainArgv("[private request]"), null);
assert.equal(ctx.canAskTurnAgain({transcript: "[private request]"}), false);
assert.equal(ctx.copyTextForTurn({transcript: "[private request]"}), "");

assert.equal(ctx.replayTranscriptForTurn(k26State.recent_turns[3]), "What time is it?");
assert.equal(ctx.canAskTurnAgain(k26State.recent_turns[3]), true);

assert.equal(k26State.recent_turns[4].full_transcript.length, 4096, "full_transcript must cap cleanly at 4096 chars");
assert.equal(ctx.copyTextForTurn(k26State.recent_turns[4]).length, 4096, "copyTextForTurn falls back to full_transcript when reply is empty");
assert.equal(ctx.copyTextForTurn(k26State.recent_turns[0]), "Here is the breakdown.", "copyTextForTurn prefers reply when present");

// Also verify camelCase fullTranscript fallback compatibility in replayTranscriptForTurn
assert.equal(
  ctx.replayTranscriptForTurn({ transcript: "abc…", fullTranscript: "abcdef full text" }),
  "abcdef full text",
);

// K39: Keyboard shortcuts `y` (Copy) and `r` (Ask Again) on selected Activity turn rows
assert.equal(ctx.selectedActivityTurnIndex("activity", true, 2, 2, 4), 0, "first turn row after 2 jobs resolves to turn index 0");
assert.equal(ctx.selectedActivityTurnIndex("activity", true, 5, 2, 4), 3, "last turn row resolves to turn index 3");
assert.equal(ctx.selectedActivityTurnIndex("activity", true, 1, 2, 4), -1, "job row must not resolve as a turn row");
assert.equal(ctx.selectedActivityTurnIndex("activity", true, -1, 2, 4), -1, "header row must not resolve as a turn row");
assert.equal(ctx.selectedActivityTurnIndex("activity", true, 6, 2, 4), -1, "out-of-bounds row must return -1");
assert.equal(ctx.selectedActivityTurnIndex("activity", false, 2, 2, 4), -1, "inactive cursor must return -1");
assert.equal(ctx.selectedActivityTurnIndex("now", true, 2, 2, 4), -1, "non-activity tab must return -1");
assert.equal(ctx.selectedActivityTurnIndex("system", true, 2, 2, 4), -1, "system tab must return -1");

assert.deepEqual(
  { ...ctx.activityTurnActionForKey("y", "activity", true, 3, 2, 4) },
  { action: "copy", index: 1 },
  "lowercase y on selected turn row triggers copy",
);
assert.deepEqual(
  { ...ctx.activityTurnActionForKey("Y", "activity", true, 3, 2, 4) },
  { action: "copy", index: 1 },
  "uppercase Y on selected turn row triggers copy",
);
assert.deepEqual(
  { ...ctx.activityTurnActionForKey("r", "activity", true, 3, 2, 4) },
  { action: "ask_again", index: 1 },
  "lowercase r on selected turn row triggers ask_again",
);
assert.deepEqual(
  { ...ctx.activityTurnActionForKey("R", "activity", true, 3, 2, 4) },
  { action: "ask_again", index: 1 },
  "uppercase R on selected turn row triggers ask_again",
);
assert.equal(ctx.activityTurnActionForKey("y", "activity", true, 0, 2, 4), null, "y on a job row must not trigger turn copy");
assert.equal(ctx.activityTurnActionForKey("r", "now", true, 0, 0, 4), null, "r on Now tab must not trigger turn ask_again");
assert.equal(ctx.activityTurnActionForKey("t", "activity", true, 3, 2, 4), null, "unrelated hotkey t must fall through");

for (const key of [
  "job.action.openFolder",
  "tooltip.jobTakeOver",
  "tooltip.jobOpenFolderStarting",
  "turn.hint.keys",
  "turn.hint.copyOnly",
  "turn.askUnavailable",
  "tooltip.askAgainUnavailable",
]) {
  assert.ok(key in enCatalog, `i18n/en.json missing M4 drawer key: ${key}`);
}

assert.equal(activityTabSrc.includes("Model.jobOpenActionLabelKey(jobCard.job)"), true, "ActivityTab.qml must distinguish Open vs Open Folder via Model.jobOpenActionLabelKey");
assert.equal(activityTabSrc.includes("tooltip.jobOpenFolderStarting"), true, "ActivityTab.qml must show non-destructive starting-job tooltip when conversation_id is absent");
assert.equal(activityTabSrc.includes("Model.replayTranscriptForTurn(turn)"), true, "ActivityTab.qml askTurnAgain must replay via Model.replayTranscriptForTurn");
assert.equal(activityTabSrc.includes("Model.canAskTurnAgain(turn)"), true, "ActivityTab.qml must guard Ask Again availability via Model.canAskTurnAgain");
assert.equal(panelSrc.includes("Model.activityTurnActionForKey("), true, "Panel.qml onTextKey must dispatch y/r turn actions on Activity tab");
assert.equal(panelSrc.includes("root.copySelectedTurn()"), true, "Panel.qml must wire y shortcut to copySelectedTurn()");
assert.equal(panelSrc.includes("root.askSelectedTurnAgain()"), true, "Panel.qml must wire r shortcut to askSelectedTurnAgain()");
assert.equal(activityTabSrc.includes("id: expandedTurnKeyHint"), true, "ActivityTab.qml must show subtle y/r keyboard hint in expanded turn actions");

// C1 control characters (\x80-\x9f, including 8-bit CSI \u009b) & copy_button shared-UI RichText neutralization
assert.equal(
  ctx.stripControlChars("Hello\u0080\u0085\u009b31m\u009f Café"),
  "Hello31m Café",
  "stripControlChars must strip C1 control chars including 8-bit CSI while preserving printable Latin chars",
);
assert.equal(
  ctx.sanitizeCodeText("line1\u009b31m\n\tline2\u0080\u009f—ok", 200, 10),
  "line131m\n  line2—ok",
  "sanitizeCodeText must strip C1 control chars while preserving newlines and tabs",
);
assert.equal(
  ctx.sanitizeCopyText("copy\u009b2J\n\t\u0080\u009fCafé", 200),
  "copy2J\n\tCafé",
  "sanitizeCopyText must strip C1 control chars while preserving newlines, tabs, and UTF-8",
);
const copyBtnRichLabel = `Copy <b>bold</b>\u009b31m`;
const sanitizedCopyBtnLabel = ctx.sanitizeForSharedUi(copyBtnRichLabel, ctx.MAX_A2UI_BUTTON_LABEL);
assert.equal(sanitizedCopyBtnLabel.includes("<"), false, "copy_button Ui.Button label must neutralize '<'");
assert.equal(sanitizedCopyBtnLabel.includes(">"), false, "copy_button Ui.Button label must neutralize '>'");
assert.equal(sanitizedCopyBtnLabel.includes("\u009b"), false, "copy_button Ui.Button label must strip C1 CSI");
assert.equal(sanitizedCopyBtnLabel, "Copy \u2039b\u203Abold\u2039/b\u203A31m");
assert.equal(
  rendererSrc.includes(
    "text: Model.sanitizeForSharedUi(copyWrap.copied ? root.copiedLabel : copyWrap.failed ? root.copyFailedLabel : copyWrap.btnLabel, Model.MAX_A2UI_BUTTON_LABEL)",
  ),
  true,
  "SurfaceRenderer.qml copy_button must pass Ui.Button.text through Model.sanitizeForSharedUi",
);

// 14. Ambient Glow modes ("pill" | "edge" | "off"), pillGlowActive, edgeGlowActive, and QML invariants
assert.equal(ctx.defaultState().glow_mode, "pill", "defaultState glow_mode must default to pill");
assert.equal(invalid.glow_mode, "pill", "malformed JSON fallback glow_mode must default to pill");

assert.equal(ctx.parseUiState(JSON.stringify({ version: 1, state: "idle" })).glow_mode, "pill", "missing glow_mode defaults to pill");
assert.equal(ctx.parseUiState(JSON.stringify({ version: 1, state: "idle", glow_mode: "pill" })).glow_mode, "pill");
assert.equal(ctx.parseUiState(JSON.stringify({ version: 1, state: "idle", glow_mode: "edge" })).glow_mode, "edge");
assert.equal(ctx.parseUiState(JSON.stringify({ version: 1, state: "idle", glow_mode: "off" })).glow_mode, "off");

for (const badGlow of ["", "PILL", "EDGE", "rainbow", "full", "toString", "__proto__", null, 123, true, {}, []]) {
  const parsedBadGlow = ctx.parseUiState(JSON.stringify({ version: 1, state: "listening", glow_mode: badGlow }));
  assert.equal(parsedBadGlow.glow_mode, "pill", `invalid glow_mode ${JSON.stringify(badGlow)} must normalize to pill`);
}

// pillGlowActive across every state and glow_mode
assert.equal(ctx.pillGlowActive(null), false);
assert.equal(ctx.pillGlowActive(undefined), false);

const allValidStates = [
  "idle",
  "listening",
  "transcribing",
  "thinking",
  "tool_running",
  "speaking",
  "done",
  "job_done",
  "cancelled",
  "error",
];

for (const st of allValidStates) {
  const pillSnap = ctx.parseUiState(JSON.stringify({ version: 1, state: st, glow_mode: "pill" }));
  const edgeSnap = ctx.parseUiState(JSON.stringify({ version: 1, state: st, glow_mode: "edge" }));
  const offSnap = ctx.parseUiState(JSON.stringify({ version: 1, state: st, glow_mode: "off" }));
  const expectedPillVis = st !== "idle";
  assert.equal(ctx.pillGlowActive(pillSnap), expectedPillVis, `pillGlowActive(pill, ${st}) must equal ${expectedPillVis}`);
  assert.equal(ctx.pillGlowActive(edgeSnap), expectedPillVis, `pillGlowActive(edge, ${st}) must equal ${expectedPillVis}`);
  assert.equal(ctx.pillGlowActive(offSnap), false, `pillGlowActive(off, ${st}) must always be false`);
}

assert.equal(
  ctx.pillGlowActive(ctx.parseUiState(JSON.stringify({ version: 1, state: "idle", awaiting_followup: true, glow_mode: "pill" }))),
  true,
  "pillGlowActive must be true on idle + awaiting_followup when glow_mode is pill",
);
assert.equal(
  ctx.pillGlowActive(ctx.parseUiState(JSON.stringify({ version: 1, state: "idle", awaiting_followup: true, glow_mode: "off" }))),
  false,
  "pillGlowActive must be false on idle + awaiting_followup when glow_mode is off",
);
assert.equal(
  ctx.pillGlowActive(ctx.parseUiState(JSON.stringify({ version: 1, state: "idle", browser_activity: "Clicking…", glow_mode: "pill" }))),
  true,
  "pillGlowActive must be true on idle + browser_activity when glow_mode is pill",
);
assert.equal(
  ctx.pillGlowActive(ctx.parseUiState(JSON.stringify({ version: 1, state: "idle", browser_activity: "Clicking…", glow_mode: "off" }))),
  false,
  "pillGlowActive must be false on idle + browser_activity when glow_mode is off",
);
assert.equal(ctx.pillGlowActive({ state: "listening" }), true, "pillGlowActive allows omitted glow_mode as non-off");

// edgeGlowActive across every state, awaiting_followup, glow_mode, and active_overlay interaction
assert.equal(ctx.edgeGlowActive(null), false);
assert.equal(ctx.edgeGlowActive(undefined), false);

for (const st of allValidStates) {
  const edgeSnap = ctx.parseUiState(JSON.stringify({ version: 1, state: st, glow_mode: "edge" }));
  const pillSnap = ctx.parseUiState(JSON.stringify({ version: 1, state: st, glow_mode: "pill" }));
  const offSnap = ctx.parseUiState(JSON.stringify({ version: 1, state: st, glow_mode: "off" }));
  const edgeWithOverlaySnap = ctx.parseUiState(JSON.stringify({
    version: 1,
    state: st,
    glow_mode: "edge",
    active_overlay: approvalOverlayPayload,
  }));

  const expectedEdge = st !== "idle";
  assert.equal(ctx.edgeGlowActive(edgeSnap), expectedEdge, `edgeGlowActive(edge, ${st}, no overlay) must be ${expectedEdge}`);
  assert.equal(ctx.edgeGlowActive(pillSnap), false, `edgeGlowActive(pill, ${st}) must always be false`);
  assert.equal(ctx.edgeGlowActive(offSnap), false, `edgeGlowActive(off, ${st}) must always be false`);
  assert.equal(ctx.edgeGlowActive(edgeWithOverlaySnap), false, `edgeGlowActive(edge, ${st}, active_overlay!=null) must always be false`);
}

assert.equal(
  ctx.edgeGlowActive(ctx.parseUiState(JSON.stringify({ version: 1, state: "idle", awaiting_followup: true, glow_mode: "edge" }))),
  true,
  "edgeGlowActive must be true on idle + awaiting_followup when glow_mode is edge and active_overlay is null",
);
assert.equal(
  ctx.edgeGlowActive(ctx.parseUiState(JSON.stringify({
    version: 1,
    state: "idle",
    awaiting_followup: true,
    glow_mode: "edge",
    active_overlay: approvalOverlayPayload,
  }))),
  false,
  "edgeGlowActive must be false on awaiting_followup when active_overlay is present",
);
assert.equal(
  ctx.edgeGlowActive(ctx.parseUiState(JSON.stringify({ version: 1, state: "idle", awaiting_followup: true, glow_mode: "pill" }))),
  false,
  "edgeGlowActive must be false on awaiting_followup when glow_mode is pill",
);
assert.equal(
  ctx.edgeGlowActive(ctx.parseUiState(JSON.stringify({ version: 1, state: "idle", browser_activity: "Scrolling…", glow_mode: "edge" }))),
  true,
  "Browser activity keeps the edge glow visible between utterances",
);
assert.equal(
  ctx.edgeGlowActive({ glow_mode: "edge", state: "bogus", active_overlay: null, awaiting_followup: false }),
  false,
  "edgeGlowActive must be false on unknown state",
);

// QML invariants for glow_mode, OverlayPill halo, AmbientGlow, StateStore, and Service
assert.equal(qmlFiles.includes("AmbientGlow.qml"), true, "AmbientGlow.qml must exist");

assert.equal(storeSrc.includes("readonly property string glowMode:"), true, "StateStore must expose glowMode");
assert.equal(storeSrc.includes("readonly property bool pillGlowActive: Model.pillGlowActive(snapshot)"), true, "StateStore must expose pillGlowActive");
assert.equal(storeSrc.includes("readonly property bool edgeGlowActive: Model.edgeGlowActive(snapshot)"), true, "StateStore must expose edgeGlowActive");

assert.equal(serviceSrc.includes("AmbientGlow {"), false, "Glow shares the card's monitor and buffer");
assert.equal(pillSrc.includes("AmbientGlow {"), true, "OverlayPill mounts AmbientGlow");

assert.equal(pillSrc.includes("import QtQuick.Effects"), true, "OverlayPill must import QtQuick.Effects");
assert.equal(pillSrc.includes("Qt5Compat.GraphicalEffects"), false, "OverlayPill must NOT use Qt5Compat.GraphicalEffects");
assert.equal(pillSrc.includes("MultiEffect"), true, "OverlayPill must use MultiEffect for pill halo");
assert.equal(pillSrc.includes("blurEnabled: true"), true, "OverlayPill pillHalo must set blurEnabled: true");
assert.equal(pillSrc.includes("blurMax: 32"), true, "OverlayPill pillHalo must set blurMax: 32");
assert.equal(pillSrc.includes("blur: 0.72"), true, "OverlayPill pillHalo must set blur: 0.72");
assert.equal(pillSrc.includes("shadowEnabled: false"), true, "OverlayPill pillHalo must set shadowEnabled: false");
assert.equal(pillSrc.includes("autoPaddingEnabled: true"), true, "OverlayPill pillHalo must set autoPaddingEnabled: true");
assert.equal(pillSrc.includes("store.glowMode !== \"off\""), true, "OverlayPill must gate pill glow on glowMode !== off");
assert.equal(pillSrc.includes("Style.reduceMotion"), true, "OverlayPill must honor Style.reduceMotion");
assert.equal(pillSrc.includes("Style.duration(90)"), true, "OverlayPill pillHalo must use Style.duration(90)");
assert.equal(/#[0-9A-Fa-f]{3,8}\b/.test(pillSrc), false, "OverlayPill.qml must contain zero hardcoded hex colors");

const glowSrc = fs.readFileSync(path.join(pluginDir, "AmbientGlow.qml"), "utf8");
assert.equal(glowSrc.includes("import QtQuick.Shapes"), true, "AmbientGlow must import QtQuick.Shapes");
assert.equal(glowSrc.includes("Qt5Compat.GraphicalEffects"), false, "AmbientGlow must NOT use Qt5Compat.GraphicalEffects");
assert.equal(/\b(OverlayWindow|PanelWindow|MouseArea|TapHandler)\s*\{/.test(glowSrc), false, "Glow cannot create its own window or intercept clicks");
assert.match(pillSrc, /shown: root.pillActive \|\| pillCard.opacity > 0.005 \|\| glow.opacity > 0.005/, "Window unmaps after both fades");
assert.match(pillSrc, /WlrLayershell.layer: WlrLayer.Overlay/);
assert.match(pillSrc, /anchors \{ left: true; right: true; bottom: true \}/, "Only allocate a bottom strip");
assert.match(pillSrc, /implicitHeight: Math.ceil\(root.bottomInset \+ Math.max\(Style.space\(192\), glow.height,\s+pillCard.height/);
assert.match(pillSrc, /canCancel: !display.preview/, "Preview is click-through");
assert.match(pillSrc, /if \(store.glowMode === "off"\) return "off"/);
assert.match(pillSrc, /if \(visible \|\| next.active_overlay \|\| next.active_glance \|\| next.glow_mode === "off"\) previewTimer.stop\(\)/, "Active work preempts preview");
assert.match(serviceSrc, /target: "orca.voice"/);
assert.match(serviceSrc, /function preview\(\): string \{ return pill.preview\(\) \}/);
assert.equal(pillSrc.includes("WlrKeyboardFocus.Exclusive"), false);
assert.match(glowSrc, /store.edgeGlowActive/);
assert.match(glowSrc, /store.glowMode === "pill" && \(store.pillGlowActive \|\| previewing\)/);
assert.doesNotMatch(glowSrc, /visible: !Style.reduceMotion/, "Reduce motion should keep a static glow");
assert.match(glowSrc, /RadialGradient/);
assert.match(glowSrc, /Commons.Color.accent/);
assert.match(glowSrc, /animated: glowActive && !Style.reduceMotion && !waiting/);
assert.match(glowSrc, /running: root.animated/);
assert.match(glowSrc, /audioLevel: isListeningGlow && !Style.reduceMotion/);
assert.equal(/\bTimer\s*\{/.test(glowSrc), false, "AmbientGlow must have zero Timers");
assert.equal(/\bCanvas\s*\{/.test(glowSrc), false, "AmbientGlow must have zero Canvas items");
assert.equal(/#[0-9A-Fa-f]{3,8}\b/.test(glowSrc), false, "AmbientGlow.qml must contain zero hardcoded hex colors");

// 15. Live Brain Switcher & Presence Glow Toggle (Model.js, StateStore.qml, Panel.qml, i18n/en.json)
const brainDefault = ctx.defaultState();
assert.equal(brainDefault.brain_provider, "", "defaultState brain_provider must default to empty string");
assert.equal(brainDefault.brain_model, "", "defaultState brain_model must default to empty string");
assert.equal(brainDefault.brain_label, "", "defaultState brain_label must default to empty string");
assert.equal(Array.isArray(brainDefault.brain_options), true, "defaultState brain_options must be an array");
assert.equal(brainDefault.brain_options.length, 0, "defaultState brain_options must default to empty");

// Backward compatibility when omitted or invalid types
assert.equal(invalid.brain_provider, "");
assert.equal(invalid.brain_model, "");
assert.equal(invalid.brain_label, "");
assert.equal(invalid.brain_options.length, 0);

const brainOmitted = ctx.parseUiState(JSON.stringify({ version: 1, state: "idle" }));
assert.equal(brainOmitted.brain_provider, "", "omitted brain_provider defaults to empty string");
assert.equal(brainOmitted.brain_model, "", "omitted brain_model defaults to empty string");
assert.equal(brainOmitted.brain_label, "", "omitted brain_label defaults to empty string");
assert.equal(brainOmitted.brain_options.length, 0, "omitted brain_options defaults to empty array");

const brainNullAndWrongTypes = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  brain_provider: null,
  brain_model: 42,
  brain_label: { nested: true },
  brain_options: "not-an-array",
}));
assert.equal(brainNullAndWrongTypes.brain_provider, "");
assert.equal(brainNullAndWrongTypes.brain_model, "");
assert.equal(brainNullAndWrongTypes.brain_label, "");
assert.equal(brainNullAndWrongTypes.brain_options.length, 0);

// Parsing valid options, XSS/markup/bidi sanitization, <= 8 cap, dedup, and unsafe provider/model rejection
const brainRichPayload = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  brain_provider: "  gemini\n\u202E  ",
  brain_model: "gemini-2.5-flash\x00",
  brain_label: `Gemini <b>2.5</b> Flash\u202E\u009b31m`,
  brain_options: [
    // Unsafe / malformed entries must be dropped safely
    null,
    "bad",
    { provider: "--evil-flag", model: "gemini-2.5-flash", label: "Evil Flag", short_label: "Evil", available: true },
    { provider: "gemini", model: "$(rm -rf /)", label: "Shell Inject", short_label: "Shell", available: true },
    { provider: "gemini", model: "../etc/passwd", label: "Traversal", short_label: "Trav", available: true },
    { provider: "<script>", model: "x", label: "XSS Provider", short_label: "XSS", available: true },
    { provider: "", model: "gemini-2.5-flash", label: "Empty Provider", short_label: "Empty", available: true },
    // Valid options (more than 8 valid entries + 1 duplicate to test dedup & cap <= 8)
    {
      provider: "gemini",
      model: "gemini-2.5-flash",
      label: `Gemini <img src="x">2.5 Flash\n\u202E`,
      short_label: `<b>Flash</b>\x00\u202E`,
      available: true,
    },
    {
      // Duplicate (provider, model) must be deduplicated
      provider: "gemini",
      model: "gemini-2.5-flash",
      label: "Duplicate Flash",
      short_label: "Dup",
      available: true,
    },
    {
      provider: "anthropic",
      model: "claude-sonnet-4-5",
      label: "Claude Sonnet 4.5",
      short_label: "Sonnet",
      available: false,
    },
    {
      provider: "openai",
      model: "gpt-4.1-mini",
      label: "GPT-4.1 Mini",
      short_label: "",
      available: "yes", // non-boolean must clamp to false
    },
    {
      provider: "ollama",
      model: "qwen3:8b",
      label: "",
      short_label: "",
      available: true,
    },
    {
      provider: "openrouter",
      model: "anthropic/claude-3.5-sonnet",
      label: "OR Sonnet",
      short_label: "OR Sonnet",
      available: 1, // non-boolean must clamp to false
    },
    { provider: "gemini", model: "gemini-2.5-pro", label: "Gemini 2.5 Pro", short_label: "Pro", available: true },
    { provider: "openai", model: "gpt-4o", label: "GPT-4o", short_label: "4o", available: true },
    { provider: "xai", model: "grok-3-mini", label: "Grok 3 Mini", short_label: "Grok", available: false },
    { provider: "deepseek", model: "deepseek-chat", label: "DeepSeek Chat", short_label: "DeepSeek", available: true },
    { provider: "mistral", model: "mistral-small", label: "Mistral Small", short_label: "Mistral", available: true },
  ],
}));

assert.equal(brainRichPayload.brain_provider, "gemini", "brain_provider must trim and strip control/bidi chars");
assert.equal(brainRichPayload.brain_model, "gemini-2.5-flash", "brain_model must strip NUL");
assert.equal(brainRichPayload.brain_label.includes("<"), false, "brain_label must neutralize '<'");
assert.equal(brainRichPayload.brain_label.includes(">"), false, "brain_label must neutralize '>'");
assert.equal(brainRichPayload.brain_label.includes("\u202E"), false, "brain_label must strip bidi chars");
assert.equal(brainRichPayload.brain_label.includes("\u009b"), false, "brain_label must strip C1 CSI chars");
assert.equal(brainRichPayload.brain_options.length, 8, "brain_options must strictly cap at 8 valid deduplicated entries");

assert.equal(brainRichPayload.brain_options[0].provider, "gemini");
assert.equal(brainRichPayload.brain_options[0].model, "gemini-2.5-flash");
assert.equal(brainRichPayload.brain_options[0].label.includes("<"), false, "option label must neutralize '<'");
assert.equal(brainRichPayload.brain_options[0].label.includes(">"), false, "option label must neutralize '>'");
assert.equal(brainRichPayload.brain_options[0].label.includes("\n"), false, "option label must strip newlines");
assert.equal(brainRichPayload.brain_options[0].label.includes("\u202E"), false, "option label must strip bidi");
assert.equal(brainRichPayload.brain_options[0].short_label, "\u2039b\u203AFlash\u2039/b\u203A", "option short_label must neutralize markup and strip NUL/bidi");
assert.equal(brainRichPayload.brain_options[0].available, true);

assert.equal(brainRichPayload.brain_options[1].provider, "anthropic");
assert.equal(brainRichPayload.brain_options[1].available, false);
assert.equal(brainRichPayload.brain_options[2].provider, "openai");
assert.equal(brainRichPayload.brain_options[2].short_label, "GPT-4.1 Mini", "empty short_label falls back to label");
assert.equal(brainRichPayload.brain_options[2].available, false, "non-boolean available string must normalize to false");
assert.equal(brainRichPayload.brain_options[3].provider, "ollama");
assert.equal(brainRichPayload.brain_options[3].model, "qwen3:8b", "colon in ollama model tag must be allowed");
assert.equal(brainRichPayload.brain_options[3].label, "qwen3:8b", "empty label falls back to model");
assert.equal(brainRichPayload.brain_options[3].short_label, "qwen3:8b", "empty short_label falls back to model");
assert.equal(brainRichPayload.brain_options[3].available, true);
assert.equal(brainRichPayload.brain_options[4].model, "anthropic/claude-3.5-sonnet", "slash in openrouter model must be allowed");
assert.equal(brainRichPayload.brain_options[4].available, false, "numeric available=1 must normalize to false");

// Brain model ID length (1..128) & character alignment with Rust validate_brain_model_id:
// (a) 100-char model ID preserved verbatim (never truncated to 80)
// (b) 129-char model ID rejected (never silently truncated)
// (c) '+'-containing model ID accepted cleanly
assert.equal(ctx.MAX_BRAIN_MODEL, 128, "MAX_BRAIN_MODEL must match Rust 128-byte limit");
const model100 = "accounts/acme/models/" + "a".repeat(79);
assert.equal(model100.length, 100);
const model128 = "m" + "b".repeat(127);
assert.equal(model128.length, 128);
const model129 = "m" + "c".repeat(128);
assert.equal(model129.length, 129);
const modelWithPlus = "openrouter/qwen2.5-coder+32b:instruct@2026";

assert.equal(ctx.isSafeBrainModel(model100), true, "100-char model ID must pass isSafeBrainModel");
assert.equal(ctx.isSafeBrainModel(model128), true, "128-char model ID must pass isSafeBrainModel");
assert.equal(ctx.isSafeBrainModel(model129), false, "129-char model ID must fail isSafeBrainModel");
assert.equal(ctx.isSafeBrainModel(modelWithPlus), true, "model ID containing '+' must pass isSafeBrainModel");
assert.equal(ctx.isSafeBrainModel("+leading-plus"), false, "model ID starting with '+' must be rejected");
assert.equal(ctx.isSafeBrainModel("vendor/model..bad"), false, "model ID containing '..' must be rejected");
assert.equal(ctx.isSafeBrainModel('vendor/model"quote'), false, "model ID containing quote must be rejected");
assert.equal(ctx.isSafeBrainModel("vendor/model\\slash"), false, "model ID containing backslash must be rejected");
assert.equal(ctx.isSafeBrainModel("vendor/model space"), false, "model ID containing whitespace must be rejected");

const opt100 = ctx.parseBrainOption({
  provider: "openai_compatible",
  model: `  ${model100}  `,
  label: "",
  short_label: "",
  available: true,
});
assert.notEqual(opt100, null, "100-char brain option must be accepted");
assert.equal(opt100.model, model100, "100-char brain option model must be preserved verbatim");
assert.equal(opt100.model.length, 100);
assert.equal(opt100.label.length, 64, "fallback label for 100-char model still caps at MAX_BRAIN_LABEL");
assert.equal(opt100.short_label.length, 32, "fallback short_label caps at MAX_BRAIN_SHORT_LABEL");

const opt128 = ctx.parseBrainOption({
  provider: "openai_compatible",
  model: model128,
  label: "Exact 128",
  short_label: "128",
  available: true,
});
assert.notEqual(opt128, null, "128-char brain option must be accepted");
assert.equal(opt128.model, model128, "128-char brain option model must be preserved verbatim");

assert.equal(
  ctx.parseBrainOption({
    provider: "openai_compatible",
    model: model129,
    label: "Too Long",
    short_label: "Long",
    available: true,
  }),
  null,
  "129-char brain option must be rejected rather than truncated",
);
assert.equal(
  ctx.parseBrainOption({
    provider: "openai_compatible",
    model: `${model128}\x00`,
    label: "Trailing NUL Over Cap",
    short_label: "NUL",
    available: true,
  }),
  null,
  "brain option with trailing NUL pushing length to 129 must be rejected",
);
assert.equal(
  ctx.parseBrainOption({
    provider: "openai_compatible",
    model: "gemini-2.5\x00flash",
    label: "Embedded NUL",
    short_label: "NUL",
    available: true,
  }),
  null,
  "brain option with embedded control char must be rejected rather than silently mutated",
);
assert.equal(
  ctx.parseBrainOption({
    provider: "p".repeat(33),
    model: "gpt-4o",
    label: "Overlong Provider",
    short_label: "Prov",
    available: true,
  }),
  null,
  "33-char provider in brain option must be rejected rather than truncated",
);

const optPlus = ctx.parseBrainOption({
  provider: "openai_compatible",
  model: modelWithPlus,
  label: "Qwen Coder+",
  short_label: "Qwen+",
  available: true,
});
assert.notEqual(optPlus, null, "brain option with '+' in model ID must be accepted");
assert.equal(optPlus.model, modelWithPlus, "brain option with '+' must preserve exact model ID");

const brainLongState = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  brain_provider: "openai_compatible",
  brain_model: model100,
  brain_label: "Custom 100",
  brain_options: [
    { provider: "openai_compatible", model: model100, label: "Custom 100", short_label: "C100", available: true },
    { provider: "openai_compatible", model: model129, label: "Overlong 129", short_label: "C129", available: true },
    { provider: "openai_compatible", model: modelWithPlus, label: "Qwen Coder+", short_label: "Qwen+", available: true },
  ],
}));
assert.equal(brainLongState.brain_model, model100, "parseUiState must preserve 100-char brain_model verbatim");
assert.equal(brainLongState.brain_options.length, 2, "parseUiState must accept 100-char & '+' options and drop 129-char option");
assert.equal(brainLongState.brain_options[0].model, model100);
assert.equal(brainLongState.brain_options[1].model, modelWithPlus);
assert.equal(
  ctx.isBrainOptionActive(brainLongState.brain_options[0], brainLongState.brain_provider, brainLongState.brain_model),
  true,
  "100-char brain option must match active brain_model",
);

const brainOverlongState = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  brain_provider: "openai_compatible",
  brain_model: model129,
  brain_label: "Overlong",
  brain_options: [
    { provider: "openai_compatible", model: model129, label: "Overlong", short_label: "Long", available: true },
  ],
}));
assert.equal(brainOverlongState.brain_model, "", "parseUiState must reject 129-char brain_model instead of truncating");
assert.equal(brainOverlongState.brain_options.length, 0, "parseUiState must drop 129-char brain_options entry");

const brainPlusState = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  brain_provider: "openai_compatible",
  brain_model: modelWithPlus,
  brain_label: "Qwen Coder+",
  brain_options: [
    { provider: "openai_compatible", model: modelWithPlus, label: "Qwen Coder+", short_label: "Qwen+", available: true },
  ],
}));
assert.equal(brainPlusState.brain_model, modelWithPlus, "parseUiState must accept '+'-containing brain_model verbatim");
assert.equal(brainPlusState.brain_options.length, 1);
assert.equal(brainPlusState.brain_options[0].model, modelWithPlus);

// cleanText bounds & markup checks
assert.equal(ctx.cleanText("<script>alert(1)</script>\n\x00\u202E", 100), "\u2039script\u203Aalert(1)\u2039/script\u203A");
assert.equal(ctx.cleanText("a".repeat(100), 32).length, 32, "cleanText must enforce maxLen");
assert.equal(ctx.cleanText(null, 32), "");
assert.equal(ctx.cleanText(123, 32), "");

// isSameBrainOptions equality (including Qt V4Sequence / QVariantList compatibility)
const bOpt1 = { provider: "gemini", model: "gemini-2.5-flash", label: "Gemini Flash", short_label: "Flash", available: true };
const bOpt2 = { provider: "anthropic", model: "claude-sonnet-4-5", label: "Claude Sonnet", short_label: "Sonnet", available: false };
assert.equal(ctx.isSameBrainOptions([], []), true, "empty brain_options lists are equal");
assert.equal(ctx.isSameBrainOptions([bOpt1, bOpt2], [{ ...bOpt1 }, { ...bOpt2 }]), true, "identical cloned brain_options are equal");
assert.equal(ctx.isSameBrainOptions({ 0: bOpt1, 1: bOpt2, length: 2 }, [{ ...bOpt1 }, { ...bOpt2 }]), true, "isSameBrainOptions must support Qt V4Sequence-like objects");
assert.equal(ctx.isSameBrainOptions([bOpt1, bOpt2], [bOpt1, { ...bOpt2, available: true }]), false, "availability flip must break equality");
assert.equal(ctx.isSameBrainOptions([bOpt1], [bOpt1, bOpt2]), false, "different length must break equality");
assert.equal(ctx.isSameBrainOptions([bOpt1], [{ ...bOpt1, short_label: "Fast" }]), false, "label change must break equality");

// brainDisplayLabel fallbacks & sanitization
assert.equal(ctx.brainDisplayLabel({ brain_label: "Gemini 2.5 Flash", brain_model: "gemini-2.5-flash" }), "Gemini 2.5 Flash");
assert.equal(ctx.brainDisplayLabel({ brain_label: "", brain_model: "gemini-2.5-flash" }), "gemini-2.5-flash");
assert.equal(ctx.brainDisplayLabel({ brain_label: "  \n ", brain_model: "gpt-4o" }), "gpt-4o");
assert.equal(ctx.brainDisplayLabel({ brain_label: "", brain_model: "" }), "Default");
assert.equal(ctx.brainDisplayLabel(null), "Default");
assert.equal(ctx.brainDisplayLabel(undefined), "Default");
assert.equal(ctx.brainDisplayLabel({ brain_label: "<b>Pro</b>\u202E" }), "\u2039b\u203APro\u2039/b\u203A");

// Brain active matching, cursor helpers, and glow cycling helpers
assert.equal(ctx.isBrainOptionActive(bOpt1, "gemini", "gemini-2.5-flash"), true);
assert.equal(ctx.isBrainOptionActive(bOpt1, "openai", "gemini-2.5-flash"), false);
assert.equal(ctx.isBrainOptionActive(bOpt1, "", "gemini-2.5-flash"), true, "model-only fallback matches when provider is omitted");
assert.equal(ctx.isBrainOptionActive(bOpt1, "", ""), false);
assert.equal(ctx.isBrainOptionActive(null, "gemini", "gemini-2.5-flash"), false);

const mixedBrainOpts = [
  { provider: "anthropic", model: "claude-sonnet-4-5", label: "Sonnet", short_label: "Sonnet", available: false },
  { provider: "gemini", model: "gemini-2.5-flash", label: "Flash", short_label: "Flash", available: true },
  { provider: "openai", model: "gpt-4o", label: "GPT-4o", short_label: "4o", available: false },
  { provider: "ollama", model: "qwen3:8b", label: "Qwen3", short_label: "Qwen3", available: true },
];
assert.equal(ctx.findInitialBrainCursorCol(mixedBrainOpts, "ollama", "qwen3:8b"), 3, "initial cursor lands on active available chip");
assert.equal(ctx.findInitialBrainCursorCol(mixedBrainOpts, "anthropic", "claude-sonnet-4-5"), 1, "initial cursor skips unavailable active chip to first available");
assert.equal(ctx.stepAvailableBrainOption(mixedBrainOpts, 1, 1), 3, "stepping right skips unavailable chip at index 2");
assert.equal(ctx.stepAvailableBrainOption(mixedBrainOpts, 3, -1), 1, "stepping left skips unavailable chip at index 2");
assert.equal(ctx.stepAvailableBrainOption(mixedBrainOpts, 1, -1), 1, "stepping left with no earlier available chip stays put");
assert.equal(ctx.stepAvailableBrainOption(mixedBrainOpts, 3, 1), 3, "stepping right with no later available chip stays put");

assert.equal(ctx.isSafeGlowMode("pill"), true);
assert.equal(ctx.isSafeGlowMode("edge"), true);
assert.equal(ctx.isSafeGlowMode("off"), true);
assert.equal(ctx.isSafeGlowMode("--evil"), false);
assert.equal(ctx.glowModeIndex("pill"), 0);
assert.equal(ctx.glowModeIndex("edge"), 1);
assert.equal(ctx.glowModeIndex("off"), 2);
assert.equal(ctx.glowModeAt(0), "pill");
assert.equal(ctx.glowModeAt(1), "edge");
assert.equal(ctx.glowModeAt(2), "off");
assert.equal(ctx.glowModeAt(3), "");
assert.equal(ctx.nextGlowMode("pill"), "edge");
assert.equal(ctx.nextGlowMode("edge"), "off");
assert.equal(ctx.nextGlowMode("off"), "pill");
assert.equal(ctx.glowModeLabelKey("pill"), "label.glowPill");
assert.equal(ctx.glowModeLabelKey("edge"), "label.glowEdge");
assert.equal(ctx.glowModeLabelKey("off"), "label.glowOff");

// i18n/en.json required Brain Switcher & Presence Glow keys
assert.equal(enCatalog["section.brain"], "Brain");
assert.equal(enCatalog["section.glow"], "Presence Glow");
assert.equal(enCatalog["label.brainNeedsKey"], "Add API key to ~/.config/orca/env");
assert.equal(enCatalog["label.glowPill"], "Pill");
assert.equal(enCatalog["label.glowEdge"], "Edge");
assert.equal(enCatalog["label.glowOff"], "Off");
assert.equal(enCatalog["action.brainHint"], "Switches live without restarting");

// StateStore.qml brain switcher properties & reference stability
assert.equal(storeSrc.includes("readonly property string brainProvider:"), true, "StateStore must expose brainProvider");
assert.equal(storeSrc.includes("readonly property string brainModel:"), true, "StateStore must expose brainModel");
assert.equal(storeSrc.includes("readonly property string brainLabel:"), true, "StateStore must expose brainLabel");
assert.equal(storeSrc.includes("property var brainOptions: []"), true, "StateStore must expose stable brainOptions");
assert.equal(storeSrc.includes("Model.isSameBrainOptions"), true, "StateStore must diff brainOptions via Model.isSameBrainOptions");

// Modular Drawer static assertions for Brain Switcher, Presence Glow toggle, keyboard nav, and security invariants
assert.equal(
  systemTabSrc.includes('Util.execArgv(["orca-ctl", "brain", "set", opt.provider, opt.model])'),
  true,
  "SystemTab.qml must invoke argv-only orca-ctl brain set",
);
assert.equal(
  systemTabSrc.includes('Util.execArgv(["orca-ctl", "glow", "set", mode])'),
  true,
  "SystemTab.qml must invoke argv-only orca-ctl glow set",
);
assert.equal(systemTabSrc.includes("Model.isSafeBrainProvider(opt.provider)"), true, "SystemTab.qml must validate brain provider before execArgv");
assert.equal(systemTabSrc.includes("Model.isSafeBrainModel(opt.model)"), true, "SystemTab.qml must validate brain model before execArgv");
assert.equal(systemTabSrc.includes("Model.isSafeGlowMode(mode)"), true, "SystemTab.qml must validate glow mode before execArgv");
for (const [modName, modSrc] of drawerModules) {
  assert.equal(modSrc.includes("sh -c"), false, `${modName} must NEVER invoke sh -c`);
  assert.equal(modSrc.includes("bash -c"), false, `${modName} must NEVER invoke bash -c`);
  assert.doesNotMatch(modSrc, /wl-copy|buildCopyArgv/);
  if (modName === "MemoryDesk.qml") assert.doesNotMatch(modSrc, /ClipboardWriter|clipboard[.]copy/);
  if (modName === "AssistantDesk.qml") {
    assert.equal((modSrc.match(/clipboard[.]copy/g) || []).length, 1);
    assert.match(modSrc, /onClicked: root[.]copyVisibleText\(\)/);
    assert.match(modSrc, /!editing && !reading/);
  }
  if (privateEditors.has(modName)) {
    assert.match(modSrc, /textFormat: TextEdit\.PlainText/);
    assert.doesNotMatch(modSrc, /Process\s*\{|execArgv|console\.|Qt\.openUrlExternally|[.]clipboardText/);
    assert.match(modSrc, /PrivateRequest/);
  } else {
    assert.equal(/\b(TextInput|TextField|TextEdit|TextArea)\b/.test(modSrc), false, `${modName} must contain ZERO free-text input controls`);
  }
  assert.equal(/\b(api_key|apiKey|API_KEY|GEMINI_API_KEY|OPENAI_API_KEY|ANTHROPIC_API_KEY)\b/.test(modSrc), false, `${modName} must contain ZERO API key fields`);
  assert.equal(/https?:\/\//.test(modSrc), false, `${modName} must contain ZERO hardcoded URLs`);
  assert.equal(modSrc.includes("Text.RichText"), false, `${modName} must NEVER use Text.RichText`);
  assert.equal(modSrc.includes("Text.StyledText"), false, `${modName} must NEVER use Text.StyledText`);
  assert.equal(modSrc.includes("Array.isArray("), false, `${modName} must use Model.asList() instead of Array.isArray()`);
}

assert.equal(systemTabSrc.includes("id: brainSwitcherCard"), true, "SystemTab.qml must render Brain Switcher card");
assert.equal(systemTabSrc.includes("id: brainChipsFlow"), true, "SystemTab.qml must render brain chips inside Flow");
assert.equal(systemTabSrc.includes("id: glowSelectorBar"), true, "SystemTab.qml must render compact Presence Glow bar");
assert.equal(systemTabSrc.includes("id: glowSegmentedContainer"), true, "SystemTab.qml must render 3-way segmented Glow selector");
assert.equal(systemTabSrc.includes("readonly property int systemBrainRow:"), true, "SystemTab.qml must expose systemBrainRow");
assert.equal(systemTabSrc.includes("readonly property int systemGlowRow:"), true, "SystemTab.qml must expose systemGlowRow");
assert.equal(systemTabSrc.includes("readonly property int systemFileIndexRow:"), true, "SystemTab.qml must expose systemFileIndexRow");
assert.equal(systemTabSrc.includes("readonly property int systemUsageRow:"), true, "SystemTab.qml must expose systemUsageRow");
assert.equal(systemTabSrc.includes("readonly property int systemMaxRow:"), true, "SystemTab.qml must expose systemMaxRow");
assert.equal(systemTabSrc.includes("opacity: isAvailable ? 1.0 : 0.45"), true, "Unavailable brain chips must dim to opacity 0.45");
assert.equal(systemTabSrc.includes("enabled: brainChip.isAvailable"), true, "Unavailable brain chips must be non-clickable");
assert.equal(panelSrc.includes('root.activeTab === "system" && (t === "g" || t === "G")'), true, "Panel.qml must bind g/G shortcut in System tab to cycle Glow mode");
assert.equal(systemTabSrc.includes("model: Model.asList(root.brainOptions)"), true, "SystemTab.qml brainOptions Repeater must use Model.asList()");
assert.equal(systemTabSrc.includes("model: Model.asList(Model.GLOW_MODES)"), true, "SystemTab.qml glowMode Repeater must use Model.asList()");
assert.equal(systemTabSrc.includes('root.strings.t("section.brain")'), true, "SystemTab.qml must use i18n section.brain");
assert.equal(systemTabSrc.includes('root.strings.t("section.glow")'), true, "SystemTab.qml must use i18n section.glow");
assert.equal(systemTabSrc.includes('root.strings.t("label.brainNeedsKey")'), true, "SystemTab.qml must use i18n label.brainNeedsKey");
assert.equal(systemTabSrc.includes('root.strings.t("action.brainHint")'), true, "SystemTab.qml must use i18n action.brainHint");

// Route compatibility: both canonical "brain" and legacy "gemini_flash" normalize identically to "brain".
const routeCompatModern = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "done",
  route: "brain",
  locality: "cloud",
  updated_at_ms: 1764354800000,
  recent_turns: [
    {
      id: "turn-route-brain",
      ts_utc: "2026-12-01T10:10:00Z",
      trigger_mode: "cli",
      route: "brain",
      locality: "cloud",
      transcript: "modern brain turn",
      reply: "modern reply",
      tool_names: [],
      ok: true,
    },
    {
      id: "turn-route-legacy",
      ts_utc: "2026-12-01T10:09:00Z",
      trigger_mode: "cli",
      route: "gemini_flash",
      locality: "cloud",
      transcript: "legacy gemini_flash turn",
      reply: "legacy reply",
      tool_names: [],
      ok: true,
    },
  ],
}));
const routeCompatLegacy = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "done",
  route: "gemini_flash",
  locality: "cloud",
  updated_at_ms: 1764354800000,
}));
assert.equal(routeCompatModern.route, "brain", "canonical 'brain' top-level route must be preserved");
assert.equal(routeCompatLegacy.route, "brain", "legacy 'gemini_flash' top-level route must normalize identically to 'brain'");
assert.equal(routeCompatModern.recent_turns[0].route, "brain", "canonical 'brain' turn route must be preserved");
assert.equal(routeCompatModern.recent_turns[1].route, "brain", "legacy 'gemini_flash' turn route must normalize identically to 'brain'");
assert.equal(ctx.normalizeRoute("brain"), "brain");
assert.equal(ctx.normalizeRoute("gemini_flash"), "brain");
assert.equal(ctx.normalizeRoute("t0_fixed"), "t0_fixed");
assert.equal(ctx.normalizeRoute("evil"), "");

// 16. Live-switchable 3-way Runtime Modes ("local" | "hybrid" | "cloud")
assert.deepEqual(Array.from(ctx.RUNTIME_MODES), ["local", "hybrid", "cloud"], "RUNTIME_MODES must list local, hybrid, cloud in order");

// normalizeRuntimeMode & safety/index/cycle/i18n helpers
assert.equal(ctx.normalizeRuntimeMode("local"), "local");
assert.equal(ctx.normalizeRuntimeMode("hybrid"), "hybrid");
assert.equal(ctx.normalizeRuntimeMode("cloud"), "cloud");
for (const badMode of ["", "LOCAL", "HYBRID", "CLOUD", "offline", "bogus", "toString", "__proto__", "constructor", null, undefined, 123, true, {}, []]) {
  assert.equal(
    ctx.normalizeRuntimeMode(badMode),
    "hybrid",
    `normalizeRuntimeMode(${JSON.stringify(badMode)}) must default to hybrid`,
  );
  assert.equal(
    ctx.isSafeRuntimeMode(badMode),
    false,
    `isSafeRuntimeMode(${JSON.stringify(badMode)}) must be false`,
  );
}
assert.equal(ctx.isSafeRuntimeMode("local"), true);
assert.equal(ctx.isSafeRuntimeMode("hybrid"), true);
assert.equal(ctx.isSafeRuntimeMode("cloud"), true);
assert.equal(ctx.isSafeRuntimeMode("--evil"), false);

assert.equal(ctx.runtimeModeIndex("local"), 0);
assert.equal(ctx.runtimeModeIndex("hybrid"), 1);
assert.equal(ctx.runtimeModeIndex("cloud"), 2);
assert.equal(ctx.runtimeModeIndex("unknown"), 1, "unknown runtimeModeIndex defaults to hybrid (1)");
assert.equal(ctx.runtimeModeAt(0), "local");
assert.equal(ctx.runtimeModeAt(1), "hybrid");
assert.equal(ctx.runtimeModeAt(2), "cloud");
assert.equal(ctx.runtimeModeAt(-1), "");
assert.equal(ctx.runtimeModeAt(3), "");
assert.equal(ctx.nextRuntimeMode("local"), "hybrid");
assert.equal(ctx.nextRuntimeMode("hybrid"), "cloud");
assert.equal(ctx.nextRuntimeMode("cloud"), "local");
assert.equal(ctx.nextRuntimeMode("hybrid", true, false), "local");
assert.equal(ctx.nextRuntimeMode("hybrid", false, false), "hybrid");
assert.equal(ctx.nextRuntimeMode("cloud", false, true), "hybrid");
assert.equal(ctx.runtimeModeLabelKey("local"), "mode.local");
assert.equal(ctx.runtimeModeLabelKey("hybrid"), "mode.hybrid");
assert.equal(ctx.runtimeModeLabelKey("cloud"), "mode.cloud");
assert.equal(ctx.runtimeModeSubtitleKey("local"), "mode.subtitle.local");
assert.equal(ctx.runtimeModeSubtitleKey("hybrid"), "mode.subtitle.hybrid");
assert.equal(ctx.runtimeModeSubtitleKey("cloud"), "mode.subtitle.cloud");

// defaultState() and invalid/omitted JSON runtime_mode defaults
const modeDefault = ctx.defaultState();
assert.equal(modeDefault.runtime_mode, "hybrid", "defaultState runtime_mode must default to hybrid");
assert.equal(modeDefault.runtime_mode_label, "", "defaultState runtime_mode_label must default to empty string");
assert.equal(modeDefault.local_available, false, "defaultState local_available must default to false");
assert.equal(modeDefault.cloud_live_available, false, "defaultState cloud_live_available must default to false");

assert.equal(invalid.runtime_mode, "hybrid", "malformed JSON fallback runtime_mode must default to hybrid");
assert.equal(invalid.runtime_mode_label, "", "malformed JSON fallback runtime_mode_label must default to empty string");
assert.equal(invalid.local_available, false, "malformed JSON fallback local_available must default to false");
assert.equal(invalid.cloud_live_available, false, "malformed JSON fallback cloud_live_available must default to false");

const modeOmitted = ctx.parseUiState(JSON.stringify({ version: 1, state: "idle" }));
assert.equal(modeOmitted.runtime_mode, "hybrid");
assert.equal(modeOmitted.runtime_mode_label, "");
assert.equal(modeOmitted.local_available, false);
assert.equal(modeOmitted.cloud_live_available, false);

// parseUiState with valid local / hybrid / cloud payloads
const modeLocalState = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  runtime_mode: "local",
  runtime_mode_label: "Local · Ollama",
  local_available: true,
  cloud_live_available: false,
}));
assert.equal(modeLocalState.runtime_mode, "local");
assert.equal(modeLocalState.runtime_mode_label, "Local · Ollama");
assert.equal(modeLocalState.local_available, true);
assert.equal(modeLocalState.cloud_live_available, false);

const modeHybridState = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  runtime_mode: "hybrid",
  runtime_mode_label: "Hybrid · Claude Sonnet 5.5",
  local_available: true,
  cloud_live_available: true,
}));
assert.equal(modeHybridState.runtime_mode, "hybrid");
assert.equal(modeHybridState.runtime_mode_label, "Hybrid · Claude Sonnet 5.5");
assert.equal(modeHybridState.local_available, true);
assert.equal(modeHybridState.cloud_live_available, true);

const modeCloudState = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  runtime_mode: "cloud",
  runtime_mode_label: "Cloud · Gemini 4 Live",
  local_available: false,
  cloud_live_available: true,
}));
assert.equal(modeCloudState.runtime_mode, "cloud");
assert.equal(modeCloudState.runtime_mode_label, "Cloud · Gemini 4 Live");
assert.equal(modeCloudState.local_available, false);
assert.equal(modeCloudState.cloud_live_available, true);

// Malicious / non-boolean / overlong runtime_mode fields clamp and sanitize safely
const modeAdversarial = ctx.parseUiState(JSON.stringify({
  version: 1,
  state: "idle",
  runtime_mode: "CLOUD",
  runtime_mode_label: `<b>Cloud</b>\n\x00\u202E\u009b31m ` + "X".repeat(200),
  local_available: "yes",
  cloud_live_available: 1,
}));
assert.equal(modeAdversarial.runtime_mode, "hybrid", "invalid runtime_mode must clamp to hybrid");
assert.equal(modeAdversarial.runtime_mode_label.includes("<"), false, "runtime_mode_label must neutralize '<'");
assert.equal(modeAdversarial.runtime_mode_label.includes(">"), false, "runtime_mode_label must neutralize '>'");
assert.equal(modeAdversarial.runtime_mode_label.includes("\n"), false, "runtime_mode_label must strip newlines");
assert.equal(modeAdversarial.runtime_mode_label.includes("\x00"), false, "runtime_mode_label must strip NUL");
assert.equal(modeAdversarial.runtime_mode_label.includes("\u202E"), false, "runtime_mode_label must strip bidi chars");
assert.equal(modeAdversarial.runtime_mode_label.includes("\u009b"), false, "runtime_mode_label must strip C1 CSI");
assert.equal(modeAdversarial.runtime_mode_label.length, ctx.MAX_RUNTIME_MODE_LABEL, "runtime_mode_label must cap cleanly");
assert.equal(modeAdversarial.local_available, false, "non-boolean local_available must clamp to false");
assert.equal(modeAdversarial.cloud_live_available, false, "non-boolean cloud_live_available must clamp to false");

// runtimeModeDisplayLabel fallbacks & sanitization
assert.equal(ctx.runtimeModeDisplayLabel(modeLocalState), "Local · Ollama");
assert.equal(ctx.runtimeModeDisplayLabel(modeHybridState), "Hybrid · Claude Sonnet 5.5");
assert.equal(ctx.runtimeModeDisplayLabel(modeCloudState), "Cloud · Gemini 4 Live");
assert.equal(ctx.runtimeModeDisplayLabel({ runtime_mode: "local", runtime_mode_label: "" }), "Local");
assert.equal(ctx.runtimeModeDisplayLabel({ runtime_mode: "hybrid", runtime_mode_label: "" }), "Hybrid");
assert.equal(ctx.runtimeModeDisplayLabel({ runtime_mode: "cloud", runtime_mode_label: "   \n " }), "Cloud");
assert.equal(ctx.runtimeModeDisplayLabel({ runtime_mode: "bogus", runtime_mode_label: "" }), "Hybrid");
assert.equal(ctx.runtimeModeDisplayLabel({ runtime_mode: "local" }), "Local");
assert.equal(ctx.runtimeModeDisplayLabel({ runtime_mode: "cloud", runtime_mode_label: "<b>Live</b>\u202E" }), "\u2039b\u203ALive\u2039/b\u203A");
assert.equal(ctx.runtimeModeDisplayLabel(null), "Hybrid");
assert.equal(ctx.runtimeModeDisplayLabel(undefined), "Hybrid");

// i18n/en.json required Runtime Mode keys
assert.equal(enCatalog["mode.sectionTitle"], "Mode");
assert.equal(enCatalog["mode.local"], "Local");
assert.equal(enCatalog["mode.hybrid"], "Hybrid");
assert.equal(enCatalog["mode.cloud"], "Cloud");
for (const key of [
  "mode.sectionTitle",
  "mode.local",
  "mode.hybrid",
  "mode.cloud",
  "mode.subtitle.local",
  "mode.subtitle.hybrid",
  "mode.subtitle.cloud",
  "mode.cloudUnavailableBadge",
  "mode.cloudNeedsKey",
  "mode.localUnavailableHint",
  "mode.switchFailed",
  "mode.switchTimedOut",
]) {
  assert.ok(key in enCatalog && typeof enCatalog[key] === "string" && enCatalog[key].length > 0, `i18n/en.json missing runtime mode key: ${key}`);
}

// StateStore.qml runtime mode properties
assert.equal(storeSrc.includes("readonly property string runtimeMode:"), true, "StateStore must expose runtimeMode");
assert.equal(storeSrc.includes("readonly property string runtimeModeLabel:"), true, "StateStore must expose runtimeModeLabel");
assert.equal(storeSrc.includes("readonly property bool localAvailable:"), true, "StateStore must expose localAvailable");
assert.equal(storeSrc.includes("readonly property bool cloudLiveAvailable:"), true, "StateStore must expose cloudLiveAvailable");

// SystemTab.qml & Panel.qml static wiring & safety assertions for 3-way Runtime Mode selector
assert.equal(
  systemTabSrc.includes('runtimeModeRunner.runArgv(["orca-ctl", "mode", "set", mode], mode)'),
  true,
  "SystemTab.qml must dispatch argv-only orca-ctl mode set via OrcaCtlRunner",
);
assert.equal(systemTabSrc.includes("id: runtimeModeRunner"), true, "SystemTab.qml must host runtimeModeRunner via OrcaCtlRunner");
assert.equal(systemTabSrc.includes("Model.isSafeRuntimeMode(mode)"), true, "SystemTab.qml must validate runtime mode via Model.isSafeRuntimeMode before dispatch");
assert.equal(/\bProcess\s*\{/.test(systemTabSrc), false, "SystemTab.qml must keep zero raw Process {} declarations");
assert.equal(systemTabSrc.includes("id: runtimeModeCard"), true, "SystemTab.qml must render runtimeModeCard");
assert.equal(systemTabSrc.includes("id: runtimeModeSegmentedContainer"), true, "SystemTab.qml must render 3-way segmented runtimeModeSegmentedContainer");
assert.equal(systemTabSrc.includes("model: Model.asList(Model.RUNTIME_MODES)"), true, "SystemTab.qml runtimeMode Repeater must use Model.asList(Model.RUNTIME_MODES)");
assert.equal(systemTabSrc.includes("id: cloudUnavailableBadge"), true, "SystemTab.qml must render subtle cloudUnavailableBadge when !cloudLiveAvailable");
assert.equal(systemTabSrc.includes("id: runtimeModeErrorBanner"), true, "SystemTab.qml must render inline error banner for mode switch failures");
assert.equal(systemTabSrc.includes("readonly property int systemModeRow: 0"), true, "SystemTab.qml must expose systemModeRow as row 0");
assert.equal(systemTabSrc.includes("readonly property int systemVoiceRow: 1"), true, "SystemTab.qml must expose systemVoiceRow as row 1");
assert.equal(systemTabSrc.includes("Model.runtimeModeDisplayLabel("), true, "SystemTab.qml must resolve mode display label via Model.runtimeModeDisplayLabel");
assert.equal(systemTabSrc.includes('root.strings.t("mode.sectionTitle")'), true, "SystemTab.qml must use i18n mode.sectionTitle");
assert.equal(systemTabSrc.includes('root.strings.t("mode.cloudUnavailableBadge")'), true, "SystemTab.qml must use i18n mode.cloudUnavailableBadge");
assert.equal(systemTabSrc.includes('root.strings.t("mode.cloudNeedsKey")'), true, "SystemTab.qml must use i18n mode.cloudNeedsKey");
assert.equal(systemTabSrc.includes('root.strings.t("mode.switchFailed")'), true, "SystemTab.qml must use i18n mode.switchFailed");
assert.equal(systemTabSrc.includes('root.strings.t("mode.switchTimedOut")'), true, "SystemTab.qml must use i18n mode.switchTimedOut");
assert.equal(panelSrc.includes("readonly property string runtimeMode:"), true, "Panel.qml must bind store.runtimeMode");
assert.equal(panelSrc.includes("id: headerModeBadge"), true, "Panel.qml must render subtle headerModeBadge");
assert.equal(panelSrc.includes('root.activeTab === "system" && (t === "m" || t === "M")'), true, "Panel.qml must bind m/M shortcut in System tab to cycle Runtime Mode");

console.log(`PASS: ${qmlFiles.length} QML files + Model.js A2UI v1.1/glance/usage/file-index/3-tab-drawer/job/browser/duplex/glow/brain/runtime-mode/safety/markup/stale-seq tests passed.`);
