#!/usr/bin/env node
// Cross-language golden JSON contract verifier (zero npm deps).
//
// Validates the exact same golden fixtures verified by Rust `tests/contract_golden.rs`
// against the REAL `shell-plugin/orca.presence/Model.js` and the REAL
// `extension/orca-browser-bridge/protocol.js` so Rust <-> QML <-> MV3 wire schemas
// can never silently drift.

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

import {
  CAPABILITIES,
  ERROR_CODES,
  EXPECTED_EXTENSION_ID,
  NATIVE_HOST_NAME,
  PROTOCOL_VERSION,
  isAllowedHttpUrl,
  makeErrResponse,
  makeHello,
  makeOkResponse,
  makePong,
} from "../extension/orca-browser-bridge/protocol.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");
const fixturesDir = path.join(repoRoot, "tests", "fixtures", "contracts");

function readFixtureText(name) {
  return fs.readFileSync(path.join(fixturesDir, name), "utf8");
}

function readFixtureJson(name) {
  return JSON.parse(readFixtureText(name));
}

// Load real `shell-plugin/orca.presence/Model.js` the exact same way `model_test.mjs` does.
const modelPath = path.join(repoRoot, "shell-plugin", "orca.presence", "Model.js");
const modelSrc = fs
  .readFileSync(modelPath, "utf8")
  .replace(/^\s*\.pragma\s+library\s*$/m, "");
const modelCtx = vm.createContext({});
vm.runInContext(modelSrc, modelCtx);

function collectComponentTypes(list, out) {
  for (const node of list) {
    out.add(node.type);
    if (Array.isArray(node.children)) {
      collectComponentTypes(node.children, out);
    }
  }
}

const ALL_13_A2UI_PRIMITIVES = [
  "badge",
  "button",
  "card",
  "code_block",
  "column",
  "copy_button",
  "divider",
  "key_value",
  "list_row",
  "metric_tile",
  "progress_bar",
  "row",
  "text",
];

// ---------------------------------------------------------------------------
// 1. Standalone A2UiSurface golden contract (all 13 A2UI v1.1 primitives)
// ---------------------------------------------------------------------------
const surfaceFixture = readFixtureJson("a2ui_surface_all_primitives.json");
const parsedSurface = modelCtx.parseA2UiSurface(surfaceFixture, "drawer");
assert.notEqual(parsedSurface, null, "Model.js parseA2UiSurface must accept golden A2UI surface");
assert.equal(parsedSurface.version, surfaceFixture.version);
assert.equal(parsedSurface.surface_id, surfaceFixture.surface_id);
assert.equal(parsedSurface.placement, surfaceFixture.placement);
assert.equal(parsedSurface.category, surfaceFixture.category);
assert.equal(parsedSurface.nonce, surfaceFixture.nonce);
assert.equal(parsedSurface.title, surfaceFixture.title);
assert.equal(parsedSurface.subtitle, surfaceFixture.subtitle);
assert.equal(parsedSurface.risk, surfaceFixture.risk);
assert.equal(parsedSurface.created_at_ms, surfaceFixture.created_at_ms);
assert.equal(parsedSurface.expires_at_ms, null);
assert.equal(modelCtx.surfaceHasAction(parsedSurface, "window_7"), true);
assert.equal(modelCtx.surfaceHasAction(parsedSurface, "dismiss"), true);
assert.equal(modelCtx.findHotkeyAction(parsedSurface, "1"), "window_7");
assert.equal(modelCtx.findHotkeyAction(parsedSurface, "escape"), "dismiss");

const seenPrimitives = new Set();
collectComponentTypes(parsedSurface.components, seenPrimitives);
assert.deepEqual(
  Array.from(seenPrimitives).sort(),
  ALL_13_A2UI_PRIMITIVES,
  "Model.js normalization must preserve all 13 A2UI primitives",
);

// ---------------------------------------------------------------------------
// 2. Full UiStateSnapshot golden contract through Model.js
// ---------------------------------------------------------------------------
const uiStateRaw = readFixtureText("ui_state_snapshot.json");
const uiStateFixture = JSON.parse(uiStateRaw);
const parsedState = modelCtx.parseUiState(uiStateRaw);

assert.equal(parsedState.version, uiStateFixture.version);
assert.equal(parsedState.state, uiStateFixture.state);
assert.equal(parsedState.trigger_mode, uiStateFixture.trigger_mode);
assert.equal(parsedState.transcript, uiStateFixture.transcript);
assert.equal(parsedState.reply, uiStateFixture.reply);
assert.equal(parsedState.route, uiStateFixture.route);
assert.equal(parsedState.locality, uiStateFixture.locality);
assert.equal(parsedState.model_id, uiStateFixture.model_id);
assert.equal(parsedState.tool_name, uiStateFixture.tool_name);
assert.equal(parsedState.error_message, "");
assert.equal(parsedState.ttfa_ms, uiStateFixture.ttfa_ms);
assert.equal(parsedState.total_ms, uiStateFixture.total_ms);
assert.equal(parsedState.tts_engine, uiStateFixture.tts_engine);
assert.equal(parsedState.wake_enabled, uiStateFixture.wake_enabled);
assert.equal(parsedState.wake_available, uiStateFixture.wake_available);
assert.equal(parsedState.wake_full_assistant, uiStateFixture.wake_full_assistant);
assert.equal(parsedState.stats_turns_total, uiStateFixture.stats_turns_total);
assert.equal(parsedState.stats_t0_hit_rate_pct, uiStateFixture.stats_t0_hit_rate_pct);
assert.equal(parsedState.stats_p50_ttfa_ms, uiStateFixture.stats_p50_ttfa_ms);
assert.equal(parsedState.updated_at_ms, uiStateFixture.updated_at_ms);
assert.equal(parsedState.seq, uiStateFixture.seq);

// recent_turns
assert.equal(parsedState.recent_turns.length, 2);
assert.equal(parsedState.recent_turns[0].id, "turn-0001-local");
assert.equal(parsedState.recent_turns[0].route, "t0_fixed");
assert.equal(parsedState.recent_turns[0].locality, "local");
assert.deepEqual(Array.from(parsedState.recent_turns[0].tool_names), ["audio_mute"]);
assert.equal(parsedState.recent_turns[1].id, "turn-0002-cloud");
assert.equal(parsedState.recent_turns[1].route, "brain");
assert.equal(parsedState.recent_turns[1].full_transcript, uiStateFixture.recent_turns[1].full_transcript);
assert.equal(parsedState.recent_turns[1].user_feedback, "thumbs_up");
assert.equal(modelCtx.canAskTurnAgain(parsedState.recent_turns[1]), true);

// active_jobs & recent_jobs & job_announcement
assert.equal(parsedState.active_jobs.length, 1);
assert.equal(parsedState.active_jobs[0].id, "job-active-001");
assert.equal(parsedState.active_jobs[0].status, "running");
assert.equal(parsedState.active_jobs[0].worktree_state, "none");
assert.equal(parsedState.recent_jobs.length, 1);
assert.equal(parsedState.recent_jobs[0].id, "job-done-001");
assert.equal(parsedState.recent_jobs[0].status, "completed");
assert.equal(parsedState.recent_jobs[0].worktree_state, "pending_review");
assert.equal(parsedState.recent_jobs[0].diff_stat, "3 files changed, 42 insertions(+)");
assert.notEqual(parsedState.job_announcement, null);
assert.equal(parsedState.job_announcement.job_id, "job-done-001");
assert.equal(parsedState.job_announcement.status, "completed");

// active_overlay, active_glance & drawer_surfaces (all 13 A2UI primitives)
assert.notEqual(parsedState.active_overlay, null);
assert.equal(parsedState.active_overlay.surface_id, "approval_aabbccddeeff");
assert.equal(modelCtx.findHotkeyAction(parsedState.active_overlay, "enter"), "approve_execute");
assert.equal(modelCtx.findHotkeyAction(parsedState.active_overlay, "escape"), "deny");
assert.equal(modelCtx.isSurfaceExpired(parsedState.active_overlay, 1764354650000), false);
assert.equal(modelCtx.isSurfaceExpired(parsedState.active_overlay, 1764354690000), true);

assert.notEqual(parsedState.active_glance, null);
assert.equal(parsedState.active_glance.surface_id, "glance_weather_01");
assert.equal(parsedState.active_glance.placement, "drawer");

assert.equal(parsedState.drawer_surfaces.length, 1);
const drawerSeen = new Set();
collectComponentTypes(parsedState.drawer_surfaces[0].components, drawerSeen);
assert.deepEqual(
  Array.from(drawerSeen).sort(),
  ALL_13_A2UI_PRIMITIVES,
  "drawer_surfaces[0] inside UiStateSnapshot must preserve all 13 A2UI primitives",
);

// usage_summary & file_index_summary
assert.deepEqual(
  { ...parsedState.usage_summary },
  { cost_note: null, ...uiStateFixture.usage_summary },
);
for (const cost_note of ["partial", "live_audio_rate"]) {
  const summary = { ...uiStateFixture.usage_summary, cost_note };
  const updated = modelCtx.parseUsageSummary(summary);
  assert.deepEqual({ ...updated }, summary);
  assert.equal(modelCtx.isSameUsageSummary(updated, parsedState.usage_summary), false);
}
assert.deepEqual(
  { ...parsedState.file_index_summary },
  uiStateFixture.file_index_summary,
);

// discourse, browser, duplex, glow_mode & brain_options
assert.equal(parsedState.active_thread_turns, 3);
assert.equal(parsedState.discourse_mode, "continue_thread");
assert.equal(parsedState.browser_connected, true);
assert.equal(parsedState.browser_activity, "Clicking 'Merge'...");
assert.equal(parsedState.conversation_mode, true);
assert.equal(parsedState.duplex_barge_in_armed, true);
assert.equal(parsedState.awaiting_followup, false);
assert.equal(parsedState.glow_mode, "edge");
assert.equal(parsedState.brain_provider, "gemini");
assert.equal(parsedState.brain_model, "gemini-3.5-flash-lite");
assert.equal(parsedState.brain_label, "Gemini 3.5 Flash Lite");
assert.equal(parsedState.brain_options.length, 2);
assert.equal(parsedState.brain_options[0].provider, "gemini");
assert.equal(parsedState.brain_options[1].provider, "anthropic");
assert.equal(parsedState.runtime_mode, "hybrid");
assert.equal(parsedState.runtime_mode_label, "Hybrid · Claude Haiku 5.5");
assert.equal(parsedState.local_available, true);
assert.equal(parsedState.cloud_live_available, true);

// shouldApplySnapshot monotonicity & daemon-restart handling
assert.equal(
  modelCtx.shouldApplySnapshot(parsedState, { ...parsedState, seq: parsedState.seq + 1 }, true),
  true,
  "higher seq must apply",
);
assert.equal(
  modelCtx.shouldApplySnapshot(
    parsedState,
    { ...parsedState, seq: parsedState.seq - 1, updated_at_ms: parsedState.updated_at_ms },
    true,
  ),
  false,
  "stale lower seq without newer timestamp must be rejected",
);
assert.equal(
  modelCtx.shouldApplySnapshot(
    parsedState,
    { ...parsedState, seq: 1, updated_at_ms: parsedState.updated_at_ms + 5000 },
    true,
  ),
  true,
  "daemon restart with lower seq and strictly newer timestamp must apply",
);

// ---------------------------------------------------------------------------
// 3. BrowserBridge wire protocol constants & envelopes via MV3 protocol.js
// ---------------------------------------------------------------------------
const bridgeFixture = readFixtureJson("browser_bridge_envelopes.json");
assert.equal(PROTOCOL_VERSION, bridgeFixture.protocol_version);
assert.equal(NATIVE_HOST_NAME, bridgeFixture.native_host_name);
assert.equal(EXPECTED_EXTENSION_ID, bridgeFixture.expected_extension_id);
assert.deepEqual(Array.from(CAPABILITIES), bridgeFixture.capabilities);
assert.deepEqual(Object.values(ERROR_CODES).sort(), bridgeFixture.error_codes);

assert.deepEqual(
  makeHello(EXPECTED_EXTENSION_ID, "0.5.0", "Brave/158", CAPABILITIES),
  bridgeFixture.envelopes.hello,
  "makeHello must match golden hello envelope",
);
assert.deepEqual(
  makePong("req-golden-1", 1764354600123),
  bridgeFixture.envelopes.pong,
  "makePong must match golden pong envelope",
);
assert.deepEqual(
  makeOkResponse("req-golden-2", { closed: true, tab_id: 7 }),
  bridgeFixture.envelopes.ok,
  "makeOkResponse must match golden ok envelope",
);
assert.deepEqual(
  makeErrResponse("req-golden-3", ERROR_CODES.stale_snapshot, "snapshot epoch expired", true),
  bridgeFixture.envelopes.err,
  "makeErrResponse must match golden err envelope",
);

// ---------------------------------------------------------------------------
// 4. Shared adversarial URL corpus parity against MV3 protocol.js
// ---------------------------------------------------------------------------
const urlCorpus = readFixtureJson("adversarial_urls.json");
assert.ok(Array.isArray(urlCorpus) && urlCorpus.length >= 30, "expected >= 30 URL cases");

for (const entry of urlCorpus) {
  const actual = isAllowedHttpUrl(entry.url);
  assert.equal(
    actual,
    entry.allowed,
    `isAllowedHttpUrl mismatch for category '${entry.category}' (${JSON.stringify(entry.url)}): expected ${entry.allowed}, got ${actual}`,
  );
}

console.log(
  `Cross-language golden contracts PASSED: UiStateSnapshot (all 13 A2UI primitives), ` +
    `BrowserBridge (v${PROTOCOL_VERSION}, ${CAPABILITIES.length} capabilities, ${Object.keys(ERROR_CODES).length} error codes, 4 envelopes), ` +
    `and ${urlCorpus.length} adversarial URL parity cases.`,
);
