import test from "node:test";
import assert from "node:assert/strict";
import { createRpcDispatcher } from "../background.js";

function fixture(changes = {}, onCheck = () => {}, ready = true) {
  const tab = { id: 91, windowId: 2, active: true, url: "https://www.youtube.com/watch?v=fixture", ...changes };
  const win = { focused: true, type: "normal", id: tab.windowId, tabs: [tab] };
  const removed = [];
  const api = {
    windows: { getLastFocused: async () => structuredClone(win) },
    tabs: {
      get: async () => structuredClone(tab),
      query: async () => structuredClone(win.tabs),
      remove: async id => {
        removed.push(id);
        win.tabs = win.tabs.filter(t => t.id !== id);
      },
    },
    scripting: {
      executeScript: async ({ args, target }) => {
        assert.equal(target.tabId, tab.id);
        assert.deepEqual(args, ["media_control", {
          action: "fullscreen", check_only: true, closing_video: true, expected_url: tab.url,
        }]);
        const origin = new URL(tab.url).origin;
        onCheck(tab, win);
        return [{result: {ok: true, result: {origin, ready}}}];
      },
    },
  };
  const { handleRequest } = createRpcDispatcher(api);
  return {
    removed, api,
    close: (params = {}) => handleRequest({v: 1, type: "tab_control", id: "close", action: "close_video", ...params}),
  };
}

test("a video close checks the focused player and verifies its tab is gone", async () => {
  const f = fixture();
  const reply = await f.close();
  assert.equal(reply.ok, true, JSON.stringify(reply));
  assert.equal(reply.result.action, "close_video");
  assert.equal(reply.result.tab_id, 91);
  assert.equal(reply.result.closed_origin, "https://www.youtube.com");
  assert.deepEqual(f.removed, [91]);
  const pending = fixture();
  pending.api.tabs.remove = async () => {};
  assert.equal((await pending.close()).ok, false);
});

test("video close ignores background, pinned, navigating and preview tabs", async () => {
  for (const f of [
    fixture({active:false}), fixture({pinned:true}), fixture({pendingUrl:"https://example.com/"}),
    fixture({url:"https://www.youtube.com/"}), fixture({url:"https://youtube.com/results?search_query=example"}),
    fixture({}, undefined, false),
    fixture({}, tab => { tab.pinned = true; }), fixture({}, tab => { tab.active = false; }),
    fixture({}, tab => { tab.url += "-next"; }), fixture({}, (_, win) => { win.focused = false; }),
    fixture({}, (_, win) => { win.id += 1; }), fixture({}, tab => { tab.pendingUrl = "https://example.org/"; }),
  ]) {
    assert.equal((await f.close()).ok, false);
    assert.deepEqual(f.removed, []);
  }
});

test("no retargeting or overriding pinned protection on a video close", async () => {
  for (const extra of [{tab_id: 91}, {force_pinned:true}, { action: "close_youtube_video" }]) {
    const f = fixture({url: "https://example.org/video.mp4"});
    assert.equal((await f.close(extra)).ok, false);
    assert.deepEqual(f.removed, []);
  }
});
