// Optional, offline Chromium smoke test. Use a throwaway profile, a local HTML
// file and the same self-contained function injected by the MV3 service worker.
// Only the document URL is simulated. Layout, editing, and events are Chromium's.
import { executeOrcaPageCommand } from "../extension/orca-browser-bridge/content_snapshot.js";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { spawnSync } from "node:child_process";

async function exercise(run) {
  const assert = (value, why) => {
    if (!value) throw Error(why);
  };
  const fixture = (url) => new Proxy(document, {
    get(doc, key) {
      if (key === "location") return new URL(url);
      const value = Reflect.get(doc, key, doc);
      return typeof value === "function" ? value.bind(doc) : value;
    },
  });
  // A high z-index within the player column cannot cover a sibling stacking
  // context. Checking only getBoundingClientRect would miss both overlays.
  document.body.innerHTML = `
    <div id="primary" style="position:relative;z-index:0">
      <div id="movie_player" style="position:relative;width:320px;height:180px">
        <div class="html5-video-container" style="width:320px;height:180px">
          <video class="html5-main-video" style="width:320px;height:180px"></video>
        </div>
        <button class="ytp-fullscreen-button" style="position:absolute;bottom:10px;right:10px;z-index:2">F</button>
      </div>
    </div>
    <div id="related" style="position:fixed;inset:0 0 0 65%;z-index:1;background:#fff">
      Suggested videos <video id="preview"></video>
    </div>
    <div id="masthead" style="position:fixed;inset:0 0 auto 0;height:75px;z-index:999;background:#ddd">Search</div>`;
  const youtube = fixture("https://www.youtube.com/watch?v=offline");
  const player = document.getElementById("movie_player");
  const video = player.querySelector("video");
  const fullscreenButton = player.querySelector("button");
  const primary = player.parentElement;
  const media = (action) => run("media_control", {action}, youtube);
  const verifyCloseTarget = () => run("media_control", {
    action: "fullscreen", check_only: true, closing_video: true, expected_url: youtube.location.href,
  }, youtube);
  const before = video.getBoundingClientRect().width;
  const sidebar = () => document.elementFromPoint(innerWidth * 0.8, innerHeight * 0.5);
  const masthead = () => document.elementFromPoint(innerWidth * 0.5, 12);
  assert(masthead().id === "masthead" && sidebar().id === "related", "broken overlay fixture");
  assert(!(await verifyCloseTarget()).ok, "an empty video could close a tab");
  // This stream is a generated color frame. No camera, microphone or network.
  const canvas = document.createElement("canvas");
  canvas.width = 320;
  canvas.height = 180;
  const context = canvas.getContext("2d");
  video.muted = true;
  video.srcObject = canvas.captureStream(1);
  context.fillRect(0, 0, 320, 180);
  await video.play();
  assert((await verifyCloseTarget()).ok, "visible watch page was not recognized");
  const header = document.getElementById("masthead");
  header.style.height = "200px";
  assert(!(await verifyCloseTarget()).ok, "an occluded video could close a tab");
  header.style.height = "75px";
  for (const exit of ["exit_fullscreen", "Escape", "yt-navigate-start", "f", "button", "remove"]) {
    const entered = await media("fullscreen");
    assert(entered.ok && entered.result.expanded, "no-gesture expansion " + JSON.stringify(entered));
    assert(player.contains(sidebar()), "related thumbnails still cover the video");
    assert(player.contains(masthead()), "page header still covers the video");
    assert(player.parentElement === primary && video.isConnected, "player was reparented");
    assert(!video.paused && (await verifyCloseTarget()).ok, "expanded player lost playback or could not close");
    assert((await media("fullscreen")).result.expanded, "repeated command collapsed the player");
    for (const el of [video, player]) {
      const r = el.getBoundingClientRect();
      assert(r.width === innerWidth && r.height === innerHeight, "incorrect player size");
    }
    const controls = fullscreenButton.getBoundingClientRect();
    assert(document.elementFromPoint(controls.x + 2, controls.y + 2) === fullscreenButton, "player controls covered");
    if (exit === "exit_fullscreen") assert((await media(exit)).ok, "voice exit failed");
    else if (exit === "button") fullscreenButton.click();
    else if (exit === "remove") {
      player.remove();
      await Promise.resolve();
      primary.append(player);
    } else if (exit === "yt-navigate-start") document.dispatchEvent(new Event(exit));
    else document.dispatchEvent(new KeyboardEvent("keydown", {key: exit}));
    assert(!player.hasAttribute("popover") && !window.__orcaFast.videoExpansion, "stale expansion on " + exit);
    assert(video.getBoundingClientRect().width === before, "restore failed on " + exit);
    assert(masthead().id === "masthead" && sidebar().id === "related", "overlays did not return");
    // Also exercise containment, clipping and transforms on an ancestor.
    primary.style.cssText += ";contain:paint;overflow:hidden;transform:translateX(8px)";
  }
  for (const track of video.srcObject.getTracks()) track.stop();

  document.body.innerHTML = `<div data-testid="SideNav_AccountSwitcher_Button">@river_demo</div>
    <div role="dialog">
      <div style="white-space:pre-wrap;min-height:80px" data-testid="tweetTextarea_0" contenteditable="true" role="textbox" aria-label="alias"></div>
      <span data-testid="tweetAudience">Everyone</span>
      <button data-testid="tweetButton">Post</button>
    </div>`;
  const x = fixture("https://x.com/compose/post");
  let clicks = 0;
  document.querySelector("button").onclick = () => clicks++;
  const capture = () => run("snapshot", {}, x);
  const initial = await capture();
  const field = initial.actions.find(a => a.kind === "type_text");
  assert(field?.label === "Post text", "missing verified editor " + JSON.stringify(initial.actions));
  const text = "Hello & नमस्ते ✨\nBeta launch!";
  const request = (snap, a) => ({
    snapshot_epoch: snap.snapshot_epoch, origin: snap.origin, kind: a.kind,
    node_id: a.node_id, page_key: snap.page_key,
    node_guard: snap.guards[a.node_id], marker: snap.marker,
  });
  const written = await run("act", {...request(initial, field), text}, x);
  assert(written.ok, "draft failure " + JSON.stringify(written));
  const typed = await capture();
  const button = typed.actions.find(a => a.role === "button");
  const submit = request(typed, button);
  const evidence = submit.node_guard[14];
  assert(evidence[1] === "submit" && evidence[2] === "@river_demo" && evidence[3] === "Everyone"
    && evidence[4] === text, "draft readback mismatch " + JSON.stringify(evidence));
  document.querySelector('[role="textbox"]').innerText = "manual edit";
  const stale = await run("check_fresh",submit,x);
  assert(stale.fresh === false && !clicks, "changed draft remained actionable");
}

const root = mkdtempSync(join(tmpdir(),"orca-dom-"));
try {
  const path = join(root,"fixture.html");
  writeFileSync(path, `<!doctype html><meta charset="utf-8"><body><script>
  (${exercise})(${executeOrcaPageCommand})
    .then(() => document.body.innerText = "ORCA_FIXTURES_OK")
    .catch(e => document.body.innerText = "FAIL " + e);
  </script>`);
  const browser = spawnSync(process.env.CHROMIUM || "chromium", [
    "--headless", "--disable-background-networking", "--disable-sync", "--disable-extensions",
    "--no-first-run", "--no-default-browser-check", "--disable-gpu", "--mute-audio",
    "--host-resolver-rules=MAP * ~NOTFOUND", "--no-proxy-server", "--window-size=1100,720",
    "--user-data-dir=" + join(root,"profile"), "--virtual-time-budget=6500",
    "--dump-dom", pathToFileURL(path).href,
  ], {encoding:"utf8", timeout:30000});
  if (browser.error) throw browser.error;
  if (browser.status || !browser.stdout.includes("<body>ORCA_FIXTURES_OK</body>")) {
    throw Error(browser.stdout.slice(-500) || browser.stderr.slice(-500));
  }
  console.log("PASS — Chromium playback, occlusion, close checks, controls, exit, navigation, X draft readback and change detection");
} finally {
  rmSync(root, {recursive:true, force:true, maxRetries:3});
}
