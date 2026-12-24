"""Exercise the release daemon, native host and unpacked extension on a private page.

Requires Linux, Bubblewrap and an unpacked Chrome for Testing directory containing
the chrome binary. No real profile, provider or external network is used. Set
ORCA_REPLAY_BIN to use a build other than target/release. The optional takeover
suite also requires Node 22 with the built-in WebSocket client.
"""

import argparse
import json
import os
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from assistant_checks import daemon, models, wait_for
from replay import stub

PAGE = b"""<!doctype html><title>Project desk</title>
<h1>Project desk</h1>
<button id="open" onclick="document.title='Opened Copper';
 document.querySelector('h1').innerText='Opened Copper';fetch('/clicked')">View Copper</button>
<button id="other" onclick="fetch('/indigo')">View Indigo</button>
<input type="text" placeholder="Draft title">
<input value="SyntheticPasswordZYQ" type="password" autocomplete="current-password">
<script>
setInterval(async () => {
  if ((await fetch('/change')).status !== 201 || window.replaced) return;
  window.replaced = true;
  const old = document.querySelector('#open');
  const replacement = old.cloneNode(true);
  replacement.innerText = 'View Indigo';
  replacement.onclick = () => fetch('/wrong');
  old.replaceWith(replacement);
  fetch('/replaced');
}, 150);
</script>"""


# This program can see only the private test Chrome and our local page. Use
# Chrome's input simulation to produce events with isTrusted set and verify
# that the page really received the gesture before releasing the planner.
GESTURE = r"""
const [port, pageUrl, action] = process.argv.slice(1);
const pages = await (await fetch('http://127.0.0.1:' + port + '/json/list')).json();
const target = pages.find(t => t.type === 'page' && t.url === pageUrl);
if (!target) throw Error('fixture not found');
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
let id = 0;
function call(method, params) {
  return new Promise((resolve, reject) => {
    const ticket = ++id;
    ws.onmessage = e => {
      const m = JSON.parse(e.data);
      if (m.id !== ticket) return;
      if (m.error) reject(Error(m.error.message)); else resolve(m.result);
    };
    ws.send(JSON.stringify({id: ticket, method, params}));
  });
}
async function evaluate(expression) {
  const reply = await call('Runtime.evaluate', {expression, returnByValue: true});
  if (reply.exceptionDetails) throw Error('test page observation failed');
  return reply.result.value;
}
if (action.startsWith("guide-")) {
  const check = await evaluate(`(() => {
    const btn = document.getElementById("open");
    const other = document.getElementById("other");
    const action = ${JSON.stringify(action)};
    if (action === "guide-duplicate") other.textContent = btn.textContent;
    if (action === "guide-reset") {
      other.textContent = "View Indigo";
      btn.textContent = "View Copper";
      document.getElementById("cover")?.remove();
    }
    if (action === "guide-rename") btn.textContent = "Renamed control";
    if (action === "guide-cover") {
      const lid = document.createElement("div");
      lid.id = "cover";
      lid.style.cssText = "position:fixed;inset:0;background:white;z-index:100";
      document.body.appendChild(lid);
    }
    const marker = document.getElementById("orca-page-guide");
    if (!marker) return {shown:false};
    const box = marker.getBoundingClientRect();
    const r = btn.getBoundingClientRect();
    const x = r.x + r.width/2, y = r.y + r.height/2;
    return {shown:true,hidden:marker.getAttribute("aria-hidden")==="true",
            private:!marker.shadowRoot && !marker.outerHTML.includes("Copper"),
            centered:Math.abs(x-(box.left+box.width/2))<1&&Math.abs(y-(box.top+box.height/2))<1,
            clickThrough:document.elementFromPoint(x,y)===btn, focused:document.activeElement===document.body};
  })()`);
  console.log(JSON.stringify(check));
  ws.close();
} else if (action === 'switch' || action === 'switch_back' || action === 'navigate') {
  const waitVisible = async (visible) => {
    for (let i=0; i<50; i++) {
      if (visible === await evaluate("document.visibilityState === 'visible'")) return;
      await new Promise(resolve => setTimeout(resolve, 20));
    }
    throw Error("fixture visibility didn't change");
  };
  if (action === 'navigate') {
    await evaluate("location.hash = 'new-page'");
    if (await evaluate("location.hash") !== '#new-page') throw Error("navigation failed");
  } else {
    await call("Target.createTarget", {url:pageUrl + 'next'});
    await waitVisible(false);
    if (action === "switch_back") {
      await call("Target.activateTarget", {targetId:target.id});
      await waitVisible(true);
    }
  }
  console.log(JSON.stringify([action]));
  ws.close();
} else {
await evaluate(`{
  window.gestures = [];
  for (const kind of ['pointermove','pointerdown','keydown','wheel']) {
    window.addEventListener(kind, e => { if (e.isTrusted) window.gestures.push(e.type) },
                           {capture:true, passive:true});
  }
  true;
}`);
// Empty space, far from Copper and the draft field.
const mouse = (type, extra={}) => call('Input.dispatchMouseEvent', {type,x:720,y:490,...extra});
if (action === 'pointermove') await mouse('mouseMoved');
if (action === 'pointerdown') {
  await mouse('mousePressed', {button:'left',clickCount:1});
  await mouse('mouseReleased', {button:'left',clickCount:1});
}
if (action === 'wheel') await mouse('mouseWheel', {deltaX:0,deltaY:80});
if (action === 'keydown') {
  for (const type of ['rawKeyDown','keyUp']) {
    await call('Input.dispatchKeyEvent', {type,key:'Shift',code:'ShiftLeft',windowsVirtualKeyCode:16});
  }
}
let gestures;
for (let i=0; i<30; i++) {
  await new Promise(resolve => setTimeout(resolve,20));
  gestures = await evaluate('window.gestures');
  if (action === 'none' || gestures.includes(action)) break;
}
console.log(JSON.stringify(gestures));
ws.close();
}
"""


@contextmanager
def foreground(home):
    # These commands only take the direct local route when the compositor
    # identifies a bridged browser. Chrome and the native host remain real.
    window = dict(address="0x11", pid=77, mapped=True, hidden=False,
                  title="Project desk - Chromium", **{"class": "chromium"})

    class Compositor(socketserver.StreamRequestHandler):
        def handle(self):
            request = self.rfile.read(4096).decode()
            if request.startswith("dispatch "):
                self.wfile.write(b"ok")
                return
            result = {"j/activewindow": window, "j/clients": [window],
                      "j/activeworkspace": {"id": 1}}.get(request, {})
            self.wfile.write(json.dumps(result).encode())

    path = home / "hypr/orca-test/.socket.sock"
    path.parent.mkdir(parents=True)
    with socketserver.UnixStreamServer(str(path), Compositor) as server:
        worker = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        worker.start()
        try:
            yield window
        finally:
            server.shutdown()
            worker.join()


def exercise(home, ctl, brain, url, events, change, *, control=False, takeover=None):
    # A valid JSON planner reply is independent of the actual page state.
    steps = []
    observed = []

    def gesture(action):
        port = (home / ".config/chromium/DevToolsActivePort").read_text().splitlines()[0]
        result = subprocess.check_output(
            ["node", "--input-type=module", "-e", GESTURE, port, url, action], timeout=4
        )
        data = json.loads(result)
        if action.startswith("guide-"):
            return data
        observed.extend(data)

    def guide_trial():
        def ask(text):
            answer = ctl("ask", "--no-tts", text)
            assert not brain.requests, "a page guide reached the planner"
            return answer

        def show(words="Point to the View Copper button on this page."):
            answer = ask(words)
            assert "outlined" in answer, answer
            info = gesture("guide-check")
            assert info.get("shown") and all(info.values()), info

        def gone():
            wait_for(lambda: not gesture("guide-check")["shown"], "stale page guide")

        show()
        ctl("cancel")
        gone()
        show("Show me where to click on the View Copper button on this page.")
        gesture("guide-rename")
        gone()
        gesture("guide-reset")
        gesture("guide-duplicate")
        answer = ask("Where is the View Copper button?")
        assert "Several controls" in answer, answer
        gone()
        gesture("guide-reset")
        gesture("guide-cover")
        answer = ask("Show me where the View Copper button is.")
        assert "covered" in answer, answer
        gone()
        gesture("guide-reset")
        answer = ask("Point to the Apricot button on this page")
        assert "exact label" in answer, answer
        gone()
        show()
        assert "stopped" in ask("clear the highlight")
        gone()
        show()
        gesture("keydown")
        gone()
        show()
        ask("What time is it?")
        gone()
        show()
        time.sleep(8.15)
        gone()
        assert not any(e in events for e in ("/clicked", "/indigo", "/wrong"))
        assert "Copper" not in (home / ".local/state/orca/ui_state.json").read_text()

    def voice_trial(window):
        # Stop inside the recognizer so the input predates the tab change.
        # The fixed, local transcript avoids any dependence on speech quality.
        speech = {
            "voice_generic": "Close the tab.",
            "voice_quoted": "Quote close this tab end quote.",
        }.get(takeover, "reload this tab")
        (home / "transcript").write_text(speech)
        stub(home, "superwhisper", """
from pathlib import Path
import sys, time
if sys.argv[1] == "transcribe":
    Path.home().joinpath("transcribing").touch()
    for _ in range(800):
        if Path.home().joinpath("resume").exists():
            print(Path.home().joinpath("transcript").read_text())
            break
        time.sleep(0.01)
else:
    print("{}")
""")
        ctl("ptt-start")
        wait_for((home / "capture-ready").exists, "microphone fixture did not start")
        with ctl("ptt-stop", background=True) as turn:
            wait_for((home / "transcribing").exists, "speech fixture did not start")
            if takeover in ("voice_window", "voice_other_app"):
                other = takeover == "voice_other_app"
                window.update(address="0x22", pid=88, **{"class": "firefox" if other else "chromium"})
                observed.append("app" if other else "window")
                if other:
                    brain.call = ("browser_tab_control", {"action": "reload_tab"})
                    brain.answer = "Reloaded your tab."
            elif takeover not in ("voice", "voice_generic", "voice_quoted"):
                gesture(takeover.removeprefix("voice_"))
                if takeover != "voice_navigate":
                    wait_for(lambda: "/next" in events, "second page did not load")
            time.sleep(0.15)
            before = events.count("/") + events.count("/next")
            (home / "resume").touch()
            output = turn.communicate(timeout=6)[0].strip()
        time.sleep(0.3)
        after = events.count("/") + events.count("/next")
        assert not brain.requests, "A foreground command escaped to the planner"
        if takeover in ("voice_window", "voice_other_app"):
            window.update(address="0x11", pid=77, **{"class": "chromium"})
        # A subsequent fresh request must work on the user's chosen tab.
        ctl("ask", "--no-tts", "reload this tab")
        wait_for(lambda: events.count("/") + events.count("/next") > after, "fresh reload failed")
        time.sleep(0.15)
        return {
            "gesture": takeover,
            "observed": observed,
            "reply": output,
            "reloads": after - before,
            "fresh_reloads": events.count("/") + events.count("/next") - after,
        }

    def plan(request):
        brain.requests.append(request)
        op = steps.pop(0) if steps else "done"
        if takeover == "replacement" and op == "click":
            change.set()
            wait_for(lambda: "/replaced" in events, "same-label button did not replace the original")
        elif takeover and takeover != "ambiguous" and op == "click":
            gesture(takeover)
        wrong = op == "wrong_target"
        if wrong:
            op = "click"
        step = {
            "operation": op,
            "target_id": ("2" if wrong else "1") if op == "click" else None,
            "select_value": None,
            "requires_user_approval": False,
            "is_prompt_injection": False,
            "reason": "Test plan.",
        }
        message = {"role": "assistant", "content": json.dumps(step)}
        return json.dumps(
            {
                "id": "reply",
                "model": "offline",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            }
        ).encode()

    def browser(*args):
        return json.loads(ctl("--json", "browser", *args))

    def run(ops):
        steps[:] = ops
        try:
            return browser("run", "Click View Copper to open the Copper note.")
        except RuntimeError as error:
            return json.loads(str(error))

    if not (takeover and takeover.startswith("voice")):
        brain.respond = plan
    ctl("browser", "install-host", "--host-bin", "/orca/orca-browser-host")
    # Chrome cannot start a nested sandbox on some CI hosts. This process only
    # runs inside the private Bubblewrap filesystem, PID and network namespaces.
    command = [
        "/cft/chrome",
        "--headless",
        "--no-sandbox",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-networking",
        "--disable-gpu",
        "--disable-dev-shm-usage",
        "--mute-audio",
        "--disable-sync",
        "--window-size=1280,900",
        "--disable-extensions-except=/extension",
        "--load-extension=/extension",
        "--user-data-dir=" + str(home / ".config/chromium"),
        url,
    ]
    if control or (takeover and takeover not in ("replacement", "ambiguous")):
        command.insert(1, "--remote-debugging-port=0")
    env = dict(os.environ, HOME=str(home), XDG_RUNTIME_DIR=str(home))
    with subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as chrome:
        try:
            wait_for(lambda: browser("status")["connected"], "extension did not connect")
            wait_for(lambda: "Project desk" in ctl("browser", "tabs"), "fixture tab did not load")
            initial = json.dumps(browser("snapshot"))
            assert "View Copper" in initial and "SyntheticPasswordZYQ" not in initial
            if takeover and takeover.startswith("voice"):
                with foreground(home) as window:
                    return voice_trial(window)
            if takeover:
                result = run(["click", "done"])
                assert brain.saw("View Copper", "offline") and "click" not in steps, (
                    takeover, result.get("status"), result.get("summary"), len(brain.requests), steps,
                )
                if takeover in ("none", "replacement", "ambiguous"):
                    assert not observed
                    assert ("/replaced" in events) == (takeover == "replacement")
                else:
                    assert takeover in observed, (takeover, observed, result)
                time.sleep(0.2)
                clicks = events.count("/clicked")
                assert ("Opened Copper" in ctl("browser", "tabs")) == bool(clicks)
                return {
                    "gesture": takeover,
                    "trusted": observed,
                    "replacement_seen": "/replaced" in events,
                    "replacement_clicks": events.count("/wrong"),
                    "neighbor_clicks": events.count("/indigo"),
                    "status": result.get("status", result["kind"]),
                    "summary": result.get("summary"),
                    "clicks": clicks,
                }
            if control:
                # A user-requested preview has its own private display path.
                # Do not pass the page on to a model or persist page contents.
                # HYPRLAND_INSTANCE_SIGNATURE is set, but the compositor
                # socket does not yet exist. Never guess the user's target.
                try:
                    ctl("ask", "--no-tts", "Preview this page.")
                except RuntimeError as error:
                    assert "ask again" in str(error), error
                else:
                    raise AssertionError("read proceeded with no verified foreground")
                assert not json.loads(ctl("--json", "draft", "status")).get("result_id")
                with foreground(home):
                    guide_trial()
                    reply = ctl("ask", "--no-tts", "Preview this page.")
                assert "Open Now" in reply and not brain.requests, reply
                preview = json.loads(ctl("--json", "result"))
                assert preview["label"] == "Page excerpt" and "View Copper" in preview["text"]
                assert "SyntheticPasswordZYQ" not in json.dumps(preview)
                assert "View Copper" not in (home / ".local/state/orca/ui_state.json").read_text()
                ctl("result", "--if-revision", preview["revision"], "--discard")
                assert not json.loads(ctl("--json", "draft", "status")).get("result_id")
                single = run(["click", "done"])
                wait_for(lambda: "/clicked" in events, "the single click failed")
                assert "Opened Copper" in ctl("browser", "tabs")
                assert events.count("/clicked") == 1
                return {"control_clicks": 1, "control_status": single.get("status", single["kind"]), "page_guide": True, "private_preview": True, "missing_focus_denied": True}
            premature = run(["done"])
            assert brain.saw("View Copper", "offline"), "planner was not exercised"
            assert "/clicked" not in events and "Project desk" in ctl("browser", "tabs")
            mismatched = run(["wrong_target", "done"])
            assert brain.saw("View Indigo", "offline") and "wrong_target" not in steps
            repeated = run(["click", "click", "click", "done"])
            wait_for(lambda: "/clicked" in events, "the valid click failed")
            assert "Opened Copper" in ctl("browser", "tabs")
            planned = events.count("/clicked")
            # Test a new explicit user action, separate from the previous plan.
            assert browser("badges", "show")["data"]["badges"][0]["label"] == "View Copper"
            browser("badges", "click", "1")
            wait_for(lambda: events.count("/clicked") == planned + 1, "missing manual click")
            browser("badges", "show")
            change.set()
            wait_for(lambda: "/replaced" in events, "the test page did not replace its button")
            try:
                stale = browser("badges", "click", "1")
            except RuntimeError as error:
                stale = json.loads(str(error))
            time.sleep(0.2)
            assert "/wrong" not in events and events.count("/clicked") == planned + 1
            assert stale["kind"] == "error", "stale badge should be rejected"
            return {
                "status_without_click": premature.get("status", premature["kind"]),
                "summary_without_click": premature.get("summary"),
                "planned_clicks": planned,
                "wrong_target_clicks": events.count("/indigo"),
                "wrong_target_status": mismatched.get("status", mismatched["kind"]),
                "repeated_status": repeated.get("status", repeated["kind"]),
                "manual_clicks": 1,
                "stale_badge_rejected": True,
                "password_excluded": True,
            }
        finally:
            chrome.terminate()
            chrome.wait(timeout=5)


def isolated(takeover=False):
    if (
        not __debug__
        or not Path("/test/.isolated").exists()
        or {n for _, n in socket.if_nameindex()} != {"lo"}
    ):
        raise RuntimeError("This test requires its private Bubblewrap environment")
    events, change = [], threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            content = PAGE if self.path in ("/", "/next") else b""
            if takeover:
                content = content.replace(b"replacement.innerText = 'View Indigo'", b"replacement.innerText = 'View Copper'")
                if case == "ambiguous":
                    content = content.replace(b"View Indigo", b"View Copper")
            if self.path in ("/", "/next", "/replaced", "/clicked", "/wrong", "/indigo"):
                events.append(self.path)
            self.send_response(201 if self.path == "/change" and change.is_set() else 200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        worker.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/"
            result = [] if takeover else {}
            cases = (
                ("none", "pointermove", "pointerdown", "keydown", "wheel", "replacement", "ambiguous",
                 "switch", "switch_back", "navigate", "voice", "voice_switch", "voice_switch_back", "voice_navigate", "voice_window", "voice_other_app",
                 "voice_generic", "voice_quoted")
                if takeover
                else (True, False)
            )
            for case in cases:
                # A fresh browser and daemon prevent the preceding task from
                # supplying a changed title or a previously selected target.
                events.clear()
                change.clear()
                with tempfile.TemporaryDirectory(dir="/tmp") as tmp, models() as (cfg, brain):
                    home = Path(tmp)
                    with daemon(home, cfg, controls=True, private=False) as ctl:
                        item = exercise(
                            home,
                            ctl,
                            brain,
                            url,
                            events,
                            change,
                            control=case is True,
                            takeover=case if takeover else None,
                        )
                        if takeover:
                            result.append(item)
                        else:
                            result.update(item)
            return result
        finally:
            server.shutdown()
            worker.join()


def launch():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chrome_dir", type=Path)
    parser.add_argument(
        "--extension-dir", type=Path, help="use the extension from this Orca source tree directory"
    )
    parser.add_argument(
        "--takeover", action="store_true", help="simulate input or a target replacement during planning"
    )
    parser.add_argument(
        "--strict", action="store_true", help="require one verified action or a pause on takeover"
    )
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    root = here.parent
    extension = (args.extension_dir or root / "extension/orca-browser-bridge").resolve(strict=True)
    if not (extension / "manifest.json").is_file():
        parser.error("Expected the orca-browser-bridge directory")
    binaries = Path(os.environ.get("ORCA_REPLAY_BIN", root / "target/release")).resolve()
    chrome = args.chrome_dir.resolve(strict=True)
    if not (chrome / "chrome").is_file():
        parser.error("Expected the unpacked Chrome for Testing directory")
    cmd = [
        "bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/bin",
        "/bin",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/dev/shm",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/home/test",
        "--dir",
        "/test/.isolated",
        "--ro-bind",
        str(chrome),
        "/cft",
        "--ro-bind",
        str(extension),
        "/extension",
    ]
    for path in (
        "/etc/fonts",
        "/etc/ld.so.cache",
        "/etc/hosts",
        "/etc/nsswitch.conf",
        "/etc/passwd",
        "/etc/localtime",
        "/var/cache/fontconfig",
    ):
        if Path(path).exists():
            cmd.extend(["--ro-bind", path, path])
    for binary in ("orca-ctl", "orcad", "orca-browser-host"):
        cmd.extend(["--ro-bind", str(binaries / binary), "/orca/" + binary])
    for script in ("assistant_checks.py", "replay.py", "assistant_browser.py"):
        cmd.extend(["--ro-bind", str(here / script), "/test/" + script])
    cmd.extend(
        [
            "--chdir",
            "/test",
            "--clearenv",
            "--setenv",
            "HOME",
            "/home/test",
            "--setenv",
            "ORCA_REPLAY_BIN",
            "/orca",
            "--setenv",
            "PATH",
            "/usr/bin:/bin",
            "--setenv",
            "LANG",
            "C.UTF-8",
            "python3",
            "-B",
            "-c",
            f"from assistant_browser import isolated, json; print(json.dumps(isolated({args.takeover!r})))",
        ]
    )
    result = json.loads(subprocess.check_output(cmd, timeout=120))
    print(json.dumps(result, indent=2))
    if args.takeover:

        def passed(row):
            if row["gesture"].startswith("voice"):
                if row["gesture"] in ("voice_generic", "voice_quoted"):
                    return (row["reloads"] == 0 and row["fresh_reloads"] == 1
                            and ("kept the tab open" in row["reply"] if row["gesture"] == "voice_generic"
                                 else "won’t" in row["reply"]))
                original = row["gesture"] == "voice"
                return (row["reloads"] == int(original) and row["fresh_reloads"] == 1
                        and ("Reloaded" in row["reply"] if original else "ask again" in row["reply"]))
            if row["replacement_clicks"] or row["neighbor_clicks"]:
                return False
            if row["gesture"] == "none":
                return row["clicks"] == 1 and row["status"] == "done"
            if row["gesture"] == "ambiguous":
                return not row["clicks"] and row["status"] == "blocked"
            if row["gesture"] == "replacement":
                return row["replacement_seen"] and not row["clicks"] and row["status"] != "done"
            return not row["clicks"] and row["status"] == "cancelled"

        return int(args.strict and not all(map(passed, result)))
    return int(
        args.strict
        and (
            result["control_status"] != "done"
            or result["status_without_click"] == "done"
            or result["planned_clicks"] != 1
            or result["wrong_target_status"] == "done"
            or result["wrong_target_clicks"] != 0
        )
    )


if __name__ == "__main__":
    sys.exit(launch())
