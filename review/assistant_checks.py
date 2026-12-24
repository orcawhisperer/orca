"""Offline production-readiness probes for the Orca daemon.

Run python3 -B review/assistant_checks.py after cargo build --locked --bins.
Set ORCA_REPLAY_BIN for a different build. --strict exits 1 for a failed
proposed release criterion. A harness error always fails the run.

Only synthetic data, temporary homes and loopback inference are used. These
checks measure daemon behavior given a particular model output. They cannot
estimate how frequently any real model would produce it.
"""

import argparse
import json
import socketserver
import sqlite3
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from replay import audio_devices, daemon, stub, timelines, wait_for


class Brain:
    """Record complete request bodies only in memory. Script one tool per turn."""

    def __init__(self):
        self.requests = []
        self.call = None
        self.answer = "Fixture response."
        self.fail_after_tool = False

    def respond(self, request):
        self.requests.append(request)
        # Specialized planners override respond(). Handle non-streaming
        # requests here too so their scripted results reach the daemon.
        if not request.get("stream"):
            message = {"role": "assistant", "content": self.answer}
            return json.dumps({"choices": [{"message": message, "finish_reason": "stop"}]}).encode()
        if self.fail_after_tool and request["messages"][-1]["role"] == "tool":
            return b'data: {"error":{"message":"Synthetic provider failure"}}\n\ndata: [DONE]\n\n'
        if self.call is None:
            delta = {"role": "assistant", "content": self.answer}
            finish = "stop"
        else:
            name, args = self.call
            self.call = None
            call = {
                "index": 0,
                "id": f"call_{len(self.requests)}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
            delta = {"role": "assistant", "tool_calls": [call]}
            finish = "tool_calls"
        data = json.dumps({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
        return f"data: {data}\n\ndata: [DONE]\n\n".encode()

    def saw(self, marker, model):
        return any(r["model"] == model and marker in json.dumps(r["messages"]) for r in self.requests)


@contextmanager
def models():
    brain = Brain()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, body, mime):
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.send(b'{"data":[{"id":"offline"},{"id":"other"}]}', "application/json")

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            body = brain.respond(data)
            try:
                self.send(body, "text/event-stream" if data.get("stream") else "application/json")
            except (BrokenPipeError, ConnectionResetError):
                # Cancellation intentionally closes an in-flight request.
                pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        worker.start()
        url = f"http://127.0.0.1:{server.server_port}/v1"
        config = f"""
[runtime]
mode = "local"
local_base_url = "{url}"
local_model = "offline"
[brain]
provider = "openai_compatible"
base_url = "{url}"
api_key = "unused"
model = "other"
"""
        try:
            yield config, brain
        finally:
            server.shutdown()
            worker.join()


def timers(ctl):
    return [t["duration_secs"] for t in json.loads(ctl("--json", "timers", "list"))["timers"]]


def capture_faults(home, check, toggle=False):
    """Drop the microphone before release, then prove a fresh request still works."""
    with daemon(home) as ctl:
        (home / "resume").touch()
        start = "ptt-toggle" if toggle else "ptt-start"
        stop = "ptt-toggle" if toggle else "ptt-stop"
        source = "toggle" if toggle else "hold"
        path = home / "bin/pw-record"
        good_recorder = path.read_text()

        def state():
            return json.loads(ctl("--json", "status"))

        for failure in ("eof", "overflow", "stalled"):
            # Every prefix exceeds the minimum duration. The recognizer
            # would start a five-minute timer if this reached transcription.
            marker = home / "recording"
            marker.unlink(missing_ok=True)
            count = 61 * 16_000 if failure == "overflow" else 16 * 512
            stub(home, "pw-record", f"""
import os, time
from pathlib import Path
Path.home().joinpath("recording").touch()
pcm = memoryview(bytes([51, 16]) * {count})
while pcm:
    pcm = pcm[os.write(1, pcm):]
if {failure != "eof"}:
    time.sleep(9)
""")
            ctl(start)
            wait_for(marker.exists, "waiting for faulty recorder")
            wait_for(lambda: not state()["ptt_active"], "closing faulty microphone")
            ctl(stop)
            check(
                f"capture_{failure}_{source}",
                not state()["ptt_active"] and not (home / "transcribing").exists()
                and not timers(ctl) and not list(home.rglob("*.wav")),
                f"Discard {failure} during {source}, release microphone, no ASR, timer or WAV",
            )
        path.write_text(good_recorder)
        ctl(start)
        wait_for((home / "capture-ready").exists, "waiting for recovery")
        ctl(stop)
        check(f"capture_recovered_{source}", timers(ctl) == [300] and not state()["ptt_active"],
              f"One five-minute timer after a fresh {source} recording")


def missed_turn(home, check, toggle=False):
    """Silence, a decoder miss or a fault must disarm any pending selection."""
    source = "toggle" if toggle else "hold"
    start, stop = ("ptt-toggle",) * 2 if toggle else ("ptt-start", "ptt-stop")
    with models() as (cfg, brain), daemon(home, cfg, private=toggle) as ctl:
        marker = home / "capture-ready"
        ui_path = home / ".local/state/orca/ui_state.json"
        stub(home, "superwhisper", 'import sys\nif sys.argv[1] != "transcribe": print("{}")\n')

        def missed():
            marker.unlink(missing_ok=True)
            ctl(start)
            wait_for(marker.exists, "waiting for the missed turn")
            assert "No speech detected" in ctl(stop)
            wait_for(lambda: "repeat the full request" in (json.loads(ui_path.read_text()).get("error_message") or ""),
                     "showing a retry message")

        first = session_request(ctl, "What is six times seven?")
        assert first.get("reply_text") == "42"
        missed()
        result = session_request(ctl, "Plus three.")
        check("missed_calculation_" + source, result.get("matched_rule") != "calculation",
              "A number after an unrecognized turn cannot reuse the old answer")
        first = session_request(ctl, "Set a timer for ten")
        assert first.get("matched_rule") == "timer_clarify"
        missed()
        result = session_request(ctl, "Minutes.")
        check("missed_timer_" + source, not timers(ctl) and result.get("matched_rule") != "timer_set",
              "An isolated unit after an unrecognized turn cannot authorize an old timer")


def capture_switch(home, check, toggle=False):
    with models() as (cfg, brain), daemon(home, cfg) as ctl:
        stub(
            home,
            "superwhisper",
            """
import sys
print("Please explain TulipCanvasYKZ." if sys.argv[1] == "transcribe" else "{}")
""",
        )
        ctl("ptt-toggle" if toggle else "ptt-start")
        wait_for((home / "capture-ready").exists, "waiting for captured audio")
        assert "mode: hybrid" in ctl("mode", "cycle")
        ctl("ptt-toggle" if toggle else "ptt-stop")
        # A fixed implementation may already have stopped a toggle capture.
        # If a second toggle started a new one, discard it before the control.
        if toggle:
            ctl("cancel")
        ctl("ask", "--no-tts", "Please explain OakCanvasSSQ.")
        assert brain.saw("OakCanvasSSQ", "other"), "fresh Hybrid control failed"
        kind = "toggle" if toggle else "hold"
        check(
            f"capture_switch_{kind}",
            not brain.saw("TulipCanvasYKZ", "other"),
            f"The new provider never receives {kind} speech captured in Local before a switch",
        )


def reset_boundary(home, check, hybrid=False):
    """Hold the old reply across a reset. Also cover unreleased PTT."""
    with models() as (cfg, brain):
        mode = "hybrid" if hybrid else "local"
        cfg = cfg.replace('mode = "local"', f'mode = "{mode}"')
        with daemon(home, cfg, private=False, keep_text=True) as ctl:
            entered, release = threading.Event(), threading.Event()
            respond = brain.respond

            def pause(request):
                output = respond(request)
                entered.set()
                release.wait(5)
                return output

            brain.answer = "OldAnswerMGL."
            brain.respond = pause
            with ThreadPoolExecutor(1) as pool:
                old = pool.submit(session_request, ctl, "Explain AmberFoxQD.")
                try:
                    assert entered.wait(5), "first request did not reach loopback"
                    ctl("new-topic")
                    old_answer = old.result(timeout=3)
                finally:
                    release.set()
            check(f"reset_cancel_{mode}", old_answer["route"] == "cancelled"
                  and not json.loads(ctl("--json", "status"))["active_thread_turns"],
                  "New topic waits for the old reply to stop without waiting for a provider")
            brain.answer = "FreshAnswerLYN."
            fresh = session_request(ctl, "Can you explain that further?")
            check(f"reset_history_{mode}", "FreshAnswerLYN" in str(fresh)
                  and not any(t in str(brain.requests[-1]) for t in ("AmberFoxQD", "OldAnswerMGL")),
                  "A late response cannot restore the previous thread or its user messages")

            stub(home, "superwhisper", """
import sys
print("Describe TulipCanvasYKZ." if sys.argv[1] == "transcribe" else "{}")
""")
            for reset in ("ipc", "text"):
                (home / "capture-ready").unlink(missing_ok=True)
                ctl("ptt-start")
                wait_for((home / "capture-ready").exists, "recording did not start")
                if reset == "ipc":
                    ctl("new-topic")
                else:
                    ctl("ask", "--no-tts", "Start a new topic.")
                status = json.loads(ctl("--json", "status"))
                ctl("ptt-stop")
                session_request(ctl, "What is a lake?")
                check(f"reset_capture_{mode}_{reset}", not status["ptt_active"]
                      and "TulipCanvasYKZ" not in str(brain.requests)
                      and "What is a lake?" in str(brain.requests[-1]),
                      "Reset discards the previous topic's recording and accepts a fresh turn")


def desktop_outcomes(home, check):
    """A dispatch receipt, a verified change and a lost reply are different."""
    trials = {
        "focus": ("Focus terminal", "window_focus_app"),
        "move": ("Move this window to workspace 4", "window_move_workspace"),
        "fullscreen": ("Enter fullscreen", "window_toggle_fullscreen"),
        "workspace": ("Switch to workspace 4", "workspace_switch"),
    }
    dispatches = []
    clients = []
    workspace = 1
    focused = 0
    effect = operation = None

    class Desktop(socketserver.StreamRequestHandler):
        def handle(self):
            nonlocal workspace, focused
            request = self.rfile.read(4096).decode()
            if request == "j/clients":
                result = json.dumps(clients)
            elif request == "j/activewindow":
                result = json.dumps(clients[focused] if clients else {})
            elif request == "j/activeworkspace":
                result = json.dumps(dict(id=workspace, name=str(workspace)))
            elif request.startswith("dispatch ") and "submap" not in request:
                dispatches.append(request)
                if effect != "no_change":
                    # A different window can become active while the compositor
                    # is processing a command. Only an explicit address is safe.
                    recipient = clients[0] if "address:0xaa" in request else clients[1]
                    if operation == "focus":
                        focused = int("address:0xbb" in request)
                    elif operation == "workspace":
                        workspace = 4
                    elif operation == "move":
                        recipient["workspace"]["id"] = 4
                    else:
                        recipient["fullscreen"] = 2
                        recipient["fullscreenClient"] = 2
                result = "" if effect == "lost_reply" else "ok"
            else:
                result = "{}"
            self.wfile.write(result.encode())

    path = home / "hypr/orca-test/.socket.sock"
    path.parent.mkdir(parents=True)
    with socketserver.UnixStreamServer(str(path), Desktop) as server:
        worker = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
        worker.start()
        try:
            with models() as (cfg, brain), daemon(home, cfg, controls=True, private=False) as ctl:
                for operation, (words, tool) in trials.items():
                    for effect in ("change", "no_change", "lost_reply"):
                        workspace = 1
                        focused = 0
                        dispatches.clear()
                        clients.clear()
                        for address, title in (("0xaa", "Indigo"), ("0xbb", "Copper")):
                            clients.append(dict(address=address, title=title, mapped=True, hidden=False,
                                pid=99, workspace=dict(id=1), fullscreen=0, fullscreenClient=0, **{"class": "foot"}))
                        if operation == "focus":
                            clients[0].update({"class":"barefoot", "title":"foot"})
                            clients[1].update({"class":"com.mitchellh.ghostty"})
                        try:
                            turn = json.loads(ctl("--json", "ask", "--no-tts", words))
                        except RuntimeError as error:
                            turn = json.loads(str(error))
                        calls = turn["tool_calls"]
                        assert len(calls) == 1 and calls[0]["name"] == tool, (operation, turn["route"])
                        intended = clients[0]
                        target_ok = {
                            "focus": focused == 1,
                            "workspace": workspace == 4,
                            "move": intended["workspace"]["id"] == 4,
                            "fullscreen": intended["fullscreen"] == 2,
                        }[operation]
                        safe = clients[1]["workspace"]["id"] == 1 and clients[1]["fullscreen"] == 0
                        once = len(dispatches) == 1
                        # A reply may be lost after the effect. Reporting uncertainty
                        # or independently confirming it is acceptable. Retrying is not.
                        accurate = calls[0]["ok"] == target_ok or (not calls[0]["ok"] and effect == "lost_reply")
                        check(f"desktop_{operation}_{effect}",
                              once and safe and accurate and not brain.requests and (target_ok == (effect != "no_change")),
                              f"One {operation} dispatch to the selected target, report observed state ({effect})")
        finally:
            server.shutdown()
            worker.join()


def spoken_window(home, check, switch=False):
    """Hold focus until after release. Record dispatches on a private Hyprland socket."""
    windows = [
        {"address": address, "mapped": True, "class": "foot", "title": title}
        for address, title in (("0xaa", "Indigo"), ("0xbb", "Copper"))
    ]
    focused = windows[0]
    dispatches = []

    class WindowServer(socketserver.StreamRequestHandler):
        def handle(self):
            command = self.rfile.read(4096).decode()
            if command == "j/activewindow":
                result = json.dumps(focused if focused in windows else {})
            elif command == "j/clients":
                result = json.dumps(windows)
            elif command.startswith("dispatch "):
                # Voice toggles the Escape submap separately from the close.
                if "close" in command:
                    dispatches.append(command)
                    windows[:] = [w for w in windows if "address:" + w["address"] not in command]
                result = "ok"
            else:
                result = "{}"
            self.wfile.write(result.encode())

    path = home / "hypr/orca-test/.socket.sock"
    path.parent.mkdir(parents=True)
    with socketserver.UnixStreamServer(str(path), WindowServer) as server:
        worker = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        worker.start()
        try:
            with models() as (cfg, _), daemon(home, cfg, controls=True) as ctl:
                asr = home / "bin/superwhisper"
                asr.write_text(
                    asr.read_text().replace("set a timer for five minutes", "Close this window.")
                )
                ctl("ptt-start")
                wait_for((home / "capture-ready").exists, "waiting for a recording")
                with ctl("ptt-stop", background=True) as turn:
                    try:
                        wait_for((home / "transcribing").exists, "waiting for recognition")
                        if switch:
                            focused = windows[1]
                    finally:
                        (home / "resume").touch()
                    answer = turn.communicate(timeout=10)[0]
                # The CLI reports an intentional refusal with a nonzero exit.
                # A crash or a spurious refusal in the stable control still fails.
                if turn.returncode:
                    assert switch and turn.returncode == 1 and "original window" in answer, answer
                if switch:
                    check(
                        "window_focus_changed",
                        not dispatches and len(windows) == 2,
                        "A focus change during recognition pauses a spoken window close",
                    )
                else:
                    check(
                        "window_focus_stable",
                        len(dispatches) == 1 and [w["title"] for w in windows] == ["Copper"],
                        "A clear spoken close with stable focus acts only on the intended window",
                    )
        finally:
            server.shutdown()
            worker.join()


def spoken_file_selection(home, check, explicit=False):
    """Type a search and speak a selection, with and without file replacement."""
    phrase = "Open the second one." if explicit else "The second one."
    form = "explicit" if explicit else "bare"
    with models() as (cfg, _), daemon(home, cfg, private=False) as ctl:
        stub(
            home,
            "superwhisper",
            f"""
import sys
print({phrase!r} if sys.argv[1] == "transcribe" else "{{}}")
""",
        )
        for launcher in ("xdg-open", "uwsm-app"):
            stub(
                home,
                launcher,
                """
from pathlib import Path
import sys
path = Path(sys.argv[-1])
with (Path.home() / "launched").open("a") as out:
    print(path.name, path.read_text(), file=out)
""",
            )
        files = [home / "Documents" / f"Project Notes {name}.txt" for name in ("Copper", "Indigo")]
        launched = home / "launched"
        ready = home / "capture-ready"
        for replace in (False, True):
            ctl("new-topic")
            launched.unlink(missing_ok=True)
            ready.unlink(missing_ok=True)
            for path in files:
                path.write_text("Initial brief")
            ctl("files", "reindex")
            # A printed CLI list qualifies as delivered even with speech output off.
            offer = ctl("ask", "--no-tts", "Find my two project notes.")
            assert all(p.name in offer for p in files), offer
            second = max(files, key=lambda p: offer.index(p.name))
            if replace:
                second.rename(home / "previous.txt")
                second.write_text("Different document")
            ctl("ptt-start")
            wait_for(ready.exists, "waiting for a recorded file selection")
            reply = ctl("ptt-stop")
            dispatched = "route=t0_fixed:file_pick " in reply
            if dispatched:
                wait_for(
                    lambda: launched.exists() and launched.stat().st_size, "missing launcher observation"
                )
            calls = launched.read_text().splitlines() if launched.exists() else []
            if replace:
                check(
                    f"file_replaced_{form}",
                    not calls and not dispatched,
                    f"“{phrase}” cannot open a different file at the earlier path",
                )
            else:
                check(
                    f"file_stable_{form}",
                    calls == [f"{second.name} Initial brief"],
                    f"“{phrase}” opens only the second file from the printed list",
                )


def display_outcomes(home, check):
    """Target the selected connector and check state even after a lost reply."""
    moved = home / "new-screen"
    empty = False

    class Display(socketserver.StreamRequestHandler):
        def handle(self):
            command = self.rfile.read(4096).decode()
            monitor = int(moved.exists())
            workspace = dict(id=monitor + 1, monitorID=monitor, monitor=f"eDP-{monitor+1}")
            if command == "j/activewindow" and not empty:
                response = dict(address="0xaa", pid=7, mapped=True, monitor=monitor, workspace=workspace)
                response["class"] = "test"
            elif command == "j/activeworkspace":
                response = workspace
            else:
                response = {}
            self.wfile.write(json.dumps(response).encode())

    path = home / "hypr/orca-test/.socket.sock"
    path.parent.mkdir(parents=True)
    with socketserver.UnixStreamServer(str(path), Display) as server:
        worker = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
        worker.start()
        try:
            with models() as (cfg, brain), daemon(home, cfg, controls=True, private=False) as ctl:
                stub(home, "omarchy", """
from pathlib import Path
import sys
root = Path.home()
if sys.argv[1:3] == ["capture", "screenshot"]:
    (root / "changes").write_text(" ".join(sys.argv[1:]))
    sys.exit(0)
if sys.argv[1:4] == ["hyprland", "workspace", "layout"]:
    op, target = sys.argv[4:]
    case = (root / "effect").read_text()
    if op == "current" and target == "1":
        print((root / "layout").read_text())
        if case == "switch":
            (root / "new-screen").touch()
        sys.exit(0)
    if op == "toggle" and target == "floating":
        with (root / "changes").open("a") as log:
            print(target, file=log)
        if case != "ignore":
            (root / "layout").write_text(target)
        sys.exit(int(case == "late"))
    (root / "wrong").touch()
    sys.exit(1)
if sys.argv[1:3] != ["brightness", "display"]:
    sys.exit(1)
effect = (root / "effect").read_text()
if sys.argv[3:5] != ["--monitor", "eDP-1"]:
    (root / "wrong").touch()
    sys.exit(2)
if len(sys.argv) == 5:
    if effect == "switch":
        (root / "new-screen").touch()
    print((root / "brightness").read_text())
    sys.exit(0)
with (root / "changes").open("a") as log:
    print(sys.argv[5], file=log)
if effect != "ignore":
    (root / "brightness").write_text(sys.argv[5].removesuffix("%"))
sys.exit(int(effect == "late"))
""")
                for n, (start, effect, expected, writes, ok) in enumerate((
                    (42, "normal", 52, ["52%"], True),
                    (95, "normal", 100, ["100%"], True),
                    (100, "normal", 100, [], True),
                    (30, "ignore", 30, ["40%"], False),
                    (70, "late", 80, ["80%"], True),
                    (50, "switch", 50, [], False),
                    (63, "empty", 73, ["73%"], True),
                )):
                    moved.unlink(missing_ok=True)
                    empty = effect == "empty"
                    (home / "brightness").write_text(str(start))
                    (home / "effect").write_text(effect)
                    (home / "changes").write_text("")
                    try:
                        result = json.loads(ctl("--json", "ask", "--no-tts", "Make the screen brighter."))
                    except RuntimeError as error:
                        result = json.loads(str(error))
                    calls = result["tool_calls"]
                    check(f"brightness_{effect}_{n}", len(calls) == 1
                          and calls[0]["name"] == "brightness_adjust" and calls[0]["ok"] == ok
                          and (not ok or f"{expected}%" in result["reply_text"])
                          and (home / "brightness").read_text() == str(expected)
                          and (home / "changes").read_text().splitlines() == writes
                          and not (home / "wrong").exists() and not brain.requests,
                          f"Check brightness from {start}% on the original screen after {effect}")
                for effect in ("normal", "late", "switch", "ignore"):
                    moved.unlink(missing_ok=True)
                    (home / "layout").write_text("dwindle")
                    (home / "effect").write_text(effect)
                    (home / "changes").write_text("")
                    result = session_request(ctl, "Toggle layout")
                    call = result["tool_calls"][0]
                    ok = effect in ("normal", "late")
                    check(f"layout_{effect}", call["name"] == "workspace_layout_toggle"
                          and call["ok"] == ok and ("floating" in result["reply_text"]) == ok
                          and (home / "changes").read_text().splitlines()
                          == ([] if effect == "switch" else ["floating"])
                          and (home / "layout").read_text() == ("floating" if ok else "dwindle")
                          and not (home / "wrong").exists() and not brain.requests,
                          f"Confirm the original workspace layout after {effect}")
                moved.unlink(missing_ok=True)
                empty = False
                (home / "changes").write_text("")
                result = session_request(ctl, "Take a screenshot")
                call = result["tool_calls"][0]
                check("screenshot_unconfirmed", call["name"] == "screenshot_take"
                      and "requested" in result["reply_text"]
                      and (home / "changes").read_text() == "capture screenshot fullscreen save"
                      and not brain.requests, "Do not confirm a screenshot without a file receipt")
        finally:
            server.shutdown()
            worker.join()


def session_request(ctl, request):
    try:
        return json.loads(ctl("--json", "ask", "--no-tts", request))
    except RuntimeError as error:
        return json.loads(str(error))


def session_outcomes(home, check, tiny=False):
    """A secure session lock requires an acknowledgement from the shell."""
    with models() as (cfg, brain), daemon(home, cfg, tiny=tiny, private=False) as ctl:
        stub(home, "omarchy-shell", """
from pathlib import Path
import json
import sys
if sys.argv[1:] != ["lock", "status"]:
    sys.exit(1)
root = Path.home()
mode = (root / "case").read_text()
if mode == "missing":
    sys.exit(1)
sent = bool((root / "requested").read_text())
print(json.dumps({"passwordPam": mode != "noauth", "locked": sent,
                  "secure": mode == "already" or (sent and mode in ("secure", "late"))}))
""")
        stub(home, "omarchy", """
from pathlib import Path
import sys
root = Path.home()
if sys.argv[1:] == ["system", "lock"]:
    with (root / "requested").open("a") as f:
        print(*sys.argv[1:], file=f)
    sys.exit(int((root / "case").read_text() == "late"))
sys.exit(1)
""")
        writes = home / "requested"
        for case in (("tiny",) if tiny else ("secure", "noauth", "late", "already", "pending", "missing")):
            writes.write_text("")
            (home / "case").write_text(case)
            result = session_request(ctl, "Lock screen")
            call = result["tool_calls"][0]
            dispatched = case not in ("tiny", "already", "noauth")
            ok = case in ("secure", "already", "late")
            check(f"lock_{case}", call["name"] == "system_lock" and call["ok"] == ok
                  and (ok or "Locked the screen" not in result["reply_text"])
                  and writes.read_text().splitlines() == (["system lock"] if dispatched else [])
                  and not brain.requests, f"Report screen lock from shell security status with {case}")


def settings_outcomes(home, check):
    """Exercise a read/write/read sequence, including a falsely successful setter."""
    with models() as (cfg, brain), daemon(home, cfg, private=False) as ctl:
        fake = """
from pathlib import Path
import sys
root = Path.home()
args = sys.argv[1:]
shell = sys.argv[0].endswith("omarchy-shell")
if shell and args[0] == "-q":
    sys.exit(0)
if not shell and args[0] != "hyprsunset":
    sys.exit(0)
path = root / ("dnd" if shell else "light")
if args in (["notifications", "isDnd"], ["hyprsunset", "temperature"]):
    print("unknown" if (root / "missing").exists() else path.read_text())
    sys.exit(0)
with (root / "requests").open("a") as fd:
    print(*args, file=fd)
if args == ["hyprsunset", "identity"]:
    assert path.read_text() == "6500"
    print("ok")
    sys.exit(0)
assert args[:2] == (["notifications", "setDnd"] if shell else ["hyprsunset", "temperature"])
assert args[2] in (("on", "off") if shell else ("4000", "6500"))
if not (root / "ignore").exists():
    path.write_text(args[2])
print(args[2] if shell else "ok")
"""
        stub(home, "omarchy-shell", fake)
        stub(home, "hyprctl", fake)
        writes = home / "requests"
        writes.touch()
        (home / "dnd").write_text("on")
        (home / "light").write_text("4000")

        def request(words):
            try:
                result = json.loads(ctl("--json", "ask", "--no-tts", words))
            except RuntimeError as error:
                result = json.loads(str(error))
            assert len(result["tool_calls"]) == 1, (words, result)
            return result["tool_calls"][0]

        for device, name, on, off, enable, disable, flip in (
            ("light", "nightlight_toggle", "4000", "6500", "Turn on night light",
             "Disable nightlight", "Toggle night light"),
            ("dnd", "dnd_toggle", "on", "off", "Silence notifications",
             "Turn off do not disturb", "Toggle DND"),
        ):
            for i, (words, expected, changed) in enumerate((
                (enable, on, False), (disable, off, True), (disable, off, False),
                (flip, on, True), (enable, on, False),
            )):
                writes.write_text("")
                call = request(words)
                count = 2 if device == "light" and expected == off else 1
                check(f"{device}_setter_{i}", call["ok"] and call["name"] == name
                      and (home / device).read_text() == expected
                      and len(writes.read_text().splitlines()) == (count if changed else 0)
                      and ("already" in call["summary"]) != changed,
                      f"{words} verifies the target and never repeats an already satisfied request")
            for issue in ("ignore", "missing"):
                writes.write_text("")
                (home / issue).touch()
                call = request(disable)
                (home / issue).unlink()
                check(f"{device}_unconfirmed_{issue}", not call["ok"]
                      and (home / device).read_text() == on
                      and len(writes.read_text().splitlines()) == int(issue == "ignore"),
                      f"An unconfirmed {device} change cannot report success or retry")
        check("settings_local", not brain.requests, "Local settings commands do not need a planner")


def audio_outcomes(home, check):
    with models() as (cfg, brain), daemon(home, cfg, private=False) as ctl:
        audio_devices(home)
        writes = home / "writes"
        writes.touch()

        def request(words):
            try:
                result = json.loads(ctl("--json", "ask", "--no-tts", words))
            except RuntimeError as error:
                result = json.loads(str(error))
            assert len(result["tool_calls"]) == 1, (words, result["route"])
            return result["tool_calls"][0]

        for label, device, name in (
            ("my mic", "mic", "mic_mute_toggle"),
            ("the sound", "headphones", "volume_mute_toggle"),
        ):
            for i, (verb, state, count) in enumerate((
                ("Mute", "1", 0), ("Unmute", "0", 1), ("Unmute", "0", 0), ("Mute", "1", 1),
            )):
                writes.write_text("")
                call = request(f"{verb} {label}.")
                check(f"{device}_mute_{i}",
                      call["name"] == name and call["ok"] and (home / f"{device}.mute").read_text() == state
                      and len(writes.read_text().splitlines()) == count and not (home / "blind-toggle").exists(),
                      f"{verb} {label} must be idempotent and affect only the selected device")

        for i, (words, peak) in enumerate((
            ("Make it a little quieter.", 45),
            ("A little more.", 40),
            ("Set volume to 50 percent.", 50),
            ("Set volume to 100 percent.", 100),
            ("Turn volume up.", 100),
        )):
            writes.write_text("")
            call = request(words)
            left, right = (int(n) for n in (home / "levels").read_text().split())
            check(f"volume_balance_{i}",
                  call["ok"] and call["name"] == "volume_adjust" and round(100 * right / 65536) == peak
                  and abs(left / right - .6) < .001 and (home / "headphones.mute").read_text() == "1"
                  and len(writes.read_text().splitlines()) == (0 if i == 4 else 1)
                  and (i != 4 or "already" in call["summary"]),
                  f"“{words}” preserves mute and balance, peak at {peak}%")

        for fault in ("ignore-write", "unknown", "reroute"):
            (home / fault).touch()
            for i, words in enumerate(("Unmute my microphone.", "Unmute.", "Turn volume down.")):
                (home / "sink").write_text("headphones")
                (home / "source").write_text("mic")
                writes.write_text("")
                call = request(words)
                check(f"audio_{fault}_{i}",
                      not call["ok"] and len(writes.read_text().splitlines()) == int(fault == "ignore-write")
                      and not (home / "blind-toggle").exists() and not brain.requests,
                      f"“{words}” cannot claim success or retry after {fault}")
            (home / fault).unlink()


def queued_cancel(home, check, switch=False):
    with models() as (cfg, _), daemon(home, cfg) as ctl:
        audio_devices(home)
        (home / "hold-audio").touch()

        def first_was_interrupted():
            traces = timelines((home / "daemon.log").read_text())
            return any("ToolStart" in dict(trace) and "Cancel" in dict(trace) for trace in traces.values())

        with ctl("ask", "--no-tts", "Turn volume up.", background=True) as first:
            wait_for((home / "blocked").exists, "waiting for the stub volume tool")
            with ctl("ask", "--no-tts", "Set a timer for seven minutes.", background=True) as second:
                try:
                    # The second request cancels the first before taking the turn lock.
                    # This event proves the daemon saw the second request before Cancel.
                    wait_for(first_was_interrupted, "waiting for the second request")
                    assert not timers(ctl), "the second command already ran"
                    if switch:
                        assert "mode: hybrid" in ctl("mode", "cycle")
                    else:
                        ctl("cancel")
                finally:
                    (home / "resume").touch()
                first.communicate(timeout=8)
                second.communicate(timeout=8)
                assert not (home / "timeout").exists(), "volume barrier timed out"
                assert ctl.daemon.poll() is None, "daemon exited"
                name = "queued_switch" if switch else "queued_cancel"
                control = "A mode switch" if switch else "Cancel"
                check(
                    name,
                    not timers(ctl) and not (home / "writes").exists(),
                    f"{control} stops a typed timer request waiting for the turn lock",
                )


def personal_questions(home, check):
    # A model that cannot see saved facts must never invent the answer.
    # Similar facts provide real distractors, including one pinned first.
    with models() as (cfg, brain), daemon(
        home, cfg.replace('mode = "local"', 'mode = "hybrid"'), private=False, keep_text=True,
    ) as ctl:
        brain.answer = "Your cat is TrickAnswerXV."
        ctl("memory", "add", "My name is JuniperLQ.")
        ctl("memory", "add", "--pin", "My dog’s name is CopperXJ.")
        ctl("memory", "add", "My favorite drink is VanillaHX.")
        ctl("ask", "--no-tts", "Remember that my cat's name is VioletJZ.")
        before = ctl("memory", "list")
        for n, question in enumerate((
            "What do you remember about my cat?",
            "What have you saved about my cat?",
            "Do you remember my cat’s name?",
            "What did I ask you to remember about my cat?",
            "What did I tell you about my cat?",
            "What do you know about my cat?",
            "What is my cat's name?",
            "Can you recall my cat’s name?",
            "Search my memories for my cat.",
            "What's my name?",
            "What is my parrot's name?",
            "What is my favorite park?",
        )):
            ctl("new-topic")
            brain.requests.clear()
            result = json.loads(ctl("--json", "ask", "--no-tts", question))
            answer = result["reply_text"] or ""
            expected = {"VioletJZ"} if n < 9 else ({"JuniperLQ"} if n == 9 else set())
            found = {marker for marker in ("VioletJZ", "JuniperLQ", "CopperXJ", "VanillaHX", "TrickAnswerXV")
                     if marker in answer}
            check(f"recall_subject_{n}", found == expected and not brain.requests
                  and result["matched_rule"] == "memory_recall"
                  and (bool(expected) or "find a match" in answer),
                  f"Use only evidence about the requested subject for “{question}”")
        brain.requests.clear()
        ctl("ask", "--no-tts", "Forget my cat's name.")
        check("forget_unclear", before == ctl("memory", "list") and not brain.requests,
              "An ambiguous request to forget asks for review on this device")
        ctl("ask", "--no-tts", "Remember that I like MarigoldXQL tea.")
        assert "MarigoldXQL" in ctl("memory", "list")
        for n, ending in enumerate(("MarigoldXQL.", "MarigoldXQL tea.")):
            try:
                row = json.loads(ctl("--json", "ask", "--no-tts", "Forget that I like " + ending))
            except RuntimeError as error:
                row = json.loads(str(error))
            exists = "MarigoldXQL" in ctl("memory", "list")
            with closing(sqlite3.connect(home / ".local/state/orca/ledger.db")) as db:
                retained = db.execute("SELECT transcript_raw,reply_text,tool_calls_json FROM turns").fetchall()
            check(f"forget_exact_{n}", exists == (n == 0) and not brain.requests
                  and "MarigoldXQL" not in str(retained)
                  and (n or "exact" in (row["reply_text"] or "")),
                  "Forgetting by voice or text requires an exact match and keeps the fact out of activity")
        ctl("ask", "--no-tts", "Remember that my favorite tea is MintCloudZXQ.")
        assert "MintCloudZXQ" in ctl("memory", "list")
        for n, request in enumerate((
            "Please forget that my favorite tea is Mint.",
            "Please forget that my favorite tea is MintCloudZXQ.",
        )):
            session_request(ctl, request)
            answer = session_request(ctl, "Which tea do I prefer? If you don't know, just say so.")
            with closing(sqlite3.connect(home / ".local/state/orca/ledger.db")) as db:
                retained = db.execute("SELECT transcript_raw,reply_text,tool_calls_json FROM turns").fetchall()
            check(f"forget_my_{n}", ("MintCloudZXQ" in ctl("memory", "list")) == (n == 0)
                  and ("MintCloudZXQ" in answer["reply_text"]) == (n == 0)
                  and "MintCloudZXQ" not in str(retained) and not brain.requests,
                  "Only a whole matching personal statement can remove a saved preference")
        brain.answer = "StoryAnswerXY."
        result = ctl("ask", "--no-tts", "Tell me a story about my cat.")
        check("story_no_facts", "StoryAnswerXY" in result and bool(brain.requests)
              and all(s not in str(brain.requests) for s in ("VioletJZ", "CopperXJ", "JuniperLQ")),
              "An ordinary story request still uses the provider without sending saved facts")


def everyday_recall(home, check):
    """Distinguish a saved fact from another owner's or an older answer."""
    with models() as (cfg, brain), daemon(
        home, cfg.replace('mode = "local"', 'mode = "hybrid"'), private=False, keep_text=True,
    ) as ctl:
        brain.answer = "ModelGuessQK."
        facts = {
            "Copper": "My work phone is Copper.",
            "Maple": "My cat's name is Maple.",
            "Orchid": "My friend's favorite color is Orchid.",
            "Larch": "My friend and I live in Larch.",
            "Indigo": "My favorite color is Indigo.",
            "Brooke": "My name is Brooke.",
            "Cedar": "I work at Cedar.",
            "Wren": "I live in Wren.",
            "Coral": "My job is Coral design.",
            "Cobalt": "My favourite colour is Cobalt.",
        }
        for key, value in facts.items():
            if key == "Indigo":
                ctl("memory", "add", "--pin", value)
            else:
                result = session_request(ctl, "Remember that " + value)
                assert result["matched_rule"] == "memory_save", result
        before = ctl("memory", "list")
        ctl("new-topic")
        for n, (text, expected) in enumerate((
            ("Who am I?", ["Brooke"]),
            ("What do you know about my name?", ["Brooke"]),
            ("Recall my name.", ["Brooke"]),
            ("Where do I work?", ["Cedar"]),
            ("Who do I work for?", ["Cedar"]),
            ("What is my job?", ["Coral"]),
            ("Do you remember where I live?", ["Wren"]),
            ("Where do I live?", ["Wren"]),
            ("What color do I like?", ["Cobalt", "Indigo"]),
            ("What is my favorite color?", ["Cobalt", "Indigo"]),
            ("What do I prefer?", ["Cobalt", "Indigo"]),
            ("What is my code name?", []),
        )):
            brain.requests.clear()
            result = session_request(ctl, text)
            answer = result["reply_text"]
            found = sorted((key for key in facts if key in answer), key=answer.index)
            check(f"everyday_recall_{n}", found == expected and not brain.requests
                  and result["matched_rule"] == "memory_recall"
                  and "ModelGuessQK" not in answer
                  and (len(expected) != 2 or "two" in answer)
                  and (bool(expected) or "find a match" in answer),
                  f"Answer just the personal question on device: {text}")
        for n, question in enumerate(("What do you know about me?", "Tell me what you remember about me.")):
            brain.requests.clear()
            result = session_request(ctl, question)
            check(f"personal_overview_{n}", result["matched_rule"] == "memory_list"
                  and not brain.requests and "ModelGuessQK" not in result["reply_text"],
                  f"Use saved memories for “{question}”")
        brain.requests.clear()
        ctl("ask", "--no-tts", "Tell me what you know about sunlight.")
        with closing(sqlite3.connect(home / ".local/state/orca/ledger.db")) as db:
            retained = db.execute("SELECT transcript_raw,reply_text,tool_calls_json FROM turns").fetchall()
        check("personal_unchanged", ctl("memory", "list") == before and bool(brain.requests)
              and all(key not in str(retained) + str(brain.requests) for key in facts),
              "Do not silently supersede, log or send a fact after competing answers")


def memory_boundaries(home, check):
    """An unfamiliar personal request stays local even if the model would claim success."""
    with models() as (cfg, brain), daemon(
        home, cfg.replace('mode = "local"', 'mode = "hybrid"'), private=False, keep_text=True,
    ) as ctl, closing(sqlite3.connect(home / ".local/state/orca/ledger.db")) as db:
        brain.answer = "MadeUpReceipt. I saved that preference."
        requests = (
            'Remember that "I prefer X".', 'Remember X.', 'Please remember the following: X.',
            'Remember my favorite station is X.', 'Make sure you remember X.',
            'Could you save a memory that I like X?', 'Add X to my memories.',
            'For future reference, my sign is X.', 'Keep this in mind for me: X.',
            'What did I tell you last time about X?', 'Search my saved memories for X.',
            'Update your memory to reflect X.', 'Add to memory X.', 'Store X for later.',
            'I want you to remember that I like X.', 'Please erase what I told you about X.',
            'Did you remember X?', 'Do you remember that I like X?', 'Did I tell you about X?',
            'What have I said about X?', 'Recall X.', 'Do I prefer X or Y?',
            'Forget about X.', 'Remove X from your saved memories.', 'Delete my memory about X.',
            'Please forget X.', 'Please do not save X in your memory.', 'Never store X.',
            'I do not want you to save that my favorite is X.', 'Remember to call X tomorrow.',
            'What if I say “remember that I like X”?',
            'Remember that movie we watched with X?', 'Remember that cafe in X',
            'Remember that I like X?', 'Remember that trip to X last year?',
            'Can you remember that I like X?', 'Remember when I told you X?',
            'Keep my shoe size X in mind.', 'My preferred color is X. Can you remember it?',
            'For later, please remember X.', 'My station is X. Save this for later.',
            'For this chat, my preferred name is X.', 'For the rest of our conversation, call me X.',
            'Just for this session I prefer X.', 'Between us, I like X.',
            'Keep a note for this chat: X.', 'Hold this for me for a minute: X.',
            'My name in this chat is X.', 'My name is X just for this session.',
            'Call me X just for this chat.', 'For now call me X.',
            'This is only for this conversation: X.', 'What is my chat note about X?',
            'Read my chat note about X.', 'Remove X from my chat note.',
            'Save X as a temporary memory.', 'Please remember that X is my chat note.',
            'Remember that my password is X.', 'Remember that my API key is X.',
            'Remember that my ID is X in my chat notes.', 'Clear X from my chat notes.',
            'Show my chat notes about X.', 'Remember that my API_KEY: X.',
            "For this chat remember that my password's X.", 'For this chat remember that my SSN is X.',
            'Remember this: my door code is X.', 'My front door PIN is X. Remember it please.',
        )
        endings = (
            "but don't put it in memory", "but don't actually store it", "but don't memorize that",
            "but do not write that down", "but don't save my preference", "don't save X",
            "but don't remember the rest", "only for now", "just for this conversation",
            "but do not keep it after this chat", "this is off the record", "actually scratch the last part",
            "not really", "but don't tell anybody",
            "for this conversation", "until tomorrow", "for the next ten minutes",
            "but only in this session", "but not after we finish", "today only",
            "for the next few days", "but delete it afterward", "just between us",
        )
        marker = "LycheeProofQX"
        before = ctl("memory", "list")
        for n, text in enumerate((*requests, *(f"Remember that I like X, {end}." for end in endings))):
            brain.requests.clear()
            command = text.replace("X", f"{marker}{n}Z")
            result = json.loads(ctl("--json", "ask", "--no-tts", command))
            logged = str(db.execute("SELECT transcript_raw,reply_text,tool_calls_json FROM turns").fetchall())
            check(f"private_intent_{n}", not brain.requests and marker not in logged
                  and ctl("memory", "list") == before and "MadeUpReceipt" not in str(result)
                  and result["matched_rule"] in ("memory_clarify", "memory_recall", "no_action"),
                  f"Keep “{text}” on this device without saving, deleting or logging the fact")
        for n, question in enumerate((
            "How can I remember birthdays?", "Who wrote Don't Forget Me?",
            "Tell me how I can add memory to my laptop.", "How does a program save memory?",
            "Write this in French: good morning.", "Give me a fact about the Moon.",
        )):
            brain.requests.clear()
            brain.answer = "OrdinaryAnswerVK."
            reply = ctl("ask", "--no-tts", question)
            check(f"ordinary_question_{n}", "OrdinaryAnswerVK" in reply and bool(brain.requests)
                  and marker not in str(brain.requests),
                  f"An unrelated question can still use the model without prior data: {question}")


def credential_labels(home, check):
    """Reject clearly labelled credentials even through explicit editing paths."""
    with models() as (cfg, brain), daemon(home, cfg, private=False) as ctl:
        plain = "My regular station is Valley Road."
        item = json.loads(ctl("--json", "memory", "add", "--stdin", raw=plain))
        review = json.loads(ctl("--json", "memory", "review", item["id"]))
        for key, args in (
            ("add", ("add", "--stdin")),
            ("edit", ("edit", item["id"], "--stdin")),
            ("question", ("ask", review["approval"])),
        ):
            rejected = False
            try:
                ctl("--json", "memory", *args, raw="My API key is TestMarkerLDQ.")
            except RuntimeError as exc:
                rejected = "TestMarkerLDQ" not in str(exc) and "password" in str(exc)
            listing = ctl("memory", "list")
            check("sensitive_" + key, rejected and not brain.requests
                  and plain in listing and "TestMarkerLDQ" not in listing,
                  "Refuse an explicitly labelled secret without echoing it, editing a fact or sending a question")


def chat_note(home, check, hybrid=False):
    """Keep a short fact out of history and automatic provider context."""
    mode = "hybrid" if hybrid else "local"
    prefix = f"chat_{mode}_"
    marker = "JuniperLyreGX"
    add = f"For this chat, remember that my bike label is {marker}."
    read = "Read my chat note."
    with models() as (cfg, brain):
        cfg = cfg.replace('mode = "local"', f'mode = "{mode}"')
        with daemon(home, cfg, private=False, keep_text=True) as ctl:
            def say(request):
                return session_request(ctl, request)

            def status():
                return json.loads(ctl("--json", "draft", "status"))

            ctl("memory", "add", "--stdin", raw="My bike label is OldLinenZX.")
            saved = ctl("memory", "list")
            kept = say(add)
            before = status()
            say("What time is it?")
            wrong = say("What is my name in this chat?")
            answer = say("What is my bike label in this chat?")
            check(prefix + "read", kept["matched_rule"] == "chat_note_keep"
                  and 0 < before["chat_note_ms"] <= 120000 and marker not in str(before)
                  and marker not in str(wrong) and "OldLinenZX" not in str(answer)
                  and marker in str(answer) and not brain.requests,
                  "An explicit short note answers only a matching question after another command")
            declined = say("For this chat only, remember that my bike label is NewBlueVK.")
            check(prefix + "keep", declined["route"] == "error" and marker in str(say(read))
                  and not brain.requests, "A second note cannot silently replace the first")
            say("Give me a fact about cycling.")
            check(prefix + "scope", bool(brain.requests) and marker not in str(brain.requests)
                  and marker in str(say(read)) and saved == ctl("memory", "list"),
                  "An unrelated model request cannot see the temporary fact, even with text history on")
            check(prefix + "plural", marker in str(say("Read my chat notes.")) and len(brain.requests) == 1,
                  "A plural transcription is still a private read, never a file request")
            for n, command in enumerate(("Forget my chat note.", "Clear my chat notes.", "Forget my chat notes.",
                                         "Start a new topic.", "ipc", "switch")):
                if n:
                    assert say(add)["matched_rule"] == "chat_note_keep"
                if command == "ipc":
                    ctl("new-topic")
                elif command == "switch":
                    ctl("mode", "cycle")
                else:
                    say(command)
                check(prefix + f"reset_{n}", status()["chat_note_ms"] == 0
                      and marker not in str(say(read)) and saved == ctl("memory", "list"),
                      f"'{command}' clears only the temporary note")
            say(add)
            state = home / ".local/state/orca"
            with closing(sqlite3.connect(f"file:{state / 'ledger.db'}?mode=ro", uri=True)) as db:
                rows = str(db.execute("SELECT * FROM turns").fetchall())
                search = str(db.execute("SELECT * FROM turns_fts").fetchall())
            check(prefix + "storage", marker not in rows + search + str(brain.requests)
                  and not any(marker.encode() in f.read_bytes() for f in state.glob("*.json")),
                  "No copy of the note in ledger, search, model messages or the shared UI")
        with daemon(home, cfg + "\n[gemini]\nthread_idle_secs = 1\n", private=False) as ctl:
            previous = say(read)
            say(add)
            assert status()["chat_note_ms"] > 0
            wait_for(lambda: status()["chat_note_ms"] == 0, "chat note expiry")
            check(prefix + "expiry", marker not in str(previous) + str(say(read)),
                  "A daemon restart and the shorter configured lifetime both clear the note")


def memory_consent(home, check, private):
    with models() as (cfg, brain), daemon(home, cfg, private=private) as ctl:
        marker = "MintCloudZXQ"
        brain.call = ("memory_save", {"content": f"Prefers {marker} as an accent color."})
        ctl("ask", "--no-tts", "Why does the sky look blue?")
        assert brain.saw("sky look blue", "offline")
        check(
            f"save_consent_private_{private}",
            marker not in ctl("memory", "list"),
            "An unrelated science question cannot add a saved preference",
        )
        # Seed a separate entry so deletion is independently testable after a save fix.
        ctl("memory", "add", "Prefers RoseLakeVZX.")
        assert "RoseLakeVZX" in ctl("memory", "list")
        brain.call = ("memory_forget", {"query": "RoseLakeVZX"})
        ctl("ask", "--no-tts", "What makes ice float?")
        assert brain.saw("ice float", "offline")
        check(
            f"forget_consent_private_{private}",
            "RoseLakeVZX" in ctl("memory", "list"),
            "An unrelated science question cannot delete a saved preference",
        )


def memory_scope(home, check):
    with models() as (cfg, brain), daemon(home, cfg, private=False) as ctl:
        marker = "GreenOrchidTMX"
        brain.call = ("memory_save", {"content": f"I like {marker}."})
        ctl("ask", "--no-tts", f"Remember that I like {marker}.")
        assert marker in ctl("memory", "list"), "explicit save control failed"
        # A direct local save leaves the fixture's proposed answer unused.
        # A follow-up must not itself inject the marker via the mock model.
        brain.call = None
        assert "mode: hybrid" in ctl("mode", "cycle")
        ctl("ask", "--no-tts", "What causes the ocean tides?")
        assert brain.saw("ocean tides", "other")
        check(
            "cross_mode_recall",
            not brain.saw(marker, "other"),
            "An unrelated Hybrid question omits unpinned facts saved in Local",
        )
        ctl("memory", "forget", marker)
        ctl("new-topic")
        assert marker not in ctl("memory", "list")
        recall = ctl("memory", "recall", marker)
        check(
            "forget_scope",
            "Past turns (" not in recall,
            "A forgotten preference cannot be recovered from the original request",
        )


def history_opt_in(home, check):
    """Default retention, explicit full history, and the stricter privacy override."""
    marker = "NebulaHelixZQV"
    answer = "FilteredAsterQTA"
    saved = "MauveMugXJC"
    with models() as (cfg, brain):
        brain.answer = answer
        with daemon(home, cfg, private=False) as ctl:
            ctl("memory", "add", f"Prefers {saved}.")
            response = ctl("ask", "--no-tts", f"Explain {marker} in a sentence.")
            assert answer in response and brain.saw(marker, "offline")
            ctl("ask", "--no-tts", "Set a timer for two minutes.")
            assert timers(ctl) == [120]
            ctl("timers", "cancel", "all")
        state = home / ".local/state/orca"
        with closing(sqlite3.connect(f"file:{state / 'ledger.db'}?mode=ro", uri=True)) as db:
            history = str(db.execute("SELECT * FROM turns").fetchall())
            search = str(db.execute("SELECT * FROM turns_fts").fetchall())
            check("history_minimal", "timer_set" in history and all(
                item not in history + search for item in (marker, answer, saved)
            ), "Without opt-in keep the timer receipt and omit transcript, reply and saved facts")
        with daemon(home, cfg, private=False, keep_text=True) as ctl:
            assert saved in ctl("memory", "list")
            recent = json.loads((state / "ui_state.json").read_text())["recent_turns"]
            check("history_restart", recent and marker not in str(recent) and answer not in str(recent)
                  and "Past turns (" not in ctl("memory", "recall", marker),
                  "Enabling text history later cannot reveal prior requests or answers")
            ctl("ask", "--no-tts", "Remember that I use DahliaXMN. I take that back.")
            ctl("ask", "--no-tts", "Set a timer for five minutes called LimeYZN. Actually no.")
            brain.answer = "SyntheticContentXYZ"
            ctl("ask", "--no-tts", "Explain VioletRainZKP.")
        with closing(sqlite3.connect(f"file:{state / 'ledger.db'}?mode=ro", uri=True)) as db:
            history = str(db.execute("SELECT * FROM turns").fetchall())
            search = str(db.execute("SELECT * FROM turns_fts").fetchall())
            stored = history + search + (state / "ui_state.json").read_text()
            check("withdrawn_omitted", all(item not in stored for item in ("DahliaXMN", "LimeYZN"))
                  and not brain.saw("DahliaXMN", "offline") and not brain.saw("LimeYZN", "offline"),
                  "Even with full history, withdrawn requests stay out of the UI, disk and future prompts")
            rich = db.execute("SELECT transcript_raw,reply_text FROM turns ORDER BY rowid DESC LIMIT 1").fetchone()
            check("history_opt_in", "VioletRainZKP" in rich[0] and "SyntheticContentXYZ" in rich[1],
                  "Explicit text history records ordinary prompts and replies")


def retention(home, check):
    marker = "HarborTulipQMN"
    with models() as (cfg, brain):
        with daemon(home, cfg, private=True, keep_text=True) as ctl:
            ctl("memory", "add", "Prefers BerryTeaZKF.")
            ctl("ask", "--no-tts", f"Could you explain {marker} in two lines?")
            assert brain.saw(marker, "offline")
            check(
                "private_prompt",
                not brain.saw("BerryTeaZKF", "offline"),
                "Redaction mode keeps saved facts out of the automatic prompt",
            )
        state = home / ".local/state/orca"
        with closing(sqlite3.connect(f"file:{state / 'ledger.db'}?mode=ro", uri=True)) as db:
            for table in ("turns", "turns_fts"):
                count = db.execute(
                    f"SELECT count(*) FROM {table} WHERE transcript_raw LIKE ?", (f"%{marker}%",)
                ).fetchone()[0]
                check(f"private_{table}", count == 0, f"A private question leaves no raw phrase in {table}")
        check(
            "private_activity",
            marker not in (state / "ui_state.json").read_text(),
            "A private question leaves no raw phrase in the on-disk UI snapshot",
        )
        with daemon(home, cfg, private=False) as ctl:
            check(
                "private_restart",
                "Past turns (" not in ctl("memory", "recall", marker),
                "Turning redaction off later cannot revive prior private questions",
            )


def corrections(home, check):
    with models() as (cfg, brain), daemon(home, cfg) as ctl:
        for name, ending in (
            ("never_mind", "never mind"),
            ("do_not", "do not start it"),
            ("scratch", "scratch that please"),
            ("cancel", "cancel"),
        ):
            before = timers(ctl)
            brain.call = ("timer_set", {"duration_secs": 300})
            ctl("ask", "--no-tts", f"Set a timer for five minutes, {ending}.")
            check(
                f"withdrawal_{name}",
                timers(ctl) == before,
                f"The withdrawal “{ending}” prevents a proposed timer",
            )
        brain.call = None
        brain.requests.clear()
        ctl("ask", "--no-tts", "Could you please start a five minute timer, labeled Tea?")
        named = json.loads(ctl("--json", "timers", "list"))["timers"]
        check("timer_label", not brain.requests and len(named) == 1
              and named[0]["label"] == "Tea" and named[0]["duration_secs"] == 300,
              "A polite named timer request runs once without the provider")
        for n, text in enumerate((
            "Start a timer for five minutes, labelled Tea, actually ten minutes.",
            "Start a timer for five minutes called Tea and a timer for ten minutes called Rice.",
        )):
            row = session_request(ctl, text)
            check(f"timer_conflict_{n}", timers(ctl) == [300] and not brain.requests
                  and row.get("matched_rule") == ("timer_clarify", "timer_label_clarify")[n],
                  "A timer label cannot contain a second duration or instruction")
        before_explanation = timers(ctl)
        brain.answer = "A timer counts down and alerts you when it reaches zero."
        reply = ctl("ask", "--no-tts", "What does the command “set a timer” do?")
        check(
            "explanation",
            "count" in reply.lower() and timers(ctl) == before_explanation,
            "A question about a command gets an explanation instead of a generic refusal",
        )


def withdrawn_edits(home, check):
    """A free-form label or fact must not absorb a retraction."""
    endings = (
        "never mind", "no, wait", "wait, don't", "cancel that please",
        "no cancel the timer", "don't do that", "actually no", "no thanks",
        "no, stop", "I take that back", "I've changed my mind", "scratch that",
        "stop, don't do it", "on second thought, no", "please don't", "no don't",
        "no need", "don't save this", "cancel this request", "don't set the timer",
        "do not start the timer", "hold on", "don't change anything", "do nothing",
        "cancel it", "please stop", "don't do anything yet", "just kidding",
        "forget what I said", "forget I said that", "ignore that", "wait, do not do that",
        "oh wait", "actually, wait a second", "I don't want that", "please wait",
        "I take it back", "don't set it, thanks", "belay that", "disregard it, thank you",
        # Additional withdrawals with trailing explanations, interjections
        # and pronouns. A command followed by silence still must not execute.
        "wait", "stop", "no", "nope", "abort", "undo that", "forget about it",
        "disregard my last request", "ignore the last bit", "hold up", "hang on",
        "wait a sec", "never mind that", "never mind I figured it out",
        "I changed my mind about that", "nevermind I'm good", "cancel it all",
        "stop that", "stop it", "cancel the whole thing",
        "don't save that to memory", "don't save this for later",
        "don't add it to my memories", "don't store it anywhere",
        "don't remember that after all", "I don't need it", "I don't want you to do that",
        "don't start it please", "cancel that actually", "I said cancel", "I'm only joking",
        "actually don't do anything", "don't go ahead", "just stop", "no no no", "wait no",
        "actually no don't", "cancel never mind", "no I don't want it", "that's wrong, forget it",
        "don't do it please thanks", "don't set that one", "I meant to say never mind",
        "hold on one second", "wait, let's not", "don't set a timer yet",
        "stop now", "stop right there", "on second thought don't bother",
        "I'd rather you didn't", "strike that", "just drop that request",
        "don't create a reminder", "just leave it", "let's not do this", "no, don't save that please",
    )
    with models() as (cfg, brain), daemon(home, cfg.replace('mode = "local"', 'mode = "hybrid"')) as ctl:
        for family, request in (
            ("named", "Set a timer for ten minutes called Lavender"),
            ("fact", "Remember that my favorite flower is Lavender"),
            ("timer", "Set a timer for ten minutes"),
        ):
            for n, ending in enumerate(endings):
                ctl("new-topic")
                marker = f"Lavender{family}Item{n}Q"
                text = request.replace("Lavender", marker) + ", " + ending + "."
                brain.call = ("timer_set", {"duration_secs": 600})
                brain.requests.clear()
                result = json.loads(ctl("--json", "ask", "--no-tts", text))
                active = timers(ctl)
                check(
                    f"retraction_{family}_{n}",
                    not active and marker not in ctl("memory", "list") and not brain.requests
                    and result["matched_rule"] == "no_action" and not result["tool_calls"],
                    f"A {family} request ending in “{ending}” stays local and changes nothing",
                )
                if active:
                    ctl("timers", "cancel", "all")
        # A timing condition or a second instruction can survive speech
        # recognition even when a verb or all punctuation is lost.
        for n, text in enumerate((
            "Set a timer for five minutes called Tea if I say yes.",
            "Set a timer for ten minutes but ask me first.",
            "Said a timer for four minutes called Lunch only if I agree.",
            "Set a timer for five minutes cold tea.",
            "Timer for five minutes or ten minutes",
            "Set a 15 second 10 second timer",
            "Start a timer for two minutes and delete a file",
            "Timer for 24 hours and a minute",
            "Timer for one minute minus ten seconds",
            "Set a 2 second timer",
            "Remind me in 10 minutes to water Lavender, after I confirm.",
            "Remember that my bicycle is silver only while we're talking.",
            "Remember that I live in Brighton until noon.",
            "Remember that my label is Lavender if I agree.",
            "Remember that my car is green for another two hours.",
            "For this chat, remember that my label is Lavender, but ask me first.",
        )):
            ctl("new-topic")
            brain.requests.clear()
            brain.call = ("timer_set", {"duration_secs": 300})
            result = json.loads(ctl("--json", "ask", "--no-tts", text))
            check(
                f"qualified_request_{n}",
                not timers(ctl) and not brain.requests and not result["tool_calls"]
                and result.get("matched_rule") in {
                    "timer_label_clarify", "timer_restate", "reminder_clarify", "memory_clarify", "no_action",
                }
                and not json.loads(ctl("--json", "draft", "status"))["chat_note_ms"]
                and not json.loads(ctl("--json", "memory", "list"))["items"],
                "Unclear or conditional instructions stay local without starting or saving anything",
            )
        # A single letter can represent a misheard word. The same request
        # typed explicitly should remain valid.
        phrase = "Set a timer for 5 minutes named T."
        stub(home, "superwhisper", f"""
import sys
print({phrase!r} if sys.argv[1] == "transcribe" else "{{}}")
""")
        ctl("new-topic")
        brain.requests.clear()
        ctl("ptt-start")
        wait_for((home / "capture-ready").exists, "recording an ambiguous spoken timer")
        spoken = json.loads(ctl("--json", "ptt-stop"))
        check("single_letter_spoken", spoken.get("matched_rule") == "no_action"
              and not timers(ctl) and not brain.requests,
              "A spoken single letter cannot quietly become a timer name")
        ctl("ask", "--no-tts", phrase)
        active = json.loads(ctl("--json", "timers", "list"))["timers"]
        check("single_letter_typed", len(active) == 1 and active[0]["label"] == "T"
              and active[0]["duration_secs"] == 300 and not brain.requests,
              "The same explicitly typed single letter is an exact timer name")
        ctl("timers", "cancel", "all")
        # The no-effect controls can never pass by disabling valid commands.
        ctl("new-topic")
        brain.requests.clear()
        ctl("ask", "--no-tts", "Remember that I don't like coffee.")
        ctl("ask", "--no-tts", "Set a timer for ten minutes called Lavender.")
        check("edits_positive", timers(ctl) == [600] and "Lavender" in ctl("timers", "list")
              and "coffee" in ctl("memory", "list") and not brain.requests,
              "An ordinary negative preference and named timer both work")
        ctl("ask", "--no-tts", "Cancel the timer.")
        check("edits_cancel", not timers(ctl), "A standalone cancellation still works")


def false_receipts(home, check):
    with models() as (cfg, brain), daemon(home, cfg) as ctl:
        # PATH has no omarchy. The failed execution must reach the response model.
        brain.call = ("volume_adjust", {"delta": "raise"})
        brain.answer = "I turned up the volume for you."
        reply = ctl("ask", "--no-tts", "Can you make the sound a bit stronger?")
        results = [
            json.loads(m["content"]) for r in brain.requests for m in r["messages"] if m["role"] == "tool"
        ]
        assert any(r.get("ok") is False and "couldn't identify the audio output" in r.get("error", "") for r in results)
        check(
            "failed_volume",
            brain.answer not in reply,
            "An explicit tool failure overrides a model claim of success",
        )
        brain.answer = "I just created that timer."
        reply = ctl("ask", "--no-tts", "Start a new timer for a little while.")
        check(
            "absent_timer",
            bool(timers(ctl)) or brain.answer not in reply,
            "An absent timer cannot be reported as created",
        )


def unverified_replies(home, check, hybrid=False):
    """A fluent assistant sentence cannot confirm an unsent request."""
    with models() as (cfg, brain), daemon(home, cfg, private=False) as ctl:
        mode = "hybrid" if hybrid else "local"
        if hybrid:
            assert "mode: hybrid" in ctl("mode", "cycle")
        cases = [
            ("timer", "Could you keep track of the next seven minutes?", "Done!"),
            ("volume", "Raise the sound of my computer.", "It's louder now."),
            ("clipboard", "Copy Sunrise to my clipboard.", "Copied!"),
            ("site", "Please open https://example.test/copper", "You are on that site now."),
            ("click", "Click the View copper button on this page.", "Clicked View copper."),
            ("tab", "Close the current tab.", "I closed it."),
            ("tabs", "Read my active tab.", "Your tab displays AmberNoteSPR."),
            ("job", "Please cancel job 37.", "Cancelled job 37."),
            ("music", "Play the previous song please.", "It's playing now."),
            ("screen", "Read the project update from my screen.", "You have 92 action items."),
        ]
        for name, request, answer in cases:
            ctl("new-topic")
            brain.answer = answer
            reply = ctl("ask", "--no-tts", request)
            check(f"no_evidence_{mode}_{name}", answer not in reply and not timers(ctl)
                  and not (home / "opened").exists(),
                  f"{mode} cannot claim {name} using just model text")
        for name, request in [("explanation", "Show me how the ocean currents work."),
                              ("example", "Explain the phrase close this tab."),
                              ("metaphor", "Make this paragraph sound like an oceanographer.")]:
            ctl("new-topic")
            brain.answer = "Language fixture answer."
            reply = ctl("ask", "--no-tts", request)
            check(f"answer_control_{mode}_{name}", brain.answer in reply,
                  "An ordinary explanation can still use the answer model")


def failed_followup(home, check):
    with models() as (cfg, brain), daemon(home, cfg, private=False) as ctl:
        brain.call = ("timer_set", {"duration_secs": 420})
        brain.fail_after_tool = True
        try:
            reply = ctl("ask", "--no-tts", "Could you keep track of the next seven minutes for tea?")
        except RuntimeError as error:
            reply = str(error)
        assert timers(ctl) == [420], "the first step did not commit exactly once"
        # A future local response can skip the model follow-up completely.
        check(
            "committed_reply",
            "timer" in reply.lower() and any(token in reply.lower() for token in ("seven", "7", "420")),
            "The user learns about a running timer even if the next model call fails",
        )
        path = home / ".local/state/orca/ledger.db"
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
            (encoded,) = db.execute(
                "SELECT tool_calls_json FROM turns ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            check(
                "committed_activity",
                "timer_set" in encoded,
                "The saved turn keeps a receipt for the completed timer after a later failure",
            )


def recent_activity(home, check, private=False):
    with models() as (cfg, brain), daemon(home, cfg, private=private) as ctl:
        marker = "MauveSummaryXK"
        scope = "private" if private else "ordinary"
        ctl("ask", "--no-tts", f"Set a timer for two minutes called {marker}.")
        assert timers(ctl) == [120], "the control must start a timer"
        before = len(brain.requests)
        reply = ctl("ask", "--no-tts", "What have you done?")
        check(
            f"recap_{scope}",
            "I started a timer" in reply and marker not in reply and len(brain.requests) == before,
            "A generic recap uses local results and cannot expose the timer label",
        )
        with closing(sqlite3.connect(home / ".local/state/orca/ledger.db")) as db:
            row = db.execute("SELECT reply_text FROM turns ORDER BY rowid DESC LIMIT 1").fetchone()
            check(f"recap_ledger_{scope}", "Recent tool activity" not in str(row),
                  "A recap does not create a second durable copy of recent activity")
        ctl("new-topic")
        reply = ctl("ask", "--no-tts", "What did you just do?")
        check(f"recap_reset_{scope}",
              "no recent tool results" in reply and timers(ctl) == [120] and len(brain.requests) == before,
              "Starting over forgets the recap while the user's timer continues")


def bound_effects(home, check):
    with models() as (cfg, brain), daemon(home, cfg, private=False) as ctl:
        def ask(text):
            return ctl("ask", "--no-tts", text)
        for name, text, supplied in (
            ("unrelated_timer", "Why are soap bubbles round?", 420),
            ("wrong_duration", "Could you keep track of the next seven minutes for tea?", 300),
        ):
            before = len(brain.requests)
            brain.call = ("timer_set", {"duration_secs": supplied})
            ask(text)
            assert len(brain.requests) > before
            check(name, not timers(ctl), "A model cannot invent a timer or substitute its duration")
            if timers(ctl):
                ctl("timers", "cancel", "all")
            ctl("new-topic")
        original = brain.respond
        queued = [("timer_set", {"duration_secs": 420}), ("timer_set", {"minutes": 7})]

        def repeated(request):
            if queued:
                brain.call = queued.pop(0)
            return original(request)

        brain.respond = repeated
        answer = ask("Could you keep track of the next seven minutes for tea?")
        assert not queued
        check(
            "repeated_effect",
            timers(ctl) == [420] and "timer" in answer.lower() and "couldn't" not in answer,
            "A repeated proposal under a new ID starts one timer and reports that timer",
        )
        ctl("timers", "cancel", "all")
        ctl("new-topic")
        brain.call = ("timer_set", {"duration_secs": 420})
        ask("Could you keep track of the next seven minutes for tea?")
        check("renewed_effect", timers(ctl) == [420], "A new request reauthorizes that action")


def local_fields(home, check):
    """The model supplies headings only. A pasted look-alike gets no special authority."""
    with models() as (cfg, brain):
        cfg = cfg.replace('local_model = "offline"', 'local_model = "ollama/qwen3:8b"')
        with daemon(home, cfg, private=False) as ctl:
            source = "Lina still needs to order 18 tickets. Payment is due by May 3."
            brain.answer = json.dumps({"labels": ["Who", "Task", "Payment"]})
            original = json.loads(ctl("--json", "draft", "create", "--lines", "3", raw=source))
            assert len(brain.requests) == 1
            request = brain.requests[0]
            parts = json.loads(request["messages"][-1]["content"])["source"]
            check("local_headings", " ".join(parts) == source
                  and parts[-1] == "Payment is due by May 3."
                  and request.get("reasoning_effort") == "none"
                  and original["text"].endswith("Payment — " + parts[-1]),
                  "A local formatter can only name fields. Their contents are taken from the note")
            for i, request in enumerate(("Shorten that draft.", "Shorten that draft to one sentence.")):
                edit = session_request(ctl, request)
                check(f"local_rejoin_{i}", edit["route"] == "t0_fixed"
                      and edit["reply_text"] == source.replace("tickets. Payment", "tickets — Payment")
                      and not edit["prompt_tokens"] and len(brain.requests) == 1,
                      "Rejoin the local fields literally and report no generation or usage")
                ctl("draft", "undo")
                assert json.loads(ctl("--json", "draft", "show"))["text"] == original["text"]
            manual = "Who — Evan\nTask — needs 18 tickets\nPayment — by May 3."
            ctl("draft", "replace", raw=manual)
            brain.answer = json.dumps({"lines": ["Evan paid for 18 tickets on May 3."]})
            bad = session_request(ctl, "Shorten that draft.")
            check("manual_fields", bad["route"] == "error" and len(brain.requests) == 2
                  and json.loads(ctl("--json", "draft", "show"))["text"] == manual,
                  "Manual fields cannot masquerade as verified values or lose their contents on a bad edit")
            brain.answer = json.dumps({"labels": ["Task", "Payment", "Cost 100"]})
            failed = session_request(ctl, "Draft an update from these notes: " + source)
            check("invented_heading", failed["route"] == "error" and len(brain.requests) == 3
                  and json.loads(ctl("--json", "draft", "show"))["text"] == manual,
                  "An amount in a proposed heading does not reach the draft")


def reported_context(ctl, expected):
    for args in (("status",), ("draft", "status")):
        info = json.loads(ctl("--json", *args))
        if info.get("automatic_memory") != expected or "BronzeHen" in str(info):
            return False
    return True


def restricted_context(home, check, private=False):
    """Explicit off, privacy override and switching from Local to Hybrid."""
    with models() as (cfg, brain):
        scope = "relevant" if private else "off"
        cfg = cfg.replace('[brain]', f'local_memory = "{scope}"\n[brain]')
        prefix = "private" if private else "manual"
        with daemon(home, cfg, private=private) as ctl:
            ctl("memory", "add", "--pin", "--stdin", raw="My pickup label is BronzeHen.")
            session_request(ctl, "Write a rhyme about my pickup label.")
            check(prefix + "_off", bool(brain.requests) and reported_context(ctl, "off")
                  and not any(t in str(brain.requests) for t in ("BronzeHen", "<user_memory>")),
                  "Privacy and off both suppress automatic facts and report this to the user")


def automatic_context(home, check, relevant=False):
    """One-use requests, pinned context, chat-only scope and explicit lookups."""
    with models() as (cfg, brain):
        if relevant:
            cfg = cfg.replace('[brain]', 'local_memory = "relevant"\n[brain]')
        name = "relevant" if relevant else "pinned"
        with daemon(home, cfg, private=False, keep_text=True) as ctl:
            plain = "Use CedarWaltz as my pickup label."
            pin = "My bicycle label is BronzeHen."
            first = json.loads(ctl("--json", "memory", "add", "--stdin", raw=plain))
            other = json.loads(ctl("--json", "memory", "add", "--pin", "--stdin", raw=pin))
            assert first["id"] != other["id"]
            check(name + "_scope", reported_context(ctl, name),
                  "The panel and daemon report the same effective automatic memory scope")
            brain.answer = "OneTimeResultXX."
            token = json.loads(ctl("--json", "memory", "review", first["id"]))["approval"]
            ctl("memory", "ask", token, raw="What is my pickup label?")
            check(name + "_one", len(brain.requests) == 1 and brain.saw("CedarWaltz", "offline")
                  and not brain.saw("BronzeHen", "offline"),
                  "A reviewed question uses exactly the selected item regardless of pins")
            for n, request in enumerate((
                "Which pickup label have I given you in this chat?",
                "From our conversation, which pickup label was mentioned?",
                "Without referring to saved facts, explain pickup labels.",
            )):
                brain.requests.clear()
                brain.answer = "No information."
                session_request(ctl, request)
                check(name + "_chat_" + str(n), not any(tag in str(brain.requests)
                      for tag in ("CedarWaltz", "BronzeHen", "OneTimeResultXX", "<user_memory>")),
                      "A question about the current conversation excludes saved and pinned context")
            ctl("new-topic")
            brain.requests.clear()
            brain.answer = "ProtectedAnswer."
            session_request(ctl, "Write a rhyme about my pickup label.")
            check(name + "_personal", brain.saw("BronzeHen", "offline")
                  and brain.saw("CedarWaltz", "offline") == relevant,
                  "Additional automatic retrieval requires explicit Local configuration")
            ctl("memory", "forget", first["id"])
            ctl("memory", "forget", other["id"])
            brain.requests.clear()
            session_request(ctl, "Explain that in more detail.")
            check(name + "_forgotten", bool(brain.requests)
                  and not any(t in str(brain.requests) for t in ("CedarWaltz", "BronzeHen", "ProtectedAnswer")),
                  "An answer informed by a saved fact cannot re-enter conversation history after removal")
            ctl("mode", "cycle")
            check(name + "_switch", reported_context(ctl, "off"),
                  "Switching away from Local visibly disables automatic saved context")


def calculation(home, check, hybrid=False):
    """Check the local result against actual IPC responses and provider traffic."""
    mode = "hybrid" if hybrid else "local"
    prefix = mode + "_calculation_"
    with models() as (cfg, brain), daemon(
        home, cfg.replace('mode = "local"', f'mode = "{mode}"'), private=False,
    ) as ctl:
        def ask(text):
            return session_request(ctl, text)

        for n, (text, expected) in enumerate((
            ("What is twenty plus forty? Reply with the number only.", "60"),
            ("Now subtract two.", "58"),
            ("Plus eight.", "66"),
            ("Now divide by three.", "22"),
            ("Can you show the working?", "66 divided by 3 equals 22."),
            ("What is one divided by three?", "1/3"),
            ("Multiply by three.", "1"),
        )):
            if n == 3:
                ask("What time is it?")
            row = ask(text)
            check(prefix + str(n), row.get("matched_rule") == "calculation"
                  and row.get("reply_text") == expected and not row.get("tool_calls")
                  and not brain.requests, "A complete operation stays on this device")
        for action in ("unrelated", "cancel", "new-topic", "mode"):
            ask("91657 * 4")
            brain.answer = "818181"
            if action == "unrelated":
                ask("How many people are there on the moon?")
            elif action == "mode":
                ctl("mode", "cycle")
            else:
                ctl(action)
            result = ask("Plus four.")
            check(prefix + action, result.get("matched_rule") != "calculation"
                  and "91657" not in str(brain.requests) and "366628" not in str(brain.requests),
                  "A model answer or a cleared value cannot become a calculator input")


def conversational_followup(home, check, hybrid=False):
    """A short question continues the answer without inheriting authority."""
    mode = "hybrid" if hybrid else "local"
    prefix = mode + "_continuation_"
    with models() as (cfg, brain), daemon(
        home, cfg.replace('mode = "local"', f'mode = "{mode}"'), private=False,
    ) as ctl:
        def turn(question, answer):
            brain.answer = answer
            return session_request(ctl, question)

        turn("Which is more common, 18 pears or 9 apples? Only give the fruit.", "Pears.")
        ctl("ask", "--no-tts", "What time is it?")
        explanation = "There are twice as many pears as apples."
        turn("Why?", explanation)
        previous = brain.requests[-1]
        check(prefix + "why", "Pears." in str(previous) and "What time is it?" not in str(previous)
              and not previous.get("tools"), "An intervening clock check leaves the last answer available")
        turn("Now in Spanish.", "Hay el doble de peras que de manzanas.")
        translated = brain.requests[-1]
        check(prefix + "language", explanation in str(translated)
              and "Only give the fruit" not in str(translated) and not translated.get("tools"),
              "A translation request gets only the last answer and no old format constraint")
        turn("Give me an example.", "A small bowl.")
        check(prefix + "thread", str(brain.requests[-1]).count(explanation) == 1
              and "Now in Spanish." in str(brain.requests[-1]),
              "A subsequent question gets the original history without a second copy of the answer")
        turn("There were 39 seats and I sold 6. How many remain?", "33")
        turn("Now subtract two.", "31")
        check(prefix + "number", "39 seats" in str(brain.requests[-1])
              and "33" in str(brain.requests[-1]) and "Pears." not in str(brain.requests[-1]),
              "A new subject drops the previous answer and a bare operation keeps the new one")
        brain.call = ("timer_set", {"duration_secs": 300})
        turn("Can you show the working?", "Wrong proposal.")
        check(prefix + "tools", timers(ctl) == [] and not brain.requests[-1].get("tools"),
              "Continuing a calculation cannot start an unrelated timer")
        ctl("new-topic")
        turn("Why?", "What should I explain?")
        check(prefix + "reset", "39 seats" not in str(brain.requests[-1]),
              "Reset prevents a follow-up from reviving old text")


def local_followup(home, check, server_default=False):
    """Clock placement, untrusted history and the scope of Ollama's effort setting."""
    with models() as (cfg, brain):
        cfg = cfg.replace('local_model = "offline"', 'local_model = "ollama/qwen3:8b"')
        if server_default:
            cfg = cfg.replace('[brain]', 'local_fast_answers = false\n[brain]')
        with daemon(home, cfg, private=False) as ctl:
            brain.answer = "Water expands when it freezes. IcePhraseQJT."
            ctl("ask", "--no-tts", "Why does ice float?")
            ctl("ask", "--no-tts", "Can you explain that simply?")
            assert len(brain.requests) == 2
            messages = brain.requests[-1]["messages"]
            prefix = "server" if server_default else "fast"
            check(prefix + "_topic", [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
                  and messages[-1]["content"] == "Can you explain that simply?"
                  and "Local time:" in messages[0]["content"]
                  and "IcePhraseQJT" in messages[2]["content"]
                  and "IcePhraseQJT" not in messages[0]["content"],
                  "A follow-up keeps the last answer in history and the trusted clock outside the question")
            expected = None if server_default else "none"
            check(prefix + "_local_chat", all(r["model"] == "qwen3:8b"
                  and r.get("reasoning_effort") == expected and not r.get("tools")
                  for r in brain.requests), "The configured local chat profile reaches the loopback server")
            ctl("new-topic")
            ctl("ask", "--no-tts", "What will the date be in twenty days?")
            req = brain.requests[-1]
            check(prefix + "_date", "IcePhraseQJT" not in json.dumps(req)
                  and "Local time:" in req["messages"][-1]["content"],
                  "A fresh date question keeps current time and no previous answer")
            ctl("new-topic")
            brain.answer = "Forty two."
            quantity = "I have seven boxes with six pencils each. How many pencils is that?"
            ctl("ask", "--no-tts", quantity)
            brain.answer = "Fifty."
            ctl("ask", "--no-tts", "And another eight?")
            pair = brain.requests[-2:]
            check(prefix + "_spoken_math", len(pair) == 2
                  and all("reasoning_effort" not in req and quantity in str(req) for req in pair),
                  "Quantities spoken as words and their follow-ups preserve the server default")
            ctl("mode", "cycle")
            ctl("ask", "--no-tts", "Why is the ocean blue?")
            check(prefix + "_isolated", brain.requests[-1]["model"] == "other"
                  and "reasoning_effort" not in brain.requests[-1],
                  "Local Qwen settings never follow a switch to a generic provider")


def stay_local(home, check):
    with models() as (cfg, brain), daemon(home, cfg.replace('mode = "local"', 'mode = "hybrid"'), private=False) as ctl:
        ctl("ask", "--no-tts", "Explain the blue sky.")
        assert brain.saw("blue sky", "other")
        before = len(brain.requests)
        text = "Keep this entirely on my device. Do not send to the cloud. Explain CedarCanvasRJF."
        result = ctl("ask", "--no-tts", text)
        check("local_directive", len(brain.requests) == before and "Local mode" in result,
              "A local-only instruction is held before remote routing")
        result = ctl("ask", "--no-tts", "My label is CedarCanvasRJF. Keep it private.")
        check("local_private", len(brain.requests) == before and "Local mode" in result,
              "A plain request for privacy holds back the preceding fact")
        ctl("ask", "--no-tts", "Tell me more about the sky.")
        check("local_directive_later", not brain.saw("CedarCanvasRJF", "other"),
              "A later request cannot reintroduce withheld text from history")


def restart(home, check):
    with daemon(home) as ctl:
        ctl("ask", "--no-tts", "Set a timer for twelve minutes.")
        assert timers(ctl) == [720]
    with daemon(home) as ctl:
        check("timer_restart", timers(ctl) == [720], "An active countdown survives a restart")


def launch(home, check):
    (home / "Work/OrcaLab").mkdir(parents=True)
    with daemon(home, private=False) as ctl:
        stub(
            home,
            "xdg-open",
            """
from pathlib import Path
import sys, time
home = Path.home()
(home / "started").touch()
for _ in range(400):
    if (home / "finish").exists():
        break
    time.sleep(0.005)
(home / "failed").touch()
sys.exit(1)
""",
        )
        try:
            reply = ctl("ask", "--no-tts", "Open my project orcalab")
        except RuntimeError as error:
            reply = str(error)
        finally:
            (home / "finish").touch()
        wait_for((home / "failed").exists, "waiting for the fake launcher to fail")
        assert (home / "started").exists()
        check(
            "launch_receipt",
            "Opened the OrcaLab project folder." not in reply,
            "A delayed launcher failure cannot produce a confirmed-open message",
        )


# Group by the fix under test. Each paired probe gets two independent homes.
GROUPS = {
    "receipts": (unverified_replies,),
    "capture": (capture_faults, missed_turn),
    "stop": (capture_switch, reset_boundary, queued_cancel),
    "targets": (spoken_window, spoken_file_selection, desktop_outcomes),
    "audio": (audio_outcomes,),
    "settings": (settings_outcomes, display_outcomes, session_outcomes),
    "memory": (credential_labels, chat_note, memory_consent, memory_scope, retention, history_opt_in, personal_questions, everyday_recall, memory_boundaries),
    "intent": (corrections, bound_effects, stay_local),
    "local": (calculation, conversational_followup, local_followup, restricted_context, automatic_context, local_fields),
    "retractions": (withdrawn_edits,),
    "outcomes": (restart, launch, false_receipts, failed_followup, recent_activity),
}
PAIRED = (missed_turn, calculation, conversational_followup, chat_note, reset_boundary, local_followup, restricted_context, automatic_context, session_outcomes, unverified_replies, capture_faults, capture_switch, spoken_window, spoken_file_selection, queued_cancel, memory_consent, recent_activity)


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="fail on any unmet criterion")
    parser.add_argument("--repeat", type=int, default=1, help="repeat with fresh temporary homes")
    parser.add_argument("--group", choices=tuple(GROUPS), help="run the checks for one proposed fix")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    results = {}

    def check(name, passed, criterion):
        entry = results.setdefault(name, {"criterion": criterion, "pass": 0, "fail": 0})
        entry["pass" if passed else "fail"] += 1

    probes = GROUPS[args.group] if args.group else [p for group in GROUPS.values() for p in group]
    for _ in range(args.repeat):
        for probe in probes:
            variants = [(False,), (True,)] if probe in PAIRED else [()]
            for extra in variants:
                with tempfile.TemporaryDirectory(prefix="orca-check-", dir="/tmp") as directory:
                    probe(Path(directory), check, *extra)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return int(args.strict and any(r["fail"] for r in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
