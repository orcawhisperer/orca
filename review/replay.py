"""Replay Orca review scenarios. Run after cargo build --locked --bins.

Exercise the real daemon and CLI against isolated stubs. Any failed expectation
exits nonzero. No model credentials or desktop session needed.
"""

import json
import os
import re
import select
import socket
import sqlite3
import stat
import subprocess
import tempfile
import threading
import time
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


BIN = Path(os.environ.get("ORCA_REPLAY_BIN", Path(__file__).resolve().parents[1] / "target" / "debug")).resolve()
CONFIG = """\
[tts]
engine = "noop"
[audio]
chimes_enabled = false
duck_on_listen = false
[asr]
backend = "superwhisper"
[jobs]
enabled = false
[events]
crash_triage_enabled = false
[browser]
enabled = false
[duplex]
barge_in_enabled = false
auto_followup_on_question = false
[decisions]
enabled = false
[files]
roots = ["~/Documents"]
watch_enabled = false
[ledger]
privacy_mode = true
"""


def wait_for(ready, description):
    deadline = time.monotonic() + 5
    while not ready():
        if time.monotonic() > deadline:
            raise TimeoutError(description)
        time.sleep(0.01)


def stub(home, name, code):
    path = home / "bin" / name
    path.write_text("#!/usr/bin/python3\n" + code)
    path.chmod(0o700)


def audio_devices(home, *, label_sink=False):
    """Named virtual devices. Only physical state changes count as effects."""
    (home / "sink").write_text("headphones")
    (home / "source").write_text("mic")
    (home / "levels").write_text("19661 32768")
    (home / "mic.mute").write_text("1")
    (home / "headphones.mute").write_text("1")
    (home / "speakers.mute").write_text("0")
    if label_sink:
        (home / "label-sink").touch()
    stub(home, "omarchy", """
from pathlib import Path
import sys
home = Path.home()
if sys.argv[1:] == ["audio", "output", "sink"]:
    print((home / "sink").read_text())
elif sys.argv[1:4] == ["audio", "output", "volume"] or sys.argv[1:4] == ["audio", "input", "mute"]:
    (home / "blind-toggle").touch()
    raise SystemExit(1)
""")
    stub(home, "pactl", """
from pathlib import Path
import os, sys, time
home = Path.home()
cmd = sys.argv[1]
if cmd == "get-default-source":
    print((home / "source").read_text())
    raise SystemExit(0)
device = sys.argv[2]
assert device in ("headphones", "speakers", "mic")
assert os.getenv("LC_ALL") == "C"
mute = home / (device + ".mute")
volumes = home / "levels"
old = [int(n) for n in volumes.read_text().split()]
if cmd.startswith("get-") and (home / "reroute").exists():
    (home / "sink").write_text("speakers")
    (home / "source").write_text("second_mic")
if cmd.startswith("get-") and (home / "unknown").exists():
    print("Unknown")
    raise SystemExit(0)
# Hold the read before the write. A second request can cancel an
# in-flight setter immediately, so the write cannot serve as a queue barrier.
if cmd == "get-sink-volume" and (home / "hold-audio").exists():
    (home / "blocked").touch()
    for _ in range(800):
        if (home / "resume").exists():
            break
        time.sleep(.005)
    else:
        (home / "timeout").touch()
if cmd == "get-sink-volume":
    print("Volume: " + ", ".join(f"ch{i}: {n} / {round(n * 100 / 65536)}%" for i, n in enumerate(old)))
elif cmd in ("get-source-mute", "get-sink-mute"):
    print("Mute: yes" if mute.read_text() == "1" else "Mute: no")
elif cmd.startswith("set-"):
    with (home / "writes").open("a") as events:
        print(*sys.argv[1:], file=events)
    if (home / "ignore-write").exists():
        raise SystemExit(0)
    if cmd == "set-sink-volume":
        levels = list(map(int, sys.argv[3:]))
        volumes.write_text(" ".join(sys.argv[3:]))
        with (home / "volume").open("a") as events:
            label = device + " " if (home / "label-sink").exists() else ""
            print(label + ("raise" if max(levels) > max(old) else "lower"), file=events)
    else:
        assert cmd == ("set-source-mute" if device == "mic" else "set-sink-mute")
        assert sys.argv[3] in {"1", "0"}
        mute.write_text(sys.argv[3])
else:
    raise SystemExit(1)
""")


@contextmanager
def daemon(home, extra_config="", *, default_tts=False, kokoro=False, private=True, controls=False,
           runtime=None, config_template=None, keep_text=False, session_bus=None, tiny=False):
    # Only the stubs are on PATH. The daemon and client share a private socket.
    runtime = runtime or home
    runtime.mkdir(mode=0o700, exist_ok=True)
    env = dict(HOME=str(home), XDG_RUNTIME_DIR=str(runtime),
               PATH=str(home / "bin"), RUST_LOG="orca=info,orca::timing=debug")
    config = home / ".config/orca/config.toml"
    config.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    base = CONFIG if config_template is None else config_template
    if tiny:
        env["OMARCHY_TINY"] = "1"
    if session_bus:
        env["DBUS_SESSION_BUS_ADDRESS"] = session_bus
    if default_tts or kokoro:
        base = base.replace('engine = "noop"', "")
    if controls:
        env["HYPRLAND_INSTANCE_SIGNATURE"] = "orca-test"
        base = base.replace("[browser]\nenabled = false", "[browser]\nenabled = true")
    if keep_text:
        base = base.replace("[ledger]", "[ledger]\nsave_turn_text = true")
    if not private:
        base = base.replace("privacy_mode = true", "privacy_mode = false")
    config.write_text(base + extra_config)
    config.chmod(0o600)
    (home / "bin").mkdir(exist_ok=True)
    if kokoro:
        for program in ("python3", "espeak-ng"):
            (home / "bin" / program).symlink_to((Path("/usr/bin") / program).resolve(strict=True))
    (home / "Documents").mkdir(exist_ok=True)
    stub(home, "hyprctl", "pass")
    for launcher in ("uwsm-app", "xdg-open"):
        stub(home, launcher, """
import sys
from pathlib import Path
with (Path.home() / "opened").open("a") as log:
    print(sys.argv[-1], file=log)
""")
    stub(home, "pw-record", r"""
import array, fcntl, os, signal, termios, time
from pathlib import Path
# Signal once the daemon has read half a second of whole 512-sample frames.
# The parent stops this process, exactly as it would stop pw-record.
pcm = memoryview(b"\x33\x10" * (16 * 512))
while pcm:
    pcm = pcm[os.write(1, pcm):]
remaining = array.array("i", [0])
while True:
    fcntl.ioctl(1, termios.FIONREAD, remaining)
    if not remaining[0]:
        break
    time.sleep(0.001)
(Path.home() / "recorder-pid").write_text(str(os.getpid()))
(Path.home() / "capture-ready").touch()
signal.pause()
""")
    stub(home, "superwhisper", """
import os, sys, time
from pathlib import Path
if sys.argv[1] == "transcribe":
    Path.home().joinpath("asr-pid").write_text(str(os.getpid()))
    Path.home().joinpath("transcribing").write_text(sys.argv[2])
    for _ in range(800):
        if Path.home().joinpath("resume").exists():
            print("what time is it" if (Path.home() / "benchmark").exists()
                  else "set a timer for five minutes")
            break
        time.sleep(0.01)
else:
    print("{}")
""")

    def ctl(*args, background=False, raw=None):
        process = subprocess.Popen(
            [BIN / "orca-ctl", *args], env=env, cwd=home, text=True,
            stdin=subprocess.PIPE if raw is not None else None,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        if background:
            return process
        output = process.communicate(input=raw, timeout=10)[0]
        if process.returncode:
            raise RuntimeError(output)
        return output.strip()

    log = home / "daemon.log"
    with log.open("w") as stream, subprocess.Popen(
        [BIN / "orcad", "--no-wake", "--no-notifications"], cwd=home,
        env=env, stdout=stream, stderr=subprocess.STDOUT,
    ) as process:
        try:
            def ready():
                # A daemon killed during the previous run leaves a stale socket.
                if process.poll() is not None:
                    return True
                with socket.socket(socket.AF_UNIX) as probe:
                    return probe.connect_ex(str(runtime / "orca.sock")) == 0

            wait_for(ready, "waiting for daemon")
            if process.poll() is not None:
                raise RuntimeError(log.read_text())
            ctl.daemon = process
            yield ctl
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()


def timelines(log):
    """Read only the closed timing format. Any extra payload fails the replay."""
    requests = {}
    for line in log.splitlines():
        if "orca_timing " not in line:
            continue
        payload = re.sub(r"\x1b\[[0-9;]*m", "", line.split("orca_timing ", 1)[1]).strip()
        event = re.fullmatch(r"([a-f0-9-]{36}) ([A-Za-z]+) ([0-9]+)", payload)
        if not event:
            raise ValueError("unexpected content in timing event")
        request, name, offset = event.groups()
        requests.setdefault(request, []).append((name, int(offset)))
    return requests


def voice_and_files(home):
    names = ["resume-alpha.txt", "resume-bravo.txt"]
    with daemon(home) as ctl:
        marker = home / "transcribing"
        recordings = set()
        for start, stop, interrupt in [
            ("ptt-start", "ptt-stop", "cancel"),
            ("ptt-toggle", "ptt-toggle", "cancel"),
            ("ptt-start", "ptt-stop", "ptt-start"),
        ]:
            marker.unlink(missing_ok=True)
            (home / "resume").unlink(missing_ok=True)
            ready = home / "capture-ready"
            ready.unlink(missing_ok=True)
            ctl(start)
            wait_for(ready.exists, "waiting for the recorder pipe to drain")
            with ctl(stop, background=True) as stopped:
                try:
                    wait_for(lambda: marker.exists() and marker.stat().st_size,
                             "waiting for transcription")
                    recording = Path(marker.read_text())
                    assert recording.is_relative_to(home), recording
                    assert stat.S_IMODE(recording.stat().st_mode) == 0o600
                    assert recording not in recordings
                    recordings.add(recording)
                    response = ctl(interrupt)
                    assert "Nothing active" not in response, response
                    output = stopped.communicate(timeout=3)[0].strip()
                    assert output == "Cancelled.", output
                    assert not recording.exists(), recording
                    if interrupt == "ptt-start":
                        assert "recording" in ctl("cancel")
                finally:
                    (home / "resume").touch()
            timers = json.loads(ctl("--json", "timers", "list"))["timers"]
            assert not timers, timers
            assert not list(home.rglob("ptt*.wav"))
            print(f"PASS {start} / {interrupt} during ASR, zero timers or recordings")

        for phrase in ("Could you tell me the time?", "What's the time right now?"):
            assert "route=t0_fixed:time_now" in ctl("ask", "--no-tts", phrase)
        answer = ctl("ask", "--no-tts", "Could you set a five-minute timer?")
        assert "Timer set for 5 minutes." in answer, answer
        assert len(json.loads(ctl("--json", "timers", "list"))["timers"]) == 1
        print("PASS polite time questions and a five-minute timer without a model")
        for name in names:
            (home / "Documents" / name).write_text("Synthetic document")
        ctl("files", "reindex")
        answer = ctl("ask", "find my resume")
        assert "[redacted in privacy mode]" in answer, answer
        selection = ctl("ask", "--no-tts", "open the first one")
        assert "route=t0_fixed:file_pick" in selection, selection
        opened = home / "opened"
        wait_for(lambda: opened.exists() and opened.stat().st_size, "waiting for stub opener")
        paths = opened.read_text().splitlines()
        assert len(paths) == 1 and Path(paths[0]) in [home / "Documents" / n for n in names], paths
        assert "[redacted in privacy mode]" in selection, selection
        print("PASS file selection reached the stub opener locally")
    log = (home / "daemon.log").read_text()
    requests = timelines(log)
    interrupted = [events for events in requests.values() if "AsrStart" in dict(events)]
    assert len(interrupted) == 3, interrupted
    for events in interrupted:
        assert [name for name, _ in events] == [
            "CaptureStart", "Release", "CaptureStopped", "AsrStart", "Cancel", "AsrEnd"
        ], events
        offsets = [offset for _, offset in events]
        assert offsets == sorted(offsets), offsets
    print("PASS three distinct monotonic request traces through cancellation")
    state = (home / ".local/state/orca/ui_state.json").read_text()
    db = home / ".local/state/orca/ledger.db"
    with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as ledger:
        stored = ledger.execute("SELECT reply_text, error_text, tool_calls_json FROM turns").fetchall()
        assert len(stored) >= 5
    for name in names:
        assert name not in log and name not in state and name not in str(stored), name
    print("PASS no synthetic filenames in logs, UI state or stored replies")


def foreground_controls(home):
    """Run the CLI through the daemon into isolated compositor and extension sockets."""
    path = home / "hypr/orca-test/.socket.sock"
    path.parent.mkdir(parents=True)
    window = dict(address="0x1f", mapped=True, title="fixture.mp4", **{"class": "omaview"})
    commands = []
    stopped = threading.Event()

    def compositor():
        while not stopped.is_set():
            if not select.select([server], [], [], 0.1)[0]:
                continue
            with server.accept()[0] as conn:
                command = conn.recv(4096).decode()
                reply = {"j/activewindow": window, "j/activeworkspace": {"id": 3},
                         "j/clients": []}.get(command)
                if command.startswith("dispatch hl.dsp."):
                    commands.append(command)
                conn.sendall((json.dumps(reply) if reply is not None else "ok").encode())

    with socket.socket(socket.AF_UNIX) as server:
        server.bind(str(path))
        server.listen()
        worker = threading.Thread(target=compositor, daemon=True)
        worker.start()
        try:
            with daemon(home, controls=True) as ctl:
                for text, expected in [
                    ("Close the video player.", "Closed the video player."),
                    ("Press Escape", "Sent Escape."),
                    ("Can you close the current window?", "Closed the window."),
                ]:
                    answer = ctl("ask", "--no-tts", text)
                    assert expected in answer, answer
                close = 'dispatch hl.dsp.window.close({ window = "address:0x1f" })'
                escape = 'dispatch hl.dsp.send_shortcut({ mods = "", key = "Escape", window = "address:0x1f" })'
                assert commands == [close, escape, close], commands
                print("PASS native video, explicit Escape and window close target the focused address once")

                window["class"] = "brave-origin"
                fixture = Path(__file__).resolve().parents[1] / "tests/fixtures/contracts/browser_bridge_envelopes.json"
                hello = json.loads(fixture.read_text())["envelopes"]["hello"]
                with socket.socket(socket.AF_UNIX) as bridge:
                    bridge.settimeout(5)
                    bridge.connect(str(home / "orca/browser.sock"))
                    bridge.sendall((json.dumps(hello) + "\n").encode())
                    wait_for(lambda: json.loads(ctl("--json", "browser", "status"))["connected"], "test extension")
                    with bridge.makefile("rb") as reader:
                        for words, expected in [("Close the video", "close_video"),
                                                ("Close the YouTube video", "close_youtube_video")]:
                            with ctl("ask", "--no-tts", words, background=True) as proc:
                                while True:
                                    req = json.loads(reader.readline())
                                    if req["type"] == "get_active_tab":
                                        result = {"tab": {"tab_id": 7, "window_id": 1, "active": True,
                                                          "url": "https://www.youtube.com/watch?v=fixture"}}
                                    else:
                                        assert req["type"] == "tab_control" and req["action"] == expected, req
                                        assert req.get("tab_id") is None and not req["force_pinned"]
                                        result = {"action": expected, "tab_id": 7, "closed_origin": "https://www.youtube.com"}
                                    ack = dict(v=1, type="response", id=req["id"], ok=True, result=result)
                                    bridge.sendall((json.dumps(ack) + "\n").encode())
                                    if req["type"] == "tab_control":
                                        break
                                output = proc.communicate(timeout=5)[0]
                                assert proc.returncode == 0 and "Closed the video tab." in output, output
                assert commands == [close, escape, close], commands
                print("PASS video tab close only uses the guarded player operation, never the browser window")
        finally:
            stopped.set()
            worker.join(timeout=1)


def project_aliases(home):
    root = home / "Work"
    for name in ("vel", "vel-a-plus", "vel-site"):
        (root / name).mkdir(parents=True)
    (root / "escape").symlink_to(home)
    with daemon(home, '\n[jobs.project_aliases]\nwhale = "vel"\nwell = "vel"\nbel = "vel"\nbeil = "vel"\n') as ctl:
        opened = home / "opened"
        for spoken in ("whale", "well", "B E L", "B E I L", "V E L", "vel site"):
            reply = ctl("ask", "--no-tts", f"Open my project {spoken}")
            assert "project_open" in reply or "project folder" in reply, reply
        expected = [str(root / "vel")] * 5 + [str(root / "vel-site")]
        assert opened.read_text().splitlines() == expected, opened.read_text()
        (root / "well").mkdir()
        for name, expected_error in [("well", "More than one project"), ("escape", "couldn't find"), ("vel copy", "couldn't find")]:
            try:
                ctl("ask", "--no-tts", f"Open my project {name}")
            except RuntimeError as error:
                assert expected_error in str(error) and "project_open" in str(error), error
            else:
                raise AssertionError(f"Expected a rejected project name: {name}")
        assert opened.read_text().splitlines() == expected
        print("PASS project speech aliases, explicit variants, ambiguous names and symlink refusal")


def dialogue(home):
    with daemon(home, private=False) as ctl:
        def ask(text):
            return ctl("ask", "--no-tts", text)

        assert "route=t0_fixed:timer_clarify" in ask("set a timer for ten")
        assert not json.loads(ctl("--json", "timers", "list"))["timers"]
        assert "route=t0_fixed:timer_set" in ask("Set a timer for ten… actually, five minutes.")
        assert "route=t0_fixed:timer_clarify" in ask("timer for 10 actually five minutes and open a file")
        timers = json.loads(ctl("--json", "timers", "list"))["timers"]
        assert [t["duration_secs"] for t in timers] == [300], timers
        print("PASS one corrected 300-second timer, incomplete and compound requests had no effect")
        assert json.loads(ctl("--json", "thread")) == {
            "kind": "thread", "post_draft": None, "turns": 0, "remaining_ms": 0
        }
        assert "timer_clarify" in ask("Set a timer for ten")
        assert "route=t0_fixed:timer_set" in ask("Minutes, please")
        assert "timer_clarify" in ask("Start a timer")
        assert "route=t0_fixed:timer_set" in ask("A minute and a half.")
        # No model is configured. An unresolved fragment may return a CLI
        # error. Check independently that it never starts another countdown.
        for boundary in ("repeat", "cancel", "new-topic", "unrelated"):
            if boundary != "repeat":
                assert "timer_clarify" in ask("set a timer for five")
                if boundary == "unrelated":
                    assert "time_now" in ask("What time is it?")
                else:
                    ctl(boundary)
            try:
                ask("Minutes.")
            except RuntimeError as err:
                assert "timer_set" not in str(err)
        timers = json.loads(ctl("--json", "timers", "list"))["timers"]
        assert sorted(t["duration_secs"] for t in timers) == [90, 300, 600], timers
        print("PASS one-shot timer clarification, unit replies, cancellation and reset")

        audio_devices(home, label_sink=True)
        sink = home / "sink"
        assert "volume_down" in ask("Make it a little quieter.")
        assert "volume_down" in ask("A little more.")
        sink.write_text("speakers")
        assert "volume_clarify" in ask("A little more.")
        assert "volume_up" in ask("Make it a little louder.")
        assert "time_now" in ask("What time is it?")
        assert "volume_clarify" in ask("A bit more")
        assert (home / "volume").read_text().splitlines() == [
            "headphones lower", "headphones lower", "speakers raise"
        ]
        print("PASS one relative volume follow-up, no adjustment after device or topic change")

        docs = [home / "Documents" / f"resume-{name}.txt" for name in ("alpha", "bravo")]
        for doc in docs:
            doc.write_text("test")
        ctl("files", "reindex")
        opened = home / "opened"
        phrase = "The second one."
        assert "file_pick_unavailable" in ask(phrase)
        first = ask("find my resume")
        assert "Which one should I open?" in first, first
        second = max(docs, key=lambda path: first.index(path.name))
        assert "route=t0_fixed:file_pick " in ask(phrase)
        wait_for(lambda: opened.exists() and opened.stat().st_size, "waiting for second file")
        assert "file_pick_unavailable" in ask(phrase)
        for interruption in ("What time is it?", "Don’t open it.", "What happens if I say ‘close the tab’?"):
            assert "Which one should I open?" in ask("find my resume")
            assert "route=t0_fixed:" in ask(interruption)
            assert "file_pick_unavailable" in ask(phrase)
        assert "Which one should I open?" in ask("find my resume")
        second.write_text("changed after listing")
        assert "file_pick_unavailable" in ask(phrase)
        assert opened.read_text().splitlines() == [str(second)]
        print("PASS bare selection opened the second match once, skipped stale and changed files")


def crash_recovery(home):
    def crash_during(ctl, pid_file):
        # The pidfd pins the exact helper across a forced exit and possible PID reuse.
        fd = os.pidfd_open(int((home / pid_file).read_text()))
        try:
            watcher = select.poll()
            watcher.register(fd, select.POLLIN)
            assert not watcher.poll(0), "helper already exited"
            ctl.daemon.kill()
            ctl.daemon.wait(timeout=3)
            assert watcher.poll(3000), f"{pid_file} survived daemon crash"
        finally:
            os.close(fd)

    ready = home / "capture-ready"
    with daemon(home) as ctl:
        ctl("ptt-start")
        wait_for(ready.exists, "waiting for recorder")
        crash_during(ctl, "recorder-pid")
        assert not list(home.rglob("ptt*.wav"))
    ready.unlink()
    with daemon(home) as ctl:
        ctl("ptt-toggle")
        wait_for(ready.exists, "waiting for toggle capture")
        marker = home / "transcribing"
        with ctl("ptt-toggle", background=True) as stopping:
            wait_for(lambda: marker.exists() and marker.stat().st_size, "waiting for ASR")
            recording = Path(marker.read_text())
            assert recording.is_relative_to(home)
            unrelated = recording.with_name("ptt-" + "a" * 32 + ".wav")
            unrelated.write_bytes(b"user file")
            unrelated.chmod(0o600)
            crash_during(ctl, "asr-pid")
            stopping.communicate(timeout=3)
            assert recording.is_file() and recording.with_suffix(".orca-ptt").is_file()
    with daemon(home) as ctl:
        assert not recording.exists() and not recording.with_suffix(".orca-ptt").exists()
        assert unrelated.read_bytes() == b"user file"
        assert "route=t0_fixed:time_now" in ctl("ask", "--no-tts", "What time is it?")
        assert not json.loads(ctl("--json", "timers", "list"))["timers"]
        (home / "bin/pw-record").unlink()
        with ctl("ptt-start", background=True) as missing:
            output = missing.communicate(timeout=3)[0]
            assert "failed to start push-to-talk" in output, output
        assert "Nothing active" in ctl("cancel")
    print("PASS crash during capture and ASR, safe cleanup, restart and missing recorder")


def missing_speech_models(home):
    name = "resume-private-fallback.txt"
    with daemon(home, default_tts=True) as ctl:
        (home / "Documents" / name).write_text("Synthetic document")
        ctl("files", "reindex")
        assert "[redacted in privacy mode]" in ctl("ask", "find my resume")
        assert "noop" in ctl("status").lower()
        with ctl("test-voice", background=True) as sound:
            assert "unavailable" in sound.communicate(timeout=3)[0]
            assert sound.returncode != 0
        assert not (home / "capture-ready").exists()
        checks = json.loads(ctl("doctor", "--live", "--json"))["checks"]
        results = {c["name"]: c["status"] for c in checks}
        assert results["Voice output"] == "warn" and results["Browser"] == "info", results
        assert results["Shortcuts"] == "warn" and results["Microphone"] == "warn", results
        print("PASS live checks report missing local speech, devices and bindings without capture")
    assert name not in (home / "daemon.log").read_text()
    print("PASS automatic speech fallback kept the filename out of logs")


def switch_during_tool(home, *, initial="hybrid", private=True):
    to_local = initial == "hybrid"
    started, switched = threading.Event(), threading.Event()
    rounds = []

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, body, mime):
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(b'{"data":[{"id":"before"},{"id":"after"}]}', "application/json")

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            rounds.append((request["model"], switched.is_set(), request["messages"][-1]["role"]))
            if len(rounds) == 1:
                started.set()
                if not switched.wait(8):
                    return
                call = dict(index=0, id="call_t", type="function",
                            function=dict(name="timer_list", arguments="{}"))
                delta, finish = dict(role="assistant", tool_calls=[call]), "tool_calls"
            else:
                delta, finish = dict(role="assistant", content="Timers checked."), "stop"
            payload = json.dumps(dict(choices=[dict(index=0, delta=delta, finish_reason=finish)]))
            try:
                self.reply(f"data: {payload}\n\ndata: [DONE]\n\n".encode(), "text/event-stream")
            except (BrokenPipeError, ConnectionResetError):
                pass  # A corrected daemon may cancel the original HTTP request.

    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/v1"
        config = f"""[runtime]
mode = "{initial}"
local_base_url = "{url}"
local_model = "after"
[brain]
provider = "openai_compatible"
base_url = "{url}"
api_key = "unused"
model = "before"
"""
        try:
            with daemon(home, config, private=private, keep_text=True) as ctl:
                for phrase in ("Don’t open it.", "What happens if I say ‘close the tab’?",
                               "Please don't set a timer for five minutes.", "“close the tab”"):
                    assert "route=t0_fixed:no_action" in ctl("ask", "--no-tts", phrase)
                assert not rounds, rounds
                with ctl("ask", "--no-tts", "Can you check on my active countdowns?",
                         background=True) as turn:
                    try:
                        if not started.wait(5):
                            raise TimeoutError("waiting for initial model request")
                        mode = ctl("mode", "cycle")
                        assert ("mode: local" if to_local else "mode: hybrid") in mode, mode
                    finally:
                        switched.set()
                    original = turn.communicate(timeout=10)[0].strip()
                    assert "route=cancelled" in original, original
                question = "Explain why leaves change color."
                ctl("ask", "--no-tts", question)
                first, second = ("before", "after") if to_local else ("after", "before")
                assert rounds == [(first, False, "user"), (second, True, "user")], rounds
                state = home / ".local/state/orca/ui_state.json"

                ledger = home / ".local/state/orca/ledger.db"
                with closing(sqlite3.connect(f"file:{ledger}?mode=ro", uri=True)) as db:
                    (turn_id, transcript) = db.execute(
                        "SELECT id, transcript_raw FROM turns ORDER BY rowid DESC LIMIT 1"
                    ).fetchone()
                assert transcript == ("[private request]" if private else question), transcript

                def recent_turn():
                    turns = json.loads(state.read_text())["recent_turns"]
                    return next((t for t in turns if t["id"] == turn_id), None)

                wait_for(recent_turn, "waiting for the new turn in Activity")
                current = recent_turn()
                assert current["transcript"] == transcript, current
                if private:
                    assert question not in state.read_text()
                    assert not current.get("full_transcript") and not current.get("reply")
                if to_local:
                    assert recent_turn()["locality"] == "local", recent_turn()
                print(f"PASS mode cycle from {initial} cancelled the old request, next turn used {second}")
        finally:
            server.shutdown()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The replay requires Python assertions")
    for scenario in (voice_and_files, dialogue, project_aliases, foreground_controls, crash_recovery, missing_speech_models, switch_during_tool,
                     lambda home: switch_during_tool(home, initial="local"),
                     lambda home: switch_during_tool(home, private=False),
                     lambda home: switch_during_tool(home, initial="local", private=False)):
        with tempfile.TemporaryDirectory(prefix="orca-review-", dir="/tmp") as directory:
            scenario(Path(directory))
