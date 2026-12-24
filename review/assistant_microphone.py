#!/usr/bin/env python3
"""Verify microphone ownership on the daemon. No real mic, output, cloud or user config.

Uses real Silero VAD (pass --models and --ort), synthetic PipeWire producers
and consumers, a Piper stub, fixed transcripts and a loopback model. Linux only.
"""
import argparse
import json
from pathlib import Path
import tempfile
import threading
import time

from assistant_checks import models, timers
from replay import CONFIG, daemon, stub, wait_for


def prepare(home):
    (home / "bin").mkdir(exist_ok=True)
    (home / "fixture.onnx").touch()
    stub(home, "pactl", 'import sys\nif sys.argv[1:] == ["get-default-sink"]: print("bluez_output.headphones")')
    stub(home, "piper", '''
import sys
for line in sys.stdin:
    sys.stdout.buffer.write(b"\x13\x14" * 8192)
    sys.stdout.buffer.flush()
''')
    stub(home, "pw-play", '''
import os, time
from pathlib import Path
if os.read(0, 2):
    home = Path.home()
    (home / "played").write_text(str(os.getpid()))
    while not (home / "return").exists():
        time.sleep(.005)
while os.read(0, 65536):
    pass
''')


def audio(home):
    stub(home, "pw-record", r'''
import array, fcntl, os, termios, time
from pathlib import Path
home = Path.home()
with (home / "recorders").open("a") as events:
    print(os.getpid(), file=events)
if (home / "eof").exists():
    raise SystemExit()
if (home / "stalled").exists():
    time.sleep(30)
number = len((home / "recorders").read_text().splitlines())
if number == 2 and (home / "interrupt.pcm").exists():
    while not (home / "interrupt").exists():
        os.write(1, bytes(1024))
        time.sleep(.032)
    samples = (home / "interrupt.pcm").read_bytes()
    for start in range(0, len(samples), 1024):
        os.write(1, samples[start:start + 1024].ljust(1024, b"\0"))
        time.sleep(.032)
samples = b"\x33\x10" * (16 * 512)
if (home / "initial.pcm").exists():
    samples = (home / "initial.pcm").read_bytes() if number == 1 else bytes(1024)
pcm = memoryview(samples + bytes(-len(samples) % 1024))
while pcm:
    pcm = pcm[os.write(1, pcm):]
remaining = array.array("i", [0])
while True:
    fcntl.ioctl(1, termios.FIONREAD, remaining)
    if not remaining[0]:
        break
    time.sleep(.001)
(home / "pcm").touch()
while True:
    os.write(1, bytes(1024))
    time.sleep(.032)
''')
    stub(home, "superwhisper", '''
from pathlib import Path
import sys
if sys.argv[1] == "transcribe":
    home = Path.home()
    with (home / "transcribed").open("a") as events:
        print("speech", file=events)
    print("Explain a nebula")
else:
    print("{}")
''')


def template(args, short):
    config = CONFIG.replace('engine = "noop"', '''engine = "piper"
models_dir = "~"
piper_model = "fixture.onnx"''')
    config = config.replace('barge_in_enabled = false', '''barge_in_enabled = true
barge_in_require_aec = false
post_tts_decay_ms = 300''')
    return config.replace('auto_followup_on_question = false',
                          'auto_followup_on_question = true' if short else '') + f"""
[wake]
models_dir = {json.dumps(str(args.models.resolve()))}
ort_dylib_path = {json.dumps(str(args.ort.resolve()))}
"""


def rows(path):
    return path.read_text().splitlines() if path.exists() else []


def alive(pid):
    path = Path("/proc") / str(pid) / "stat"
    try:
        return path.read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def run(home, args, case):
    prepare(home)
    played = home / "played"
    recorders = home / "recorders"
    ui = home / ".local/state/orca/ui_state.json"
    answer = home / "return"
    entered, release = threading.Event(), threading.Event()

    def state():
        return json.loads(ui.read_text())

    def readers():
        return [p for p in rows(recorders) if alive(p)]

    def closed():
        return not readers() and not state().get("live_mic_open")

    with models() as (config, brain):
        brain.answer = "Would you like more detail?"
        if case == "thinking":
            original = brain.respond

            def delayed(data):
                entered.set()
                release.wait(timeout=4)
                return original(data)

            brain.respond = delayed

        config = config.replace('mode = "local"', 'mode = "hybrid"')
        short = case.startswith("short")
        with daemon(home, config, config_template=template(args, short)) as ctl:
            audio(home)
            conversation = not short and case != "manual"
            if conversation:
                ctl("duplex", "on")
            status = json.loads(ctl("--json", "status"))
            assert status["duplex_barge_in_armed"], "Silero and headset policy required"

            typed = case == "typed"
            if typed:
                reply = ctl("ask", "Explain a nebula", background=True)
            else:
                ctl("ptt-start")
                wait_for((home / "pcm").exists, "manual microphone")
                if case in ("eof", "stalled"):
                    (home / case).touch()
                reply = ctl("ptt-stop", background=True)
            baseline = int(not typed)
            with reply:
                if case == "thinking":
                    assert entered.wait(timeout=3)
                    time.sleep(.16)
                    assert len(rows(recorders)) == baseline and closed()
                    release.set()
                wait_for(played.exists, "TTS")
                if typed or not conversation:
                    time.sleep(.18)
                    assert len(rows(recorders)) == baseline and closed()
                    if case == "short_revoked":
                        ctl("duplex", "off")
                    answer.touch()
                    if case == "short":
                        wait_for(lambda: readers() and state()["awaiting_followup"], "clarification")
                        ctl("duplex", "off")
                    else:
                        time.sleep(.64)
                elif case in ("eof", "stalled"):
                    wait_for(lambda: len(rows(recorders)) == 2, case)
                    time.sleep(.13)
                    assert not state()["live_mic_open"]
                    ctl("duplex", "off")
                    answer.touch()
                else:
                    wait_for(lambda: readers() and state()["live_mic_open"], "barge-in")
                    assert state()["state"] == "speaking"
                    if case == "cancel":
                        ctl("cancel")
                    elif case == "press":
                        ctl("ptt-start")
                        wait_for(lambda: len(rows(recorders)) == 3 and len(readers()) == 1,
                                 "recorder takeover")
                        assert readers() == rows(recorders)[-1:]
                        ctl("cancel")
                    else:
                        if case in ("decay", "listening"):
                            answer.touch()
                            wait_for(closed, "barge-in teardown")
                        if case == "listening":
                            wait_for(lambda: readers() and state()["awaiting_followup"], "reply mic")
                        ctl("duplex", "off")
                wait_for(closed, "microphone off")
                answer.touch()
                reply.communicate(timeout=4)
            time.sleep(.4)
            expected = baseline + int(conversation and not typed) + int(case in ("press", "listening", "short"))
            assert len(rows(recorders)) == expected, (case, rows(recorders))
            assert len(rows(home / "transcribed")) == baseline, case
            assert len(brain.requests) == 1 and closed(), case
            assert not state()["awaiting_followup"]
            assert not list(home.rglob("*.wav"))
            assert not alive(played.read_text()), "orphan player"


def spoken(home, args, case):
    """Real VAD and ASR. Synthetic local time query, then one spoken timer."""
    prepare(home)
    (home / "initial.pcm").write_bytes((args.speech / "0.pcm").read_bytes())
    (home / "interrupt.pcm").write_bytes((args.speech / "4.pcm").read_bytes())
    played = home / "played"
    ui = home / ".local/state/orca/ui_state.json"
    recorders = home / "recorders"

    def state():
        return json.loads(ui.read_text())

    def closed():
        return not any(alive(p) for p in rows(recorders)) and not state().get("live_mic_open")

    base = template(args, False).replace('backend = "superwhisper"', f'''backend = "onnx"
models_dir = {json.dumps(str((args.models / "asr").resolve()))}
ort_dylib_path = {json.dumps(str(args.ort.resolve()))}''')
    with models() as (config, brain), daemon(home, config, config_template=base) as ctl:
        audio(home)
        (home / "bin/superwhisper").unlink()
        ctl("duplex", "on")
        ctl("ptt-start")
        wait_for((home / "pcm").exists, "first utterance")
        with ctl("ptt-stop", background=True) as reply:
            wait_for(lambda: played.exists() and state()["live_mic_open"], "speaking headset")
            assert not brain.requests and not timers(ctl)
            first_player = played.read_text()
            time.sleep(.32)
            (home / "interrupt").touch()
            wait_for(lambda: state()["state"] == "listening" and not alive(first_player),
                     "real VAD interruption")
            if case == "spoken":
                wait_for(lambda: played.read_text() != first_player and alive(played.read_text()),
                         "second spoken answer")
                assert timers(ctl) == [300]
            if case == "spoken_escape":
                ctl("cancel")
            else:
                ctl("duplex", "off")
            wait_for(closed, "close spoken interruption")
            (home / "return").touch()
            reply.communicate(timeout=5)
        time.sleep(.45)
        assert not brain.requests and not (home / "transcribed").exists()
        assert closed() and not state()["awaiting_followup"]
        assert not list(home.rglob("*.wav"))
        assert timers(ctl) == ([300] if case == "spoken" else [])
        if case == "spoken":
            ctl("timers", "cancel", "all")


def crashed(home, args, case):
    prepare(home)
    ui = home / ".local/state/orca/ui_state.json"
    recorders = home / "recorders"
    played = home / "played"
    base = template(args, False)
    with models() as (config, brain):
        config = config.replace('mode = "local"', 'mode = "hybrid"')
        with daemon(home, config, config_template=base) as ctl:
            audio(home)
            ctl("duplex", "on")
            ctl("ptt-start")
            wait_for((home / "pcm").exists, "manual mic")
            with ctl("ptt-stop", background=True) as reply:
                wait_for(lambda: played.exists() and json.loads(ui.read_text())["live_mic_open"],
                         "speaking before crash")
                if case == "crash_listening":
                    (home / "return").touch()
                    wait_for(lambda: len(rows(recorders)) == 3 and alive(rows(recorders)[-1]),
                             "follow-up mic")
                children = rows(recorders) + [played.read_text()]
                assert alive(rows(recorders)[-1])
                ctl.daemon.kill()
                ctl.daemon.wait(timeout=3)
                reply.communicate(timeout=5)
                wait_for(lambda: not any(alive(p) for p in children), "orphan audio child")
        with daemon(home, config, config_template=base) as fresh:
            def reset():
                state = json.loads(ui.read_text())
                return state["state"] == "idle" and not any(
                    state.get(key) for key in ("live_mic_open", "awaiting_followup", "conversation_mode")
                )
            wait_for(reset, "restoring manual mode")
            assert "route=t0_fixed:time_now" in fresh("ask", "--no-tts", "What time is it?")
            assert len(brain.requests) == 1
            assert not list(home.rglob("*.wav")) and not timers(fresh)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--ort", required=True, type=Path)
    parser.add_argument("--speech", type=Path,
                        help="0.pcm (time), 4.pcm (5 minute timer) from assistant_speech.py at 16 kHz")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    assert args.repeat > 0 and args.ort.is_file() and (args.models / "silero_vad.onnx").is_file()
    cases = ["manual", "typed", "short", "short_revoked", "thinking", "cancel", "press",
             "decay", "listening", "eof", "stalled", "crash_speaking", "crash_listening"]
    if args.speech:
        cases += ["spoken", "spoken_off", "spoken_escape"]
    for _ in range(args.repeat):
        for case in cases:
            with tempfile.TemporaryDirectory(prefix="orca-mic-") as root:
                home = Path(root)
                try:
                    trial = {"spoken": spoken, "crash": crashed}.get(case.split("_")[0], run)
                    trial(home, args, case)
                except BaseException:
                    print((home / "daemon.log").read_text())
                    raise
                print(case, "PASS", flush=True)


if __name__ == "__main__":
    main()
