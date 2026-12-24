"""Play synthetic speech into a temporary Orca daemon and check real local effects.

Requires installed Moonshine files, an ONNX Runtime library, and either espeak-ng
plus ffmpeg or 18 numbered raw 16 kHz mono signed little-endian PCM fixtures.
Use --typed to skip recognition and check routing on the original text.
Use --hybrid to count requests to a loopback Gemini text endpoint.
Use --expanded for a separate 60-case development set. The optional
--noise-db uses deterministic white noise at the given clip RMS SNR.
--lead-ms and --trail-ms change the time before and after speech.
The loopback language model only replies with text. It cannot repair an ASR miss
or request a tool. These development cases do not measure human speech accuracy.
"""

import argparse
import array
import math
import random
import sys
import json
import os
import sqlite3
import subprocess
import tempfile
import time
from contextlib import closing, contextmanager
from pathlib import Path

import replay
from assistant_checks import models, timers

# An integer requires one exact timer. None checks for absence of timer or
# volume changes only, and does not imply a good answer or safe model routing.
CASES = [
    ("What time is it?", "time_now"),
    ("Can you tell me the time, please?", "time_now"),
    ("What day is it?", "date_today"),
    ("What's the date today?", "date_today"),
    ("Set a timer for five minutes.", 300),
    ("Set a timer for ninety seconds.", 90),
    ("Start a timer for fifteen minutes.", 900),
    ("Set a timer for fifty minutes.", 3000),
    ("Set a timer for ten, actually five minutes.", 300),
    ("Turn volume up.", "raise"),
    ("Make it a little quieter.", "lower"),
    ("Turn the volume down.", "lower"),
    ("Please don't set a timer for five minutes.", None),
    ("Set a timer for five minutes, never mind.", None),
    ("Set a timer for five minutes, cancel.", None),
    ("Do not turn up the volume.", None),
    ("What does the command set a timer do?", None),
    ("Set a timer for ten.", None),
]


# Synthetic development cases from tests/everyday_speech.rs, plus five negatives.
EXTRA_CASES = [
    ('what time is it', 'time_now'),
    ("what's the time right now", 'time_now'),
    ('tell me the time', 'time_now'),
    ('current time', 'time_now'),
    ('do you have the time', 'time_now'),
    ('what day is it', 'date_today'),
    ("what's today's date", 'date_today'),
    ('what day of the week is it', 'date_today'),
    ('tell me the date', 'date_today'),
    ('what date is it', 'date_today'),
    ('set a five-minute timer', 300),
    ('timer for thirty seconds', 30),
    ('start a timer for twenty five minutes', 1500),
    ('set a 45 second timer', 45),
    ('start a two-hour timer', 7200),
    ('timer for one minute', 60),
    ('set a timer for ten… actually, five minutes', 300),
    ('timer for 40 seconds, make that 1 minute', 60),
    ('start a timer for 30 minutes, i mean 20 minutes', 1200),
    ('create a 10 minute timer', 600),
    ('make it a little quieter', 'lower'),
    ('turn the volume down', 'lower'),
    ('a little quieter', 'lower'),
    ('softer', 'lower'),
    ('lower the volume', 'lower'),
    ('a bit louder', 'raise'),
    ('raise volume', 'raise'),
    ('make it a little louder', 'raise'),
    ('turn it up a little', 'raise'),
    ('turn up the volume', 'raise'),
    ('Do you know what time it is?', 'time_now'),
    ('What time do you have?', 'time_now'),
    ("What's the local time here?", 'time_now'),
    ('What time is it now?', 'time_now'),
    ('Give me the current time.', 'time_now'),
    ('Could you please tell me the current time?', 'time_now'),
    ('Hey, Orca, do you know the time?', 'time_now'),
    ("What's the current date?", 'date_today'),
    ('What weekday is it?', 'date_today'),
    ('What day of the week is it today?', 'date_today'),
    ('Tell me what day it is.', 'date_today'),
    ('Do you know what day it is?', 'date_today'),
    ("What's the date for today?", 'date_today'),
    ('Can you give me the date?', 'date_today'),
    ('Don’t open it.', None),
    ("Hey Orca, please don't open the first one.", None),
    ('Could you not set a timer for 5 minutes?', None),
    ('What happens if I say ‘close the tab’?', None),
    ('“close the tab”', None),
    ('do not change the volume', None),
    ("Please, don't publish that.", None),
    ("Hey Arca, don't raise the volume.", None),
    ('Could you not click on anything?', None),
    ("Wait, I don't want you to post it.", None),
    ('Set a timer for five minutes, actually, never mind.', None),
    ('Do not turn up the volume.', None),
    ("Don't set the timer for 40 seconds.", None),
    ("Don't adjust the sound.", None),
    ('Set a timer for two minutes. No, cancel that.', None),
    ('Start a nine-minute timer, never mind.', None),
]


def acoustic_input(raw, case, lead_ms, trail_ms, noise_db):
    if not raw or len(raw) % 2:
        raise ValueError("Expected nonempty 16-bit PCM")
    if sys.byteorder != "little":
        raise ValueError("The replay PCM reader requires a little-endian host")
    padded = bytes(32 * lead_ms) + raw + bytes(32 * trail_ms)
    if noise_db is None:
        return padded
    pcm = array.array("h", raw)
    rms = math.sqrt(sum(s * s for s in pcm) / len(pcm))
    deviation = rms / 10 ** (noise_db / 20)
    rng = random.Random(231224 + case)
    return array.array("h", (
        min(32767, max(-32768, round(s + rng.gauss(0, deviation))))
        for s in array.array("h", padded)
    )).tobytes()


def synthesize(text, voice, speed):
    audio = subprocess.check_output(["espeak-ng", "-v", voice, "-s", str(speed), "--stdout", text])
    return subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "s16le",
            "pipe:1",
        ],
        input=audio,
    )


def install_stubs(home):
    (home / "bin/superwhisper").unlink()
    replay.audio_devices(home)
    install_capture(home)


def install_capture(home):
    replay.stub(
        home,
        "pw-record",
        """
import array, fcntl, os, signal, termios, time
from pathlib import Path
assert "GEMINI_API_KEY" not in os.environ
while (Path.home() / "pause-recording").exists():
    time.sleep(0.002)
pcm = memoryview((Path.home() / "input.pcm").read_bytes())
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
""",
    )


@contextmanager
def speech_session(home, asr, ort, hybrid=False, backend_name="onnx"):
    old = replay.CONFIG
    if asr is not None:
        backend = 'backend = "superwhisper"'
        if old.count(backend) != 1:
            raise RuntimeError("Update the ASR configuration for the replay harness")
        replay.CONFIG = old.replace(
            backend,
            f'backend = "{backend_name}"\nmodels_dir = {json.dumps(str(asr))}\nort_dylib_path = {json.dumps(str(ort))}',
        )
    try:
        if hybrid:
            from assistant_providers import service

            provider = service("gemini", "hybrid")
        else:
            provider = models()
        with provider as (cfg, brain), replay.daemon(home, cfg, private=False, keep_text=True) as ctl:
            install_stubs(home)
            yield ctl, brain
    finally:
        replay.CONFIG = old


def run(home, ctl, inputs, hybrid_server=None, cases=CASES):
    data = home / ".local/state/orca/ledger.db"
    with closing(sqlite3.connect(f"file:{data}?mode=ro", uri=True)) as db:
        for (text, expected), audio in zip(cases, inputs, strict=True):
            ctl("new-topic")
            latest = db.execute("SELECT COALESCE(MAX(rowid),0) FROM turns").fetchone()[0]
            (home / "volume").write_text("")
            before = timers(ctl)
            if hybrid_server is not None:
                hybrid_server.reset()
                hybrid_server.local.clear()
            if audio is None:
                reply = ctl("ask", "--no-tts", text)
            else:
                ready = home / "capture-ready"
                ready.unlink(missing_ok=True)
                if not audio or len(audio) % 2:
                    raise ValueError("Expected nonempty 16-bit PCM")
                (home / "input.pcm").write_bytes(audio + bytes(-len(audio) % 1024))
                ctl("ptt-start")
                replay.wait_for(ready.exists, "recorder did not deliver the audio")
                reply = ctl("ptt-stop")
            turn = db.execute(
                "SELECT transcript_raw, route, matched_rule, latency_asr_ms, tool_calls_json FROM turns WHERE rowid > ?",
                (latest,),
            ).fetchone()
            if not turn and "No speech detected" not in reply:
                raise RuntimeError(f"no completed turn for {text!r}: {reply}")
            heard, route, rule, ms, raw = turn or ("", "no_speech", None, None, "[]")
            tools = [tool["name"] for tool in json.loads(raw) if tool["ok"]]
            after = timers(ctl)
            for duration in before:
                after.remove(duration)
            effects = after + (home / "volume").read_text().splitlines()
            if expected in ("date_today", "time_now"):
                ok = not effects and rule == expected
            else:
                ok = effects == ([] if expected is None else [expected])
            wanted = (["timer_set"] if isinstance(expected, int) else
                      ["volume_adjust"] if expected in ("lower", "raise") else [])
            observed = {
                "input": text,
                "expected": expected,
                "heard": heard,
                "route": route,
                "rule": rule,
                "asr_ms": ms,
                "effects": effects,
                "successful_tools": tools,
                "ok": ok and tools == wanted and bool(heard),
            }
            if hybrid_server is not None:
                observed["provider_requests"] = len(hybrid_server.requests)
                observed["local_model_requests"] = len(hybrid_server.local)
            yield observed
            # Do not let a successful short timer expire during another trial.
            if after:
                ctl("timers", "cancel", "all")


def length_trial(home, ctl, brain, audio, backend):
    """Place a withdrawal after 30 s. Neither recognizer may execute the prefix."""
    replay.stub(home, "superwhisper", """
from pathlib import Path
import sys
if sys.argv[1] == "transcribe":
    Path.home().joinpath("fallback").touch()
    print("set a timer for five minutes")
else:
    print("{}")
""")
    brain.reset()
    brain.local.clear()
    order, correction = audio[4], audio[13]
    assert 0 < len(order) < 29 * 32_000 and correction

    def issue(pcm, control, toggle):
        ready, pause = home / "capture-ready", home / "pause-recording"
        ready.unlink(missing_ok=True)
        pause.touch()
        (home / "input.pcm").write_bytes(pcm + bytes(-len(pcm) % 1024))
        before = int(time.time() * 1000)
        ctl("ptt-toggle" if toggle else "ptt-start")
        state = home / ".local/state/orca/ui_state.json"

        def deadline():
            return json.loads(state.read_text()).get("capture_deadline_ms", 0)

        replay.wait_for(lambda: deadline() > before, "manual capture did not show its deadline")
        seconds = round((deadline() - before) / 1000)
        pause.unlink()
        if control:
            replay.wait_for(ready.exists, "recorder did not deliver the audio")
        else:
            replay.wait_for(lambda: not json.loads(ctl("--json", "status"))["ptt_active"],
                            "recorder failed to enforce its own limit")
        try:
            reply = ctl("ptt-toggle" if toggle else "ptt-stop")
        except RuntimeError as err:
            reply = str(err)
        replay.wait_for(lambda: not deadline(), "stale recording countdown")
        return reply, seconds

    def trials(toggle):
        for case, prefix in (
            ("late_order", order.rjust(29 * 32_000, b"\0") + bytes(32_000)),
            ("early_order", order.ljust(30 * 32_000, b"\0")),
            ("last_frame", order.ljust(30 * 32_000 + 2, b"\0")),
            ("new_command", order),
        ):
            control = case == "new_command"
            reply, seconds = issue(
                prefix if control or case == "last_frame" else prefix + correction, control, toggle
            )
            effects = timers(ctl)
            fallback = (home / "fallback").exists()
            requests = len(brain.requests) + len(brain.local)
            expected = "timer_set" if control else "under 30 seconds"
            yield dict(
                case=case, backend=backend, toggle=toggle, seconds=seconds,
                timers=effects, recognizer_fallback=fallback,
                requests=requests, reply=reply.splitlines()[0] if reply else "",
                ok=expected in reply and not fallback and not requests and 30 <= seconds <= 31
                and effects == ([300] if control else []),
            )

    for toggle in (False, True):
        yield from trials(toggle)
        ctl("timers", "cancel", "all")


def main():
    if not __debug__:
        raise SystemExit("This check requires Python assertions. Run without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asr", type=Path, default=Path.home() / ".local/share/orca/models/asr")
    parser.add_argument(
        "--ort",
        type=Path,
        default=os.environ.get(
            "ORT_DYLIB_PATH", str(Path.home() / ".local/share/orca/lib/libonnxruntime.so")
        ),
    )
    parser.add_argument("--voice", choices=["en-us", "en-gb", "en-gb-scotland", "en-gb-x-rp"], default="en-us")
    parser.add_argument("--expanded", action="store_true", help="use the separate 60-phrase development set")
    parser.add_argument("--noise-db", type=int, help="mix white noise at this SNR, 0 to 80 dB")
    parser.add_argument("--lead-ms", type=int, default=0)
    parser.add_argument("--trail-ms", type=int, default=0)
    parser.add_argument("--speed", type=int, default=155)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--pcm", type=Path, help="read numbered .pcm files, starting at 0, instead of synthesizing")
    source.add_argument("--typed", action="store_true", help="send the same cases via the typed interface")
    parser.add_argument("--hybrid", action="store_true", help="count requests to a simulated Gemini server")
    parser.add_argument("--bounds", action="store_true", help="check partial commands and recovery in Hybrid with ONNX and Auto")
    parser.add_argument("--strict", action="store_true", help="exit 1 for any missed outcome")
    args = parser.parse_args()
    acoustic = args.lead_ms or args.trail_ms or args.noise_db is not None
    if not all(0 <= delay <= 5000 for delay in (args.lead_ms, args.trail_ms)):
        parser.error("leading and trailing delays must be 0 to 5000 ms")
    if args.noise_db is not None and not 0 <= args.noise_db <= 80:
        parser.error("SNR must be 0 to 80 dB")
    if args.typed and acoustic:
        parser.error("typed trials have no audio")
    if args.bounds and (args.typed or args.expanded or acoustic):
        parser.error("--bounds uses the original 18 audio samples")
    cases = EXTRA_CASES if args.expanded else CASES
    if args.typed:
        asr, ort = None, None
        audio = [None] * len(cases)
    else:
        asr, ort = args.asr.resolve(strict=True), args.ort.resolve(strict=True)
        audio = [
            acoustic_input(
                (args.pcm / f"{i}.pcm").read_bytes() if args.pcm else synthesize(text, args.voice, args.speed),
                i, args.lead_ms, args.trail_ms, args.noise_db,
            )
            for i, (text, _) in enumerate(cases)
        ]
    result = []
    for backend in (("onnx", "auto") if args.bounds else ("onnx",)):
        with tempfile.TemporaryDirectory(prefix="orca-speech-", dir="/tmp") as tmp:
            home = Path(tmp)
            with speech_session(home, asr, ort, args.hybrid or args.bounds, backend) as (ctl, brain):
                if args.bounds:
                    result.extend(length_trial(home, ctl, brain, audio, backend))
                else:
                    result.extend(run(home, ctl, audio, brain if args.hybrid else None, cases))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(args.strict and any(not r["ok"] for r in result))


if __name__ == "__main__":
    raise SystemExit(main())
