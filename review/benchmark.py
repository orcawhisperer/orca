"""Measure Orca's synthetic push-to-talk path with the installed Kokoro model.

Run after cargo build --locked --bins. The mic, recognizer, desktop and player
are stubs. No sound leaves the process and no model is downloaded.
"""

import argparse
import json
import math
import os
import statistics
import tempfile
from pathlib import Path

from replay import daemon, stub, timelines, wait_for


def measure(home, models, count, interruptions):
    local = home / ".local/share/orca/models"
    local.mkdir(parents=True)
    for name in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
        (local / name).symlink_to((models / name).resolve(strict=True))
    library = os.environ.get("ORT_DYLIB_PATH", str(models.parent / "lib/libonnxruntime.so"))
    if Path(library).is_file():
        (local.parent / "lib").mkdir()
        (local.parent / "lib/libonnxruntime.so").symlink_to(Path(library).resolve())
    (home / "benchmark").touch()
    (home / "resume").touch()
    with daemon(home, kokoro=True) as ctl:
        if "noop" in ctl("status").lower():
            raise RuntimeError("Kokoro unavailable, check models and ONNX Runtime")
        stub(home, "pw-play", """
import os, signal
from pathlib import Path
if os.read(0, 2):
    (Path.home() / "audio-received").touch()
    if (Path.home() / "stall").exists():
        signal.pause()
while os.read(0, 65536):
    pass
""")
        for i in range(count + 1 + interruptions):
            if i == count + 1:
                (home / "stall").touch()
            ready = home / "capture-ready"
            played = home / "audio-received"
            ready.unlink(missing_ok=True)
            played.unlink(missing_ok=True)
            ctl("ptt-start")
            wait_for(ready.exists, "no recorder handshake")
            if i > count:
                with ctl("ptt-stop", background=True) as turn:
                    try:
                        wait_for(played.exists, "stalled player did not receive voice PCM")
                        if "Nothing active" in ctl("cancel"):
                            raise RuntimeError("cancel did not find the stalled player")
                        turn.communicate(timeout=3)
                    finally:
                        if turn.poll() is None:
                            turn.kill()
                continue
            output = ctl("ptt-stop")
            if "route=t0_fixed:time_now" not in output or not played.exists():
                raise RuntimeError(f"no spoken time answer: {output}")
        # The explicit time check must use local speech and never open a
        # follow-up mic, even when Conversation is enabled.
        (home / "stall").unlink(missing_ok=True)
        ready.unlink(missing_ok=True)
        played.unlink(missing_ok=True)
        ctl("duplex", "on")
        wait_for(lambda: json.loads((home / ".local/state/orca/ui_state.json").read_text())["state"] == "idle",
                 "waiting for the last test turn to return to idle")
        before = json.loads(ctl("--json", "status"))["turns_this_session"]
        reply = ctl("test-voice")
        assert "It's " in reply and played.exists() and not ready.exists(), reply
        after = json.loads(ctl("--json", "status"))
        assert not after["awaiting_followup"] and after["turns_this_session"] == before
    events = timelines((home / "daemon.log").read_text())
    if len(events) != count + 1 + interruptions:
        raise RuntimeError("unexpected request count")
    steps = ["Release", "CaptureStopped", "AsrStart", "AsrEnd", "ContextStart",
             "RouteStart", "RouteEnd", "FirstAudio"]
    values = {}
    stops = []
    for trace in events.values():
        times = dict(trace)
        extra = ["Cancel"] if "Cancel" in times else []
        if (list(times) != ["CaptureStart", *steps, *extra, "PlaybackStopped", "Complete"]
                or len(times) != len(trace) or sorted(times.values()) != list(times.values())):
            raise ValueError(f"incomplete or out-of-order trace {trace}")
        if extra:
            stops.append((times["PlaybackStopped"] - times["Cancel"]) / 1000)
            continue
        for start, end in [("Release", "FirstAudio"), *zip(steps, steps[1:])]:
            values.setdefault(f"{start} to {end}", []).append((times[end] - times[start]) / 1000)
    if len(stops) != interruptions:
        raise RuntimeError("number of cancellations did not match")
    result = {name: dict(first_ms=data[0], warm_median_ms=round(statistics.median(data[1:]), 3),
                       warm_p95_ms=sorted(data[1:])[math.ceil(count * .95) - 1])
              for name, data in values.items()}
    if stops:
        result["Cancel to PlaybackStopped"] = {
            "warm_median_ms": round(statistics.median(stops), 3),
            "warm_p95_ms": sorted(stops)[math.ceil(interruptions * .95) - 1],
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warm", type=int, default=100)
    parser.add_argument("--interruptions", type=int, default=100)
    parser.add_argument("--models", type=Path, default=Path.home() / ".local/share/orca/models")
    args = parser.parse_args()
    if args.interruptions < 0:
        parser.error("--interruptions must be nonnegative")
    if args.warm < 1:
        parser.error("--warm must be positive")
    with tempfile.TemporaryDirectory(prefix="orca-bench-", dir="/tmp") as directory:
        home = Path(directory)
        print(json.dumps({"warm_requests": args.warm, "phonemizer": "espeak-ng",
                          "interruptions": args.interruptions,
                          "software_only": measure(home, args.models, args.warm, args.interruptions)}, indent=2))
