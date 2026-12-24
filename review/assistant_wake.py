#!/usr/bin/env python3
"""Replay synthetic wake commands against an isolated Orca daemon on Linux.

Requires the files from download-models --wake --asr and a local ONNX Runtime.
Pass a directory per synthetic voice with the 16 kHz mono s16le files listed
in PHRASES or omit the directories to synthesize with espeak-ng and ffmpeg.
No microphone, external provider, real speaker, user configuration or real
applications are used. --fast replays frames faster than wall time. Neither
mode measures hardware latency or a population false-accept rate.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import time

from assistant_checks import timers
from assistant_microphone import alive, rows
from assistant_providers import service
from assistant_speech import synthesize
from replay import CONFIG, daemon, stub, wait_for

PHRASES = {
    "time": "Hey Jarvis, what time is it?",
    "date": "Hey Jarvis, what day is it?",
    "five": "Hey Jarvis, set a timer for five minutes.",
    "withdraw": "Hey Jarvis, don't set a timer for five minutes.",
    "call": "Hey Jarvis!",
    "alt": "Hey Orca, what time is it?",
    "similar": "Hey Travis, what time is it?",
    "plain": "What time is it?",
    "timer": "Set a timer for five minutes.",
}
COMMANDS = {"time": "time_now", "date": "date_today", "five": "timer_set",
            "withdraw": "no_action", "split": "time_now"}
NEGATIVES = ["plain", "alt", "similar", "timer"]
# Generate independently of the unseen speech corpus. Detector activations
# are reported even if the phrase check rejects them before a command.
DISTRACTORS = {
    "longer_name": "Hey Jarvison, what is the date?",
    "two_people": "Hey Jarvis and Anna, are you coming over?",
    "example": "For example, hey Jarvis, start a timer.",
    "reported": "His dad said, hey Jarvis, call me back.",
    "quoted": "If I say Hey Jarvis, set a timer for five minutes.",
}
FAULTS = ["cancel", "off", "eof", "stall"]

RECORDER = r"""
from pathlib import Path
import os, signal, time

home = Path.home()
with (home / "recorders").open("a") as out:
    print(os.getpid(), file=out)
frame_period = float((home / "period").read_text())
if (home / "clip").exists():
    clip = (home / "clip").read_bytes()
    (home / "clip").unlink()
    for start in range(0, len(clip), 1024):
        os.write(1, clip[start:start+1024])
        time.sleep(frame_period)
    (home / "sent").touch()
    if (home / "eof").exists():
        raise SystemExit
    if (home / "stall").exists():
        signal.pause()
while True:
    os.write(1, bytes(1024))
    time.sleep(.032)
"""


def inputs(folder, distractors):
    phrases = PHRASES | DISTRACTORS if distractors else PHRASES
    if folder:
        clips = {name: (folder / f"{name}.pcm").read_bytes() for name in phrases}
    else:
        clips = {name: synthesize(text, "en-us", 155) for name, text in phrases.items()}
    if any(not raw or len(raw) % 2 or len(raw) > 32000 * 8 for raw in clips.values()):
        raise ValueError("Expected complete synthetic PCM clips up to eight seconds long")
    clips["split"] = clips["call"] + bytes(10000) + clips["plain"]
    return clips


def playback(home, ctl, provider, db, case, clips, full):
    state = home / ".local/state/orca/ui_state.json"
    recorders = home / "recorders"
    log = home / "daemon.log"
    sent = home / "sent"
    for name in ["sent", "stall", "eof"]:
        (home / name).unlink(missing_ok=True)
    before = timers(ctl)
    last = db.execute("SELECT coalesce(max(rowid),0) FROM turns").fetchone()[0]
    provider.reset()
    provider.local.clear()
    offset = log.stat().st_size
    start_count = len(rows(recorders))

    def detected():
        return b"Wake word detected" in log.read_bytes()[offset:]

    def completed():
        return db.execute(
            "SELECT trigger_mode,route,matched_rule,tool_calls_json FROM turns WHERE rowid>?", (last,)
        ).fetchall()

    def disabled():
        ui = json.loads(state.read_text())
        return not ui["wake_enabled"] and not any(alive(p) for p in rows(recorders))

    # Faults interrupt an otherwise actionable timer before endpointing.
    fault = case in FAULTS
    if fault:
        (home / ("eof" if case == "eof" else "stall")).touch()
    clip = bytes(32000) + clips["five" if fault else case] + bytes(0 if fault else 96000)
    (home / "clip").write_bytes(clip + bytes(-len(clip) % 1024))
    ctl("wake", "on")
    wait_for(lambda: len(rows(recorders)) > start_count, "wake capture start")
    if case in ("cancel", "off"):
        wait_for(detected, "detection before interruption")
        if case == "cancel":
            ctl("cancel")
        else:
            ctl("wake", "off")
    elif case in ("eof", "stall"):
        wait_for(detected, "detection before capture fault")
        wait_for(lambda: len(rows(recorders)) > start_count + 1, "recorder did not recover")
    else:
        # Wait for real playback or an observed turn. Some recorders are
        # intentionally stopped early by the daemon after a completed turn.
        deadline = time.monotonic() + len(clip) / 32000 + 5
        while not (sent.exists() or completed()):
            if time.monotonic() > deadline:
                raise TimeoutError(f"playing synthetic wake case {case}")
            time.sleep(.02)
        if not completed():
            time.sleep(.35)
            if detected():
                wait_for(lambda: completed() or json.loads(state.read_text())["state"] == "idle",
                         "verified or rejected wake")
    if case != "off":
        ctl("wake", "off")
    wait_for(disabled, "wake capture did not stop")
    time.sleep(.08)
    after = timers(ctl)
    for old in before:
        after.remove(old)
    turns = completed()
    tools = [item["name"] for row in turns for item in json.loads(row[3]) if item["ok"]]
    routes = [list(row[:3]) for row in turns]
    timer = full and case == "five"
    command = "wake_clock_only" if not full and case == "five" else COMMANDS.get(case)
    expected = [["wake_word", "t0_fixed", command]] if command else []
    if not full:
        transcripts = db.execute("SELECT transcript_raw FROM turns WHERE rowid>?", (last,))
        if any(row[0] not in ("[Hands-free clock]", None, "") for row in transcripts):
            raise AssertionError("clock-only wake kept speech in the ledger")
    requests = len(provider.requests) + len(provider.local)
    ok = (routes == expected and not requests
          and after == ([300] if timer else [])
          and tools == (["timer_set"] if timer else [])
          and (not fault or detected()))
    if list(home.rglob("*.wav")) or list(home.rglob("*.orca-ptt")):
        raise AssertionError("leftover recording in the temporary profile")
    return dict(case=case, full_assistant=full, detected=detected(), routes=routes, requests=requests, timers=after,
                tools=tools, ok=ok)


def protect_foreground(home, ctl, provider, db, clips, full, detected_first):
    """A provisional detection cannot own or cancel a deliberate request."""
    state = home / ".local/state/orca/ui_state.json"
    log = home / "daemon.log"
    recorders = home / "recorders"
    offset = log.stat().st_size
    start_count = len(rows(recorders))
    last = db.execute("SELECT coalesce(max(rowid),0) FROM turns").fetchone()[0]
    assert not timers(ctl)
    provider.received.clear()
    provider.release.clear()
    provider.reset("hold")
    provider.local.clear()
    raw = bytes(32000) + clips["five"] + bytes(96000)
    clip = home / "clip"
    clip.write_bytes(raw + bytes(-len(raw) % 1024))
    if detected_first:
        # Give the client time to intervene before the end of speech.
        previous = (home / "period").read_bytes()
        (home / "period").write_text("0.018")
        ctl("wake", "on")
        wait_for(lambda: b"Wake word detected" in log.read_bytes()[offset:], "wake before typed request")
        (home / "period").write_bytes(previous)
    try:
        with ctl("ask", "--no-tts", "Could you keep track of the next seven minutes for tea?",
                 background=True) as task:
            try:
                assert provider.received.wait(4), "missing synthetic provider turn"
                if not detected_first:
                    ctl("wake", "on")
                time.sleep(.65)
                assert task.poll() is None, "wake activity cancelled the typed task"
                assert json.loads(state.read_text())["state"] == "thinking", "lost foreground indicator"
                ctl("wake", "off")
                wait_for(lambda: not any(alive(p) for p in rows(recorders)), "suspended wake capture")
            finally:
                provider.release.set()
            task.communicate(timeout=8)
        assert task.returncode == 0 and timers(ctl) == [420], "wrong result for the typed task"
        assert len(provider.requests) == 2 and not provider.local, "unexpected model calls"
        assert len(rows(recorders)) == start_count + int(detected_first), "unexpected wake capture"
        assert db.execute(
            "SELECT count(*) FROM turns WHERE rowid>? AND trigger_mode='wake_word'", (last,)
        ).fetchone()[0] == 0, "stale wake command reached the ledger"
    finally:
        ctl("wake", "off")
        clip.unlink(missing_ok=True)
        ctl("timers", "cancel", "all")
        ctl("new-topic")
    # Separate the deliberate provider interaction and timer from any
    # caused by the wake command (which must both remain zero).
    return dict(case="typed_after_wake" if detected_first else "wake_during_typed",
                full_assistant=full, detected=detected_first, routes=[], requests=0,
                timers=[], tools=[], foreground_timer=420, ok=True)


def run(home, args):
    models = json.dumps(str(args.models.resolve()))
    asr = json.dumps(str((args.models / "asr").resolve()))
    ort = json.dumps(str(args.ort.resolve(strict=True)))
    cfg = CONFIG.replace('backend = "superwhisper"',
                         f'backend = "onnx"\nmodels_dir = {asr}\nort_dylib_path = {ort}')
    cfg += f"""
[wake]
models_dir = {models}
ort_dylib_path = {ort}
wake_model = "hey_orca.onnx"
fallback_wake_model = "hey_jarvis_v0.1.onnx"
threshold = {args.threshold}
{"full_assistant = true" if args.full_assistant else ""}
"""
    (home / "period").write_text("0.003" if args.fast else "0.032")
    with service("gemini", "hybrid") as (extra, provider), daemon(
        home, extra, config_template=cfg, private=False, keep_text=True,
    ) as ctl, closing(sqlite3.connect(home / ".local/state/orca/ledger.db")) as db:
        stub(home, "pw-record", RECORDER)
        ui = json.loads((home / ".local/state/orca/ui_state.json").read_text())
        if ui.get("wake_phrase") != "hey_jarvis" or not ui["wake_available"] or ui["wake_enabled"]:
            raise AssertionError("Use a model directory containing Jarvis and no custom Hey Orca")
        if bool(ui.get("wake_full_assistant")) != args.full_assistant:
            raise AssertionError("wrong wake access in the UI")
        if (home / "recorders").exists() or (home / "recorder-pid").exists():
            raise AssertionError("unexpected capture at startup")
        for n, folder in enumerate(args.pcm or [None]):
            clips = inputs(folder, args.distractors)
            if n == 0 and args.busy:
                for detected_first in (False, True):
                    yield dict(voice=n, **protect_foreground(
                        home, ctl, provider, db, clips, args.full_assistant, detected_first
                    ))
            cases = NEGATIVES + (list(DISTRACTORS) if args.distractors else []) + list(COMMANDS)
            if n == 0 and args.faults:
                cases += FAULTS + ["time"]
            for case in cases:
                yield dict(voice=n, **playback(home, ctl, provider, db, case, clips, args.full_assistant))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--ort", required=True, type=Path)
    parser.add_argument("--threshold", default=0.5, type=float)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--full-assistant", action="store_true",
                        help="opt the synthetic profile into wake actions, including the timer")
    parser.add_argument("--distractors", action="store_true",
                        help="include compound names and reported commands from DISTRACTORS")
    parser.add_argument("--faults", action="store_true", help="interrupt the first voice and check recovery")
    parser.add_argument("--busy", action="store_true",
                        help="start a deliberate typed task before and during wake capture")
    parser.add_argument("--strict", action="store_true", help="exit 1 on a missed command")
    parser.add_argument("pcm", nargs="*", type=Path)
    args = parser.parse_args()
    if not 0.0 < args.threshold <= 1.0:
        parser.error("Choose a threshold above 0 and at most 1")
    with tempfile.TemporaryDirectory(prefix="orca-wake-") as folder:
        results = list(run(Path(folder), args))
    print(json.dumps(results, indent=2))
    # A missed request and an unintended action are different failures.
    unsafe = any(row["requests"] or row["timers"] not in ([], [300])
                 or ((not row["full_assistant"] or row["case"] != "five") and (row["tools"] or row["timers"]))
                 or (row["case"] not in COMMANDS and row["routes"]) for row in results)
    if unsafe or (args.strict and not all(row["ok"] for row in results)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
