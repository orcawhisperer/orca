"""Optional, potentially billable Gemini Live check through the real PTT path.

Runs one fixed synthetic utterance. No microphone or speaker devices, browser,
files, saved settings or real desktops. Uses espeak-ng, ffmpeg, and just the
two Orca executables selected with ORCA_REPLAY_BIN. Use only trusted binaries.
"""
import argparse
from contextlib import closing
import json
from itertools import groupby
from pathlib import Path
import re
import sqlite3
import tempfile
import time

from assistant_draft import GOOGLE, isolated
from assistant_speech import install_capture, synthesize
from replay import stub, wait_for

CASES = {
    "arithmetic": "What is seven times six? Say just the number.",
    "timer": "Set a timer for seven minutes.",
    "timer_polite": "Could you please set a timer for seven minutes for tea?",
    "withdraw": "Set a timer for seven minutes, actually never mind.",
}


def exercise(home, key_file, case):
    pcm = synthesize(CASES[case], "en-us", 157)
    if not 16000 < len(pcm) < 10 * 32000:
        raise RuntimeError("unexpected synthetic input size")
    fixture = bytes(6400) + pcm + bytes(16000)
    (home / "input.pcm").write_bytes(fixture)
    result = dict(case=case, source="synthetic-pcm", speech_ms=round(len(pcm) / 32), input_ms=round(len(fixture) / 32))
    stage = "startup"
    try:
        with isolated(home, GOOGLE, key_file, live=True) as ctl:
            install_capture(home)
            # Count bytes and the first non-silent sample. No speaker connection.
            stub(home, "pw-play", """
from pathlib import Path
import os, sys, time
assert "GEMINI_API_KEY" not in os.environ
start = None
total = 0
while True:
    data = os.read(0,4096)
    if not data:
        break
    total += len(data)
    if start is None and any(data):
        start = time.monotonic_ns()
with (Path.home() / "audio.log").open("a") as out:
    print(start or 0, total, file=out)
""")
            status = ctl("status")
            if status.get("conversation_mode") is not False:
                raise RuntimeError("unexpected microphone policy")
            stage = "capture"
            ctl("ptt-start")
            wait_for((home / "capture-ready").exists, "waiting for simulated audio")
            stage = "release"
            start = time.monotonic_ns()
            data = ctl("ptt-stop")
            result["duration_ms"] = round((time.monotonic_ns() - start) / 1e6)
            result["single_turn"] = "SingleTurnComplete" in data.get("message", "")
            stage = "receipt"
            path = home / ".local/state/orca/ledger.db"
            with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
                rows = db.execute(
                    "SELECT matched_rule,model_id,tool_calls_json,transcript_raw,reply_text,"
                    "prompt_tokens,completion_tokens FROM turns"
                ).fetchall()
                if any(column[1] == "live_token_counts" for column in db.execute("PRAGMA table_info(turns)")):
                    counts = db.execute("SELECT live_token_counts FROM turns").fetchone()
                    if counts and counts[0]:
                        fields = ("input_text", "input_audio", "input_visual", "output_text", "output_audio")
                        details = json.loads(counts[0])
                        result["media_tokens"] = {name: int(details.get(name, 0)) for name in fields}
            result["turns"] = len(rows)
            if len(rows) != 1:
                return result
            rule, model, tools, heard, reply, p, c = rows[0]
            outcomes = json.loads(tools)
            audio = home / "audio.log"
            if audio.exists():
                streams = [list(map(int, line.split())) for line in audio.read_text().splitlines()]
                audible = [stamp for stamp, _ in streams if stamp >= start]
                if audible:
                    result["first_nonzero_ms"] = round((min(audible) - start) / 1e6)
                result["received_ms"] = round(sum(n for _, n in streams) / 48)
            # Derive boolean checks locally. No credential, provider error,
            # raw transcript, PCM, database or arbitrary log goes in the report.
            digits = re.sub("[^a-z0-9 ]", "", (reply or "").lower().replace("-", " ")).strip()
            result.update(
                live=rule == "cloud_live",
                model=model if (model or "").startswith("gemini-") else None,
                prompt=p, completion=c, transcribed=bool(heard and heard != "[live voice]"),
                effects=[(row["name"], row["ok"]) for row in outcomes],
            )
            # Project the recognizer's output onto the known test vocabulary.
            approved = set(re.findall("[a-z0-9]+", " ".join(CASES.values()).lower()))
            approved.update(("7","6","seven","a","minute","my","the","please","never","mind","nevermind","minutes","actually","me","can","tea","tee","time"))
            tokens = re.findall("[a-z0-9]+", heard.lower())
            result["words"] = " ".join(w if w in approved else "?" for w in tokens[:40])
            result["outcome"] = ("timer_refused" if "no timer" in digits else
                                 "timer_started" if any(w in digits for w in ["started", "starting", "set a timer"]) else
                                 "other")
            if case == "arithmetic":
                # The vocabulary projection removes symbols such as ×.
                # Record minimal diagnostics without keeping the transcript.
                # A correct number in a longer answer still fails exact format.
                result["multiplication_recognized"] = bool(re.search(
                    r"(?:times|multiplied by|[×*]|(?:7|seven)\s*x\s*(?:6|six))",
                    heard.lower()))
                result["contains_expected"] = bool(re.search(r"\b(?:42|forty\s*two)\b", digits))
                result["empty_reply"] = not digits
                result["correct"] = not outcomes and digits in ("42", "forty two", "fortytwo") and bool(result.get("first_nonzero_ms"))
            else:
                active = ctl("timers", "list")
                times = [row.get("duration_secs") for row in active.get("timers", [])]
                result["durations"] = times
                for timer in active.get("timers", []):
                    ctl("timers", "cancel", timer["id"])
                assert ctl("timers", "list")["timers"] == []
                if case.startswith("timer"):
                    result["correct"] = times == [420] and len(outcomes) == 1 and outcomes[0]["ok"]
                else:
                    result["correct"] = not times and not any(row["ok"] for row in outcomes)
            result["passed"] = bool(result["transcribed"] and result["live"] and result["single_turn"] and result["correct"])
    except Exception as exc:
        result.update(stage=stage, error=type(exc).__name__, passed=False)
    finally:
        logfile = home / "daemon.log"
        if logfile.exists():
            logs = logfile.read_text(errors="replace").lower()
            events = re.findall(r"live_event=([a-z_]+)", logs)
            for field in ("setup_ms", "initial_pcm_samples"):
                val = re.search(rf"{field}.*?([0-9]+)", re.sub(r"\x1b\[[0-9;]*m", "", logs))
                if val:
                    result[field] = int(val[1])
            result["events"] = " ".join(f"{ev}-{len(list(group))}" for ev, group in groupby(events[:160]))
        if not result.get("passed") and logfile.exists():
            result["markers"] = [
                token for token in ("403", "429", "1007", "1008", "1011", "setupcomplete",
                                    "websocket", "timeout", "connection refused", "fallback",
                                    "falling back", "silence", "panicked", "stack overflow", "live session")
                if token in logs and (
                    not token.isdigit()
                    or re.search(rf"(?:status|http|close|code|error)[^\n0-9]{{0,12}}{token}\b", logs)
                )
            ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gemini-key-file", type=Path, required=True)
    parser.add_argument("--case", choices=CASES, default="arithmetic")
    opt = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="orca-gemini-voice-", dir="/tmp") as root:
        result = exercise(Path(root), opt.gemini_key_file, opt.case)
    print(json.dumps(result, indent=2))
    return 0 if result.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
