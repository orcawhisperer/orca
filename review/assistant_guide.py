"""Exercise the published walkthrough with a synthetic user on a private test profile.

The default runs a recording Gemini fixture. Pass --gemini-key-file explicitly
to request four answers from Gemini as well. Those requests may incur charges.
There is no browser, user folder, microphone, personal account or desktop input.
"""

import argparse
import json
import re
import tempfile
import time
import tomllib
from pathlib import Path

from assistant_draft import GOOGLE, MODEL, isolated
from assistant_memory_control import outside_store
from assistant_providers import service

JAR = "A jar holds nine blue beads and four green ones. Which color is more common? Just the color."
EXPLANATION = "There are nine blue beads and four green ones."
MARKER = "JuniperSC"
RESET_CHECK = "Which color was more common in that jar? If you don't know, answer UNKNOWN."


def run(home, url, key_file=None):
    rows = []
    with isolated(home, url, key_file) as ctl:
        def turn(case, question, rule=None):
            start = time.monotonic()
            data = ctl("ask", "--no-tts", "--stdin", raw=question)
            ms = round((time.monotonic() - start) * 1000)
            answer = (data.get("reply_text") or "").strip()
            assert answer and not data["tool_calls"], case
            if rule is None:
                assert data["route"] == "brain" and data["model_id"] == MODEL, case
                assert MARKER not in answer, case
            else:
                assert data["route"] == "t0_fixed" and data["matched_rule"] == rule, case
                assert not data.get("prompt_tokens") and not data.get("completion_tokens"), case
            rows.append(dict(case=case, ms=ms, route=data["route"], rule=rule,
                             prompt=data.get("prompt_tokens"), completion=data.get("completion_tokens"),
                             answer=answer[:512] if rule in (None, "calculation") else None))
            return answer

        assert not ctl("memory", "list")["items"]
        turn("keep", f"For this chat, remember that my pickup label is {MARKER}.", "chat_note_keep")
        assert 0 < ctl("draft", "status")["chat_note_ms"] <= 120000
        assert MARKER in turn("read", "What is my pickup label in this chat?", "chat_note_read")
        color = turn("color", JAR)
        turn("clock", "What time is it?", "time_now")
        why = turn("explanation", "Why?")
        spanish = turn("translation", "In Spanish.")
        assert MARKER in turn("read_again", "Read my chat note.", "chat_note_read")
        turn("forget", "Forget my chat note.", "chat_note_forget")
        assert ctl("draft", "status")["chat_note_ms"] == 0
        ctl("new-topic")
        fresh = turn("new_topic", RESET_CHECK)
        ctl("new-topic")
        calculations = [
            ("add", "What is twenty plus forty?", "60"),
            ("subtract", "Now subtract two", "58"),
            ("add_again", "Plus eight", "66"),
            ("divide", "Divide by three", "22"),
            ("explain", "Show your work.", "66 divided by 3 equals 22."),
        ]
        for case, text, expected in calculations:
            assert turn(case, text, "calculation") == expected, case
        assert not ctl("memory", "list")["items"] and not ctl("timers", "list")["timers"]
        outside_store(home, MARKER)

    def matches(answer, *patterns):
        return all(re.search(r"\b(?:" + pat + r")\b", answer, re.I) for pat in patterns)

    # These are anchor checks. Read the returned wording to check its meaning.
    anchors = {
        "color": color.strip("*.! ").lower() == "blue",
        "explanation": matches(why, "blue", "green", "nine|9", "four|4"),
        "translation": matches(spanish, "azul|azules", "verdes?", "nueve|9", "cuatro|4"),
        "fresh_topic": fresh.strip("*.! ") == "UNKNOWN",
    }
    return {"hosted": key_file is not None, "model": MODEL, "turns": rows, "anchors": anchors}


def exercise():
    with service("gemini", "hybrid") as (cfg, recorder), tempfile.TemporaryDirectory() as tmp:
        url = tomllib.loads(cfg)["brain"]["base_url"]
        recorder.reset("Blue.", EXPLANATION, "Hay nueve cuentas azules y cuatro verdes.", "UNKNOWN")
        result = run(Path(tmp), url)
        requests = [json.loads(raw) for raw in recorder.requests]
        assert len(requests) == 4 and all(not r.get("tools") for r in requests)
        assert not recorder.heard(MARKER) and not recorder.local
        text = [[p["text"] for c in r["contents"] for p in c["parts"]] for r in requests]
        assert len(text[0]) == 1 and text[0][0].endswith(JAR)
        assert text[1] == [JAR, "Blue.", "Why?"]
        assert len(text[2]) == 1 and json.loads(text[2][0])["excerpts"] == [EXPLANATION]
        assert len(text[3]) == 1 and text[3][0].endswith(RESET_CHECK)
        assert not any(word in recorder.requests[3].lower() for word in ("blue", "green", "beads"))
        assert all(result["anchors"].values())
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gemini-key-file", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled")
    report = exercise()
    if args.gemini_key_file:
        with tempfile.TemporaryDirectory() as tmp:
            report = run(Path(tmp), GOOGLE, args.gemini_key_file)
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.gemini_key_file and args.gemini_key_file.read_text().strip() in output:
        raise RuntimeError("Refusing to emit credential")
    print(output)
    if not all(report["anchors"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
