"""Two-note workflow through orcad, including real IPC and file identity checks.

By default use a private loopback model fixture. With --gemini-key-file, use
one potentially billable Gemini generation with disposable, synthetic notes.
Launchers are stand-ins. No actual document editor or external account is used.
"""
import argparse
import json
import re
import sqlite3
import tempfile
import time
from contextlib import closing, nullcontext
from pathlib import Path

from assistant_draft import FACTS, GOOGLE, MODEL, fixture, isolated
from replay import wait_for

SELECT = "Actually, use the first one. Read it and draft a three-line update here. Don’t publish it."
SEARCH = "Find my two project notes."
AMEND = "Shorten that draft to one sentence."


def find(ctl, files):
    turn = ctl("ask", "--no-tts", SEARCH)
    assert turn["matched_rule"] == "file_find", turn["route"]
    shown = turn["reply_text"]
    assert all(p.name in shown for p in files), shown
    return sorted(files, key=lambda p: shown.index(p.name))


def ask_for_review(ctl, files):
    first, second = find(ctl, files)
    opened = ctl("ask", "--no-tts", "Open the second one.")
    assert opened["matched_rule"] == "file_pick" and opened["route"] == "t0_fixed"
    select = ctl("ask", "--no-tts", SELECT)
    assert select["route"] == "t0_fixed" and not select["tool_calls"]
    assert "draft preview" in select["reply_text"]
    assert not any(p.name in select["reply_text"] for p in files)
    view = ctl("draft", "preview")
    assert view["kind"] == "draft_preview"
    assert view["item"] == 1 and view["path"].endswith(first.name)
    assert view["provider"] == "gemini" and view["model"] == MODEL and not view["local"]
    assert view["excerpt"] == first.read_text() and not view["truncated"]
    assert 0 < view["remaining_ms"] <= 120000
    return first, second, view["approval"]


def test_switches(ctl, files, calls):
    tested = []
    for name in ("replacement", "same_text_replacement", "overwrite", "symlink", "cancel",
                 "mode", "brain", "clear", "dismiss", "topic", "manual", "search",
                 "second_preview", "other_change"):
        ctl("new-topic")
        for path, text in files.items():
            path.unlink(missing_ok=True)
            path.write_text(text)
        ctl("files", "reindex")
        first, second = find(ctl, files)
        approval = ctl("draft", "select", "1")["approval"]
        if name in ("replacement", "same_text_replacement", "symlink"):
            first.replace(first.parent.parent / "previous")
            if name == "symlink":
                first.symlink_to(second)
            else:
                first.write_text(files[first] if name == "same_text_replacement" else "New source")
        elif name == "overwrite":
            first.write_text("New text")
        elif name == "other_change":
            second.write_text("Rotated")
        elif name == "cancel":
            ctl("cancel")
        elif name == "mode":
            for m in ("local", "hybrid"):
                ctl("mode", "set", m)
        elif name == "brain":
            for model in ("gemini-2.5-flash", MODEL):
                ctl("brain", "set", "gemini", model)
        elif name == "clear":
            ctl("draft", "clear")
        elif name == "dismiss":
            ctl("draft", "dismiss", approval)
        elif name == "topic":
            ctl("new-topic")
        elif name == "manual":
            ctl("draft", "replace", raw="Local edit.")
        elif name == "search":
            find(ctl, files)
        elif name == "second_preview":
            assert ctl("draft", "select", "2")["approval"] != approval
        else:
            raise AssertionError(name)
        denied = ctl("draft", "approve", approval, error=True)
        assert denied["kind"] == "error", name
        assert len(calls) == 1, name
        assert ctl("draft", "show")["text"] == ("Local edit." if name == "manual" else None)
        tested.append(name)
    return tested


def test_manual_review(ctl, files, calls):
    marker = "Basil will deliver 83 samples by Friday. Local edit AQC."
    changes = ("dismiss", "cancel", "topic", "search", "replace", "instruction", "mode", "brain")
    for change in (*changes, "approve"):
        ctl("draft", "replace", raw=marker)
        find(ctl, files)  # A fresh list must not erase the private-edit flag.
        result = ctl("ask", "--no-tts", AMEND)
        assert result["route"] == "t0_fixed" and not result["tool_calls"]
        assert marker not in result["reply_text"] and len(calls) == 1
        status = ctl("draft", "status")
        assert status["review_edit"] and marker not in str(status)
        review = ctl("draft", "preview")
        token = review["approval"]
        assert review["excerpt"] == marker and review["edit_instruction"] == AMEND
        assert not review["local"] and not review["truncated"] and review["lines"] == 1
        if change == "dismiss":
            ctl("draft", "dismiss", token)
        elif change == "cancel":
            ctl("cancel")
        elif change == "topic":
            ctl("new-topic")
        elif change == "search":
            find(ctl, files)
        elif change == "replace":
            ctl("draft", "replace", raw="Other")
        elif change == "instruction":
            ctl("draft", "revise", raw="Use a warm tone.")
        elif change == "mode":
            for mode in ("local", "hybrid"):
                ctl("mode", "set", mode)
        elif change == "brain":
            for model in ("gemini-2.5-flash", MODEL):
                ctl("brain", "set", "gemini", model)
        elif change == "approve":
            reply = ctl("draft", "approve", token)
            assert all(v in reply["text"] for v in FACTS[0])
            request = calls[-1][1]
            assert not request.get("tools") and len(request["contents"]) == 1
            assert json.loads(request["contents"][0]["parts"][0]["text"]) == {
                "source": marker, "editing_instruction": AMEND, "line_count": 1,
            }
        ctl("draft", "approve", token, error=True)
        assert len(calls) == 1 + int(change == "approve"), change
    return list(changes)


def pilot(ctl, home, stub):
    notes = {
        home / "Documents" / f"Project Notes {name}.txt": f"{person} will deliver {count} samples by {day}."
        for (person, count, day), name in zip(FACTS, ("Indigo", "Copper"))
    }
    for path, text in notes.items():
        path.write_text(text)
    ctl("files", "reindex")
    if stub:
        for ending in ("never mind", "actually stop", "cancel that"):
            find(ctl, notes)
            request = f"Use the first note for a draft, {ending}. Don't send it."
            result = ctl("ask", "--no-tts", request)
            assert not result["tool_calls"] and not stub[0], request
            assert ctl("draft", "preview", error=True)["kind"] == "error", request
    first, second, code = ask_for_review(ctl, notes)
    launched = home / "opened"
    wait_for(lambda: launched.exists() and launched.stat().st_size, "launcher")
    assert launched.read_text().splitlines() == [str(second)]
    if stub:
        assert not stub[0]
    facts = FACTS[list(notes).index(first)]
    other = FACTS[list(notes).index(second)]
    start = time.monotonic()
    draft = ctl("draft", "approve", code)
    start_ms = round(1000 * (time.monotonic() - start))
    ctl("draft", "approve", code, error=True)
    assert ctl("ask", "--no-tts", "What time is it?")["matched_rule"] == "time_now"
    start = time.monotonic()
    edit = ctl("ask", "--no-tts", AMEND)
    revise_ms = round(1000 * (time.monotonic() - start))
    assert edit["route"] == "t0_fixed" and not edit.get("prompt_tokens")
    for text, lines in ((draft["text"], 3), (edit["reply_text"], 1)):
        assert len(text.splitlines()) == lines and all(v in text for v in facts), text
        assert not any(v in text for v in other), text
        # A quantity on one line and its unit on another passes a naive fact
        # check but makes a poor update. This fixture only covers English.
        assert re.search(rf"\b{facts[1]}[ -]+samples\b", text, re.I), text
        deadline = rf"\b(?:by|(?:due|deadline)(?:\s+(?:is|[—-]))?)\s+{facts[2]}\b"
        assert re.search(deadline, text, re.I), text
        assert not re.search(rf"\b(?:on|after|before) {facts[2]}\b", text, re.I), text
        assert not re.search(r"\b(?:the|a|will|by|of|to|and|is)[ \t]*\n", text, re.I), text
        assert all(any(v.lower() in line.lower() for v in (*facts, "deliver", "sample"))
                   for line in text.splitlines()), text
    if stub:
        assert len(stub[0]) == 1
        for _, request in stub[0]:
            assert "tools" not in request
            assert not any(v in str(request) for v in (*other, str(home), first.name, second.name))
            parts = request["contents"]
            assert len(parts) == 1 and len(parts[0]["parts"]) == 1
            excerpt = json.loads(parts[0]["parts"][0]["text"])["source"]
            assert isinstance(excerpt, list) and " ".join(excerpt) == notes[first]
    current = ctl("draft", "show")
    marker = "ManualRevisionWJL."
    final = ctl("draft", "replace", "--if-revision", current["revision"], raw=marker)
    ctl("cancel")
    assert ctl("draft", "show")["text"] == final["text"] == marker
    summary = ctl("ask", "--no-tts", "What have you done?")["reply_text"]
    assert all(x in summary for x in (
        "asked the desktop to open result 2", "approved excerpt of result 1",
        "cloud model", "revised", "manual edit", "didn't change the source files or publish",
    )), summary
    assert launched.read_text().splitlines() == [str(second)]
    assert all(p.read_text() == text for p, text in notes.items())
    with closing(sqlite3.connect(home / ".local/state/orca/ledger.db")) as db:
        assert db.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
        rows = str(db.execute("SELECT transcript_raw,reply_text,tool_calls_json FROM turns").fetchall())
        assert not any(t in rows for t in (marker, "Basil", "Aria", code)), "leak in Activity"
    report = {
        "selected": first.name, "requested_open": second.name, "launcher_calls": 1,
        "hosted": not bool(stub), "provider": draft["model"], "generations": 1, "revision_on_device": True,
        "three_lines": draft["text"], "revision": edit["reply_text"], "activity": summary,
        "ms": [start_ms, revise_ms], "manual_edit_survived_stop": True, "one_use": True,
        "note_text_in_activity": False, "unintended_saves": 0, "source_edits": 0,
        "usage": [{k: r.get(k) for k in ("prompt_tokens", "completion_tokens")} for r in (draft, edit)],
    }
    if stub:
        report["revoked_without_generation"] = test_switches(ctl, notes, stub[0])
        report["manual_edit_revocations"] = test_manual_review(ctl, notes, stub[0])
        report["manual_edit_shared_once"] = len(stub[0]) == 2
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gemini-key-file", type=Path, help="Use real Gemini for one synthetic note.")
    opt = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled")
    endpoint = nullcontext((GOOGLE, None)) if opt.gemini_key_file else fixture()
    with tempfile.TemporaryDirectory(prefix="orca-pilot-", dir="/tmp") as path, endpoint as (url, stub):
        home = Path(path)
        with isolated(home, url, opt.gemini_key_file, notes=True) as ctl:
            result = pilot(ctl, home, stub)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
