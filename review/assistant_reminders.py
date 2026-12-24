"""Check reminder receipts against an isolated scheduler and Omarchy test double."""

import json
import tempfile
import time
from pathlib import Path

from assistant_checks import models, session_request
from assistant_memory_control import outside_store
from replay import daemon, stub, wait_for

REQUEST = "Remind me in three minutes to bring the chairs."
LIST = "What reminders do I have?"

# The helper can report success before the timer appears, or raise an error
# after scheduling. The scheduler is an independent, read-only command.
SCHEDULER = """
from pathlib import Path
import json, sys, time
root = Path.home()
assert sys.argv[1:] == ["--user","list-timers","--all","--output=json","omarchy-reminder-*.timer"]
mode = (root / "mode").read_text()
after = (root / "submitted").exists()
if mode == "blocked" and not after:
    (root / "waiting").touch()
    for step in range(400):
        if (root / "release").exists():
            break
        time.sleep(.01)
if mode == "down" or (mode == "lost" and after):
    sys.exit(1)
if mode == "corrupt":
    print("unreadable")
    sys.exit()
if mode == "collision":
    stamp = int(time.time())
    print(json.dumps([{"unit":f"omarchy-reminder-3m-{i}.timer","next":(i+180)*1_000_000}
                      for i in range(stamp, stamp+3)]))
    sys.exit()
rows = json.loads((root / "schedule.json").read_text())
print(json.dumps([{"unit":r["timer"],"next":r["at"]*1_000_000} for r in rows]))
"""

HELPER = """
from pathlib import Path
import json, sys, time
root = Path.home()
mode = (root / "mode").read_text()
db = root / "schedule.json"
items = json.loads(db.read_text())
assert sys.argv[1] == "reminder"
if sys.argv[2:] == ["show", "--json"]:
    if mode == "broken_view":
        print("not a listing")
    else:
        print(json.dumps({"count":len(items),"active":bool(items),"reminders":items}))
    sys.exit()
with (root / "submitted").open("a") as f:
    f.write(json.dumps(sys.argv[2:]) + chr(10))
if mode == "ignored":
    sys.exit()
minutes = int(sys.argv[2])
message = sys.argv[3] if len(sys.argv)>3 else ""
stamp = int(time.time())
items.append(dict(timer=f"omarchy-reminder-{minutes}m-{stamp}.timer", minutes=minutes,
                  message="Original label" if mode == "renamed" else message,
                  at=stamp + (60 if mode == "soon" else minutes*60)))
db.write_text(json.dumps(items))
if mode == "late":
    print("Notification service failed.", file=sys.stderr)
    sys.exit(1)
"""


def display(home, private):
    marker = "CoastCitrus73"
    now = int(time.time())
    item = dict(timer=f"omarchy-reminder-6m-{now}.timer", minutes=6, message=marker, at=now+360)
    (home / "schedule.json").write_text(json.dumps([item]))
    mode = home / "mode"
    mode.write_text("normal")
    with models() as (cfg, planner), daemon(home, cfg.replace('mode = "local"', 'mode = "hybrid"'),
                                          private=private, keep_text=True) as ctl:
        stub(home, "systemctl", SCHEDULER)
        stub(home, "omarchy", HELPER)

        def visible():
            return json.loads(ctl("--json", "draft", "status"))["result_id"]

        count = session_request(ctl, "How many reminders do I have?")
        assert "one active" in count["reply_text"] and marker not in str(count)
        assert not visible() and count["matched_rule"] == "reminder_count"
        answer = session_request(ctl, "Show my reminders.")
        assert "one active" in answer["reply_text"] and marker not in str(answer)
        assert not planner.requests
        if private:
            assert not visible() and "Open Now" not in answer["reply_text"]
        else:
            assert visible() and "Open Now" in answer["reply_text"]
            preview = json.loads(ctl("--json", "result"))
            assert marker in preview["text"] and preview["revision"] == visible()
            assert marker not in (home / ".local/state/orca/ui_state.json").read_text()
            mode.write_text("broken_view")
            revised = session_request(ctl, LIST)
            assert "verify the labels" in revised["reply_text"] and not visible()
            mode.write_text("normal")
            session_request(ctl, LIST)
            assert visible() and json.loads(ctl("--json", "result"))["revision"] != preview["revision"]
            ctl("new-topic")
            assert not visible()
        assert not planner.requests and not (home / "submitted").exists()
        (home / "schedule.json").unlink()
        outside_store(home, marker)
    return dict(case="private" if private else "available", labels=int(not private),
                submissions=0, planner_requests=0, persisted=False)


def examine(home):
    def reset(mode):
        (home / "mode").write_text(mode)
        (home / "submitted").unlink(missing_ok=True)
        (home / "schedule.json").write_text("[]")

    def state():
        path = home / "submitted"
        args = [json.loads(row) for row in path.read_text().splitlines()] if path.exists() else []
        return args, json.loads((home / "schedule.json").read_text())

    results = []
    with models() as (cfg, planner), daemon(home, cfg.replace('mode = "local"', 'mode = "hybrid"')) as ctl:
        stub(home, "systemctl", SCHEDULER)
        stub(home, "omarchy", HELPER)
        for mode, submitted, active, confirmed in [
            ("normal", 1, 1, True),
            ("late", 1, 1, True),
            ("broken_view", 1, 1, False),
            ("ignored", 1, 0, False),
            ("renamed", 1, 1, False),
            ("soon", 1, 1, False),
            ("lost", 1, 1, False),
            ("collision", 0, 0, False),
            ("down", 0, 0, False),
            ("corrupt", 0, 0, False),
        ]:
            ctl("new-topic")
            reset(mode)
            reply = session_request(ctl, REQUEST)
            args, rows = state()
            assert len(args) == submitted and len(rows) == active, mode
            assert not args or args == [["3", "bring the chairs"]], (mode, args)
            calls = reply["tool_calls"]
            assert len(calls)==1 and calls[0]["name"]=="reminder_set" and calls[0]["ok"]==confirmed, mode
            answer = reply["reply_text"]
            assert ("Reminder scheduled" in answer) == confirmed, (mode, answer)
            assert ("notification" in answer) == (mode=="late"), (mode, answer)
            if not confirmed and submitted:
                assert "Check Omarchy" in answer
            listing = session_request(ctl, LIST)
            assert listing["matched_rule"] == "reminder_list"
            assert "chairs" not in str(listing) and "Original label" not in str(listing)
            if mode == "collision":
                assert "3 active desktop reminders" in listing["reply_text"]
            elif mode in ("down","corrupt","lost"):
                assert not listing["tool_calls"][0]["ok"]
                assert "couldn't check" in listing["reply_text"]
            else:
                assert listing["tool_calls"][0]["ok"]
                assert ("one active" if active else "no active") in listing["reply_text"]
            assert (args, rows) == state()
            results.append(dict(case=mode, submissions=len(args), entries_added=len(rows),
                                confirmed=confirmed, reply=answer, listing=listing["reply_text"]))

        reset("plain")
        plain = session_request(ctl, "Remind me in one minute.")
        assert state()[0] == [["1"]] and "scheduled for 1 minute." in plain["reply_text"]
        results.append(dict(case="plain", submissions=1, entries_added=1, confirmed=True))

        reset("blocked")
        with ctl("--json", "ask", "--no-tts", REQUEST, background=True) as pending:
            wait_for(lambda: (home / "waiting").exists(), "reminder schedule read")
            ctl("cancel")
            (home / "release").touch()
            pending.communicate(timeout=8)
        assert state() == ([], [])
        assert session_request(ctl, LIST)["tool_calls"][0]["ok"] and state() == ([], [])
        results.append(dict(case="blocked", submissions=0, entries_added=0, confirmed=False))
        assert not planner.requests
    return results


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    with tempfile.TemporaryDirectory() as folder:
        output = examine(Path(folder))
    for private in (True, False):
        with tempfile.TemporaryDirectory() as folder:
            output.append(display(Path(folder), private))
    print(json.dumps(output, indent=2))
