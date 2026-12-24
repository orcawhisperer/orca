"""Verify saved routines against a disposable daemon, including paused steps."""
import json
import tempfile
from pathlib import Path

from assistant_checks import models, session_request
from replay import daemon, stub, timelines, wait_for

ROUTINES = """
[[routines]]
name = "cabin"
triggers = ["start cabin", "cabin time", "stop", "cancel", "never mind", "local mode",
            "turn off conversation mode", "new topic", "what time is it"]
reply = "Cabin ready."

[[routines.steps]]
tool = "theme_set"
args = { theme_name = "Lagoon" }

[[routines.steps]]
tool = "launch_app"
args = { app = "editor" }

[[routines]]
name = "studio"
triggers = ["Please cabin time!", "art studio"]

[[routines.steps]]
tool = "launch_app"
args = { app = "browser" }
"""

FAKE = """
from pathlib import Path
import sys
import time

home = Path.home()
case = (home / "case").read_text()
args = sys.argv[1:]
if args == ["theme", "list"]:
    if case in ("cancel", "switch", "replace"):
        (home / "entered").touch()
        for _ in range(500):
            if (home / "release").exists():
                break
            time.sleep(.01)
        else:
            (home / "timeout").touch()
    print("Lagoon")
elif args == ["theme", "current"]:
    print("Other" if case == "ignored" else "Lagoon")
elif args[:1] in (["theme"], ["launch"]):
    with (home / "actions").open("a") as log:
        print(*args, file=log)
    if case == "failed" and args[0] == "theme":
        sys.exit(1)
"""


def trial(home):
    config = home / ".config/orca"
    config.mkdir(parents=True)
    routines = config / "routines.toml"
    routines.write_text(ROUTINES)
    routines.chmod(0o600)
    actions = home / "actions"
    count = 0
    with models() as (cfg, brain), daemon(home, cfg, private=False) as ctl:
        stub(home, "omarchy", FAKE)
        assert "cabin" in ctl("routines", "list")
        for words in (["ask", "--no-tts", "Start cabin"], ["routines", "run", "cabin"]):
            for case in ("applied", "ignored", "failed", "cancel", "switch", "replace"):
                entered = home / "entered"
                release = home / "release"
                entered.unlink(missing_ok=True)
                release.unlink(missing_ok=True)
                (home / "case").write_text(case)
                actions.write_text("")
                with ctl("--json", *words, background=True) as process:
                    if case in ("cancel", "switch", "replace"):
                        try:
                            wait_for(entered.exists, "routine theme lookup")
                            if case == "cancel":
                                ctl("cancel")
                            elif case == "switch":
                                ctl("mode", "cycle")
                            else:
                                # Keep the first step blocked until the replacement
                                # has taken ownership and cancelled this exact turn.
                                def cancelled():
                                    traces = timelines((home / "daemon.log").read_text())
                                    return {k for k, v in traces.items() if "Cancel" in dict(v)}

                                prior = cancelled()
                                with ctl("ask", "--no-tts", "What time is it?", background=True) as turn:
                                    try:
                                        wait_for(lambda: cancelled() - prior, "new turn taking ownership")
                                    finally:
                                        release.touch()
                                    turn.communicate(timeout=8)
                                    assert turn.returncode == 0
                        finally:
                            release.touch()
                    output = process.communicate(timeout=9)[0]
                    assert (process.returncode == 0) == (case == "applied"), (case, output)
                result = json.loads(output)
                assert not (home / "timeout").exists()
                if case == "applied":
                    expected = ["theme set Lagoon", "launch editor"]
                    assert "Cabin ready." in output
                elif case in ("ignored", "failed"):
                    expected = ["theme set Lagoon"]
                    assert "step 1 of 2" in output and "Cabin ready." not in output
                    if words[0] == "ask":
                        assert [c["ok"] for c in result["tool_calls"]] == [False]
                else:
                    expected = []
                    assert "cancelled" in output.lower() and "Cabin ready." not in output
                assert actions.read_text().splitlines() == expected, (case, actions.read_text())
                if case == "switch":
                    ctl("mode", "set", "local")
                assert not brain.requests
                count += 1

        (home / "case").write_text("applied")
        for request in ("Stop", "Never mind", "Cancel", "New topic", "Local mode",
                        "Turn off conversation mode", "What time is it?", "Cabin time"):
            actions.write_text("")
            result = session_request(ctl, request)
            assert result["matched_rule"] and not result["matched_rule"].startswith("routine:"), result
            if request == "Cabin time":
                assert result["matched_rule"] == "routine_ambiguous", result
            assert not actions.read_text() and not brain.requests
            count += 1
        try:
            ctl("routines", "run", "cabin time")
        except RuntimeError as error:
            assert "more than one routine" in str(error)
        else:
            raise AssertionError("accepted an ambiguous phrase")
        assert not actions.read_text()
        ctl("routines", "run", "studio")
        assert actions.read_text().splitlines() == ["launch browser"] and not brain.requests
    return count + 2


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Keep Python assertions enabled.")
    with tempfile.TemporaryDirectory(prefix="orca-routine-", dir="/tmp") as root:
        print(f"Passed {trial(Path(root))} saved routine checks.")
