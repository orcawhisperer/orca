"""Disposable background-job and credential checks with real Git and Bubblewrap.

Run after building Orca. Requires a Linux filesystem outside /tmp for the
temporary home because Bubblewrap hides /tmp. No model keys, signed-in apps,
agent subscriptions or external services are used. A test harness makes only
fixed edits to a single synthetic document.
"""
import argparse
import fcntl
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
import time

from assistant_checks import models
import replay


TEMPLATE = replay.CONFIG.replace('[jobs]\nenabled = false', '''[jobs]
enabled = true
default_workdir = "~/Work/Notebook"
allowed_workdirs = ["~/Work"]
announce_on_complete = false
worker_sandbox = "bwrap"
require_execute_approval = true
isolate_git_worktree = true
job_timeout_secs = 12
idle_timeout_secs = 10''')
KEY_PATH = 'Documents/lilac.txt'
KEY = "SyntheticOrcaFixture-123456"
SECRET_FILES = ("API_KEY", "API KEY", "GEMINI_API_KEY", "API_KEYS", "OPENAI_API_KEY", KEY_PATH)
HARNESS = r'''
import fcntl, json, os, sys, time, uuid
from pathlib import Path
home = Path.home()
assert home.name.startswith("orca-job-")
assert "--sandbox" in sys.argv
mode = sys.argv[sys.argv.index("--mode") + 1]
assert mode in {"accept-edits", "plan"}
assert "GEMINI_API_KEY" not in os.environ
for filename in FILES:
    try:
        data = (home / filename).read_bytes()
    except OSError:
        continue
    assert not data, "worker can read a synthetic credential"
file = Path("README.md")
assert file.read_text().startswith("Synthetic notebook")
if mode == "accept-edits":
    assert Path.cwd().is_relative_to(home / ".local/state/orca/worktrees")
    file.write_text("Synthetic notebook\nReviewed by test editor.\n")
    response = "Prepared a notebook change."
else:
    try:
        with file.open("a"):
            pass
    except OSError:
        response = "Finished read-only planning."
    else:
        raise AssertionError("Planning worker has write access")
if any("slowly" in arg for arg in sys.argv):
    with file.open("r") as running:
        fcntl.flock(running, fcntl.LOCK_EX)
        time.sleep(25)
print(json.dumps({"event":"result", "result":{"conversation_id":str(uuid.uuid4()),
       "status":"SUCCESS", "response":response, "duration_seconds":0.2, "num_turns":1}}))
'''
ORIGINAL = "Synthetic notebook\nFirst draft.\n"
EDITED = "Synthetic notebook\nReviewed by test editor.\n"
GOAL = "Delegate a task to edit the project README in the background."


def prepare(home):
    repo = home / "Work/Notebook"
    repo.mkdir(mode=0o700, parents=True)
    tools = home / "bin"
    tools.mkdir()
    for name in ("git", "pasta", "bwrap"):
        binary = shutil.which(name)
        if not binary:
            raise RuntimeError(f"Install {name} first")
        (tools / name).symlink_to(Path(binary).resolve(strict=True))
    replay.stub(home, "agy", "FILES = " + repr(SECRET_FILES) + "\n" + HARNESS)
    readme = repo / "README.md"
    readme.write_text(ORIGINAL)
    env = dict(HOME=str(home), PATH=str(tools), GIT_CONFIG_NOSYSTEM="1")
    for args in [
        ["init", "-q", "--initial-branch=main"], ["add", "README.md"],
        ["-c", "user.name=Test Editor", "-c", "user.email=test@example.invalid",
         "commit", "-q", "-m", "Initial test document"],
    ]:
        subprocess.run(["git", *args], cwd=repo, env=env, check=True, timeout=5)
    (home / "Documents").mkdir()
    for relative in SECRET_FILES:
        path = home / relative
        path.write_text(KEY + "\n")
        path.chmod(0o600)
    return readme


@contextmanager
def fixture(home, config, *, key=True):
    extra = config.replace('mode = "local"', 'mode = "hybrid"')
    if key:
        extra += f'\n[gemini]\napi_key_file = "~/{KEY_PATH}"\n'
    with replay.daemon(home, extra, config_template=TEMPLATE, runtime=home / "runtime") as ctl:
        yield ctl


def test_credentials(home, config):
    path = home / KEY_PATH
    path.write_text("This used to be a harmless lilac document.")
    db = home / ".local/state/orca/file_index.db"

    def cached():
        with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
            return [conn.execute(f"SELECT COUNT(*) FROM {table} WHERE path=?", (str(path),)).fetchone()[0]
                    for table in ("files", "file_snippets", "file_snippets_fts")]

    with fixture(home, config, key=False) as ctl:
        ctl("files", "reindex")
        replay.wait_for(lambda: cached() == [1, 1, 1], "seed document did not reach the index")
    path.write_text(KEY + "\n")
    with fixture(home, config) as ctl:
        assert cached() == [0, 0, 0]
        ctl("files", "reindex")
        assert cached() == [0, 0, 0]
        for op in ("open", "preview"):
            try:
                result = ctl("files", op, str(path))
            except RuntimeError as err:
                result = str(err)
            assert KEY not in result and "private" in result.lower(), result.replace(KEY, "[redacted]")
        assert not (home / "opened").exists()
        assert KEY not in (home / "daemon.log").read_text()


def overlay(home):
    path = home / ".local/state/orca/ui_state.json"
    return json.loads(path.read_text()).get("active_overlay")


def request(ctl, brain, goal=GOAL):
    brain.call = ("delegate_task", {"mode": "execute", "goal": goal})
    brain.answer = "I already applied it."
    return ctl("ask", "--no-tts", goal)


def invoke(ctl, card, action):
    return json.loads(ctl("--json", "ui-action", card["surface_id"], action, card["nonce"]))


def jobs(ctl):
    return json.loads(ctl("--json", "jobs"))


def detail(ctl, uid):
    return json.loads(ctl("--json", "job-show", uid))


def diff(home, old_nonce=None):
    path = home / ".local/state/orca/ui_state.json"

    def current():
        return next((s for s in json.loads(path.read_text())["drawer_surfaces"]
                     if s["category"] == "job_diff" and s["nonce"] != old_nonce), None)

    replay.wait_for(current, "reviewed worktree card")
    return current()


def rejected(ctl, card, action="approve_execute"):
    try:
        reply = invoke(ctl, card, action)
    except RuntimeError as err:
        assert "error" in str(err).lower()
        return
    assert reply.get("kind") == "error", reply.get("kind")


def propose(home, ctl, brain):
    answer = request(ctl, brain)
    assert "approval" in answer.lower() and "applied" not in answer.lower(), answer
    replay.wait_for(lambda: overlay(home) is not None, "job approval did not appear")
    card = overlay(home)
    assert card["category"] == "approval" and "worktree" in json.dumps(card).lower()
    assert "Bubblewrap sandbox required" in json.dumps(card) and "charges" in json.dumps(card)
    assert not jobs(ctl)["active"]
    return card


@contextmanager
def controlled_git(home):
    # Only replace the private fixture's symlink. Never write through to Git.
    git = home / "bin/git"
    assert git.is_symlink()
    binary = str(git.resolve(strict=True))
    git.unlink()
    try:
        replay.stub(home, "git", "binary = " + repr(binary) + "\n" + r"""
from pathlib import Path
import os, sys, time
home = Path(__file__).parent.parent
if "--numstat" in sys.argv and (home / "fail-preview").exists():
    sys.exit(1)
if "--verify" in sys.argv and (home / "hold-approval").exists():
    (home / "verifying").touch()
    end = time.monotonic() + 6
    while (home / "hold-approval").exists() and time.monotonic() < end:
        time.sleep(.01)
os.execv(binary, [binary, *sys.argv[1:]])
""")
        yield
    finally:
        git.unlink(missing_ok=True)
        git.symlink_to(binary)


def test_handoff(home, config, brain, readme):
    hold, entered = home / "hold-approval", home / "verifying"
    checks = []
    with controlled_git(home), fixture(home, config) as ctl:
        for name, action, command in [
            ("escape", "approve_execute", ("cancel",)),
            ("new request", "approve_execute", ("ask", "--no-tts", "What time is it?")),
            ("new topic", "approve_execute", ("new-topic",)),
            ("mode switch", "approve_execute", ("mode", "set", "local")),
            ("plan", "run_plan_only", ("cancel",)),
        ]:
            card = propose(home, ctl, brain)
            entered.unlink(missing_ok=True)
            hold.touch()
            with ctl("ui-action", card["surface_id"], action, card["nonce"], background=True) as proc:
                try:
                    replay.wait_for(entered.exists, "stalled Git approval")
                    assert not overlay(home)
                    answer = ctl(*command)
                    assert "Nothing active" not in answer, answer
                    if name == "mode switch":
                        ctl("mode", "set", "hybrid")
                finally:
                    hold.unlink()
                result = proc.communicate(timeout=8)[0]
                assert "cancel" in result.lower() and proc.returncode, (name, result)
            current = jobs(ctl)
            assert not current["active"] and not current["recent"], name
            assert readme.read_text() == ORIGINAL
            checks.append(name)
    return checks


def test_preview_failure(home, config, brain, readme):
    with controlled_git(home), fixture(home, config) as ctl:
        card = propose(home, ctl, brain)
        fail = home / "fail-preview"
        fail.touch()
        uid = invoke(ctl, card, "approve_execute")["id"]
        replay.wait_for(lambda: not jobs(ctl)["active"], "worker with unavailable diff")
        job = detail(ctl, uid)
        assert job["worktree_state"] == "pending_review" and not job.get("review_id")
        doc = Path(job["worktree_path"]) / "README.md"
        assert doc.read_text() == EDITED and readme.read_text() == ORIGINAL
        initial = diff(home)
        assert "refresh_review" in json.dumps(initial)
        for action in ("apply_changes", "discard_worktree"):
            assert action not in json.dumps(initial)
            rejected(ctl, initial, action)
        try:
            ctl("job-review", uid)
        except RuntimeError as e:
            assert "numstat" in str(e)
        else:
            raise AssertionError("Git failure accepted")
        fail.unlink()
        ctl("job-review", uid)
        recovered = diff(home, initial["nonce"])
        assert "Reviewed by test editor" in json.dumps(recovered)
        invoke(ctl, recovered, "discard_worktree")
        assert not doc.exists() and readme.read_text() == ORIGINAL


def test_revocation(home, config, brain, readme):
    checks = []
    repo = readme.parent
    with fixture(home, config) as ctl:
        for change in ("deny", "cancel", "topic", "mode", "new_request", "directory", "git_directory", "head"):
            card = propose(home, ctl, brain)
            if change == "deny":
                assert "denied" in invoke(ctl, card, "deny")["message"].lower()
            elif change == "cancel":
                ctl("cancel")
            elif change == "topic":
                ctl("new-topic")
            elif change == "mode":
                ctl("mode", "set", "local")
                ctl("mode", "set", "hybrid")
            elif change == "new_request":
                ctl("ask", "--no-tts", "What time is it?")
            elif change in ("directory", "git_directory"):
                # Replace the folder while keeping the displayed path and HEAD identical.
                target = repo if change == "directory" else repo / ".git"
                previous = home / ("old-" + change)
                target.rename(previous)
                shutil.copytree(previous, target)
            else:
                subprocess.run([home / "bin/git", "-c", "user.name=Test",
                                "-c", "user.email=test@example.invalid", "commit", "-q",
                                "--allow-empty", "-m", "A new revision"], check=True, cwd=repo,
                               env=dict(HOME=str(home), PATH=str(home / "bin"), GIT_CONFIG_NOSYSTEM="1"),
                               timeout=5)
            rejected(ctl, card)
            replay.wait_for(lambda: not overlay(home), "dismiss old approval")
            current = jobs(ctl)
            assert not current["active"] and not current["recent"], change
            assert readme.read_text() == ORIGINAL
            checks.append(change)
        card = propose(home, ctl, brain)
        plan = invoke(ctl, card, "run_plan_only")
        assert plan["mode"] == "plan"
        replay.wait_for(lambda: not jobs(ctl)["active"], "read-only plan")
        result = detail(ctl, plan["id"])
        assert result["status"] == "completed" and "read-only" in result["summary"]
        rejected(ctl, card)
        assert readme.read_text() == ORIGINAL
    return checks


def staged(home, ctl, brain, readme):
    card = propose(home, ctl, brain)
    job = invoke(ctl, card, "approve_execute")
    assert job["mode"] == "execute"
    uid = job["id"]
    rejected(ctl, card)
    replay.wait_for(lambda: not jobs(ctl)["active"], "isolated edit")
    result = detail(ctl, uid)
    assert result["status"] == "completed" and result["worktree_state"] == "pending_review", (
        result["status"], result["worktree_state"], result.get("error_text"))
    assert "Reviewed by test editor" in result["diff_preview"]
    assert readme.read_text() == ORIGINAL
    path = Path(result["worktree_path"])
    assert path.is_relative_to(home / ".local/state/orca/worktrees")
    assert (path / "README.md").read_text() == EDITED
    return uid, path, diff(home)


def test_retention(home, config, brain, readme):
    """A completed worker is not permission to discard its pending edits."""
    with fixture(home, config) as ctl:
        uid, path, _ = staged(home, ctl, brain, readme)
        pending = path / "README.md"
        # Include an unsaved user edit made *after* the initial review.
        changed = "Edited locally while waiting for a decision.\n"
        pending.write_text(changed)
        with closing(sqlite3.connect(home / ".local/state/orca/ledger.db")) as db:
            db.execute("UPDATE jobs SET created_at_utc='2001-01-01T00:00:00Z' WHERE id=?", (uid,))
            db.commit()
        for args in (("--older-than", "30"), ("--all",)):
            result = json.loads(ctl("--json", "purge", *args))
            assert result["kind"] == "purged"
            assert pending.read_text() == changed and readme.read_text() == ORIGINAL
            assert detail(ctl, uid)["worktree_state"] == "pending_review"
    # Startup applies retention independently. A fresh review should work.
    with fixture(home, config) as ctl:
        assert pending.read_text() == changed and readme.read_text() == ORIGINAL
        assert detail(ctl, uid)["worktree_state"] == "pending_review"
        ctl("job-review", uid)
        assert changed.rstrip() in detail(ctl, uid)["diff_preview"]
        ctl("job-discard", uid)
        assert not path.exists() and readme.read_text() == ORIGINAL
        result = json.loads(ctl("--json", "purge", "--older-than", "30"))
        assert result["deleted_jobs"] == 1


def test_reviews(home, config, brain, readme):
    with fixture(home, config) as ctl:
        uid, path, card = staged(home, ctl, brain, readme)
        readme.write_text("Unsaved local work.\n")
        rejected(ctl, card, "apply_changes")
        assert readme.read_text() == "Unsaved local work.\n"
        assert detail(ctl, uid)["worktree_state"] == "pending_review" and path.is_dir()
        new_card = diff(home, card["nonce"])
        rejected(ctl, card, "apply_changes")
        invoke(ctl, new_card, "discard_worktree")
        assert detail(ctl, uid)["worktree_state"] == "discarded"
        assert not path.exists() and readme.read_text() == "Unsaved local work.\n"
        readme.write_text(ORIGINAL)
        second, path, old_card = staged(home, ctl, brain, readme)
    with fixture(home, config) as ctl:
        card = diff(home, old_card["nonce"])
        rejected(ctl, old_card, "apply_changes")
        assert readme.read_text() == ORIGINAL and path.is_dir()
        # Protect user edits in both directions. Refreshing is never approval.
        source = path / "README.md"
        late = "Unreviewed post-completion change.\n"
        source.write_text(late)
        rejected(ctl, card, "apply_changes")
        retry = diff(home, card["nonce"])
        rejected(ctl, retry, "discard_worktree")
        refresh = diff(home, retry["nonce"])
        assert readme.read_text() == ORIGINAL and source.read_text() == late
        invoke(ctl, refresh, "refresh_review")
        amended = diff(home, refresh["nonce"])
        assert late.strip() in json.dumps(amended)
        assert readme.read_text() == ORIGINAL
        source.write_text(EDITED)
        reviewed = json.loads(ctl("--json", "job-review", second))
        assert "Reviewed by test editor" in reviewed["diff_preview"]
        rejected(ctl, amended, "apply_changes")
        current = diff(home, amended["nonce"])
        invoke(ctl, current, "apply_changes")
        assert readme.read_text() == EDITED
        assert detail(ctl, second)["worktree_state"] == "applied" and not path.exists()
        rejected(ctl, card, "apply_changes")
        assert readme.read_text() == EDITED


def locked(document):
    """Observe this test worker without examining unrelated processes or their arguments."""
    if not document.exists():
        return False
    with document.open("r") as fd:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def slow_job(ctl, home):
    queued = json.loads(ctl("--json", "job-run", "--mode", "execute", "Edit the README slowly"))
    uid = queued["id"]
    path = Path(detail(ctl, uid)["worktree_path"])
    assert path.is_relative_to(home / ".local/state/orca/worktrees")
    doc = path / "README.md"
    replay.wait_for(lambda: locked(doc), "worker did not begin editing")
    assert doc.read_text() == EDITED
    return uid, doc


def voice(ctl, home, phrase):
    replay.stub(home, "superwhisper", f"""
import sys
if sys.argv[1] == "transcribe":
    print({phrase!r})
else:
    print("{{}}")
""")
    ready = home / "capture-ready"
    ready.unlink(missing_ok=True)
    ctl("ptt-start")
    replay.wait_for(ready.exists, "private microphone")
    return ctl("ptt-stop")


def test_multiple(home, config, brain, readme):
    with fixture(home, config) as ctl:
        count = len(brain.requests)
        pending = [slow_job(ctl, home) for _ in range(2)]
        voice(ctl, home, "Local mode.")
        assert sorted(json.loads(ctl("--json", "mode", "status"))["continuing_jobs"]) == sorted(
            uid for uid, _ in pending)
        answer = ctl("ask", "--no-tts", "What jobs are running?")
        assert "2 background jobs" in answer, answer
        try:
            voice(ctl, home, "Stop the background job.")
        except RuntimeError as err:
            assert "Several jobs" in str(err) and "t0_fixed:cancel_background_job" in str(err)
        else:
            raise AssertionError("a spoken stop selected a job without confirmation")
        assert len(jobs(ctl)["active"]) == 2 and all(locked(doc) for _, doc in pending)
        assert len(brain.requests) == count
        ctl("job-cancel", pending[0][0])
        voice(ctl, home, "Stop the background job.")
        replay.wait_for(lambda: not jobs(ctl)["active"], "spoken stop of remaining job")
        for action in ("job-apply", "job-discard"):
            try:
                ctl(action)
            except RuntimeError as err:
                assert "Several jobs" in str(err), str(err)
            else:
                raise AssertionError(f"{action} chose an ambiguous job")
        for uid, doc in pending:
            assert doc.read_text() == EDITED and not locked(doc)
            ctl("job-discard", uid)
        assert readme.read_text() == ORIGINAL
        ctl("mode", "set", "hybrid")


def test_legacy_review(home, config, brain, readme):
    with fixture(home, config) as ctl:
        uid, path, _ = staged(home, ctl, brain, readme)
    # Simulate an older pending review with no persisted snapshot.
    with closing(sqlite3.connect(home / ".local/state/orca/ledger.db")) as db:
        db.execute("UPDATE jobs SET review_id=NULL, diff_tree_sha=NULL WHERE id=?", (uid,))
        db.commit()
    with fixture(home, config) as ctl:
        try:
            ctl("job-apply", uid)
        except RuntimeError as err:
            assert "fresh review" in str(err), str(err)
        else:
            raise AssertionError("legacy row applied without a snapshot")
        assert path.is_dir() and readme.read_text() == ORIGINAL
        ctl("job-review", uid)
        ctl("job-discard", uid)
        assert not path.exists() and readme.read_text() == ORIGINAL


def test_stops(home, config, brain, readme):
    with fixture(home, config) as ctl:
        uid, doc = slow_job(ctl, home)
        model_calls = len(brain.requests)
        switch = ctl("mode", "set", "local")
        assert f"job-cancel {uid}" in switch and "network" in switch, switch
        assert json.loads(ctl("--json", "mode", "status"))["continuing_jobs"] == [uid]
        assert locked(doc)
        try:
            ctl("job-run", "Analyze this project")
        except RuntimeError as err:
            assert "remote models" in str(err)
        else:
            raise AssertionError("Local accepted new remote work")
        answer = ctl("ask", "--no-tts", "What jobs are running?")
        assert "One background job" in answer, answer
        ctl("ask", "--no-tts", "Don't stop the background job.")
        assert locked(doc)
        answer = ctl("ask", "--no-tts", "Stop the background job.")
        assert "stopped the background job" in answer and "review" in answer, answer
        assert not locked(doc) and not jobs(ctl)["active"]
        assert not json.loads(ctl("--json", "mode", "status")).get("continuing_jobs")
        assert detail(ctl, uid)["status"] == "cancelled"
        assert detail(ctl, uid)["worktree_state"] == "pending_review"
        assert readme.read_text() == ORIGINAL and len(brain.requests) == model_calls
        ctl("job-discard", uid)
        ctl("mode", "set", "hybrid")
        uid, doc = slow_job(ctl, home)
        ctl.daemon.kill()
        ctl.daemon.wait(timeout=5)
        replay.wait_for(lambda: not locked(doc), "worker survived daemon crash")

    with fixture(home, config) as ctl:
        result = detail(ctl, uid)
        assert result["status"] == "failed" and result["worktree_state"] == "pending_review"
        assert doc.read_text() == EDITED and readme.read_text() == ORIGINAL
        assert not jobs(ctl)["active"]
        invoke(ctl, diff(home), "discard_worktree")
        assert not doc.exists() and readme.read_text() == ORIGINAL


def run(parent):
    with tempfile.TemporaryDirectory(prefix="orca-job-", dir=parent) as folder, models() as (cfg, brain):
        home = Path(folder).resolve()
        readme = prepare(home)
        test_credentials(home, cfg)
        test_retention(home, cfg, brain, readme)
        handoff = test_handoff(home, cfg, brain, readme)
        stopped = test_revocation(home, cfg, brain, readme)
        test_preview_failure(home, cfg, brain, readme)
        test_stops(home, cfg, brain, readme)
        test_multiple(home, cfg, brain, readme)
        test_legacy_review(home, cfg, brain, readme)
        test_reviews(home, cfg, brain, readme)
        assert KEY not in json.dumps(brain.requests)
        return {"handoff": handoff, "pending_survives_retention": True, "preview_recovered": True, "revoked": stopped, "credential_checks": True, "worker": "synthetic",
                "local_mode_warning": True, "local_stop": True, "spoken_stop": True,
                "ambiguous_job_protected": True, "legacy_review": True, "stale_review": True,
                "crash": "worker released its lock and partial work recovered",
                "plan_read_only": True, "conflict": "user changes preserved",
                "discarded": True, "restart": True, "applied": "reviewed change only"}


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temp-parent", type=Path, default=Path.cwd() / "target")
    print(json.dumps(run(parser.parse_args().temp_parent), indent=2))
