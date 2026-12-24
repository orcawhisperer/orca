"""Exercise memory lifecycle, outbound boundaries and stale decisions on synthetic data."""

import json
import sqlite3
import tempfile
import time
from pathlib import Path

from assistant_checks import models
from assistant_draft import isolated
from replay import daemon


def outside_store(home, *markers):
    # Check what a user or a later recall can actually recover, including the
    # always-visible UI, daemon log and FTS. No claims about backups or SSD erasure.
    for path in home.rglob("*"):
        if not path.is_file() or path.name.startswith("ledger.db"):
            continue
        body = path.read_bytes()
        for marker in markers:
            assert marker.encode() not in body, (path.name, marker)
    db = next(home.rglob("ledger.db"))
    with sqlite3.connect(db) as conn:
        for table in ("turns", "turns_fts", "api_usage"):
            data = str(conn.execute(f"SELECT * FROM {table}").fetchall())
            assert not any(m in data for m in markers), table


def lifecycle(home):
    first, second, third = "CobaltBoat89", "SilkWave76", "NorthDoor34"
    with isolated(home, "http://127.0.0.1:9", None, notes=True) as ctl:
        one = ctl("memory", "add", "--stdin", "--pin", raw=f"My drawer label is {first}.")
        assert one.pop("kind") == "memory_item"
        mid = one["id"][:8]
        ctl("memory", "edit", mid[:6], "--unpin", error=True)
        ctl("memory", "edit", mid, "--stdin", raw="a" * 401, error=True)
        assert ctl("memory", "list")["items"] == [one]
        changed = ctl("memory", "edit", mid, "--stdin", "--unpin", "--if-updated",
                      one["updated_ts_utc"], raw=f"My drawer label is {second}.")
        assert changed.pop("kind") == "memory_item"
        assert changed["id"] == one["id"] and changed["ts_utc"] == one["ts_utc"]
        assert not changed["pinned"] and first not in str(changed)
        ctl("memory", "forget", mid, "--if-updated", one["updated_ts_utc"], error=True)
        ctl("memory", "edit", mid, "--pin", "--if-updated", one["updated_ts_utc"], error=True)
        assert ctl("memory", "list")["items"] == [changed]
        assert not ctl("memory", "list", "--query", first)["items"]
        assert second in str(ctl("memory", "recall", second))
        new = ctl("memory", "edit", mid, "--pin")
        assert new["pinned"] and second in new["content"]
        saved = ctl("ask", "--no-tts", "--stdin", raw=f"Remember that my front door label is {third}.")
        assert third in saved["reply_text"]
        time.sleep(.12)
        outside_store(home, first, second, third)
        ctl("memory", "forget", mid, "--if-updated", new["updated_ts_utc"])
        ctl("memory", "forget", third)
        assert not ctl("memory", "list")["items"]
        time.sleep(.1)
        outside_store(home, first, second, third)
    return dict(stale_mutations_blocked=2, private_markers=3, forgotten=2)


def local_retention(home):
    marker = "CobaltCabinTQF"
    with models() as (cfg, brain), daemon(home, cfg, private=False) as ctl:
        ctl("memory", "add", "--pin", f"My favorite cabin is {marker}.")
        brain.answer = f"For your {marker} book, try a short title."
        answer = ctl("ask", "--no-tts", "Suggest a title for my cabin book.")
        assert marker in answer and brain.saw(marker, "offline"), "pinned local control"
        ctl("memory", "forget", marker)
        brain.answer = "A short title."
        brain.requests.clear()
        ctl("ask", "--no-tts", "Can you offer one more idea?")
        assert len(brain.requests) == 1
        assert marker not in json.dumps(brain.requests)
        assert "Past turns (" not in ctl("memory", "recall", marker)
        outside_store(home, marker)
    return dict(local_pinned=True, leaked_to_followup=False)


def answer_service():
    """Returns a controlled Gemini-compatible endpoint for consent and race checks."""
    import contextlib
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    @contextlib.contextmanager
    def run():
        requests = []
        started, finish = threading.Event(), threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append(body)
                content = body["contents"][0]["parts"][0]["text"]
                if "hold" in content:
                    started.set()
                    finish.wait(8)
                result = {"role": "model", "parts": [{"text": "Location is CobaltStation87."}]}
                reason = "MAX_TOKENS" if "short" in content else "STOP"
                if "action" in content:
                    result["parts"].append({"functionCall": {"name": "timer_set", "args": {"duration_secs": 120}}})
                payload = json.dumps({
                    "candidates": [{"content": result, "finishReason": reason}],
                    "usageMetadata": {"promptTokenCount": 112, "candidatesTokenCount": 9},
                }).encode()
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
            worker.start()
            try:
                yield f"http://127.0.0.1:{server.server_port}", requests, started, finish
            finally:
                finish.set()
                server.shutdown()
                worker.join()

    return run()


def consent(home):
    fact = "My departure point is CobaltStation87."
    other = "I love PecanPalace94."
    followup = "Which station am I leaving from?"
    with answer_service() as (url, requests, started, finish), isolated(home, url, None, notes=True) as ctl:
        saved = ctl("memory", "add", "--stdin", raw=fact)
        mid = saved["id"]
        ctl("memory", "add", "--pin", "--stdin", raw=other)

        def review():
            data = ctl("memory", "review", mid)
            assert data["origin"] == url and data["provider"] == "gemini"
            assert data["item"]["content"] == fact and other not in str(data)
            return data["approval"]

        old = review()
        current = review()
        assert current != old
        ctl("memory", "ask", old, raw=followup, error=True)
        ctl("memory", "dismiss", old)
        ctl("memory", "ask", "not-approved", raw=followup, error=True)
        assert not requests
        answer = ctl("memory", "ask", current, raw=followup)
        assert answer["text"] == "Location is CobaltStation87." and answer["prompt_tokens"] == 112
        assert len(requests) == 1
        usage = ctl("usage")
        assert (usage["prompt_tokens"], usage["completion_tokens"]) == (112, 9)
        body = requests[0]
        wire = json.loads(body["contents"][0]["parts"][0]["text"])
        assert wire == {"saved_fact": fact, "question": followup}
        assert len(body["contents"]) == 1 and "tools" not in body
        assert other not in json.dumps(body) and mid not in json.dumps(body)
        ctl("memory", "ask", current, raw=followup, error=True)
        for action in ("dismiss", "cancel", "new-topic", "edit"):
            token = review()
            if action == "dismiss":
                ctl("memory", "dismiss", token)
            elif action == "edit":
                ctl("memory", "edit", mid, "--pin")
            else:
                ctl(action)
            ctl("memory", "ask", token, raw=followup, error=True)
        ctl("memory", "ask", review(), raw="Keep this local. Where am I going?", error=True)
        assert len(requests) == 1, "review rejection must not transmit data"
        for question in ("Give a short answer", "Try an action"):
            ctl("memory", "ask", review(), raw=question, error=True)
        assert ctl("timers", "list")["timers"] == []
        aborted = {}
        for action in ("cancel", "new-topic", "dismiss", "edit", "forget"):
            started.clear()
            finish.clear()
            key = review()
            pending = ctl("memory", "ask", key, background=True)
            pending.stdin.write("Please hold this request.")
            pending.stdin.close()
            pending.stdin = None
            try:
                assert started.wait(3)
                ctl("memory", "ask", key, raw="Repeat the same question", error=True)
                start = time.monotonic()
                if action == "dismiss":
                    ctl("memory", "dismiss", key)
                elif action == "edit":
                    ctl("memory", "edit", mid, "--unpin")
                    finish.set()
                elif action == "forget":
                    ctl("memory", "forget", mid)
                    finish.set()
                else:
                    ctl(action)
                reply = pending.communicate(timeout=3)[0]
                aborted[action] = round(1000 * (time.monotonic() - start))
                assert pending.returncode and json.loads(reply)["kind"] == "error"
                assert "CobaltStation87" not in reply
            finally:
                finish.set()
                if pending.poll() is None:
                    pending.kill()
                    pending.wait()
            time.sleep(.03)
        assert len(requests) == 8, len(requests)
        outside_store(home, "CobaltStation87", "PecanPalace94", followup)
    return dict(approved_requests=len(requests), rejected_before_send=8,
                suppressed_incomplete=2, suppressed_late_ms=aborted)


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    result = {}
    for test in (lifecycle, local_retention, consent):
        with tempfile.TemporaryDirectory(prefix="orca-memory-control-") as temp:
            result[test.__name__] = test(Path(temp))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
