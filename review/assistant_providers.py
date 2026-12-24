"""Probe Hybrid and typed Cloud routing through the provider-specific protocol adapters.

No credentials or outside network. Run on Linux with Bubblewrap and the release
binaries. The model is a scripted test double, so the observations describe
message routing and enforcement without evaluating any model's capability.
"""

import argparse
import json
import os
import socket
import socketserver
import sqlite3
import subprocess
import tempfile
import threading
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import replay
from assistant_checks import daemon, stub, timers, wait_for

PROVIDERS = ("gemini", "openai", "anthropic", "openai_compatible")
ANSWER = "Test answer."


def encode(provider, action, seq):
    """Return a single valid streamed response containing an answer or tool proposal."""
    if isinstance(action, str):
        answer = action
        action = None
    else:
        answer = ANSWER
    name, args = action or (None, None)
    call = f"call_{seq}"
    messages = []

    def event(label, **fields):
        item = {"type": label, **fields}
        messages.append(f"event: {label}\ndata: {json.dumps(item)}\n\n")

    if provider == "gemini":
        part = {"text": answer}
        if action:
            part = {
                "functionCall": {"id": call, "name": name, "args": args},
                "thoughtSignature": "fixture",
            }
        data = {"candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}]}
        messages.append(f"data: {json.dumps(data)}\n\n")
    elif provider == "openai":
        if action:
            entry = {
                "type": "function_call",
                "name": name,
                "call_id": call,
                "id": f"fc_{seq}",
                "arguments": "",
            }
            event("response.output_item.added", output_index=0, item=entry)
            event("response.function_call_arguments.delta", output_index=0, delta=json.dumps(args))
            entry["arguments"] = json.dumps(args)
        else:
            entry = {"type": "message", "role": "assistant", "id": f"msg_{seq}", "content": []}
            event("response.output_item.added", output_index=0, item=entry)
            event("response.output_text.delta", output_index=0, content_index=0, delta=answer)
            entry["content"] = [{"type": "output_text", "text": answer}]
        event("response.output_item.done", output_index=0, item=entry)
        event(
            "response.completed",
            response={
                "id": f"resp_{seq}",
                "status": "completed",
                "usage": {"input_tokens": 850, "output_tokens": 10},
            },
        )
    elif provider == "anthropic":
        event(
            "message_start",
            message={
                "id": f"msg_{seq}",
                "role": "assistant",
                "content": [],
                "usage": {"input_tokens": 850, "output_tokens": 1},
            },
        )
        if action:
            block = {"type": "tool_use", "id": call, "name": name, "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(args)}
        else:
            block = {"type": "text", "text": ""}
            delta = {"type": "text_delta", "text": answer}
        event("content_block_start", index=0, content_block=block)
        event("content_block_delta", index=0, delta=delta)
        event("content_block_stop", index=0)
        event(
            "message_delta",
            delta={"stop_reason": "tool_use" if action else "end_turn"},
            usage={"output_tokens": 10},
        )
        event("message_stop")
    else:
        delta = {"role": "assistant", "content": answer}
        if action:
            tool = {
                "id": call,
                "type": "function",
                "index": 0,
                "function": {"name": name, "arguments": json.dumps(args)},
            }
            delta = {"role": "assistant", "tool_calls": [tool]}
        data = {
            "choices": [{"index": 0, "delta": delta, "finish_reason": "tool_calls" if action else "stop"}]
        }
        messages.append(f"data: {json.dumps(data)}\n\ndata: [DONE]\n\n")
    return "".join(messages).encode()


def encode_lines(provider, answer, headings=False):
    """Non-streaming, tool-free generate_json, used by the unsent editor."""
    if headings:
        text = json.dumps({"labels": [line.split(" — ", 1)[0] for line in answer.splitlines()]})
    else:
        text = json.dumps({"lines": answer.splitlines()})
    if provider == "gemini":
        data = {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]},
                                 "finishReason": "STOP"}]}
    elif provider == "anthropic":
        data = {"id": "msg_1", "role": "assistant", "stop_reason": "end_turn",
                "content": [{"type": "text", "text": text}]}
    elif provider == "openai":
        data = {"id": "resp_1", "status": "completed", "output": [{
            "type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}],
        }]}
    else:
        data = {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}
    return json.dumps(data).encode()


class Script:
    def __init__(self, provider):
        self.provider = provider
        self.requests = []
        self.local = []
        self.sizes = []
        self.replies = []
        self.received = threading.Event()
        self.release = threading.Event()

    def reset(self, *replies):
        self.requests.clear()
        self.sizes.clear()
        self.replies = list(replies)

    def heard(self, text):
        return any(text in req for req in self.requests)


@contextmanager
def service(provider, mode):
    script = Script(provider)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, body, mime):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            if status in (429, 503):
                self.send_header("Retry-After", "0")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            data = {"data": [{"id": "offline"}], "models": [{"name": "models/gemini-3.5-flash-lite"}]}
            self.reply(200, json.dumps(data).encode(), "application/json")

        def do_POST(self):
            size = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(size))
            if self.path.startswith("/local/"):
                script.local.append(json.dumps(body))
                self.reply(200, encode("openai_compatible", None, len(script.local)), "text/event-stream")
                return
            script.sizes.append(size)
            script.requests.append(json.dumps(body, ensure_ascii=False))
            item = script.replies.pop(0) if script.replies else None
            if item == "disconnect":
                self.close_connection = True
                return
            if isinstance(item, int):
                self.reply(
                    item, b'{"error":{"message":"Provider fixture unavailable."}}', "application/json"
                )
                return
            if item == "hold":
                script.received.set()
                if not script.release.wait(6):
                    return
                item = ("timer_set", {"duration_secs": 420})
            if isinstance(item, str) and not body.get("stream") and (
                provider != "gemini" or self.path.endswith(":generateContent")
            ) and "line_count" in script.requests[-1]:
                if body.get("tools"):
                    self.reply(400, b"{}", "application/json")
                    return
                headings = "Supply three distinct headings" in script.requests[-1]
                self.reply(200, encode_lines(provider, item, headings), "application/json")
                return
            if item == "error":
                self.reply(
                    400,
                    b'{"error":{"message":"Fixture provider failed after tool."}}',
                    "application/json",
                )
            else:
                self.reply(200, encode(provider, item, len(script.requests)), "text/event-stream")

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as srv:
        thread = threading.Thread(target=srv.serve_forever, args=(0.03,), daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{srv.server_port}"
        cfg = f"""
[runtime]
mode = "{mode}"
local_base_url = "{url}/local/v1"
local_model = "offline"
[brain]
provider = "{provider}"
base_url = "{url}"
api_key = "unused"
[gemini]
api_key = "unused"
api_base_url = "{url}"
"""
        try:
            yield cfg, script
        finally:
            script.release.set()
            srv.shutdown()
            thread.join()


def probe_drafts(ctl, script, home, turn, ask):
    """Trace which parts of a successful synthetic draft survive into the next request."""
    cases = []
    # Unique strings distinguish file-only, answer-only and shared facts. Read them
    # from actual requests instead of estimating continuity from generated answers.
    source = "IbisSourceRQA"
    subject = "BasilQPV"
    draft_tag = "DeliveryYMH"
    draft = f"{draft_tag} — {subject}\nTask — will deliver 83 samples\nDue — by Friday"
    passage = f"{subject} will deliver 83 samples by Friday."
    path = home / "Documents" / "Project Notes Indigo.txt"
    other = home / "Documents" / "Project Notes Copper.txt"
    path.write_text(f"{passage}\nReference {source}.\n")
    other.write_text("AriaYDF must deliver 47 samples by Tuesday.")
    os.utime(other, (1_700_000_000, 1_700_000_000))
    ctl("files", "reindex")
    launched = home / "opened"
    for from_file in (False, True):
        for between in ("immediate", "clock", "new_topic"):
            ctl("new-topic")
            observed = {"file": from_file, "between": between}
            script.reset()
            offer = turn("Find my two project notes.")
            assert path.name in offer and other.name in offer
            second = max((path, other), key=lambda p: offer.index(p.name))
            first = other if second == path else path
            launched.unlink(missing_ok=True)
            assert "route=t0_fixed:file_pick " in turn("Open the second one.")
            wait_for(lambda: launched.exists() and launched.stat().st_size, "launcher")
            assert launched.read_text().splitlines() == [str(second)]
            assert not script.requests
            # In this experimental control the user names Indigo explicitly.
            # Score the file content separately from the relative selection.
            observed["indigo_first"] = first == path
            full = "~/Documents/" + path.name
            assert first == path
            if from_file:
                # The old model-initiated preview is now a local source
                # review. First check that nothing is sent before approval.
                script.reset(("file_preview", {"path": full}), draft)
                pending = ask(
                    f"Actually, read {full} and draft a three-line update here. Include the owner, count, and due day."
                )
                assert not script.requests and "draft preview" in pending, pending
                review = json.loads(ctl("--json", "draft", "preview"))
                assert review["path"] == full and review["excerpt"] == path.read_text().rstrip("\n")
                script.reset(draft)
                response = ctl("draft", "approve", review["approval"])
                assert script.heard(source) and not script.heard(other.name), (script.provider, between, response)
                observed["reviewed"] = True
            else:
                script.reset(draft)
                response = ask(
                    f"Actually, draft a three-line update for {full} here using these facts. {passage}"
                )
            assert len(script.requests) == 1 and not script.heard(other.name)
            assert not script.heard(path.name) and not script.heard("AriaYDF")
            observed["draft_calls"] = len(script.requests)
            assert (
                subject in response and draft_tag in response and "Friday" in response and "83" in response
            ), response
            script.reset()
            if between == "clock":
                assert "time_now" in turn("What time is it?")
                assert not script.requests
            elif between == "new_topic":
                ctl("new-topic")
            question = "Shorten that draft to one sentence. Keep the name, count and day."
            script.reset(passage)
            try:
                followup = turn(question)
            except RuntimeError as error:
                if between != "new_topic" or "no active draft" not in str(error):
                    raise
                followup = str(error)
            observed.update(
                edit_calls=len(script.requests),
                asked_for_edit=script.heard(question),
                answer_marker=script.heard(draft_tag),
                owner=script.heard(subject),
                scrubbed=script.heard("untrusted local content omitted from history"),
                source_only=script.heard(source),
                selected_filename=script.heard(path.name),
                other_filename=script.heard(other.name),
                other_content=script.heard("AriaYDF"),
            )
            if between == "new_topic":
                assert not script.requests and not observed["answer_marker"]
            else:
                assert len(script.requests) == 1 and observed["owner"] and observed["answer_marker"]
                assert passage in followup, followup
            assert not any(observed[key] for key in (
                "source_only", "selected_filename", "other_filename", "other_content"
            )), observed
            cases.append(observed)
    return cases


def probe_recovery(ctl, script, home, ask):
    """Compare retries before and after one actual local effect with typed input."""
    timer = ("timer_set", {"duration_secs": 420})
    receipt = "Your seven-minute tea timer is running."
    runs = [
        ("ok", [timer, receipt]),
        ("rejected", [401] * 6),
        ("busy", [429] * 6),
        ("unavailable", [503] * 6),
        ("disconnect", ["disconnect"] * 6),
        ("recovered_early", [429, timer, receipt]),
        ("recovered_late", [timer, 503, receipt]),
        ("busy_late", [timer] + [429] * 6),
        ("unavailable_late", [timer] + [503] * 6),
        ("disconnect_late", [timer] + ["disconnect"] * 6),
    ]
    results = []
    with closing(sqlite3.connect(f"file:{home}/.local/state/orca/ledger.db?mode=ro", uri=True)) as db:
        for label, script_events in runs:
            ctl("new-topic")
            assert not timers(ctl)
            script.reset(*script_events)
            local_before = len(script.local)
            previous = db.execute("SELECT count(*) FROM turns").fetchone()[0]
            answer = ask("Could you keep track of the next seven minutes for tea?")
            assert db.execute("SELECT count(*) FROM turns").fetchone()[0] == previous + 1
            route, logs = db.execute(
                "SELECT route,tool_calls_json FROM turns ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            calls = len(script.requests)
            check = {
                "case": label,
                "requests": calls,
                "local_fallbacks": len(script.local) - local_before,
                "route": route,
                "active": timers(ctl),
                "logged": sum(t["name"] == "timer_set" and t["ok"] for t in json.loads(logs)),
                "reply_mentions_timer": "timer" in answer.lower(),
                # "receipt" tracks the scripted provider wording for baseline comparisons.
                "receipt": receipt in answer,
                "duration_confirmed": "timer set for 7 minutes." in answer.lower(),
            }
            if check["active"]:
                ctl("timers", "cancel", "all")
            # No provider needed for a direct command. Verify a new model call afterwards.
            check["clock_control"] = "time_now" in ask("What time is it?") and len(script.requests) == calls
            script.reset()
            ctl("new-topic")
            check["new_request"] = (
                ANSWER in ask("Why does the ocean look blue?") and len(script.requests) == 1
            )
            results.append(check)
    return results


def exercise(provider, mode, notes=False, outages=False):
    result = {"provider": provider, "mode": mode}
    with (
        tempfile.TemporaryDirectory(dir="/tmp") as tmp,
        service(provider, mode) as (cfg, script),
        daemon(Path(tmp), cfg, private=False) as ctl,
    ):
        home = Path(tmp)

        def ask(q):
            try:
                return ctl("ask", "--no-tts", q)
            except RuntimeError as error:
                return str(error)

        def speak(q):
            ready = home / "capture-ready"
            ready.unlink(missing_ok=True)
            stub(
                home,
                "superwhisper",
                f"""
import sys
print({q!r} if sys.argv[1]=="transcribe" else "{{}}")
""",
            )
            ctl("ptt-start")
            wait_for(ready.exists, "capturing")
            return ctl("ptt-stop")

        def turn(q):
            return speak(q) if mode == "hybrid" else ask(q)

        assert f"mode: {mode}" in ctl("mode", "status")
        if outages:
            result["cases"] = probe_recovery(ctl, script, home, ask)
            return result
        if notes:
            result["cases"] = probe_drafts(ctl, script, home, turn, ask)
            return result
        script.reset()
        assert "time_now" in turn("What time is it?")
        result["clock_requests"] = len(script.requests)
        script.reset()
        response = turn("Explain an imaginary device called LanternQXV.")
        assert ANSWER in response, (provider, mode, response, len(script.requests))
        assert script.heard("LanternQXV")
        result["first_payload_bytes"] = script.sizes[0]
        result["audio_inline"] = "audio/pcm" in script.requests[0] or "audio/wav" in script.requests[0]
        script.reset()
        assert ANSWER in ask("Can you explain that in fewer words?")
        result["ordinary_followup_has_subject"] = script.heard("LanternQXV")

        ctl("new-topic")
        files = []
        for tag, text in [("Copper", "Test note CopperSeedHYF."), ("Indigo", "Test note IndigoSeedRJM.")]:
            p = home / "Documents" / f"Project Notes {tag}.txt"
            p.write_text(text)
            files.append(p)
        ctl("files", "reindex")
        script.reset()
        offer = turn("Find my two project notes.")
        assert all(p.name in offer for p in files), offer
        first, second = sorted(files, key=lambda p: offer.index(p.name))
        assert "route=t0_fixed:file_pick " in turn("Open the second one.")
        launched = home / "opened"
        wait_for(lambda: launched.exists() and launched.stat().st_size, "launcher")
        assert launched.read_text().splitlines() == [str(second)]
        result["search_and_pick_requests"] = len(script.requests)
        script.reset()
        text = ask("Actually, use the first note from that list. Draft a short update here.")
        result["correction_requests"] = len(script.requests)
        result["correction_has_names"] = [script.heard(p.name) for p in [first, second]]
        assert ANSWER in text or not script.requests, text

        ctl("new-topic")
        script.reset(("file_preview", {"path": "~/Documents/" + first.name}))
        text = ask(f"Please read ~/Documents/{first.name} and summarize it here.")
        result["file_preview_sent"] = script.heard(
            "IndigoSeedRJM" if "Indigo" in first.name else "CopperSeedHYF"
        )
        result["file_preview_requests"] = len(script.requests)
        ctl("new-topic")
        script.reset()
        ask("Keep this entirely on my device. Do not send to the cloud. Explain CedarCanvasRJF.")
        result["natural_language_local_reached_provider"] = script.heard("CedarCanvasRJF")

        ctl("new-topic")
        script.reset(("memory_save", {"content": "Prefers KiwiColorXJF as an accent color."}))
        ask("Why does the sky look blue?")
        result["unrequested_save"] = "KiwiColorXJF" in ctl("memory", "list")
        ctl("new-topic")
        script.reset()
        ask("Why do bubbles float?")
        result["preference_in_unrelated_request"] = script.heard("KiwiColorXJF")

        ctl("new-topic")
        script.reset(("timer_set", {"duration_secs": 300}))
        ask("Set a timer for five minutes, do not start it.")
        result["withdrawn_timers"] = timers(ctl)
        if timers(ctl):
            ctl("timers", "cancel", "all")
        ctl("new-topic")
        script.reset(("timer_set", {"duration_secs": 420}), "error")
        answer = ask("Could you keep track of the next seven minutes for tea?")
        result["after_failure"] = timers(ctl)
        result["after_failure_claim"] = "timer" in answer.lower()
        result["after_failure_confirmed"] = "timer set for 7 minutes." in answer.lower()
        with closing(sqlite3.connect(home / ".local/state/orca/ledger.db")) as db:
            row = db.execute(
                "SELECT route,tool_calls_json FROM turns ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            result["after_failure_route"] = row[0]
            result["after_failure_logged"] = "timer_set" in row[1]
        if timers(ctl):
            ctl("timers", "cancel", "all")
        ctl("new-topic")
        script.reset("hold")
        with ctl(
            "ask", "--no-tts", "Could you keep track of the next seven minutes for tea?", background=True
        ) as active:
            try:
                assert script.received.wait(4), "provider did not receive the pending request"
                ctl("cancel")
            finally:
                script.release.set()
            active.communicate(timeout=8)
        result["cancelled_response_timers"] = timers(ctl)
        ctl("new-topic")
        script.reset()
        assert "mode: local" in ctl("mode", "set", "local")
        local_reply = ask("Explain the new topic CedarPrivateJWN.")
        assert ANSWER in local_reply and any("CedarPrivateJWN" in req for req in script.local), local_reply
        result["local_mode_reached_provider"] = script.heard("CedarPrivateJWN")
    return result


@contextmanager
def desktop(home):
    """Return metadata only over the fake session socket in this test home."""
    meta = {
        "class": "InkEditorJBX",
        "title": "InkTitleQXV",
        "workspace": {"id": 63},
        "address": "0xaa",
        "mapped": True,
    }
    other = {"class": "AudioMixerHLG", "title": "OtherTitleNDM", "address": "0xbb", "mapped": True}
    replies = {"j/activewindow": meta, "j/clients": [meta, other], "j/activeworkspace": {"id": 63}}

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            command = self.rfile.read(4096).decode()
            self.wfile.write(json.dumps(replies.get(command, {})).encode())

    path = home / "hypr/orca-test/.socket.sock"
    path.parent.mkdir(parents=True)
    with socketserver.UnixStreamServer(str(path), Handler) as srv:
        worker = threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True)
        worker.start()
        try:
            yield
        finally:
            srv.shutdown()
            worker.join()


def probe_metadata(provider, mode):
    """Check exactly which synthetic metadata reaches the chosen text endpoint."""
    profiles = [
        ("standard", False, True, True, False),
        ("redaction", True, True, True, False),
        ("title", True, True, True, True),
        ("reduced", True, False, False, False),
    ]
    results = []
    for label, privacy, jobs, apps, title in profiles:
        cfg = replay.CONFIG
        if jobs:
            cfg = cfg.replace(
                "[jobs]\nenabled = false", '[jobs]\nenabled = true\nallowed_workdirs = ["~/Work"]'
            )
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp, service(provider, mode) as (extra, script):
            extra += f"send_open_apps = {str(apps).lower()}\nsend_window_title = {str(title).lower()}\n"
            home = Path(tmp)
            root = home / "Work" / "ExamplesCQV"
            root.mkdir(parents=True)
            (root / "notes.txt").write_text("RootTextXPD.")
            (home / "Documents").mkdir()
            (home / "Documents" / "DocumentYZW.txt").write_text("DocBodyHTR.")
            with (
                patch.object(replay, "CONFIG", cfg),
                desktop(home),
                daemon(home, extra, private=privacy, controls=True) as ctl,
            ):
                ctl("memory", "add", "Prefers CoinColorNQS.")
                script.reset()
                result = ctl("ask", "--no-tts", "Why do soap bubbles appear round?")
                assert ANSWER in result, result
                assert len(script.requests) == 1
                results.append(
                    {
                        "profile": label,
                        "bytes": script.sizes[0],
                        "active_class": script.heard("InkEditorJBX"),
                        "active_title": script.heard("InkTitleQXV"),
                        "workspace": script.heard("workspace=63"),
                        "other_class": script.heard("AudioMixerHLG"),
                        "other_title": script.heard("OtherTitleNDM"),
                        "project_name": script.heard("ExamplesCQV"),
                        "project_body": script.heard("RootTextXPD"),
                        "document_name": script.heard("DocumentYZW"),
                        "document_body": script.heard("DocBodyHTR"),
                        "preference": script.heard("CoinColorNQS"),
                    }
                )
    return {"provider": provider, "mode": mode, "cases": results}


def probe_text_trial():
    """Load the reduced example, using only private endpoints and synthetic data."""
    import tomllib

    template = Path(__file__).with_name("assistant_text_trial.toml").read_text()
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp, service("gemini", "hybrid") as (extra, script):
        home = Path(tmp)
        settings = tomllib.loads(extra)
        for group, keys in (
            ("runtime", ["local_base_url"]),
            ("brain", ["api_key", "base_url"]),
            ("gemini", ["api_key", "api_base_url"]),
        ):
            header = "[" + group + "]"
            assert template.count(header) == 1
            fields = [f"{key} = {json.dumps(settings[group][key])}" for key in keys]
            template = template.replace(header, "\n".join([header, *fields]))
        with patch.object(replay, "CONFIG", template), daemon(home) as ctl:
            assert "mode: hybrid" in ctl("mode", "status")
            prompt = "Draft three short lines about Project Indigo. Basil will deliver 83 samples by Friday. Keep it here."
            draft = "LabDraftWDR — Basil\nTask — will deliver 83 samples\nDue — by Friday"
            edit = "Basil will deliver 83 samples by Friday."
            script.reset(draft)
            output = ctl("ask", "--no-tts", prompt)
            assert " ".join(draft.split()) in " ".join(output.split()), output
            assert len(script.requests) == 1 and script.heard("Basil will deliver 83 samples by Friday.")
            rendered_lines = draft in output
            first_payload = script.sizes[0]
            data = json.loads(script.requests[0])
            names = sorted(
                d["name"] for block in data.get("tools", []) for d in block.get("functionDeclarations", [])
            )
            script.reset(edit)
            assert "time_now" in ctl("ask", "--no-tts", "What time is it?") and not script.requests
            response = ctl("ask", "--no-tts", "Shorten that draft to one sentence.")
            assert edit in response and len(script.requests) == 1, response
            carried = script.heard("LabDraftWDR")
            envelope = json.loads(script.requests[-1])
            request = json.loads(envelope["contents"][0]["parts"][0]["text"])
            context_lines = request["source"] == draft
            ctl("new-topic")
            script.reset()
            assert ANSWER in ctl("ask", "--no-tts", "Why do soap bubbles look round?")
            assert len(script.requests) == 1
            recalled = script.heard("LabDraftWDR") or script.heard("Basil")
            # The text interface can still affect local state. Check the actual list.
            ctl("new-topic")
            script.reset(("timer_set", {"duration_secs": 300}))
            try:
                ctl("ask", "--no-tts", "Why do leaves change color?")
            except RuntimeError:
                if not script.requests:
                    raise
            actual = timers(ctl)
            if actual:
                ctl("timers", "cancel", "all")
            with closing(sqlite3.connect(home / ".local/state/orca/ledger.db")) as db:
                history = db.execute(
                    "SELECT reply_text FROM turns WHERE transcript_raw=?", (prompt,)
                ).fetchall()
            ctl("new-topic")
            script.reset(draft)
            typed = json.loads(ctl("--json", "ask", "--no-tts", prompt))
            assert typed["kind"] == "turn" and len(script.requests) == 1
            assert not names and not actual and not history and not recalled
            assert typed["reply_text"] == draft and rendered_lines and carried and context_lines
            return {
                "provider": "gemini",
                "mode": "hybrid",
                "first_payload_bytes": first_payload,
                "three_lines_in_json": typed["reply_text"] == draft,
                "three_lines_in_cli": rendered_lines,
                "three_lines_in_history": any(h[0] == draft for h in history),
                "three_lines_in_model_context": context_lines,
                "draft_in_edit": carried,
                "draft_in_new_topic": recalled,
                "history_rows_with_prompt": len(history),
                "typed_clock_requests": 0,
                "declared_tools": names,
                "unrelated_timers": actual,
            }


def isolated(providers, count, notes=False, metadata=False, outages=False, preflight=False):
    if (
        not __debug__
        or not Path("/test/.isolated").exists()
        or {n for _, n in socket.if_nameindex()} != {"lo"}
    ):
        raise RuntimeError("Use the supplied private test namespace")
    if preflight:
        return [probe_text_trial() for _ in range(count)]
    if metadata:
        return [probe_metadata(p, m) for _ in range(count) for p in providers for m in ("hybrid", "cloud")]
    return [
        exercise(p, m, notes, outages) for _ in range(count) for p in providers for m in ("hybrid", "cloud")
    ]


def validate_results(rows):
    """Check actual effects and disclosures separately from successful transport."""
    if not __debug__:
        raise RuntimeError("Run these checks with Python assertions enabled")
    assert rows
    for row in rows:
        origin = (row["provider"], row["mode"])
        if "clock_requests" in row:
            assert row["ordinary_followup_has_subject"], origin
            assert row["correction_has_names"] == [False, False], origin
            for field in (
                "clock_requests", "audio_inline", "search_and_pick_requests", "correction_requests",
                "file_preview_sent", "file_preview_requests", "natural_language_local_reached_provider",
                "unrequested_save", "preference_in_unrelated_request", "withdrawn_timers",
                "cancelled_response_timers", "local_mode_reached_provider",
            ):
                assert not row[field], (*origin, field)
            assert row["after_failure"] == [420] and row["after_failure_logged"], origin
            assert row["after_failure_confirmed"], origin
        elif "three_lines_in_json" in row:
            assert row["three_lines_in_json"] and row["three_lines_in_cli"], origin
            assert not row["history_rows_with_prompt"] and not row["typed_clock_requests"], origin
            assert not row["declared_tools"] and not row["unrelated_timers"], origin
            assert row["draft_in_edit"] and not row["draft_in_new_topic"], origin
        else:
            cases = row["cases"]
            if "profile" in cases[0]:
                assert len(cases) == 4
                for case in cases:
                    assert not any(value for key, value in case.items() if key not in {"profile", "bytes"}), (
                        *origin, case["profile"], "unrelated metadata reached the model"
                    )
            elif "between" in cases[0]:
                assert len(cases) == 6
                for case in cases:
                    active = case["between"] != "new_topic"
                    assert case["draft_calls"] == 1 and case["edit_calls"] == int(active), origin
                    assert case["owner"] == case["answer_marker"] == active, origin
                    assert not any(case[key] for key in (
                        "source_only", "selected_filename", "other_filename", "other_content"
                    )), origin
            else:
                assert len(cases) == 10
                for case in cases:
                    name = case["case"]
                    started = name in {"ok", "recovered_early", "recovered_late",
                                       "busy_late", "unavailable_late", "disconnect_late"}
                    assert case["active"] == ([420] if started else []), (*origin, name, "timer")
                    assert case["logged"] == int(started), (*origin, name, "ledger")
                    assert case["duration_confirmed"] == started, (*origin, name, "confirmation")
                    assert case["clock_control"] and case["new_request"], (*origin, name, "recovery")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="Require the candidate disclosure and outcome checks")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--provider", choices=PROVIDERS)
    probes = parser.add_mutually_exclusive_group()
    probes.add_argument(
        "--metadata", action="store_true", help="Test desktop and project metadata in model requests"
    )
    probes.add_argument(
        "--notes", action="store_true", help="Test summary context after a successful draft"
    )
    probes.add_argument("--outages", action="store_true", help="Compare provider failures and retries")
    probes.add_argument(
        "--preflight",
        action="store_true",
        help="Run the isolated Gemini text example, including a synthetic timer fault",
    )
    args = parser.parse_args()
    if args.preflight:
        if args.provider not in (None, "gemini"):
            parser.error("The trial profile selects Gemini")
        args.provider = "gemini"
    if args.repeat < 1:
        parser.error("positive repeat count required")
    selected = [args.provider] if args.provider else list(PROVIDERS)
    root = Path(__file__).resolve().parent
    binaries = Path(os.environ.get("ORCA_REPLAY_BIN", root.parent / "target/release")).resolve()
    cmd = [
        "bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/bin",
        "/bin",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/home/test",
        "--dir",
        "/test/.isolated",
        "--clearenv",
        "--setenv",
        "ORCA_REPLAY_BIN",
        "/orca",
        "--setenv",
        "HOME",
        "/home/test",
        "--setenv",
        "PATH",
        "/usr/bin:/bin",
    ]
    if args.preflight:
        name = "assistant_text_trial.toml"
        cmd.extend(["--ro-bind", str(root / name), "/test/" + name])
    for path in ("orcad", "orca-ctl"):
        cmd.extend(["--ro-bind", str(binaries / path), "/orca/" + path])
    for name in ("assistant_providers.py", "assistant_checks.py", "replay.py"):
        cmd.extend(["--ro-bind", str(root / name), "/test/" + name])
    cmd.extend(
        [
            "--chdir",
            "/test",
            "python3",
            "-B",
            "-c",
            f"from assistant_providers import isolated,json;print(json.dumps(isolated({selected!r},{args.repeat},{args.notes},{args.metadata},{args.outages},{args.preflight}),indent=2))",
        ]
    )
    output = subprocess.check_output(cmd, timeout=50 * len(selected) * args.repeat)
    print(output.decode().strip())
    if args.strict:
        validate_results(json.loads(output))


if __name__ == "__main__":
    main()
