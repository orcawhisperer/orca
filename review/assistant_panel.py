"""Exercise the installed QML types on a private Sway desktop with actual orcad.

Requires Omarchy shell, Quickshell, QtTest, Sway, wl-clipboard and the Orca binaries. Uses
generated content, a loopback provider, private sockets and fake file launchers.
The QML test hooks are only present in a disposable copy of the panel.
"""
import argparse
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import tempfile
import time
from contextlib import ExitStack, closing
from pathlib import Path

from assistant_draft import fixture, isolated
from assistant_pilot import SELECT, SEARCH
from replay import BIN, wait_for

SHELL = """
import QtQuick
import QtTest
import Quickshell
import Quickshell.Io
import qs.Commons as Commons
import qs.Ui as Ui
import "voice" as Voice
ShellRoot {
  id: shell
  Voice.StateStore { id: state }
  Commons.Translations { id: words; directory: Qt.resolvedUrl("voice/i18n") }
  PanelWindow {
    id: window
    visible: true
    focusable: true
    implicitWidth: 450
    implicitHeight: 600
    color: Commons.Color.popups.background
    Ui.PanelKeyCatcher {
      id: catcher
      anchors.fill: parent
      blocked: tab.typing
      onTextKey: function(key) { console.log("SHORTCUT", key) }
      Voice.NowTab {
        id: tab
        x: 18
        y: 16
        width: 414
        store: state
        strings: words
        fontFamily: Commons.Style.font.family
        foregroundColor: Commons.Color.popups.text
        dimColor: Commons.Color.popups.text
        urgentColor: Commons.Color.urgent
        mediumRiskColor: Commons.Color.accent
        panelOpen: true
        tabActive: true
        onReleaseKeyboard: catcher.forceActiveFocus()
      }
    }
    TestCase { id: user; when: false }
  }
  readonly property var pad: tab.testDesk
  IpcHandler {
    target: "orca.paneltest"
    function status(): string {
      var v = shell.pad
      var m = v && v.testMemory
      return v ? JSON.stringify({
        temporary: v.hasChatNote, noteSeconds: v.noteSeconds,
        scope: m ? m.scopeNotice : "",
        memories: !!m, count: m ? m.matches.length : -1, entry: m ? m.testFact.text : "",
        pin: m ? m.pinned : false, dirty: m ? m.dirty : false,
        memoryProblem: m ? m.problem : "", memoryAnswer: m ? m.answer : "",
        outdated: m ? m.outdated : false, confirmForget: m ? m.confirming : false,
        memoryReview: m ? m.reviewing : false, memoryEdit: m ? m.editing : false,
        searched: m ? m.searching : false,
        copied: v.testCopied, pending: v.testBusy || (!!m && m.testBusy), ready: !!v.info, destination: v.destination, stage: v.canSuggest, problem: v.problem, editing: v.editing,
        reading: v.reading, showResult: v.canRead, resume: v.canResume,
        showReview: v.canReview, showEdit: v.canEdit, restore: v.canRestore, reviewing: v.reviewing,
        answer: v.answer, editor: v.testEdit.text, input: v.testPrompt.text,
        focused: tab.typing, confirm: v.confirmingClear
      }) : "{}"
    }
    function input(text: string): void {
      tab.startTyping()
      shell.pad.testPrompt.text = text
    }
    function press(): void { user.keyClick(Qt.Key_Return) }
    function typeOne(): void { user.keyClick(Qt.Key_T) }
    function click(key: string): void {
      var item = key === "example" ? tab.testExamples.itemAt(0) : shell.pad.testButton(key)
      if (item && item.visible && item.enabled) user.mouseClick(item, item.width / 2, item.height / 2)
      else console.log("BUTTON_MISSING", key)
    }
    function edit(value: string): void {
      tab.startTyping()
      shell.pad.testEdit.text = value
    }
    function memory(key: string, value: string): void {
      var view = shell.pad.testMemory
      if (key === "fact" || key === "filter" || key === "question") {
        var field = key === "fact" ? view.testFact : key === "filter" ? view.testFilter : view.testQuestion
        field.forceActiveFocus()
        field.text = value
      } else {
        var button = view.testButton(key)
        if (button && button.visible && button.enabled) user.mouseClick(button, button.width / 2, button.height / 2)
        else console.log("BUTTON_MISSING", key)
      }
    }
    function unmount(): void { tab.panelOpen = false }
    function mount(): void { tab.panelOpen = true }
  }
}
"""


def setup(base, plugin):
    config = base / "panel"
    voice = config / "voice"
    voice.mkdir(parents=True)
    shell = Path(os.environ.get("OMARCHY_PATH", "/usr/share/omarchy")) / "shell"
    for name in ("Ui", "Commons"):
        (config / name).symlink_to(shell / name, target_is_directory=True)
    for path in plugin.iterdir():
        if path.name == "NowTab.qml":
            (voice / path.name).write_text(path.read_text().replace(
                "id: root", "id: root; readonly property var testDesk: desk.item; readonly property var testExamples: suggestions", 1))
        elif path.name == "AssistantDesk.qml":
            source = path.read_text().replace("id: root", """id: root
  readonly property var testMemory: memory.item
  readonly property bool testCopied: copied.running
  property alias testEdit: editor
  property alias testPrompt: prompt
  readonly property bool testBusy: client.busy
  function testButton(name) {
    var map = { readNote: readNoteButton, forgetNote: forgetNoteButton, copy: copyButton, recent: recentButton, result: resultButton, discard: discardButton,
                memories: memoryButton, ask: submit, review: reviewButton, approve: approveButton,
                edit: editButton, save: saveButton, restore: restoreButton, clear: clearButton, hide: hideButton }
    return map[name]
  }""", 1)
            for key in ("review", "approve", "edit", "save", "restore", "clear", "hide", "result", "discard"):
                action = 'text: root.strings.t("desk.' + key + '")'
                if key == "review":
                    action = 'text: root.strings.t(root.info && root.info.review_edit ? "desk.reviewEdit" : "desk.review")'
                if key == "edit":
                    action = 'text: root.strings.t(root.canResume ? "desk.resume" : "desk.edit")'
                if key == "clear":
                    action = 'text: root.strings.t(root.confirmingClear ? "desk.confirm" : "desk.clear")'
                if key == "hide":
                    action = 'text: root.strings.t(root.dirty ? "desk.undo" : "desk.hide")'
                assert source.count(action) == 1
                source = source.replace(action, f"id: {key}Button\n        " + action)
            (voice / path.name).write_text(source)
        elif path.name == "MemoryDesk.qml":
            source = path.read_text().replace("id: root", """id: root
  readonly property bool testBusy: client.busy
  property alias testFact: field
  property alias testFilter: search
  property alias testQuestion: question
  function testButton(name) {
    if (name === "view") return rows.itemAt(0).testView
    return ({ find: findButton, add: addButton, pin: pinButton, save: saveButton, share: shareButton,
              forget: forgetButton, ask: onceButton, back: backButton, hide: closeButton })[name]
  }""", 1)
            source = source.replace("required property var modelData",
                                    "required property var modelData; property alias testView: openButton")
            (voice / path.name).write_text(source)
        elif path.suffix in (".qml", ".js") or path.name == "i18n":
            (voice / path.name).symlink_to(path)
    (config / "shell.qml").write_text(SHELL)
    (base / "sway.conf").write_text("output HEADLESS-1 mode 1280x640\n")
    return config


def stop(process):
    if process.poll() is None:
        process.terminate()
        process.wait(timeout=5)


def exercise(home, ctl, calls, plugin, shots):
    config = setup(home, plugin)
    env = dict(PATH=f"{BIN}:/usr/bin", LANG="C.UTF-8", HOME=str(home), XDG_RUNTIME_DIR=str(home),
               XDG_STATE_HOME=str(home / ".local/state"), WLR_BACKENDS="headless", WLR_RENDERER="pixman",
               WLR_LIBINPUT_NO_DEVICES="1", WLR_HEADLESS_OUTPUTS="1", QT_QPA_PLATFORM="wayland",
               LIBGL_ALWAYS_SOFTWARE="1", LP_NUM_THREADS="1")
    if os.environ.get("FONTCONFIG_FILE"):
        env["FONTCONFIG_FILE"] = os.environ["FONTCONFIG_FILE"]
    # Check what actually crosses the process boundary. No text in argv.
    binary = shutil.which("wl-copy", path=env["PATH"])
    assert binary, "Install wl-clipboard to run the cross-client test"
    tools = home / "panel-tools"
    tools.mkdir()
    helper = tools / "wl-copy"
    helper.write_text(f"""#!/usr/bin/python3
import os, sys, time
from pathlib import Path
home = Path.home()
if sys.argv[1:] != ["--type", "text/plain;charset=utf-8"]:
    (home / "bad-copy-argv").touch()
    raise SystemExit(2)
if (home / "fail-copy").exists():
    raise SystemExit(1)
if (home / "stall-copy").exists():
    time.sleep(6)
    (home / "late-copy").touch()
    raise SystemExit(2)
os.execv({binary!r}, sys.argv)
""")
    helper.chmod(0o700)
    env["PATH"] = f"{tools}:{env['PATH']}"
    log = home / "shell.log"
    qs = ["qs", "-p", str(config / "shell.qml")]

    def ipc(name="status", *args):
        result = subprocess.run(qs + ["ipc", "call", "orca.paneltest", name, *args], env=env,
                                text=True, timeout=2, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        return result.stdout.strip() if result.returncode == 0 else ""

    def expect(**values):
        end = time.monotonic() + 5
        last = ""
        while time.monotonic() < end:
            last = ipc()
            if last.startswith("{"):
                state = json.loads(last)
                if not state.get("pending") and state.items() >= values.items():
                    return state
            time.sleep(0.06)
        raise AssertionError((values, last, log.read_text()[-1800:]))

    def clipboard_is(want):
        assert env["XDG_RUNTIME_DIR"] == str(home)
        assert (home / env["WAYLAND_DISPLAY"]).is_socket()

        def matches():
            proc = subprocess.run(["wl-paste", "--no-newline"], env=env, timeout=3, capture_output=True)
            return proc.returncode == 0 and proc.stdout == want.encode()

        wait_for(matches, "exact text in a separate clipboard client")

    def capture(name):
        if shots:
            time.sleep(0.15)
            subprocess.run(["grim", "-g", "415,20 450x600", shots / f"{name}.png"],
                           env=env, timeout=3, check=True)

    with ExitStack() as stack:
        stream = stack.enter_context(log.open("w"))
        for cmd in (["sway", "-c", str(home / "sway.conf")], qs):
            proc = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT)
            stack.callback(stop, proc)
            if cmd != qs:
                wait_for(lambda: any(p.is_socket() for p in home.glob("wayland-*")), "Wayland startup")
                env["WAYLAND_DISPLAY"] = next(p.name for p in home.glob("wayland-*") if p.is_socket())
        expect(ready=True, stage=True)
        wait_for(lambda: "Hybrid" in json.loads(ipc())["destination"], "Hybrid text destination")
        capture("ready")
        ipc("click", "example")
        expect(input="What time is it?", focused=True, stage=False, answer="")
        ipc("typeOne")
        expect(input="t", focused=True, stage=False, answer="")
        ipc("input", "Tell me the time.")
        expect(input="Tell me the time.", focused=True, stage=False, answer="")
        assert not calls
        ipc("press")
        wait_for(lambda: "time" in json.loads(ipc())["answer"].lower() or ":" in json.loads(ipc())["answer"],
                 "typed local clock")
        expect(input="", problem="")
        assert not calls
        ipc("input", "For this chat, remember that my pickup label is JuniperSC.")
        ipc("press")
        expect(temporary=True, pending=False)
        assert 0 < json.loads(ipc())["noteSeconds"] <= 120
        ipc("click", "readNote")
        expect(input="Read my chat note.", focused=True, temporary=True, pending=False)
        ipc("press")
        expect(answer="Your chat note says “my pickup label is JuniperSC.”", temporary=True)
        capture("temporary")
        ipc("click", "forgetNote")
        expect(input="Forget my chat note.", temporary=True, pending=False)
        ctl("new-topic")
        expect(answer="", temporary=False, pending=False, input="", noteSeconds=0)
        ipc("input", "Read my chat note.")
        ipc("press")
        expect(answer="There’s no active chat note.", pending=False)
        ipc("input", "For this chat, remember that my preferred color is blue.")
        ipc("press")
        expect(temporary=True, pending=False)
        seconds = json.loads(ipc())["noteSeconds"]
        wait_for(lambda: 0 < json.loads(ipc())["noteSeconds"] < seconds, "temporary note countdown")
        ipc("click", "forgetNote")
        expect(input="Forget my chat note.", temporary=True)
        ipc("press")
        expect(temporary=False, answer="I cleared the temporary chat note.", pending=False)
        ctl("new-topic")
        assert not calls
        # A real daemon and IPC client connected to a disposable native
        # messaging peer. No browser profile or real tab is inspected.
        fixture = Path(__file__).resolve().parents[1] / "tests/fixtures/contracts/browser_bridge_envelopes.json"
        hello = json.loads(fixture.read_text())["envelopes"]["hello"]
        with socket.socket(socket.AF_UNIX) as bridge:
            bridge.settimeout(6)
            bridge.connect(str(home / "orca/browser.sock"))
            bridge.sendall((json.dumps(hello) + "\n").encode())
            wait_for(lambda: ctl("browser", "status")["connected"], "test browser")
            with bridge.makefile("rb") as reader:
                def tabs(title):
                    with ctl("ask", "--no-tts", "Which tabs are open?", background=True) as proc:
                        req = json.loads(reader.readline())
                        assert req["type"] == "list_tabs", req
                        payload = {"tabs": [{"tab_id": 7, "window_id": 1, "index": 0, "active": True,
                                             "title": title, "url": "https://example.org/HiddenPathXD",
                                             "audible": False, "pinned": False}]}
                        ack = dict(v=1, type="response", id=req["id"], ok=True, result=payload)
                        bridge.sendall((json.dumps(ack) + "\n").encode())
                        output = proc.communicate(timeout=8)[0]
                        assert proc.returncode == 0 and "Open Now" in output and title not in output, output
                tabs("WindmillQXZ")
                expect(showResult=True, editor="", reading=False)
                old = ctl("draft", "status")["result_id"]
                ipc("click", "result")
                expect(reading=True, editor="1. WindmillQXZ (active)", editing=False)
                capture("result")
                ipc("click", "copy")
                clipboard_is("1. WindmillQXZ (active)")
                tabs("SunflowerXZO")
                expect(reading=False, editor="", showResult=True)
                ctl("result", "--if-revision", old, error=True)
                ipc("click", "result")
                expect(reading=True, editor="1. SunflowerXZO (active)")
                ctl("cancel")
                expect(reading=False, editor="", showResult=False)
                tabs("TabReviewWC")
                expect(showResult=True, editor="")
                ipc("click", "result")
                expect(reading=True, editor="1. TabReviewWC (active)")
                ipc("click", "discard")
                expect(reading=False, editor="", showResult=False)
                ctl("result", error=True)
        wait_for(lambda: json.loads(ipc())["ready"], "ready after review")
        ipc("click", "recent")
        wait_for(lambda: "checked the open tabs" in json.loads(ipc())["answer"], "local recap")
        with closing(sqlite3.connect(home / ".local/state/orca/ledger.db")) as db:
            rows = str(db.execute("SELECT tool_calls_json, reply_text FROM turns").fetchall())
        for private in ("WindmillQXZ", "SunflowerXZO", "TabReviewWC", "HiddenPathXD"):
            assert private not in rows + (home / ".local/state/orca/ui_state.json").read_text() + log.read_text()
        assert not calls
        for title, text in (("Copper", "Aria will deliver 47 samples by Tuesday."),
                            ("Indigo", "Basil will deliver 83 samples by Friday.")):
            (home / "Documents" / f"Project Notes {title}.txt").write_text(text)
        ctl("files", "reindex")
        ctl("ask", "--no-tts", SEARCH)
        ctl("ask", "--no-tts", "Open the second one.")
        ipc("input", SELECT)
        expect(input=SELECT)
        ipc("click", "ask")
        expect(showReview=True, reviewing=False, editor="")
        assert not calls
        excerpt = ctl("draft", "preview")["excerpt"]
        ipc("click", "review")
        expect(reviewing=True, editor=excerpt)
        capture("review")
        clipboard_is("1. WindmillQXZ (active)")
        # Stop from outside the drawer revokes the pending source and must
        # immediately remove the private text without waiting for the TTL.
        ctl("cancel")
        expect(reviewing=False, editor="", showReview=False)
        assert not calls
        ctl("ask", "--no-tts", SEARCH)
        ctl("draft", "select", "1")
        expect(showReview=True, editor="")
        ipc("click", "review")
        expect(reviewing=True, editor=excerpt)
        ipc("click", "approve")
        state = expect(editing=True, showEdit=True)
        text = ctl("draft", "show")["text"]
        assert len(text.splitlines()) == 3 and state["editor"] == text
        capture("draft")
        clipboard_is("1. WindmillQXZ (active)")
        edited = "An edited line.\nSecond line • €30. 🐋"
        ipc("edit", edited)
        expect(focused=True, editor=edited)
        capture("edit")
        previous = "1. WindmillQXZ (active)"
        for failure, amount in [("fail-copy", "32"), ("stall-copy", "35")]:
            (home / failure).touch()
            ipc("click", "copy")
            wait_for(lambda: "verify the copy" in json.loads(ipc())["problem"], "clipboard failure")
            expect(copied=False)
            clipboard_is(previous)
            (home / failure).unlink()
            ipc("click", "copy")
            expect(copied=True, problem="")
            clipboard_is(edited)
            previous = edited
            edited = edited[:edited.index("€")] + f"€{amount}. 🐋"
            ipc("edit", edited)
            expect(copied=False, editor=edited)
        ipc("click", "copy")
        clipboard_is(edited)
        assert ctl("draft", "show")["text"] == text and len(calls) == 1
        # A click outside the panel must hide the unsaved copy. It may
        # reappear only on request, without changing the daemon's version.
        ipc("unmount")
        wait_for(lambda: ipc() == "{}", "suspending an unsaved edit")
        ipc("mount")
        expect(ready=True, editor="", editing=False, showEdit=True, resume=True)
        capture("resume")
        assert ctl("draft", "show")["text"] == text and len(calls) == 1
        ipc("click", "edit")
        expect(editor=edited, editing=True)
        ipc("click", "save")
        expect(editor="", editing=False, showEdit=True)
        assert ctl("draft", "show")["text"] == edited
        reply = ctl("ask", "--no-tts", "Shorten that draft.")
        assert reply["route"] == "t0_fixed" and "review" in reply["reply_text"]
        expect(showReview=True, editor="")
        ipc("click", "review")
        expect(reviewing=True, editor=edited)
        capture("review-edit")
        assert len(calls) == 1
        ctl("cancel")
        expect(reviewing=False, editor="", showReview=False, showEdit=True)
        ipc("click", "edit")
        expect(editor=edited)
        ipc("unmount")
        wait_for(lambda: ipc() == "{}", "closing the drawer")
        ipc("mount")
        expect(ready=True, editor="", showEdit=True, editing=False, resume=False)
        ipc("click", "edit")
        expect(editor=edited)
        ipc("click", "clear")
        expect(confirm=True)
        ipc("click", "clear")
        expect(editor="", editing=False, showEdit=False)
        assert ctl("draft", "show")["text"] is None and len(calls) == 1
        # Hidden edits never cross a version change, discard or reset.
        original = ctl("draft", "replace", raw="Version one.")
        expect(showEdit=True)
        ipc("click", "edit")
        expect(editor="Version one.")
        ipc("edit", "Staged text.")
        expect(editor="Staged text.", resume=True)
        ipc("unmount")
        wait_for(lambda: ipc() == "{}", "closing with a second unsaved edit")
        ctl("draft", "replace", "--if-revision", original["revision"], raw="Version two.")
        ipc("mount")
        expect(ready=True, editor="", showEdit=True, resume=False)
        ipc("click", "edit")
        expect(editor="Version two.")
        ipc("edit", "Discard this.")
        expect(resume=True)
        ipc("click", "hide")
        expect(editor="", resume=False)
        ipc("click", "edit")
        expect(editor="Version two.")
        ipc("edit", "Reset this.")
        expect(resume=True)
        ctl("new-topic")
        expect(editor="", editing=False, showEdit=False, resume=False)
        assert ctl("draft", "show")["text"] is None and len(calls) == 1
        def memory(key, value="_"):
            ipc("memory", key, value)

        ctl("memory", "add", "--stdin", raw="My pickup code is Lilac21.")
        ipc("click", "memories")
        expect(memories=True, count=1, memoryProblem="",
               scope="Saved facts are only used on request in this mode.")
        memory("add")
        expect(memoryEdit=True, entry="")
        memory("fact", "My train departs from Platform 4.")
        memory("pin")
        expect(pin=True, dirty=True)
        memory("save")
        expect(memoryEdit=False, count=2)
        first = ctl("memory", "list")["items"][0]
        assert first["pinned"] and "Platform 4" in first["content"]
        capture("memories")
        memory("filter", "platform train")
        expect(count=0, searched=False)
        memory("find")
        expect(searched=True, count=1, pending=False)
        capture("found")
        assert len(calls) == 1
        memory("filter", "unknown term")
        expect(count=0, searched=False)
        memory("find")
        expect(searched=True, count=0, pending=False)
        assert len(calls) == 1
        memory("filter", "train")
        expect(count=1)
        memory("view")
        expect(memoryEdit=True, entry=first["content"], pin=True)
        memory("fact", "My train departs from Platform 8.")
        memory("pin")
        expect(pin=False, dirty=True)
        capture("correction")
        memory("save")
        expect(memoryEdit=False, count=2)
        memory("filter", "train")
        expect(count=1)
        memory("view")
        expect(entry="My train departs from Platform 8.", pin=False)
        memory("share")
        expect(memoryReview=True)
        assert len(calls) == 1, "opening the review must not transmit data"
        ctl("cancel")
        expect(memoryReview=False, entry="")
        memory("view")
        expect(memoryEdit=True)
        memory("share")
        expect(memoryReview=True)
        memory("question", "Where does my train leave from?")
        capture("use-once")
        memory("ask")
        expect(memoryReview=False, memoryAnswer="Platform 8")
        capture("private-answer")
        assert len(calls) == 2
        assert "Platform 8" in json.dumps(calls[-1])
        assert not any(token in json.dumps(calls[-1]) for token in ("Platform 4", "Lilac21"))
        memory("back")
        expect(memoryEdit=False, entry="", memoryAnswer="")
        memory("view")
        expect(memoryEdit=True)
        memory("fact", "My train leaves from Platform 5.")
        ctl("memory", "edit", first["id"], "--stdin", raw="My train departs from Platform 10.")
        expect(outdated=True, dirty=True)
        memory("back")
        expect(memoryEdit=False)
        memory("view")
        expect(memoryEdit=True, entry="My train departs from Platform 10.")
        memory("forget")
        expect(confirmForget=True)
        assert len(ctl("memory", "list")["items"]) == 2
        memory("forget")
        expect(memoryEdit=False, count=1, entry="", confirmForget=False)
        assert len(ctl("memory", "list")["items"]) == 1
        memory("view")
        expect(memoryEdit=True, entry="My pickup code is Lilac21.")
        memory("hide")
        expect(memories=False, entry="")
        ipc("click", "memories")
        expect(memories=True, entry="", memoryEdit=False)
        ipc("unmount")
        wait_for(lambda: ipc() == "{}", "closing memory view")
        ipc("mount")
        expect(ready=True, memories=False, entry="")
        # The local undo button only applies to the exact version on screen.
        # Hide it while editing, then undo without transmitting any text.
        ctl("ask", "--no-tts", "Draft an update from these notes: Basil will deliver 83 samples by Friday.")
        before = ctl("draft", "show")
        ctl("ask", "--no-tts", "Shorten that draft.")
        after = ctl("draft", "show")
        assert after["text"] != before["text"] and len(calls) == 3
        expect(showEdit=True, editing=False, restore=False)
        ipc("click", "edit")
        expect(editor=after["text"], restore=True)
        capture("restore")
        ipc("edit", "A private correction.")
        expect(editor="A private correction.", restore=False)
        ipc("click", "hide")
        expect(editor="", editing=False, restore=False)
        ipc("click", "edit")
        expect(editor=after["text"], restore=True)
        ipc("click", "restore")
        expect(editor="", editing=False, restore=False)
        restored = ctl("draft", "show")
        assert restored["text"] == before["text"]
        assert restored["revision"] not in (after["revision"], before["revision"])
        ipc("click", "edit")
        expect(editor=before["text"], restore=False)
        ipc("click", "hide")
        assert len(calls) == 3
        shared = (home / ".local/state/orca/ui_state.json").read_text()
        assert "Platform " not in shared and "Lilac21" not in shared
        assert "Platform " not in log.read_text() and "Lilac21" not in log.read_text()
        clipboard_is(edited)
        assert not (home / "bad-copy-argv").exists() and not (home / "late-copy").exists()
        for error in ("SHORTCUT", "TypeError:", "ReferenceError:", "Cannot assign", "Unable to assign",
                      "Binding loop", "BUTTON_MISSING", "QML error", "SCRIPT ERROR"):
            assert error not in log.read_text(), log.read_text()[-1500:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screens", type=Path)
    parser.add_argument("--plugin", type=Path,
                        default=Path(__file__).resolve().parents[1] / "shell-plugin/orca.presence")
    opt = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled")
    with tempfile.TemporaryDirectory(prefix="orca-ui-", dir="/tmp") as path, fixture() as (url, state):
        home = Path(path)
        with isolated(home, url, None, notes=True, browser=True) as ctl:
            exercise(home, ctl, state[0], opt.plugin.resolve(), opt.screens)
        print("PASS Hybrid model label, insert and edit an example, typed clock, note countdown and review, reset and forget, exact result and draft copy, failure and stall, local tab result, stale result, cancel, discard, recap, reviewed excerpt, model draft, multiline edit, resume, stale recovery, discard, reset, clear, memory search, correction, pin, review, stop, one-time use, stale edit, forget, hide and undo AI edit")


if __name__ == "__main__":
    main()
