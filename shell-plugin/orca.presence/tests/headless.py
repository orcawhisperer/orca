"""Optional Linux smoke test. Run with python3, Sway, Quickshell, QtTest and Omarchy installed."""

import json
import os
from pathlib import Path
from subprocess import DEVNULL, PIPE, Popen, run
from tempfile import TemporaryDirectory
from time import monotonic, sleep


def exercise(base):
    # Keep the compositor, IPC socket, state and dummy controls private to this test.
    shell = Path(os.environ.get("OMARCHY_PATH", "/usr/share/omarchy")) / "shell"
    plugin = Path(__file__).resolve().parents[1]
    config = base / "config"
    voice = config / "voice"
    voice.mkdir(parents=True)
    for directory in ("Ui", "Commons"):
        (config / directory).symlink_to(shell / directory)
    for item in plugin.iterdir():
        if item.name in {"OverlayPill.qml", "SystemTab.qml"}:
            continue
        if item.suffix in {".qml", ".js"} or item.name == "i18n":
            (voice / item.name).symlink_to(item)
    # Inject a QtTest click into a private copy. Replace the command itself so
    # a simulated button press can never cancel an actual user request.
    source = (plugin / "OverlayPill.qml").read_text()
    command = 'Util.execArgv(["orca-ctl", "cancel"])'
    assert source.count(command) == 1
    source = source.replace(command, 'console.log("TEST_CANCEL")')
    source = source.replace("id: root", """id: root
      onSecondaryTextChanged: {
        if (display.live_mic_open && secondaryText === "No wake word needed") console.log("LIVE_MIC")
        if (secondaryText === "Heard clearly") console.log("USER_CAPTION")
        if (secondaryText === "Opened the project folder.") console.log("LOCAL_RECEIPT")
      }
    """, 1)
    source = source.replace("id: cancelButton", """
        id: cancelButton
        TestCase { id: testClick; when: false }
        Timer {
          interval: 200
          running: cancelButton.enabled && root.isSpeaking
          onTriggered: testClick.mouseClick(cancelButton)
        }
    """)
    (voice / "OverlayPill.qml").write_text("import QtTest\n" + source)
    # Permit assertions on the real System tab without adding production IPC.
    system = (plugin / "SystemTab.qml").read_text()
    (voice / "SystemTab.qml").write_text(system.replace("id: root", "id: root; property alias testSetup: setup", 1))
    # Exercise the real Now tab against a temporary CLI and private clipboard.
    cli = base / "orca-ctl"
    cli.write_text("""#!/bin/sh
case "$*" in
    "--json thread") cat "$HOME/thread.json" ;;
    "--json doctor --live") cat "$HOME/checks.json"; exit 1 ;;
    "test-voice") touch "$HOME/play" ;;
    *) exit 2 ;;
esac
""")
    checks = [
        dict(name="Shortcuts", status="pass", summary="Hold, release and cancel registered", issues=[]),
        dict(name="Microphone", status="fail", summary="Muted", issues=["Unmute in Sound settings."]),
        dict(name="Browser", status="warn", summary="Player controls missing",
             issues=["Reload Orca Browser Bridge in Extensions."]),
    ]
    (base / "checks.json").write_text(json.dumps(dict(ok=False, checks=checks)))
    cli.chmod(0o700)
    (config / "shell.qml").write_text("""
import QtQuick
import Quickshell
import Quickshell.Io
import qs.Commons as Commons
import "voice" as Voice
ShellRoot {
  Voice.Service { id: service }
  Commons.Translations { id: translations; directory: Qt.resolvedUrl("voice/i18n") }
  PanelWindow {
    visible: tab.panelOpen
    implicitWidth: 480
    implicitHeight: tab.implicitHeight + 40
    color: Commons.Color.popups.background
    Voice.NowTab {
      id: tab
      anchors.centerIn: parent
      width: 440
      panelOpen: service.stateStore.runtimeMode === "cloud"
      tabActive: true
      store: service.stateStore
      strings: translations
      foregroundColor: Commons.Color.popups.text
      dimColor: Commons.Color.popups.text
      urgentColor: Commons.Color.urgent
      mediumRiskColor: Commons.Color.accent
      fontFamily: Commons.Style.font.family
    }
  }
  PanelWindow {
    visible: service.stateStore.seq === 11
    implicitWidth: 480
    implicitHeight: 520
    color: Commons.Color.popups.background
    Voice.SystemTab {
      id: systemTab
      x: 20
      y: 12
      width: 440
      panelOpen: service.stateStore.seq === 11
      tabActive: true
      store: service.stateStore
      strings: translations
      fontFamily: Commons.Style.font.family
      foregroundColor: Commons.Color.popups.text
      dimColor: Commons.Color.popups.text
      urgentColor: Commons.Color.urgent
    }
  }
  IpcHandler {
    target: "orca.test"
    function check(): void { systemTab.activateRow(systemTab.systemCheckRow, 0) }
    function voice(): void { systemTab.activateRow(systemTab.systemCheckRow, 1) }
    function results(): string {
      var setup = systemTab.testSetup
      return setup.showing ? setup.rows[0].label : setup.errorMessage
    }
    function draft(): string { return tab.draft }
    function copy(): string {
      tab.activateRow(tab.draftRow)
      return Quickshell.clipboardText
    }
  }
}
""")
    (base / "sway.conf").write_text("output HEADLESS-1 mode 1280x560\n")
    state = base / "state" / "orca"
    state.mkdir(parents=True)
    env = dict(PATH=f"{base}:/usr/bin", LANG="C.UTF-8", HOME=str(base), XDG_RUNTIME_DIR=str(base),
               XDG_STATE_HOME=str(state.parent), WLR_BACKENDS="headless", WLR_RENDERER="pixman",
               WLR_LIBINPUT_NO_DEVICES="1", WLR_HEADLESS_OUTPUTS="1", QT_QPA_PLATFORM="wayland",
               LIBGL_ALWAYS_SOFTWARE="1", LP_NUM_THREADS="1")
    processes = []

    def start(args):
        processes.append(Popen(args, env=env, stdout=log, stderr=log))

    def publish(seq, name, **fields):
        tmp = state / "next"
        tmp.write_text(json.dumps(dict(version=1, seq=seq, state=name, **fields)))
        tmp.replace(state / "ui_state.json")

    def ipc(method, target="orca.voice"):
        result = run(qs + ["ipc", "call", target, method], env=env, text=True,
                     timeout=2, stdout=PIPE, stderr=DEVNULL)
        return result.stdout.strip() if result.returncode == 0 else ""

    def expect(**expected):
        end = monotonic() + 4
        while monotonic() < end:
            data = ipc("status")
            status = json.loads(data) if data.startswith("{") else {}
            if status.items() >= expected.items():
                return status
            sleep(0.05)
        raise AssertionError((expected, data, log_path.read_text()[-1500:]))

    log_path = base / "test.log"
    qs = ["qs", "-p", str(config / "shell.qml")]
    with log_path.open("w") as log:
        try:
            start(["sway", "-c", str(base / "sway.conf")])
            for _ in range(80):
                sockets = [path for path in base.glob("wayland-*") if path.is_socket()]
                if sockets:
                    break
                sleep(0.05)
            assert len(sockets) == 1, log_path.read_text()
            env["WAYLAND_DISPLAY"] = sockets[0].name
            publish(1, "idle")
            start(qs)
            expect(seq=1, loaded=True, visible=False)
            assert ipc("preview") == "pill"
            expect(preview=True, visible=True, screen="HEADLESS-1")
            sleep(0.2)
            assert 0 < expect(seq=1)["glowWidth"] < 1280
            publish(2, "speaking", reply="A synthetic reply")
            expect(seq=2, visible=True, preview=False)
            assert ipc("preview") == "busy"
            sleep(0.4)
            assert log_path.read_text().count("TEST_CANCEL") == 1
            publish(3, "idle", awaiting_followup=True, glow_mode="edge")
            expect(seq=3, visible=True, glowWidth=1280)
            publish(4, "thinking", glow_mode="off")
            expect(seq=4, visible=True, glowWidth=0, glowHeight=0)
            publish(5, "idle", glow_mode="off")
            expect(seq=5, visible=False)
            assert ipc("preview") == "off"
            publish(6, "listening", transcript="Heard clearly")
            expect(seq=6, visible=True)
            publish(7, "listening", reply="Opened the project folder.")
            expect(seq=7, visible=True)
            sleep(0.15)
            sample = "We’re opening the beta on Friday. 👋\nJoin us for the first demo."
            def check_draft(text, ms, seq):
                (base / "thread.json").write_text(json.dumps(dict(kind="thread", remaining_ms=ms, post_draft=text)))
                publish(seq, "idle", runtime_mode="cloud")
                expect(seq=seq)
                for _ in range(60):
                    if ipc("draft", "orca.test") == text:
                        break
                    sleep(0.05)
                else:
                    raise AssertionError(log_path.read_text()[-1800:])
            check_draft(sample, 299000, 8)
            sleep(0.25)
            assert ipc("copy", "orca.test") == sample, log_path.read_text()[-1400:]
            if output := os.environ.get("ORCA_TEST_DRAWER_PNG"):
                run(["grim", "-g", "400,170 480x220", output], env=env, timeout=3, check=True)
            publish(9, "listening", runtime_mode="cloud", trigger_mode="ptt", live_mic_open=True)
            expect(seq=9)
            assert ipc("draft", "orca.test") == sample
            check_draft("Revised copy", 800, 10)
            sleep(1.2)
            assert not ipc("draft", "orca.test")
            publish(11, "idle", runtime_mode="local")
            expect(seq=11)
            assert not ipc("draft", "orca.test")
            ipc("check", "orca.test")
            for _ in range(40):
                if ipc("results", "orca.test"):
                    break
                sleep(0.05)
            assert ipc("results", "orca.test") == "Microphone", (ipc("results", "orca.test"), log_path.read_text()[-1800:])
            if output := os.environ.get("ORCA_TEST_CHECKS_PNG"):
                sleep(0.2)
                run(["grim", "-g", "400,20 480x520", output], env=env, timeout=3, check=True)
            ipc("voice", "orca.test")
            for _ in range(40):
                if (base / "play").exists():
                    break
                sleep(0.05)
            assert (base / "play").exists(), log_path.read_text()[-1500:]
            log_text = log_path.read_text()
            assert "USER_CAPTION" in log_text and "LOCAL_RECEIPT" in log_text, log_text[-1000:]
            assert "LIVE_MIC" in log_text and "Binding loop" not in log_text, log_text[-1200:]
            for label in ("TypeError:", "ReferenceError:", "Cannot assign", "Unable to assign"):
                assert label not in log_text, log_text[-1600:]
        finally:
            for process in reversed(processes):
                process.terminate()
                process.wait(timeout=3)


if __name__ == "__main__":
    with TemporaryDirectory(prefix="orca-presence-") as work:
        exercise(Path(work))
    print("PASS: isolated preview, live state handoff, cancel, edge glow, disabled glow, idle, draft copy and expiry, live mic, setup checks")
