"""Real GTK and AT-SPI, private D-Bus, Sway and GTK events. No real user data.

Needs bwrap, Sway with the headless backend, GTK 3, AT-SPI and Python GI and
dbus bindings. Supply --sway-usr for a separate Sway installation if needed.
The test compositor adapter supplies only synthetic Hyprland JSON replies.
"""
import argparse
import json
import os
from pathlib import Path
import secrets
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager

import replay


def app():
    import gi
    gi.require_version("Gtk", "3.0")
    from gi.repository import GLib, Gtk

    window = Gtk.Window(title="Test controls")
    window.set_default_size(500, 320)
    area = Gtk.Fixed()
    window.add(area)
    button = Gtk.Button(label="Export Copper")
    button.connect("clicked", lambda _: Path("activated").touch())
    other = Gtk.Button(label="Export Indigo")
    area.put(other, 110, 215)
    area.put(button, 110, 105)
    secret = Gtk.Entry()
    secret.set_visibility(False)
    secret.get_accessible().set_name("Secret")
    area.put(secret, 115, 330)
    window.show_all()
    previous = ""

    def change():
        nonlocal previous
        case = Path("case").read_text()
        if case == previous:
            return True
        previous = case
        button.set_sensitive(case != "disabled")
        button.set_label("Export Slate" if case == "rename" else "Export Copper")
        other.set_label("Export Copper" if case == "multiple" else "Export Indigo")
        area.move(other, 110, 105 if case == "covered" else 215)
        area.move(button, 470 if case == "move" else 110, 105)
        Path("ready").write_text(case)
        return True

    GLib.timeout_add(30, change)
    Gtk.main()


@contextmanager
def process(args, env):
    with subprocess.Popen(args, env=env, stdout=subprocess.DEVNULL) as worker:
        try:
            yield worker
        finally:
            worker.terminate()
            try:
                worker.wait(timeout=2)
            except subprocess.TimeoutExpired:
                worker.kill()


@contextmanager
def compositor(home, pid):
    window = dict(address="0x11", pid=pid, mapped=True, hidden=False, monitor=0,
                  at=[0, 0], size=[1280, 900], workspace={"id": 1},
                  title="Test controls", **{"class": "notebook"})
    monitor = dict(id=0, name="HEADLESS-1", x=0, y=0, width=1280, height=900,
                   focused=True, scale=1.0, transform=0)
    layers = {"HEADLESS-1": {"levels": {"2": [], "3": []}}}
    commands = []
    states = {"j/activewindow": window, "j/clients": [window],
              "j/layers": layers, "j/monitors": [monitor], "j/activeworkspace": {"id": 1}}

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            query = self.rfile.read(4096).decode()
            if query.startswith("dispatch "):
                commands.append(query)
            self.wfile.write(json.dumps(states.get(query, {})).encode())

    path = home / "hypr/orca-test/.socket.sock"
    path.parent.mkdir(parents=True)
    with socketserver.UnixStreamServer(str(path), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, args=(.02,), daemon=True)
        worker.start()
        try:
            yield states
        finally:
            server.shutdown()
            worker.join()
    # An unknown keyboard mode is not owned by Orca.
    assert not commands, commands


def run_cases(home, pid):
    def scene(name):
        Path("case").write_text(name)
        replay.wait_for(lambda: Path("ready").exists() and Path("ready").read_text() == name, name)
        time.sleep(.07)

    with compositor(home, pid) as state, replay.daemon(
        home, controls=True, private=False, session_bus=os.environ["DBUS_SESSION_BUS_ADDRESS"]
    ) as ctl:
        file = home / ".local/state/orca/ui_state.json"

        def guide():
            return json.loads(file.read_text()).get("control_guide")

        def cleared():
            replay.wait_for(lambda: guide() is None, "stale guide")
            time.sleep(.05)
            assert guide() is None

        def ask(words="Point to the Export Copper button in this window."):
            reply = ctl("ask", "--no-tts", words)
            assert not Path("activated").exists(), "Guide clicked a button"
            return reply

        def show(words=None):
            reply = ask(words) if words else ask()
            assert "top left" in reply, reply
            replay.wait_for(guide, "guide was not published")
            info = guide()
            assert (info["x"], info["y"]) == (110, 105) and info["screen"] == "HEADLESS-1", info
            assert info["width"] > 45 and info["height"] > 12
            time.sleep(.4)
            assert info == guide(), "outline changed on a stable target"
            assert "Copper" not in file.read_text() and "Test controls" not in file.read_text()
            assert "top left" in str(json.loads(file.read_text()).get("reply"))

        scene("single")
        show()
        ctl("cancel")
        cleared()
        show("Please show me where to click on the Export Copper button.")
        assert "stopped" in ask("Clear the pointer.")
        cleared()
        for change in ("rename", "move", "disabled", "covered"):
            show()
            scene(change)
            cleared()
            scene("single")
        scene("covered")
        reply = ask()
        assert "hidden" in reply, reply
        cleared()
        scene("multiple")
        reply = ask()
        assert "Several" in reply, reply
        cleared()
        scene("disabled")
        reply = ask()
        assert "disabled" in reply, reply
        cleared()
        scene("single")
        for word in ("Point to the Secret field.", "Point to the Emerald button."):
            reply = ask(word)
            assert "exact label" in reply, reply
            cleared()
        for attr, other in (("pid", 99999), ("title", "Changed"), ("size", [1280, 600])):
            show()
            old = state["j/activewindow"][attr]
            state["j/activewindow"][attr] = other
            cleared()
            assert "couldn't verify" in ask()
            cleared()
            state["j/activewindow"][attr] = old
        show()
        state["j/clients"].append(dict(state["j/activewindow"], address="0x22"))
        cleared()
        assert "hidden" in ask()
        cleared()
        state["j/clients"].pop()
        show()
        ctl("mode", "set", "local")
        cleared()
        show()
        ctl("new-topic")
        cleared()
        show()
        ask("What time is it?")
        cleared()
        show()
        time.sleep(8.25)
        cleared()
        assert not Path("activated").exists()
        return dict(native_guide=True, effects=0, ttl=True, moving_target=True,
                    identity=True, ambiguity=True, occlusion=True, password=True, stop=True)

def desktop():
    import dbus
    status = dbus.SessionBus().get_object("org.a11y.Bus", "/org/a11y/bus")
    dbus.Interface(status, "org.freedesktop.DBus.Properties").Set(
        "org.a11y.Status", "IsEnabled", dbus.Boolean(True)
    )
    run = Path("/tmp/session")
    Path("sway.conf").write_text("xwayland disable\noutput * mode 1280x900 scale 1\ndefault_border none\n")
    env = dict(os.environ, WLR_BACKENDS="headless", WLR_HEADLESS_OUTPUTS="1", WLR_RENDERER="pixman",
               LD_LIBRARY_PATH="/sway/lib/x86_64-linux-gnu:/sway/lib")
    with process(["/sway/bin/sway", "-c", "/home/test/sway.conf"], env):
        replay.wait_for(lambda: list(run.glob("wayland-*[0-9]")), "no test display")
        os.environ.update(WAYLAND_DISPLAY=next(run.glob("wayland-*[0-9]")).name)
        Path("case").write_text("start")
        with process([sys.executable, "-B", __file__, "--app"], os.environ.copy()) as gtk:
            replay.wait_for(lambda: Path("ready").exists(), "GTK fixture")
            time.sleep(.35)
            with tempfile.TemporaryDirectory(dir="/tmp") as home:
                print(json.dumps(run_cases(Path(home), gtk.pid)))


def launch():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sway-usr", type=Path, default=Path("/usr"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "machine-id").write_text(secrets.token_hex(16) + "\n")
        Path(tmp, "fixture").touch()
        cmd = [
            "bwrap", "--unshare-all", "--die-with-parent", "--symlink", "usr/bin", "/bin",
            "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
            "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", "/run",
            "--tmpfs", "/dev/shm", "--tmpfs", "/home", "--dir", "/home/test",
            "--dir", "/tmp/session", "--dir", "/sys", "--clearenv",
        ]

        def bind(path, dest):
            cmd.extend(["--ro-bind", str(Path(path).resolve(strict=True)), dest])

        for path in ("/usr", "/etc/fonts", "/etc/ld.so.cache", "/etc/hosts", "/etc/nsswitch.conf",
                     "/etc/passwd", "/etc/group", "/etc/localtime", "/var/cache/fontconfig"):
            if Path(path).exists():
                bind(path, path)
        bind(Path(tmp, "machine-id"), "/etc/machine-id")
        bind(Path(tmp, "fixture"), "/.orca-guide-test")
        bind(args.sway_usr, "/sway")
        for binary in ("orcad", "orca-ctl"):
            bind(replay.BIN / binary, "/orca/" + binary)
        for filename in ("assistant_native.py", "replay.py"):
            bind(Path(__file__).with_name(filename), "/test/" + filename)
        settings = dict(HOME="/home/test", USER="test", PATH="/usr/bin:/bin", LANG="C.UTF-8",
                        XDG_RUNTIME_DIR="/tmp/session", XDG_SESSION_TYPE="wayland", GDK_BACKEND="wayland",
                        NO_AT_BRIDGE="0", GSETTINGS_BACKEND="memory", ORCA_REPLAY_BIN="/orca")
        for key, value in settings.items():
            cmd.extend(["--setenv", key, value])
        cmd.extend(["--chdir", "/home/test", "bash", "-ec",
                    "chmod 700 /tmp/session && exec dbus-run-session -- python3 -B /test/assistant_native.py --inside"])
        raw = subprocess.check_output(cmd, timeout=65, text=True)
        print(json.dumps(json.loads(raw.strip().splitlines()[-1]), indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python with assertions enabled")
    if sys.argv[1:] in (["--app"], ["--inside"]):
        assert (Path("/.orca-guide-test").exists() and Path.cwd() == Path("/home/test")
                and {n for _, n in socket.if_nameindex()} == {"lo"} and not Path("/dev/input").exists())
        app() if sys.argv[1] == "--app" else desktop()
    else:
        launch()
