"""Use private D-Bus players to check routing and acknowledgement of real MPRIS calls."""
import json
import subprocess
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

from assistant_checks import models
from replay import daemon

ROOT = "org.mpris.MediaPlayer2"
PLAYER = ROOT + ".Player"
PROPERTIES = "org.freedesktop.DBus.Properties"
PATH = "/org/mpris/MediaPlayer2"


@contextmanager
def bus(home):
    # A private address is passed explicitly to every process. Never use
    # the active desktop's session bus or control any other players.
    with subprocess.Popen(
        ["dbus-daemon", "--session", "--nofork", "--nosyslog", "--print-address=1",
         "--address=unix:path=" + str(home / "test.bus")],
        stdout=subprocess.PIPE, text=True,
    ) as proc:
        try:
            address = proc.stdout.readline().strip()
            assert address.startswith("unix:path=" + str(home / "test.bus") + ",")
            yield address
        finally:
            proc.terminate()
            proc.wait(timeout=3)


@contextmanager
def player(address, name, status="Playing", mode="normal"):
    import dbus
    import dbus.service

    conn = dbus.bus.BusConnection(address)
    result = conn.request_name(ROOT + "." + name, dbus.bus.NAME_FLAG_DO_NOT_QUEUE)
    assert result == dbus.bus.REQUEST_NAME_REPLY_PRIMARY_OWNER

    class FakePlayer(dbus.service.Object):
        def __init__(self):
            super().__init__(conn, PATH)
            self.calls = []
            self.status = status

        def properties(self, interface):
            if interface == ROOT:
                return {"Identity": dbus.String(name), "DesktopEntry": dbus.String(name)}
            if interface == PLAYER:
                values = {k: dbus.Boolean(mode != "disabled") for k in (
                    "CanControl", "CanPlay", "CanPause", "CanGoNext", "CanGoPrevious",
                )}
                if mode != "hidden":
                    values["PlaybackStatus"] = dbus.String(self.status)
                return values
            return {}

        @dbus.service.method(PROPERTIES, in_signature="ss", out_signature="v")
        def Get(self, interface, prop):
            if interface == PLAYER and prop == "CanPause":
                if mode == "drop":
                    conn.release_name(ROOT + "." + name)
                elif mode == "changed":
                    self.status = "Paused"
            try:
                return self.properties(interface)[prop]
            except KeyError:
                raise dbus.exceptions.DBusException("Missing property") from None

        @dbus.service.method(PROPERTIES, in_signature="s", out_signature="a{sv}")
        def GetAll(self, interface):
            return self.properties(interface)

        def dispatch(self, method):
            self.calls.append(method)
            if mode in ("ignore", "disabled"):
                return
            if method in ("Play", "Pause", "PlayPause"):
                play = method == "Play" or (method == "PlayPause" and self.status != "Playing")
                self.status = "Playing" if play else "Paused"
            if mode == "failed-after-write":
                raise dbus.exceptions.DBusException("Synthetic failure")

        @dbus.service.method(PLAYER)
        def Play(self):
            self.dispatch("Play")

        @dbus.service.method(PLAYER)
        def Pause(self):
            self.dispatch("Pause")

        @dbus.service.method(PLAYER)
        def PlayPause(self):
            self.dispatch("PlayPause")

        @dbus.service.method(PLAYER)
        def Next(self):
            self.dispatch("Next")

        @dbus.service.method(PLAYER)
        def Previous(self):
            self.dispatch("Previous")

    handle = FakePlayer()
    try:
        yield handle
    finally:
        handle.remove_from_connection()
        conn.release_name(ROOT + "." + name)
        conn.close()


def trial(home, address):
    count = 0
    with models() as (cfg, brain), daemon(home, cfg, session_bus=address, private=False) as ctl:
        def check(request, *expected, ok=True, message="", proposal=None):
            nonlocal count
            brain.requests.clear()
            # A model claiming success is not evidence of a side effect.
            brain.answer = "Paused everything."
            brain.call = ("media_control", proposal) if proposal else None
            for p, _, _ in expected:
                p.calls.clear()
            try:
                reply = json.loads(ctl("--json", "ask", "--no-tts", request))
            except RuntimeError as error:
                reply = json.loads(str(error))
            actual = [(p.calls[:], p.status) for p, _, _ in expected]
            intended = [([method] if method else [], state) for _, method, state in expected]
            assert actual == intended, (request, actual, intended)
            assert [c["ok"] for c in reply["tool_calls"]] == [ok], reply
            assert message in reply["reply_text"] and "everything" not in reply["reply_text"], reply
            assert bool(brain.requests) == bool(proposal), (request, brain.requests)
            count += 1

        with player(address, "Cedar") as p:
            check("Pause music", (p, "Pause", "Paused"), message="Paused")
            check("Pause music", (p, None, "Paused"), message="already paused")
            check("Play music", (p, "Play", "Playing"), message="Resumed")
            check("Play music", (p, None, "Playing"), message="already playing")
            check("Toggle playback", (p, "Pause", "Paused"), message="Paused")
            check("Next track", (p, "Next", "Paused"), message="requested")
            check("Previous track", (p, "Previous", "Paused"), message="requested")
        for mode, method, state, message in (
            ("ignore", "Pause", "Playing", "confirm"),
            ("disabled", None, "Playing", "available"),
            ("hidden", None, "Playing", "confirm"),
            ("drop", None, "Playing", "changed"),
            ("changed", None, "Paused", "confirm"),
        ):
            with player(address, "Cedar", mode=mode) as p:
                check("Pause music", (p, method, state), ok=False, message=message)
        with player(address, "Cedar", mode="failed-after-write") as p:
            check("Pause music", (p, "Pause", "Paused"), message="Paused")
        for mode in ("normal", "hidden"):
            with player(address, "Linden", mode=mode) as a, player(address, "Cedar") as b:
                check("Pause music", (a, None, "Playing"), (b, None, "Playing"),
                      ok=False, message="name one player")
        with player(address, "Linden", status="Paused") as a, player(address, "Cedar") as b:
            check("Pause music", (a, None, "Paused"), (b, "Pause", "Paused"))
        with player(address, "Spotify") as p:
            check("Pause playback on Spotify", (p, "Pause", "Paused"))
        with player(address, "NotSpotify") as p:
            check("Pause playback on Spotify", (p, None, "Playing"), ok=False, message="find")
        with player(address, "Linden") as a:
            request = "Pause playback on Cedar"
            check(request, (a, None, "Playing"), ok=False, proposal={"action": "pause"})
            with player(address, "Cedar") as b:
                untouched = (a, None, "Playing")
                check(request, untouched, (b, None, "Playing"), ok=False,
                      proposal={"action": "pause", "player": "Linden"})
                check(request, untouched, (b, "Pause", "Paused"), message="Paused",
                      proposal={"action": "pause", "player": "Cedar"})
                check("Play some jazz on Cedar", untouched, (b, None, "Paused"), ok=False,
                      proposal={"action": "play", "player": "Cedar"})
    print(f"Passed {count} private D-Bus media checks.")


def main():
    if not __debug__:
        raise SystemExit("Keep Python assertions enabled.")
    from dbus.mainloop.glib import DBusGMainLoop
    from gi.repository import GLib
    DBusGMainLoop(set_as_default=True)
    loop = GLib.MainLoop()
    worker = threading.Thread(target=loop.run, daemon=True)
    worker.start()
    try:
        with tempfile.TemporaryDirectory(prefix="orca-media-", dir="/tmp") as path, bus(Path(path)) as address:
            trial(Path(path), address)
    finally:
        loop.quit()
        worker.join()


if __name__ == "__main__":
    main()
