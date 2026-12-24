#!/usr/bin/env python3
"""Exercise real installer artifacts without service activation, keys or physical audio.

Pass a trusted build directory containing orcad, orca-ctl and orca-browser-host.
Optionally compare the previous trusted checkout and its own built binaries.
All installs and IPC use fresh homes. No access to a real desktop is needed.
"""
import argparse
from contextlib import closing, contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
import time
import tomllib

from replay import stub, wait_for

ROOT = Path(__file__).resolve().parents[1]
BINS = ("orcad", "orca-ctl", "orca-browser-host")


def digest(path):
    with path.open("rb") as binary:
        return hashlib.file_digest(binary, "sha256").hexdigest()


def fixture(base, name, checkout, binaries):
    root = base / name
    for relative in ("install.sh", "config.example.toml", "systemd/orcad.service",
                     "scripts/package-presence.sh"):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(checkout / relative, root / relative)
    plugin = Path("shell-plugin/orca.presence")
    shutil.copytree(checkout / plugin, root / plugin)
    target = "target" if name == "prior" else "custom build"
    (root / target).mkdir()
    (root / target / "release").symlink_to(binaries.resolve(strict=True), target_is_directory=True)
    return root, root / target


def install(home, package, browser=False):
    root, target = package
    home.mkdir(exist_ok=True)
    args = ["bash", "install.sh", "--skip-build", "--no-enable"]
    if browser:
        args.append("--with-browser-host")
    proc = subprocess.run(args, cwd=root, text=True, capture_output=True, timeout=20,
                          env=dict(HOME=str(home), PATH="/usr/bin:/bin", CARGO_TARGET_DIR=str(target)))
    assert proc.returncode == 0, proc.stderr
    for name in BINS:
        installed = home / ".local/bin" / name
        assert digest(installed) == digest(target / "release" / name)
        assert installed.stat().st_mode & 0o777 == 0o755
    plugin = home / ".config/omarchy/plugins/orca.presence"
    entries = json.loads((plugin / "manifest.json").read_text())["entryPoints"]
    assert all((plugin / path).is_file() for path in entries.values())
    assert (home / ".config/systemd/user/orcad.service").read_bytes() == (root / "systemd/orcad.service").read_bytes()
    manifests = list((home / ".config").glob("**/NativeMessagingHosts/*.json"))
    if browser:
        assert len(manifests) >= 2
        for manifest in manifests:
            obj = json.loads(manifest.read_text())
            assert Path(obj["path"]) == home / ".local/bin/orca-browser-host"
            assert len(obj["allowed_origins"]) == 1
            assert manifest.stat().st_mode & 0o777 == 0o600
    else:
        assert not manifests
    config = home / ".config/orca/config.toml"
    assert config.stat().st_mode & 0o777 == 0o600
    return config


@contextmanager
def running(home, espeak, ort=None):
    runtime = home / "run"
    runtime.mkdir(exist_ok=True, mode=0o700)
    binary = home / ".local/bin"
    tools = home / "bin"
    tools.mkdir(exist_ok=True)
    for name, path in (("espeak-ng", espeak), ("python3", Path("/usr/bin/python3"))):
        wrapper = tools / name
        if not wrapper.exists():
            wrapper.symlink_to(path.resolve(strict=True))
    stub(home, "pw-record", 'from pathlib import Path\n(Path.home()/"mic").touch()\nraise SystemExit(1)')
    stub(home, "pw-play", '''
from pathlib import Path
import array, json, sys
pcm = array.array("h", sys.stdin.buffer.read())
if pcm:
    rate = int(sys.argv[sys.argv.index("--rate") + 1])
    with (Path.home() / "played").open("a") as out:
        print(json.dumps([rate, len(pcm), max(map(abs, pcm))]), file=out)
''')
    stub(home, "hyprctl", 'print("[]")')
    env = dict(HOME=str(home), XDG_RUNTIME_DIR=str(runtime), PATH=str(tools), RUST_LOG="orca=info")
    if ort:
        env["ORT_DYLIB_PATH"] = str(ort.resolve(strict=True))

    def invoke(*args):
        return subprocess.run([binary / "orca-ctl", *args], env=env, cwd=home, capture_output=True,
                              text=True, timeout=20)

    def ctl(*args):
        run = invoke("--json", *args)
        assert run.returncode == 0 or args[0] == "doctor", (args[0], run.stderr)
        return json.loads(run.stdout)

    log = home / "daemon.log"
    with log.open("w") as stream, subprocess.Popen(
        [binary / "orcad", "--no-wake", "--no-notifications"], cwd=home, env=env,
        stdout=stream, stderr=subprocess.STDOUT
    ) as process:
        try:
            wait_for(lambda: process.poll() is not None or invoke("status").returncode == 0, "installed service")
            assert process.poll() is None
            yield ctl
        except BaseException:
            print(log.read_text()[-1400:])
            raise
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                raise
    assert not (home / "mic").exists()
    db = home / ".local/state/orca/ledger.db"
    assert db.stat().st_mode & 0o777 == 0o600
    with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
        assert conn.execute("PRAGMA quick_check").fetchone() == ("ok",)


def voice(home, engine, args):
    with running(home, args.espeak, args.ort) as ctl:
        state = ctl("status")
        assert state["tts_engine"].startswith(engine), state["tts_engine"]
        checks = {item["name"]: item for item in ctl("doctor", "--live")["checks"]}
        assert checks["Voice output"]["status"] == "pass", checks["Voice output"]
        if engine == "espeak-ng":
            assert "basic" in checks["Voice output"]["summary"].lower()
        if engine == "kokoro":
            assert "verified" in checks["Voice output"]["summary"]
            # Simulate a broken update to a private test home. Swap the
            # directory entry without changing any bytes mapped by the daemon.
            path = home / ".local/share/orca/models/voices-v1.0.bin"
            backup = path.with_suffix(".backup")
            path.rename(backup)
            try:
                path.write_bytes(b"synthetic-incomplete-voice")
                broken = {row["name"]: row for row in ctl("doctor", "--live")["checks"]}
                assert broken["Voice output"]["status"] == "warn"
                assert "--verify" in str(broken["Voice output"])
            finally:
                backup.replace(path)
            restored = {item["name"]: item for item in ctl("doctor", "--live")["checks"]}
            assert restored["Voice output"]["status"] == "pass"
        audio = home / "played"
        audio.unlink(missing_ok=True)
        t0 = time.monotonic()
        check = ctl("test-voice")
        ms = round((time.monotonic() - t0) * 1000)
        assert "It's " in str(check)
        rate, samples, peak = json.loads(audio.read_text().splitlines()[-1])
        assert rate == (22_050 if engine == "espeak-ng" else 24_000)
        assert samples > rate * .35 and peak > 256
        print(json.dumps(dict(voice=engine, check_ms=ms, audio_ms=round(samples * 1000 / rate),
                              no_microphone=not (home / "mic").exists(), api_key=False)), flush=True)


def defer_busy_upgrade(home, after, reason):
    # Use the real running daemon and its installed client. The only service
    # manager on this PATH is a recorder identifying the private test daemon.
    tools = home / "bin"
    stub(home, "systemctl", """
import sys
from pathlib import Path
with Path.home().joinpath("manager").open("a") as out:
    print(" ".join(sys.argv[1:]), file=out)
raise SystemExit(0 if "is-active" in sys.argv else 2)
""")
    root, target = after
    manager = home / "manager"
    manager.unlink(missing_ok=True)
    old = [digest(home / ".local/bin" / name) for name in BINS]
    proc = subprocess.run(["bash", "install.sh", "--skip-build"], cwd=root, text=True,
                          capture_output=True, timeout=20, env=dict(
                              HOME=str(home), XDG_RUNTIME_DIR=str(home / "run"),
                              PATH=f"{tools}:/usr/bin:/bin", CARGO_TARGET_DIR=str(target)))
    assert proc.returncode != 0 and "Upgrade deferred" in proc.stderr, proc.stderr
    assert reason in proc.stderr, proc.stderr
    assert manager.read_text().splitlines() == ["--user is-active --quiet orcad.service"]
    assert old == [digest(home / ".local/bin" / name) for name in BINS]


def upgrade(home, before, after, args):
    cfg = install(home, before)
    settings = cfg.read_bytes() + b"\n# Preserve the original user's choices\n"
    cfg.write_bytes(settings)

    def active(ctl):
        items = ctl("timers", "list")["timers"]
        assert len(items) == 1 and items[0]["duration_secs"] == 420
        return items[0]["id"], items[0]["expires_at_utc"]

    with running(home, args.espeak) as ctl:
        ctl("memory", "add", "I prefer the synthetic shade IrisMauveXY.")
        ctl("ask", "--no-tts", "Set a timer for seven minutes.")
        old = active(ctl)
        defer_busy_upgrade(home, after, "timers")
        assert active(ctl) == old
        ctl("timers", "cancel", "all")
    print("prior version PASS automatic upgrade refused before interrupting a volatile timer")
    for phase, build in (("upgrade", after), ("rollback", before), ("reinstall", after)):
        assert install(home, build).read_bytes() == settings
        with running(home, args.espeak) as ctl:
            assert "IrisMauveXY" in str(ctl("memory", "list"))
            assert not ctl("timers", "list")["timers"]
            assert ctl("ask", "--no-tts", "What time is it?")["matched_rule"] == "time_now"
            if phase == "upgrade":
                ctl("ask", "--no-tts", "Set a timer for seven minutes.")
                current = active(ctl)
        if phase == "upgrade":
            with running(home, args.espeak) as restarted:
                assert active(restarted) == current
                restarted("timers", "cancel", "all")
            print("upgrade PASS restored timer identity and deadline after restart")
        print(phase, "PASS settings, memory, local command, ledger integrity", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", required=True, type=Path)
    parser.add_argument("--espeak", required=True, type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--ort", type=Path)
    parser.add_argument("--previous-root", type=Path)
    parser.add_argument("--previous-bin", type=Path)
    args = parser.parse_args()
    if bool(args.previous_root) != bool(args.previous_bin) or bool(args.ort) != bool(args.models):
        parser.error("Pass paired source/build and model/runtime paths")
    if not __debug__:
        raise RuntimeError("Python assertions required")
    with tempfile.TemporaryDirectory(prefix="orca-install-") as temp:
        base = Path(temp)
        current = fixture(base, "current", ROOT, args.bin)
        fresh = base / "new"
        start = time.monotonic()
        cfg = tomllib.loads(install(fresh, current).read_text())
        assert not cfg["ledger"]["save_turn_text"] and not cfg["events"]["crash_triage_enabled"]
        assert not cfg["duplex"]["auto_followup_on_question"]
        voice(fresh, "espeak-ng", args)
        print("fresh prebuilt install through basic check (ms)", round((time.monotonic() - start) * 1000))
        install(fresh, current, browser=True)
        print("native hosts PASS installed only on request")
        if args.models:
            dest = fresh / ".local/share/orca/models"
            for name in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
                shutil.copyfile(args.models / name, dest / name)
            voice(fresh, "kokoro", args)
        if args.previous_root:
            before = fixture(base, "prior", args.previous_root, args.previous_bin)
            upgrade(base / "existing", before, current, args)


if __name__ == "__main__":
    main()
