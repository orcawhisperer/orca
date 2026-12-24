"""Exercise the real installer in a private home with a fake desktop and binaries."""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def check(work):
    home, repo, tools = work / "home", work / "repo", work / "tools"
    home.mkdir()
    tools.mkdir()
    for name in ("install.sh", "config.example.toml", "systemd/orcad.service",
                 "scripts/package-presence.sh"):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, repo / name)
    plugin = Path("shell-plugin/orca.presence")
    shutil.copytree(ROOT / plugin, repo / plugin)
    release = repo / "target/release"
    release.mkdir(parents=True)
    for name in ("orcad", "orca-ctl", "orca-browser-host"):
        (release / name).write_text("#!/bin/sh\nexit 0\n")

    def stub(name, script):
        path = tools / name
        path.write_text('#!/bin/sh\nset -eu\necho "$*" >> "$HOME/calls"\n' + script)
        path.chmod(0o755)

    stub("systemctl", 'case "$*" in *is-active*) exit 3 ;; esac\nexit 0')
    stub("omarchy-shell", """
case "$*" in
    'orca.voice status') cat "$HOME/running" ;;
    'shell reloadPlugins')
        test ! -e "$HOME/offline" || exit 1
        jq '{loaded: true, bundle: (.entryPoints.service | split("/")[0])}' \\
            "$HOME/.config/omarchy/plugins/orca.presence/manifest.json" > "$HOME/running" ;;
    *) exit 1 ;;
esac
""")
    calls = home / "calls"

    def install(*args, extra=None, succeeds=True):
        calls.write_text("")
        process = subprocess.run(
            ["bash", "install.sh", "--skip-build", *args], cwd=repo, timeout=15,
            env={"HOME": str(home), "PATH": f"{tools}:/usr/bin:/bin",
                 "HYPRLAND_INSTANCE_SIGNATURE": "test", **(extra or {})},
            capture_output=True, text=True)
        assert (process.returncode == 0) == succeeds, process.stderr
        return process

    install("--no-enable")
    assert calls.read_text() == ""
    config = home / ".config/orca/config.toml"
    assert config.read_bytes() == (repo / "config.example.toml").read_bytes()
    config.write_text("# existing settings\n")
    (home / "running").write_text('{"loaded":true,"bundle":"old"}')
    result = install()
    assert config.read_text() == "# existing settings\n"
    assert calls.read_text().count("shell reloadPlugins") == 1
    assert json.loads((home / "running").read_text())["bundle"] in result.stdout
    install()
    assert "shell reloadPlugins" not in calls.read_text()

    with (repo / plugin / "Service.qml").open("a") as file:
        file.write("\n// updated version\n")
    (home / "offline").touch()
    assert "Could not verify the new UI" in install().stderr
    assert calls.read_text().count("shell reloadPlugins") == 1
    print("PASS clean install, settings retention, stale UI refresh, current and offline desktop")

    def files():
        return {p.relative_to(home): p.read_bytes() for p in home.rglob("*")
                if p.is_file() and p != calls}

    # A custom target root must never pick up an older checkout binary.
    custom = work / "custom target"
    shutil.copytree(release, custom / "release")
    daemon = custom / "release/orcad"
    daemon.write_text("#!/bin/sh\n# custom release\nexit 0\n")
    env = {"CARGO_TARGET_DIR": str(custom)}
    install("--no-enable", extra=env)
    assert (home / ".local/bin/orcad").read_bytes() == daemon.read_bytes()
    assert calls.read_text() == ""
    original = files()
    (custom / "release/orca-ctl").unlink()
    assert "missing binary" in install("--no-enable", extra=env, succeeds=False).stderr
    assert original == files()

    # Neither invalid destinations nor a failure *after* the plugin swap
    # should leave a mixture of the two versions.
    service = home / ".config/systemd/user/orcad.service"
    previous = service.read_bytes()
    service.unlink()
    service.symlink_to(home / "running")
    assert "refusing symlink" in install("--no-enable", succeeds=False).stderr
    service.unlink()
    service.write_bytes(previous)
    assert original == files()
    with (repo / plugin / "Service.qml").open("a") as file:
        file.write("\n// simulated failing update\n")
    stub("mv", """
for part in "$@"; do
    case "$part" in
        */.orcad.*/orcad.service) echo 'simulated unit rename failure' >&2; exit 74 ;;
    esac
done
exec /usr/bin/mv "$@"
""")
    failed = install(succeeds=False)
    assert "simulated unit rename failure" in failed.stderr and "rollback incomplete" not in failed.stderr, failed.stderr
    assert "restart" not in calls.read_text()
    assert original == files()
    assert not list(home.rglob(".orca-bin.*")) and not list(home.rglob(".orca.presence.*"))
    print("PASS custom build directory, missing binary, unsafe unit, rollback after plugin swap")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="orca-install-") as directory:
        check(Path(directory))
