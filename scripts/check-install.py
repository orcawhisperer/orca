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

    stub("systemctl", "exit 0")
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

    def install(*args):
        calls.write_text("")
        return subprocess.run(
            ["bash", "install.sh", "--skip-build", *args], cwd=repo, timeout=15,
            env={"HOME": str(home), "PATH": f"{tools}:/usr/bin:/bin",
                 "HYPRLAND_INSTANCE_SIGNATURE": "test"},
            check=True, capture_output=True, text=True)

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


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="orca-install-") as directory:
        check(Path(directory))
