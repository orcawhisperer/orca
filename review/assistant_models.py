"""Check the published local model bundle and rejection of changed files.

Supply --models DIR for an offline run with a trusted prepared directory,
or explicitly use --download for a fresh installation in a temporary home.
The source is never modified. No daemon, provider key or audio device is used.
"""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from replay import BIN

BUNDLE = {
    "asr": ("asr/encoder_model_quantized.onnx", "asr/decoder_model_merged_quantized.onnx",
            "asr/tokenizer.json"),
    "wake": ("silero_vad.onnx", "melspectrogram.onnx", "embedding_model.onnx", "hey_jarvis_v0.1.onnx"),
    "kokoro": ("kokoro-v1.0.onnx", "voices-v1.0.bin"),
    "piper": ("en_US-lessac-medium.onnx", "en_US-lessac-medium.onnx.json"),
    "embed": ("bge-small-en-v1.5-int8.onnx", "bge-small-en-v1.5-vocab.txt"),
}


def exercise(home, prepared):
    root = home / ".local/share/orca/models"
    env = dict(HOME=str(home), PATH="/usr/bin:/bin", LANG="C.UTF-8")
    options = ["--" + group for group in BUNDLE]

    def ctl(*args, success=True, online=False):
        run_env = dict(env)
        if not online:
            run_env["HTTPS_PROXY"] = "http://127.0.0.1:1"
        result = subprocess.run([BIN / "orca-ctl", *args], cwd=home, env=run_env,
                                capture_output=True, text=True, timeout=1200 if online else 40)
        if (result.returncode == 0) != success:
            raise AssertionError((args, result.returncode, result.stderr[:200], result.stdout[:200]))
        return result.stdout

    def verify(*groups, success=True):
        data = json.loads(ctl("--json", "download-models", "--verify", *groups, success=success))
        assert data["verified"] is success
        return {x["file"]: x["state"] for x in data["files"]}

    assert not verify(success=False)
    assert set(verify("--asr", success=False).values()) == {"missing"}
    assert not root.exists()
    if prepared:
        for names in BUNDLE.values():
            for name in names:
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(prepared / name, root / name)
    else:
        ctl("download-models", *options, online=True)
    files = verify(*options)
    assert len(files) == 13 and set(files.values()) == {"verified"}
    assert files == verify()
    before = {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}
    ctl("download-models", *options)
    assert {p: p.stat().st_mtime_ns for p in before} == before
    guard = home / "untouched"
    guard.write_text("synthetic")
    for group, names in BUNDLE.items():
        target = root / names[0]
        copy = target.with_suffix(".backup")
        targets = ["--" + group]
        if not prepared:
            assert target.stat().st_mode & 0o777 == 0o600
        # Same length and regular. Existence and length checks alone cannot detect this.
        with target.open("r+b") as stream:
            first = stream.read(1)
            stream.seek(0)
            stream.write(bytes([first[0] ^ 1]))
        assert verify(*targets, success=False)[target.name] == "unverified"
        ctl("download-models", *targets, success=False)
        with target.open("r+b") as stream:
            assert stream.read(1) != first
            stream.seek(0)
            stream.write(first)
        target.rename(copy)
        target.symlink_to(guard)
        assert verify(*targets, success=False)[target.name] == "unverified"
        ctl("download-models", *targets, success=False)
        assert target.is_symlink() and guard.read_text() == "synthetic"
        target.unlink()
        target.write_bytes(b"short")
        ctl("download-models", *targets, success=False)
        assert target.read_bytes() == b"short"
        copy.replace(target)
    assert not list(root.rglob("*.part"))
    assert files == verify(*options)
    return dict(source="offline" if prepared else "download", files=len(files),
                cached=True, changed=5, symlinks=5, truncated=5, final_verification=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--models", type=Path)
    choice.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled")
    with tempfile.TemporaryDirectory(dir="/tmp") as d:
        print(json.dumps(exercise(Path(d), args.models), indent=2))


if __name__ == "__main__":
    main()
