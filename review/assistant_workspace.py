"""Reproduce Orca's two experimental editor tasks in temporary, isolated apps.

Offline by default. --gemini sends only the invented tasks, private application
screens and fixture frames to Gemini. Does not launch or interact with orcad.
"""

import argparse
import base64
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "desktop"))
from agent import Agent, Grant, Interrupted, summary
from planner import Gemini
from sandbox import Session

MOVIE = HERE / "assistant-ui/motion.mp4"
SOURCE_HASH = "2d08b8940604d1cbda2d779300e708d84856e0a3b385fb301d2f8c48f7da25cf"
ORIGINAL = """Studio handoff

Follow up with Imani on the demo by Thursday.
Check the 18 sample clips with Alma.
Update the edit list.
"""
GOALS = {
    "video": [
        "Keep just the motion study. Get rid of the countdown and closing card. Let me review the result.",
        'Actually, take another second off the end. Add the title "In Orbit" at the bottom for the first two seconds. Keep the sound. Show me the new cut.',
    ],
    "text": [
        "Turn the three tasks below the heading into a numbered list without changing any other words. Keep the heading and the blank line.",
        "Actually, move the last item to the top and renumber them.",
    ],
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def formatted(order):
    lines = ORIGINAL.splitlines()
    items = [f"{i}. {lines[j]}" for i, j in enumerate(order, 1)]
    return "\n".join(lines[:2] + items) + "\n"


EXPECTED = [formatted([2, 3, 4]), formatted([4, 2, 3])]


class Script:
    """Deterministic proposals. The display, actions and exports are real."""

    def __init__(self, app):
        self.steps = iter(
            [
                ("replace_ranges", {"ranges": [{"start": 48, "end": 192}]}),
                ("render_preview", {}),
                ("replace_ranges", {"ranges": [[48, 168]]}),
                ("set_title", dict(text="In Orbit", position="bottom", start=0, end=48)),
                ("render_preview", {}),
            ]
            if app == "video"
            else [
                op
                for doc in EXPECTED
                for op in (("hotkey", {"keys": ["ctrl", "a"]}), ("type", {"text": doc}))
            ]
        )

    def next(self, request, check):
        check()
        require(request["store"] is False, "Remote state retention setting changed")
        return next(self.steps)


def verify_movie(original, output, index):
    import numpy as np

    def decode(path, *args):
        return subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-threads",
                "2",
                "-i",
                str(path),
                "-filter_threads",
                "1",
                *args,
                "pipe:1",
            ]
        )

    def frames(path):
        return np.frombuffer(
            decode(path, "-an", "-f", "rawvideo", "-pix_fmt", "gray"), dtype=np.uint8
        ).reshape(-1, 360, 640)

    src = frames(original)
    out = frames(output)
    sound = np.frombuffer(
        decode(output, "-vn", "-ac", "1", "-ar", "48000", "-f", "f32le"), dtype=np.float32
    )
    count = [144, 120][index]
    require(len(out) == count and abs(len(sound) - count * 2000) < 1200, "Duration mismatch")
    require(0.015 < np.max(np.abs(sound)) < 0.2, "Sound missing or damaged")
    # Exclude the title band from the alignment check. Check it separately.
    error = np.array(
        [
            np.abs(out[:, :255].astype(np.int16) - src[48 + n : 48 + n + count, :255]).mean(
                axis=(1, 2)
            )
            for n in (-1, 0, 1)
        ]
    )
    require(np.all(error.argmin(0) == 1) and error[1].max() < 5, "A frame is out of position")
    delta = np.abs(
        src[48 : 48 + count, 264:317, 230:410].astype(np.int16) - out[:, 264:317, 230:410]
    ).mean(axis=(1, 2))
    require(
        np.array_equal(np.where(delta > 4)[0], np.arange(48 if index else 0)),
        "Title timing mismatch",
    )


def run(app, out, cloud):
    original = out / "brief.txt"
    if app == "video":
        original = MOVIE
    else:
        original.write_text(ORIGINAL)
    require(hashlib.sha256(MOVIE.read_bytes()).hexdigest() == SOURCE_HASH, "Test video changed")
    source = original.read_bytes()
    model = Gemini(os.environ.get("GEMINI_API_KEY")) if cloud else Script(app)

    def emit(kind, value):
        if kind == "step":
            print(app, value["action"], value["result"], flush=True)

    with Session(app, original) as session:
        agent = Agent(session, model, emit)
        grant = Grant()
        first = agent.observe(grant, start=True)
        grant.wait(1)
        first = agent.observe(grant)
        require(bool(first.get("main")), "Missing main window")

        # A late action after cancellation must never be dispatched.
        class Late:
            def next(self, request, check):
                grant.revoke()
                return (
                    ("type", {"text": "late"}) if app == "text" else ("mute_audio", {"muted": True})
                )

        if app == "text":
            try:
                Agent(session, Late()).run("Check interruption", grant)
            except Interrupted:
                pass
            else:
                raise RuntimeError("Late action accepted")
            require(
                session.request("observe")["frame"] == first["frame"],
                "Late input changed the editor",
            )
            for key, frame, expected in [("o", first["frame"], "blocked"), ("a", "stale", "stale")]:
                result = session.request(
                    "perform", name="hotkey", args={"keys": ["ctrl", key]}, expected=frame
                )
                require(result["status"] == expected, "Input boundary failed")
        for i, goal in enumerate(GOALS[app]):
            screen = agent.run(goal, Grant())
            result = session.request("export")
            if app == "text":
                require(result.get("text") == EXPECTED[i], "Document differs from expected edit")
                (out / f"list-{i}.txt").write_text(result["text"])
            else:
                want = {
                    "ranges": [[48, 192 - i * 24]],
                    "mute": False,
                    "title": dict(text="In Orbit", position="bottom", start=0, end=48)
                    if i
                    else None,
                }
                require(
                    screen["video"]["cut"] == want and screen["video"]["preview"],
                    "Unexpected timeline",
                )
                movie = out / f"edit-{i}.mp4"
                movie.write_bytes(base64.b64decode(result["movie"], validate=True))
                verify_movie(original, movie, i)
            require(original.read_bytes() == source, "Source changed")
            print("PASS", summary(screen), flush=True)
        if cloud:
            print(app, model.calls, "Gemini calls")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gemini", action="store_true", help="Use paid Gemini on synthetic content only"
    )
    parser.add_argument("--app", choices=["text", "video", "both"], default="both")
    parser.add_argument("--output", type=Path, help="New directory to keep verified outputs")
    args = parser.parse_args()
    os.umask(0o077)
    with tempfile.TemporaryDirectory() as temp:
        out = args.output or Path(temp)
        if args.output:
            out.mkdir(mode=0o700)
        for app in ["text", "video"] if args.app == "both" else [args.app]:
            run(app, out, args.gemini)


if __name__ == "__main__":
    main()
