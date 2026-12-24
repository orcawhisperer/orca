"""Artificial signals only. No devices, personal audio or provider calls."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
import wave
from array import array
from pathlib import Path

from assistant_scorecard import template
from assistant_timing import add_series, measure, read_series

LEVELS = (-35, -40)


def clip(left=((250, 280),), right=((535, 670),), *, rate=8000, peak=6000, noise=0):
    frames = array("h")
    for ms in range(1000):
        start = ms * rate // 1000
        count = (ms + 1) * rate // 1000 - start
        pair = [peak if any(a <= ms < b for a, b in ranges) else noise for ranges in (left, right)]
        frames.extend(pair * count)
    if sys.byteorder == "big":
        frames.byteswap()
    dst = io.BytesIO()
    with wave.open(dst, "wb") as out:
        out.setparams((2, 2, rate, 0, "NONE", "PCM"))
        out.writeframes(frames.tobytes())
    return dst.getvalue()


class TimingTest(unittest.TestCase):
    def test_key_release_and_speech_end_are_distinct(self):
        for rate in (8000, 22050, 44100, 48000, 96000):
            for metric, trigger, want in (("ptt", "switch", 290), ("cloud", "switch", 290),
                                          ("wake", "speech", 265), ("cloud", "speech", 265)):
                row = io.BytesIO(clip(rate=rate, noise=12))
                self.assertEqual(measure(row, metric, trigger, LEVELS)[0], want)
        row = io.BytesIO(clip(left=((110, 155), (195, 315))))
        self.assertEqual(measure(row, "wake", "speech", LEVELS)[0], 230)

    def test_interruption_uses_final_output_edge(self):
        for metric, trigger in (("escape", "switch"), ("spoken_stop", "speech")):
            row = io.BytesIO(clip(right=((125, 275), (310, 340))))
            self.assertEqual(measure(row, metric, trigger, LEVELS)[0], 90)

    def test_refuse_unusable_traces(self):
        for kw in (dict(left=()), dict(right=()), dict(peak=32767), dict(peak=10), dict(noise=400),
                   dict(left=((280, 310), (400, 470))), dict(left=((280, 285),)),
                   dict(right=((100, 340),)), dict(right=((680, 770),))):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                measure(io.BytesIO(clip(**kw)), "ptt", "switch", LEVELS)
        for targets in (((130, 200),), ((155, 290), (560, 635))):
            with self.assertRaises(ValueError):
                measure(io.BytesIO(clip(right=targets)), "escape", "switch", LEVELS)
        for bad in ((float("nan"), -40), (-30, float("inf")), (-30, 0)):
            with self.assertRaises(ValueError):
                measure(io.BytesIO(clip()), "wake", "speech", bad)
        with self.assertRaises(ValueError):
            measure(io.BytesIO(clip()), "spoken_stop", "switch", LEVELS)

    def test_counts_missing_attempts_and_duplicates(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            first = root / "0001-warm.wav"
            first.write_bytes(clip())
            with self.assertRaises(ValueError):
                read_series(root, 2, "ptt", "switch", LEVELS)
            second = root / "0002-cold.wav"
            second.write_bytes(clip())
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_series(root, 2, "ptt", "switch", LEVELS)
            second.write_bytes(clip()[:-80])
            with self.assertRaisesRegex(ValueError, "Review attempt 2"):
                read_series(root, 2, "ptt", "switch", LEVELS)
            second.write_bytes(clip(peak=7400))
            (root / "0003-tool_wait.wav").write_bytes(clip(peak=8100))
            (root / "0004-error").touch()
            (root / "0005-timeout").touch()
            series = read_series(root, 5, "ptt", "switch", LEVELS)
            self.assertEqual(series, dict(enabled=True, warm_ms=[290], cold_ms=[290],
                                          tool_wait_ms=[290], errors=1, timeouts=1))
            (root / "0005-error").touch()
            with self.assertRaises(ValueError):
                read_series(root, 5, "ptt", "switch", LEVELS)
            (root / "0005-error").unlink()
            second.unlink()
            second.symlink_to(first)
            with self.assertRaises(ValueError):
                read_series(root, 5, "ptt", "switch", LEVELS)

    def test_copy_keeps_unknowns_and_refuses_overwrite(self):
        key = "1/headset/ptt"
        row = dict(enabled=True, warm_ms=[290], cold_ms=[], tool_wait_ms=[], errors=0, timeouts=0)
        old = template()
        with self.assertRaises(ValueError):
            add_series(old, key, row)
        old["candidate"] = "1" * 64
        updated = add_series(old, key, row)
        self.assertEqual(old["timings"][key], template()["timings"][key])
        self.assertEqual(updated["reviews"], template()["reviews"])
        self.assertEqual(updated["timings"][key], row)
        with self.assertRaises(ValueError):
            add_series(updated, key, row)

    def test_cli_never_includes_path_or_raw_samples(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            (folder / "0001-warm.wav").write_bytes(clip())
            cmd = [sys.executable, "-B", str(Path(__file__).with_name("assistant_timing.py")), name,
                   "--series", "2/speakers/ptt", "--trigger", "switch", "--expected", "1",
                   "--input-db", "-35", "--output-db", "-40"]
            run = subprocess.run(cmd, capture_output=True, check=True, text=True)
            self.assertEqual(json.loads(run.stdout)["2/speakers/ptt"]["warm_ms"], [290])
            self.assertNotIn(name, run.stdout + run.stderr)
            (folder / "0001-warm.wav").write_bytes(b"invalid")
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertEqual(run.stdout, "")
            self.assertNotIn(name, run.stderr)


if __name__ == "__main__":
    unittest.main()
