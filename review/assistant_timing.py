"""Measure one series of pre-recorded two-channel release checks locally.

Left channel: isolated marker or input speech. Right channel: isolated playback.
There is no device access, model, upload or automatic release decision here.
See ASSISTANT_SCORECARD.md for calibration, clip boundaries and limitations.
"""

import argparse
import hashlib
import json
import math
import os
import re
import stat
import struct
import sys
import wave
from array import array
from pathlib import Path

from assistant_scorecard import evaluate, require, template, unique_object


WINDOW_MS = 5
TRIGGERS = {
    "ptt": ("switch",), "wake": ("speech",), "cloud": ("switch", "speech"),
    "escape": ("switch",), "spoken_stop": ("speech",),
}


def power(values):
    return sum(v * v for v in values) / len(values)


def signals(source, levels):
    """Return activity per five milliseconds and an in-process duplicate check."""
    require(len(levels) == 2, "Expected a separate threshold per channel")
    digest = hashlib.sha256()
    with wave.open(source, "rb") as audio:
        rate = audio.getframerate()
        count = audio.getnframes()
        require(audio.getnchannels() == 2 and audio.getsampwidth() == 2
                and audio.getcomptype() == "NONE", "Expected stereo 16-bit PCM")
        require(8000 <= rate <= 96000 and rate // 2 <= count <= 45 * rate,
                "Check recording length and sample rate")
        # Work in integer frame positions to avoid drift at 44.1 kHz.
        inputs, outputs = [], []
        offset = 0
        while offset < count:
            end = min(count, (len(inputs) + 1) * WINDOW_MS * rate // 1000)
            raw = audio.readframes(end - offset)
            require(len(raw) == (end - offset) * 4, "Truncated PCM")
            digest.update(raw)
            samples = array("h", raw)
            if sys.byteorder == "big":
                samples.byteswap()
            require(-32768 not in samples and 32767 not in samples, "Check clipping")
            inputs.append(power(samples[0::2]))
            outputs.append(power(samples[1::2]))
            offset = end

    active = []
    for track, db in zip((inputs, outputs), levels):
        require(math.isfinite(db) and -90 <= db <= -1, "Use a calibrated threshold in dBFS")
        threshold = (32768 ** 2) * 10 ** (db / 10)
        require(max(track[:20] + track[-50:]) < threshold / 4,
                "Need clean, quiet lead-in and tail on each channel")
        mask = [value >= threshold for value in track]
        require(any(mask), "Channel missing or below threshold")
        first = mask.index(True)
        last = len(mask) - 1 - mask[::-1].index(True)
        require(first < last and mask[first + 1] and mask[last - 1], "Ambiguous edge or click")
        active.append((first, last, mask))
    return (*active, digest.digest())


def measure(source, metric, trigger, levels):
    require(trigger in TRIGGERS[metric], "Check the trigger against the metric")
    (start, end, marker), (first, last, playback), digest = signals(source, levels)
    if trigger == "switch":
        require(end - start < 50 and all(marker[start:end + 1]), "Expected one short switch marker")
    if metric in ("escape", "spoken_stop"):
        require(all(playback[start - 4:start]), "No sustained playback at interruption")
        # A subsequent reply cannot be timed as part of the cancelled answer.
        require("0" * 50 not in "".join("1" if on else "0" for on in playback[start:last]),
                "Playback resumed after a pause. Inspect the stop and any follow-up")
        left, right = start, last
    else:
        left, right = (start if trigger == "switch" else end), first
        require(right > left, "Output overlaps the trigger. Check echo, chimes or channel order")
    # Use the earlier edge of the input window and the later edge of the
    # output window. This adds up to two bins relative to the detected edges.
    return (right + 1 - left) * WINDOW_MS, digest


def read_series(folder, expected, metric, trigger, levels):
    require(1 <= expected <= 9999, "Expected 1 to 9999 attempts")
    require(trigger in TRIGGERS[metric], "Check the trigger against the metric")
    rows = {}
    for file in folder.iterdir():
        name = re.fullmatch(r"([0-9]{4})-(?:(warm|cold|tool_wait)\.wav|(error|timeout))", file.name)
        require(name and file.is_file() and not file.is_symlink(), "Unexpected entry in series")
        serial = int(name[1])
        require(serial not in rows, "Two results for one attempt")
        rows[serial] = (file, name[2], name[3])
    require(set(rows) == set(range(1, expected + 1)), "Missing or extra attempts")
    results = dict(enabled=True, warm_ms=[], cold_ms=[], tool_wait_ms=[], errors=0, timeouts=0)
    seen = set()
    for i in range(1, expected + 1):
        file, group, incident = rows[i]
        with os.fdopen(os.open(file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as source:
            info = os.fstat(source.fileno())
            require(stat.S_ISREG(info.st_mode), "Expected a regular file")
            if incident:
                require(info.st_size == 0, "Use empty files to count errors and timeouts")
                results[incident + "s"] += 1
                continue
            try:
                require(info.st_size <= 20 * 1024 * 1024, "Expected one short attempt")
                delay, digest = measure(source, metric, trigger, levels)
                require(digest not in seen, "Duplicate recording")
                seen.add(digest)
                results[group + "_ms"].append(delay)
            except (ValueError, EOFError, wave.Error, struct.error) as exc:
                issue = str(exc) if isinstance(exc, ValueError) else "Malformed WAV"
                raise ValueError(f"Review attempt {i}. {issue}") from None
    return results


def add_series(sheet, key, results):
    """Produce a new sheet, preserving all other rows and every manual review."""
    evaluate(sheet)
    require(sheet["candidate"], "First identify the candidate on the worksheet")
    require(sheet["timings"][key] == template()["timings"][key],
            "Refusing to replace a measured or disabled series")
    updated = {**sheet, "timings": {**sheet["timings"], key: results}}
    evaluate(updated)
    return updated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--series", required=True, choices=list(template()["timings"]))
    parser.add_argument("--trigger", required=True, choices=["speech", "switch"])
    parser.add_argument("--expected", required=True, type=int)
    parser.add_argument("--input-db", required=True, type=float)
    parser.add_argument("--output-db", required=True, type=float)
    parser.add_argument("--sheet", type=Path, help="Print a copy of this worksheet with the new row")
    args = parser.parse_args()
    try:
        metric = args.series.rsplit("/", 1)[1]
        measured = read_series(args.directory, args.expected, metric, args.trigger,
                               (args.input_db, args.output_db))
        if args.sheet:
            data = json.loads(args.sheet.read_text(), object_pairs_hook=unique_object)
            output = add_series(data, args.series, measured)
        else:
            output = {args.series: measured}
    except (OSError, RecursionError, UnicodeError, json.JSONDecodeError):
        parser.error("Check the private input directory, files and worksheet")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
