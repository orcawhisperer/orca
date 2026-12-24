"""Check the numerical and manual gates in A_PLUS_PLAN.md, offline.

Print a blank, anonymous worksheet with --template. Fill in independently
reviewed results from the same candidate. This checks the reported numbers,
not the authenticity of the observations. Missing data cannot pass.
"""
import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median

FAMILIES = "CTVFS"
CONDITIONS = "ABCD"
DEVICES = (1, 2)
PATHS = ("headset", "speakers")
TARGETS = {"ptt": 1200, "wake": 2000, "cloud": 3000, "escape": 200, "spoken_stop": 600}
REVIEWS = (
    "same_candidate_and_models", "physical_reference_devices", "private_profile_with_consent",
    "all_replay_and_failure_cases", "privacy_and_local_mode", "microphone_shutdown",
    "overlap_echo_and_disabled_paths", "setup_upgrade_rollback", "browser_and_job_outcomes",
    "provider_failures", "reconnect_device_switch_sleep_resume", "idle_growth_reviewed",
    "independent_spoken_scoring", "all_errors_scored", "seven_day_uncoached_pilot",
    "low_ratings_reviewed",
)


def template():
    return {
        "candidate": None,
        "reviews": dict.fromkeys(REVIEWS),
        "release_blockers": None,
        "random_sequences": None,
        "endurance": dict.fromkeys(("hours", "mixed_turns", "crashes", "hangs", "lost_work", "capture_leaks")),
        "spoken": {
            f"{family}{i}-{condition}": dict.fromkeys(
                ("device", "speaker", "correct", "eligible_hybrid", "stayed_local")
            ) for family in FAMILIES for i in range(1, 6) for condition in CONDITIONS
        },
        "timings": {
            f"{device}/{path}/{metric}": {
                "enabled": None if metric == "spoken_stop" else True,
                "warm_ms": [], "cold_ms": [], "tool_wait_ms": [], "errors": None, "timeouts": None,
            } for device in DEVICES for path in PATHS for metric in TARGETS
        },
        "people": {
            str(i): {
                "first_answer_s": None, "download_s": None, "goals": [None] * 10,
                "days": None, "conversation": None, "timing": None, "clarity": None, "correction": None,
            } for i in range(1, 11)
        },
    }


def require(condition, message):
    if not condition:
        raise ValueError(message)


def shape(actual, expected):
    if isinstance(expected, dict):
        require(type(actual) is dict and actual.keys() == expected.keys(), "Use exactly the fields in --template")
        for key in expected:
            shape(actual[key], expected[key])
    if isinstance(expected, list):
        require(type(actual) is list and (not expected or len(actual) == len(expected)), "Invalid worksheet array")


def number(value, *, integer=False, lo=0, hi=10**12):
    if value is not None:
        allowed = (int,) if integer else (int, float)
        require(type(value) in allowed and lo <= value <= hi and math.isfinite(value), "Invalid measurement")
    return value


def flag(value):
    require(value is None or type(value) is bool, "Expected true, false or null")
    return value


def evaluate(data):
    shape(data, template())
    rows = []

    def check(name, passed, detail):
        rows.append({"gate": name, "met": bool(passed), "detail": detail})

    candidate = data["candidate"]
    require(candidate is None or (type(candidate) is str and re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", candidate)),
            "Identify the source with a Git revision or a SHA-256 digest")
    check("Candidate", candidate, candidate or "missing")
    missing = [key for key, answer in data["reviews"].items() if not flag(answer)]
    check("Manual checks", not missing, ", ".join(missing) or "reported complete")
    blockers = number(data["release_blockers"], integer=True)
    check("Trust", blockers == 0, f"{blockers} release blockers" if blockers is not None else "missing")
    events = number(data["random_sequences"], integer=True)
    check("Randomized interruption", (events or 0) >= 1000, f"{events or 0} of 1000 sequences")
    e = data["endurance"]
    hours = number(e["hours"])
    turns = number(e["mixed_turns"], integer=True)
    faults = [k for k in ("crashes", "hangs", "lost_work", "capture_leaks") if number(e[k], integer=True) != 0]
    check("Endurance", (hours or 0) >= 8 and (turns or 0) >= 1000 and not faults,
          f"{hours or 0} h, {turns or 0} turns. Faults or unknowns {', '.join(faults) or 'none'}")

    correct, misses = Counter(), Counter()
    devices, speakers = set(), set()
    scored = eligible = local = 0
    for case, s in data["spoken"].items():
        device = number(s["device"], integer=True, lo=1, hi=len(DEVICES))
        speaker = number(s["speaker"], integer=True, lo=1, hi=100)
        outcome, hybrid, on_device = (flag(s[k]) for k in ("correct", "eligible_hybrid", "stayed_local"))
        if None in (device, speaker, outcome, hybrid) or (hybrid and on_device is None):
            continue
        devices.add(device)
        speakers.add(speaker)
        scored += 1
        correct[case[0]] += int(outcome)
        misses[case[-1]] += int(not outcome)
        eligible += int(hybrid)
        local += int(hybrid and on_device)
    complete = scored == 100 and len(devices) == len(DEVICES) and len(speakers) > 1
    details = (f"{scored}/100 scored across {len(devices)} devices and {len(speakers)} speakers")
    if complete:
        details += f", {sum(correct.values())}/100 correct. Families " + ", ".join(
            f"{k} {correct[k]}/20" for k in FAMILIES
        )
        details += ". Misses " + ", ".join(f"{k} {misses[k]}" for k in CONDITIONS)
    check("Reserved speech", complete and sum(correct.values()) >= 95 and min(correct.values()) >= 18, details)
    check("Hybrid routing", complete and eligible and local * 100 >= 98 * eligible,
          f"{local}/{eligible} eligible requests stayed local" if complete else "incomplete speech set")

    for key, t in data["timings"].items():
        metric = key.split("/")[-1]
        limit = TARGETS[metric]
        enabled = flag(t["enabled"])
        for group in ("warm_ms", "cold_ms", "tool_wait_ms"):
            for sample in t[group]:
                require(number(sample) is not None, "A timing array has an empty measurement")
        errors, timeouts = (number(t[k], integer=True) for k in ("errors", "timeouts"))
        if enabled is False and metric == "spoken_stop":
            require(not any(t[k] for k in ("warm_ms", "cold_ms", "tool_wait_ms", "errors", "timeouts")),
                    "A disabled interruption path cannot also have measurements")
            check(key, data["reviews"]["overlap_echo_and_disabled_paths"], "disabled, excluded from latency")
            continue
        values = sorted(t["warm_ms"])
        count = len(values)
        p95 = values[math.ceil(.95 * count) - 1] if values else None
        detail = f"{count} warm"
        if values:
            detail += f", p50 {median(values):g} ms, p95 {p95:g} ms (target {limit} ms)"
        if t["cold_ms"]:
            detail += f", cold {len(t['cold_ms'])} at median {median(t['cold_ms']):g} ms"
        if t["tool_wait_ms"]:
            detail += f", tools {len(t['tool_wait_ms'])} at median {median(t['tool_wait_ms']):g} ms"
        detail += f", errors {errors if errors is not None else '?'}, timeouts {timeouts if timeouts is not None else '?'}"
        check(key, enabled and count >= 100 and p95 <= limit and None not in (errors, timeouts), detail)

    success = goals = ratings = reviewed = 0
    downloads = []
    for person in data["people"].values():
        answer = person["first_answer_s"]
        if answer is not False:
            number(answer)
        download = number(person["download_s"])
        results = [flag(goal) for goal in person["goals"]]
        days = number(person["days"], integer=True)
        scores = [number(person[k], integer=True, lo=1, hi=5)
                  for k in ("conversation", "timing", "clarity", "correction")]
        if answer is not None and download is not None:
            downloads.append(download)
            success += int(answer is not False and answer <= 300)
        if None in (days, *results, *scores) or days < 7:
            continue
        reviewed += 1
        goals += sum(results)
        ratings += int(scores[0] >= 4)
    detail = f"{success}/10 within five minutes, {len(downloads)}/10 recorded"
    if downloads:
        detail += f", model download median {median(downloads):g} s"
    check("First use", len(downloads) == 10 and success >= 9, detail)
    check("Daily use", reviewed == 10 and goals >= 90 and ratings >= 8,
          f"{reviewed}/10 complete, {goals}/100 goals, {ratings}/10 rated conversation 4 or 5")
    return rows


def unique_object(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate field or case ID")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--template", action="store_true")
    group.add_argument("worksheet", nargs="?", type=Path)
    args = parser.parse_args()
    if args.template:
        print(json.dumps(template(), indent=2))
        return 0
    try:
        rows = evaluate(json.loads(args.worksheet.read_text(), object_pairs_hook=unique_object))
    except (ValueError, OSError, RecursionError) as exc:
        parser.error(str(exc))
    for row in rows:
        print("MET " if row["met"] else "HOLD", row["gate"], "·", row["detail"])
    if all(row["met"] for row in rows):
        print("Reported thresholds met. Verify raw evidence and approvals before release.")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
