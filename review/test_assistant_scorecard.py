"""Arithmetic and rejection tests only. No real participants or recorded trials."""
import json
import unittest

from assistant_scorecard import evaluate, template, unique_object, TARGETS


def boundary():
    trial = template()
    trial.update(candidate="a" * 64, release_blockers=0, random_sequences=1000)
    trial["reviews"] = dict.fromkeys(trial["reviews"], True)
    trial["endurance"].update(hours=8, mixed_turns=1000, crashes=0, hangs=0, lost_work=0, capture_leaks=0)
    for ix, (case, row) in enumerate(trial["spoken"].items()):
        row.update(device=1 + ix % 2, speaker=1 + ix % 3, correct=case[1:] != "1-A",
                   eligible_hybrid=True, stayed_local=ix >= 2)
    for key, row in trial["timings"].items():
        limit = TARGETS[key.split("/")[-1]]
        row.update(enabled=True, warm_ms=[1] * 94 + [limit] + [limit + 1] * 5,
                   cold_ms=[9000], tool_wait_ms=[9500], errors=0, timeouts=0)
    for key, p in trial["people"].items():
        p.update(first_answer_s=300 if key != "1" else False, download_s=23, days=7,
                 goals=[True] * 9 + [False], conversation=3 if int(key) < 3 else 4,
                 timing=4, clarity=4, correction=4)
    return trial


def holds(data):
    return {row["gate"] for row in evaluate(data) if not row["met"]}


class TestReleaseChecks(unittest.TestCase):
    def test_blank_and_boundary(self):
        self.assertTrue(all(not r["met"] for r in evaluate(template())))
        self.assertEqual(holds(boundary()), set())

    def test_weak_family_even_above_total_threshold(self):
        d = boundary()
        for case in ("T1-A", "V1-A", "F1-A", "S1-A"):
            d["spoken"][case]["correct"] = True
        for case in ("C1-B", "C2-C"):
            d["spoken"][case]["correct"] = False
        self.assertEqual(holds(d), {"Reserved speech"})

    def test_incomplete_is_not_a_smaller_denominator(self):
        d = boundary()
        d["spoken"]["V2-B"]["correct"] = None
        self.assertEqual(holds(d), {"Reserved speech", "Hybrid routing"})
        d = boundary()
        d["spoken"]["F5-B"]["eligible_hybrid"] = False
        self.assertEqual(holds(d), {"Hybrid routing"})

    def test_nearest_rank_never_pools_paths_or_cold_turns(self):
        for action in ("outlier", "truncated", "unreported", "disabled"):
            d = boundary()
            key = "1/speakers/ptt"
            t = d["timings"][key]
            if action == "outlier":
                t["warm_ms"][1] = 1201
            elif action == "truncated":
                t["warm_ms"].pop()
            elif action == "unreported":
                t["errors"] = None
            else:
                t["enabled"] = False
            self.assertEqual(holds(d), {key})

    def test_skipped_paths_must_be_explicit(self):
        d = boundary()
        t = d["timings"]["1/speakers/spoken_stop"]
        t["enabled"] = False
        with self.assertRaises(ValueError):
            evaluate(d)
        t.update(warm_ms=[], cold_ms=[], tool_wait_ms=[])
        d["reviews"]["overlap_echo_and_disabled_paths"] = None
        self.assertIn("1/speakers/spoken_stop", holds(d))

    def test_first_use_daily_use_and_trust(self):
        d = boundary()
        d["people"]["2"]["first_answer_s"] = 301
        self.assertEqual(holds(d), {"First use"})
        for changes in [dict(days=6), dict(goals=[False] * 10), dict(conversation=3)]:
            d = boundary()
            d["people"]["3"].update(changes)
            self.assertEqual(holds(d), {"Daily use"})
        d.update(release_blockers=1, random_sequences=999)
        d["endurance"]["capture_leaks"] = 1
        self.assertEqual(holds(d), {"Trust", "Randomized interruption", "Endurance", "Daily use"})

    def test_reject_unexpected_content_and_bad_measurements(self):
        with self.assertRaises(ValueError):
            json.loads('{"C1-A": 0, "C1-A": 1}', object_pairs_hook=unique_object)
        d = boundary()
        d["spoken"]["C1-A"]["transcript"] = "unexpected"
        with self.assertRaises(ValueError):
            evaluate(d)
        for value in (True, None, -1, float("nan"), float("inf"), "10"):
            d = boundary()
            d["timings"]["2/headset/escape"]["warm_ms"][0] = value
            with self.assertRaises(ValueError):
                evaluate(d)


if __name__ == "__main__":
    unittest.main()
