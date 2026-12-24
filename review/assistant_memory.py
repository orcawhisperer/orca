"""Compare personal memory search and actual prompt inclusion on generated facts.

Run against the release binaries with a directory containing Orca's optional
BGE model and its vocabulary, plus an ONNX Runtime dynamic library. All writes
go to disposable homes. The model receiving the prompts is a loopback fixture.
"""

import argparse
import json
import os
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path

from assistant_checks import daemon, models

# Synthetic fact, literal lookup, natural question with different wording.
CASES = [
    ("I take my coffee without sugar.", "coffee", "How sweet should my espresso be?"),
    ("My bicycle is parked in the courtyard.", "bicycle", "Where did I leave my bike?"),
    ("My preferred editor is Neovim.", "editor", "Which app do I use to write code?"),
    ("I commute by train on Fridays.", "commute", "How do I get to work at the end of the week?"),
    ("My favorite soup is lentil.", "soup", "Which broth do I like best?"),
    ("The spare key is inside the blue vase.", "vase", "Where is the backup for unlocking the door?"),
    ("I prefer temperatures in Celsius.", "Celsius", "How should you display degrees in a forecast?"),
    ("Our release manager is Darcy.", "Darcy", "Who coordinates shipping our software?"),
    ("I use a split keyboard at the office.", "keyboard", "Which typing device do I have at work?"),
    ("My dog is named Biscuit.", "Biscuit", "What do I call my puppy?"),
    ("I archive invoices in the Juniper folder.", "invoices", "Where do I keep old bills?"),
    ("My preferred airport is Haneda.", "airport", "Where do I usually fly into Tokyo?"),
    ("I like my tea with milk.", "tea", "What do I add to my Earl Grey?"),
    ("The garden tools are in the shed.", "shed", "Where can I find my rake?"),
    ("I read science fiction before bed.", "fiction", "Which genre of books do I enjoy at night?"),
    ("I buy groceries on Saturdays.", "groceries", "When do I shop for food?"),
    ("My main browser is Firefox.", "Firefox", "Which program do I surf the web with?"),
    ("My brother lives in Lisbon.", "Lisbon", "Where does my male sibling live?"),
    ("I prefer the aisle seat on flights.", "aisle", "Where should I sit on a plane?"),
    ("My favorite flower is jasmine.", "jasmine", "Which blossom do I like best?"),
    ("I run five kilometers on Mondays.", "kilometers", "How far do I jog at the start of the week?"),
    ("My cat sleeps on the red chair.", "cat", "Where does my kitten take a nap?"),
    ("I back up photos to an external drive.", "photos", "Where do I store copies of pictures?"),
    ("My favorite instrument is the cello.", "cello", "What do I most enjoy playing in the orchestra?"),
]

UNRELATED = [
    "Why does the sky look blue?",
    "Explain the phases of the moon.",
    "What is the capital of Canada?",
    "Why do leaves change color?",
    "How is ocean depth measured?",
    "How do birds navigate?",
]


def vector_count(home):
    uri = f"file:{home}/.local/state/orca/ledger.db?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        return db.execute("SELECT count(*) FROM memory_embeddings WHERE kind='memory'").fetchone()[0]


def evaluate(home, cfg, server, embed, expected_vectors, burst=False):
    # Compare both startup indexing and coalescing updates on a running daemon.
    if not burst:
        with daemon(home, cfg + "[embeddings]\nenabled = false\n", private=False) as ctl:
            for fact, _, _ in CASES:
                ctl("memory", "add", fact)
    with daemon(home, cfg + embed, private=False) as ctl:
        if burst:
            for fact, _, _ in CASES:
                ctl("memory", "add", fact)
        waiting_from = time.monotonic()
        if expected_vectors:
            deadline = time.monotonic() + 25
            while vector_count(home) < expected_vectors and time.monotonic() < deadline:
                time.sleep(0.05)
        count = vector_count(home)
        if count != expected_vectors:
            raise RuntimeError(f"Expected {expected_vectors} memory vectors, got {count}")
        results = {
            "vectors": count,
            "index": "burst" if burst else "restart",
            "wait_ms": round(1000 * (time.monotonic() - waiting_from)),
        }
        for idx, kind in ((1, "literal"), (2, "paraphrase")):
            ranks = []
            for row in CASES:
                result = ctl("memory", "recall", "--no-turns", "--limit", "3", row[idx])
                hits = [line for line in result.splitlines() if any(f in line for f, _, _ in CASES)]
                ranks.append(next((n for n, line in enumerate(hits, 1) if row[0] in line), None))
            desktop = []
            for fact, keyword, sentence in CASES:
                query = keyword if idx == 1 else sentence
                result = json.loads(ctl("--json", "memory", "search", raw=query))
                items = [item["content"] for item in result["items"]]
                assert len(items) <= 20 and len(items) == len(set(items))
                desktop.append(items.index(fact) + 1 if fact in items[:3] else None)
            assert desktop == ranks, (kind, desktop, ranks)
            assert not server.requests, "a search sent a request to the answer model"
            results[kind] = {
                "desktop_matches": True,
                "rank": ranks,
                "first": ranks.count(1),
                "top_three": len(ranks) - ranks.count(None),
            }
        for mode, model in (("local", "offline"), ("hybrid", "other")):
            if mode == "hybrid":
                assert "mode: hybrid" in ctl("mode", "cycle")
            prompts = []
            for question in UNRELATED:
                ctl("new-topic")
                before = len(server.requests)
                ctl("ask", "--no-tts", question)
                assert len(server.requests) == before + 1
                assert server.requests[-1]["model"] == model
                request = json.dumps(server.requests[-1]["messages"])
                assert question in request
                prompts.append([i for i, (fact, _, _) in enumerate(CASES) if fact in request])
            results[f"{mode}_unrelated_fact_indices"] = prompts
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path.home() / ".local/share/orca"
    parser.add_argument("--models", type=Path, default=root / "models")
    parser.add_argument(
        "--ort", type=Path, default=os.environ.get("ORT_DYLIB_PATH", str(root / "lib/libonnxruntime.so"))
    )
    parser.add_argument(
        "--burst", action="store_true", help="Save all facts on a running daemon without restarting."
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled")
    backends = {
        "lexical": "[embeddings]\nenabled = false\n",
        "hybrid": f"""[embeddings]
enabled = true
models_dir = {json.dumps(str(args.models.resolve(strict=True)))}
ort_dylib_path = {json.dumps(str(args.ort.resolve(strict=True)))}
intra_threads = 2
""",
    }
    results = {}
    for name, config in backends.items():
        with tempfile.TemporaryDirectory(dir="/tmp") as d, models() as (cfg, server):
            expected_vectors = len(CASES) if name == "hybrid" else 0
            results[name] = evaluate(Path(d), cfg, server, config, expected_vectors, args.burst)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
