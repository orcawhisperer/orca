#!/usr/bin/env python3
"""Analyze Orca's Rust crate module dependency graph using Tarjan's SCC algorithm.

Parses top-level `mod` declarations from `src/lib.rs`, scans production code
(stripping comments, string/char literals, and `#[cfg(test)]` items/blocks) for
inter-module `crate::` dependencies, and computes strongly connected components
(SCCs) and coupling metrics.

Examples:
    # Print a full architecture coupling & SCC report (always exits 0)
    python3 scripts/check-module-dag.py --report

    # Enforce the CI ratchet so cyclic SCC size can never regress
    python3 scripts/check-module-dag.py --max-scc-size 24

    # Print report and enforce ratchet simultaneously
    python3 scripts/check-module-dag.py --report --max-scc-size 24

    # Strict DAG check (exits 1 if any cyclic SCC of size > 1 exists)
    python3 scripts/check-module-dag.py --strict
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
from typing import Dict, List, Set, Tuple

MOD_DECL_RE = re.compile(
    r"^\s*(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;",
    re.MULTILINE,
)
CFG_TEST_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")
CRATE_REF_RE = re.compile(r"\bcrate\s*::\s*([A-Za-z_][A-Za-z0-9_]*)\b")
USE_CRATE_GROUP_RE = re.compile(r"\buse\s+crate\s*::\s*\{")
IDENT_HEAD_RE = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*)")


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def strip_rust_noise(text: str) -> str:
    """Remove Rust line/block comments and string/char literals while preserving layout."""
    out: List[str] = []
    i = 0
    n = len(text)

    while i < n:
        c = text[i]

        # Line comment: // ...
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue

        # Nested block comment: /* ... */
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if text[i] == "/" and i + 1 < n and text[i + 1] == "*":
                    depth += 1
                    i += 2
                elif text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    if text[i] == "\n":
                        out.append("\n")
                    i += 1
            continue

        prev_is_ident = i > 0 and _is_ident_char(text[i - 1])

        # Raw strings: r"...", r#"..."#, br#"..."#, cr#"..."#
        if not prev_is_ident and (
            c == "r" or (c in ("b", "c") and i + 1 < n and text[i + 1] == "r")
        ):
            j = i + (2 if c in ("b", "c") else 1)
            hashes = 0
            while j < n and text[j] == "#":
                hashes += 1
                j += 1
            if j < n and text[j] == '"':
                j += 1
                end_seq = '"' + ("#" * hashes)
                end_idx = text.find(end_seq, j)
                if end_idx == -1:
                    break
                out.append(" ")
                newlines = text.count("\n", j, end_idx)
                if newlines:
                    out.append("\n" * newlines)
                i = end_idx + len(end_seq)
                continue

        # Normal / byte / C string literals: "...", b"...", c"..."
        if c == '"' or (
            not prev_is_ident and c in ("b", "c") and i + 1 < n and text[i + 1] == '"'
        ):
            i += 2 if c in ("b", "c") else 1
            out.append(" ")
            while i < n:
                ch = text[i]
                if ch == "\\":
                    i += 2
                    continue
                if ch == "\n":
                    out.append("\n")
                if ch == '"':
                    i += 1
                    break
                i += 1
            continue

        # Byte char literal: b'a', b'\n', b'\x7f'
        if not prev_is_ident and c == "b" and i + 1 < n and text[i + 1] == "'":
            k = i + 2
            if k < n and text[k] == "\\":
                k += 1
                while k < n and text[k] != "'" and text[k] != "\n":
                    k += 1
                if k < n and text[k] == "'":
                    out.append(" ")
                    i = k + 1
                    continue
            elif k + 1 < n and text[k + 1] == "'" and text[k] != "\n":
                out.append(" ")
                i = k + 2
                continue

        # Char literal: 'a', '\n', '\u{...}' (avoid lifetimes like 'a or 'static)
        if c == "'":
            if i + 2 < n and text[i + 1] == "\\":
                k = i + 2
                while k < n and text[k] != "'" and text[k] != "\n":
                    k += 1
                if k < n and text[k] == "'":
                    out.append(" ")
                    i = k + 1
                    continue
            elif i + 2 < n and text[i + 2] == "'" and text[i + 1] != "\n":
                out.append(" ")
                i += 3
                continue

        out.append(c)
        i += 1

    return "".join(out)


def strip_cfg_test_items(code: str) -> str:
    """Strip items and blocks annotated with `#[cfg(test)]`."""
    out: List[str] = []
    i = 0
    n = len(code)

    while i < n:
        match = CFG_TEST_RE.search(code, i)
        if not match:
            out.append(code[i:])
            break

        out.append(code[i : match.start()])
        j = match.end()

        # Skip whitespace and any stacked attributes #[...] attached to the same item.
        while j < n:
            while j < n and code[j].isspace():
                j += 1
            if j < n and code[j] == "#":
                bracket = code.find("[", j)
                if bracket == -1:
                    break
                depth = 1
                k = bracket + 1
                while k < n and depth > 0:
                    if code[k] == "[":
                        depth += 1
                    elif code[k] == "]":
                        depth -= 1
                    k += 1
                j = k
            else:
                break

        # Advance to the item's top-level `;` or `{ ... }` body.
        paren_depth = 0
        bracket_depth = 0
        while j < n:
            ch = code[j]
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth = max(0, paren_depth - 1)
            elif ch == "[":
                bracket_depth += 1
            elif ch == "]":
                bracket_depth = max(0, bracket_depth - 1)
            elif paren_depth == 0 and bracket_depth == 0 and ch in (";", "{"):
                break
            j += 1

        if j < n and code[j] == ";":
            j += 1
        elif j < n and code[j] == "{":
            brace_depth = 1
            j += 1
            while j < n and brace_depth > 0:
                if code[j] == "{":
                    brace_depth += 1
                elif code[j] == "}":
                    brace_depth -= 1
                j += 1

        i = j

    return "".join(out)


def discover_lib_modules(src_dir: pathlib.Path) -> List[str]:
    """Return top-level module names declared in `src/lib.rs`."""
    lib_rs = src_dir / "lib.rs"
    if not lib_rs.is_file():
        raise FileNotFoundError(f"Could not find {lib_rs}")
    cleaned = strip_cfg_test_items(strip_rust_noise(lib_rs.read_text(encoding="utf-8")))
    seen: Set[str] = set()
    modules: List[str] = []
    for name in MOD_DECL_RE.findall(cleaned):
        if name not in seen:
            seen.add(name)
            modules.append(name)
    return modules


def collect_module_files(src_dir: pathlib.Path, mod_name: str) -> List[pathlib.Path]:
    """Collect production `.rs` files belonging to a top-level library module."""
    single_file = src_dir / f"{mod_name}.rs"
    if single_file.is_file():
        return [single_file]
    mod_dir = src_dir / mod_name
    if mod_dir.is_dir():
        return sorted(
            p
            for p in mod_dir.rglob("*.rs")
            if "tests" not in p.relative_to(mod_dir).parts
        )
    return []


def extract_crate_targets(clean_code: str, mod_set: Set[str], current_mod: str) -> Set[str]:
    """Extract top-level `crate::<mod>` dependencies from stripped production code."""
    targets: Set[str] = set()

    for target in CRATE_REF_RE.findall(clean_code):
        if target in mod_set and target != current_mod:
            targets.add(target)

    for group_match in USE_CRATE_GROUP_RE.finditer(clean_code):
        start = group_match.end()
        depth = 1
        k = start
        n = len(clean_code)
        while k < n and depth > 0:
            if clean_code[k] == "{":
                depth += 1
            elif clean_code[k] == "}":
                depth -= 1
            k += 1
        body = clean_code[start : k - 1]

        # Split only at brace depth 0 so nested groups like `actions::{a, b}` stay intact.
        segment: List[str] = []
        d = 0
        parts: List[str] = []
        for ch in body:
            if ch == "{":
                d += 1
            elif ch == "}":
                d -= 1
            elif ch == "," and d == 0:
                parts.append("".join(segment))
                segment = []
                continue
            if d == 0:
                segment.append(ch)
        if segment:
            parts.append("".join(segment))

        for part in parts:
            ident_match = IDENT_HEAD_RE.match(part)
            if ident_match:
                target = ident_match.group(1)
                if target in mod_set and target != current_mod:
                    targets.add(target)

    return targets


def build_dependency_graph(
    src_dir: pathlib.Path, modules: List[str]
) -> Dict[str, Set[str]]:
    """Build directed adjacency list `{mod -> {imported_mods}}` for `src/lib.rs`."""
    mod_set = set(modules)
    graph: Dict[str, Set[str]] = {m: set() for m in modules}

    for mod_name in modules:
        for file_path in collect_module_files(src_dir, mod_name):
            raw = file_path.read_text(encoding="utf-8")
            clean = strip_cfg_test_items(strip_rust_noise(raw))
            graph[mod_name].update(extract_crate_targets(clean, mod_set, mod_name))

    return graph


def tarjan_scc(nodes: List[str], graph: Dict[str, Set[str]]) -> List[List[str]]:
    """Compute strongly connected components using Tarjan's algorithm."""
    index_counter = 0
    indices: Dict[str, int] = {}
    lowlink: Dict[str, int] = {}
    stack: List[str] = []
    on_stack: Set[str] = set()
    sccs: List[List[str]] = []

    # Increase recursion limit conservatively for large module graphs.
    sys.setrecursionlimit(max(sys.getrecursionlimit(), len(nodes) * 4 + 100))

    def strongconnect(v: str) -> None:
        nonlocal index_counter
        indices[v] = index_counter
        lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack.add(v)

        for w in sorted(graph[v]):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])

        if lowlink[v] == indices[v]:
            component: List[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                component.append(w)
                if w == v:
                    break
            sccs.append(sorted(component))

    for node in sorted(nodes):
        if node not in indices:
            strongconnect(node)

    return sccs


def compute_degrees(
    modules: List[str], graph: Dict[str, Set[str]]
) -> Tuple[Dict[str, int], Dict[str, int]]:
    out_deg = {m: len(graph[m]) for m in modules}
    in_deg = {m: 0 for m in modules}
    for targets in graph.values():
        for t in targets:
            in_deg[t] += 1
    return in_deg, out_deg


def print_report(
    modules: List[str],
    graph: Dict[str, Set[str]],
    cyclic_sccs: List[List[str]],
) -> None:
    total_edges = sum(len(v) for v in graph.values())
    max_scc_size = max((len(s) for s in cyclic_sccs), default=0)
    in_deg, out_deg = compute_degrees(modules, graph)

    print("Orca Module Dependency Graph (src/lib.rs production code)")
    print("=========================================================")
    print(f"Modules:             {len(modules)}")
    print(f"Directed edges:      {total_edges}")
    print(f"Cyclic SCCs (>1):    {len(cyclic_sccs)}")
    print(f"Max cyclic SCC size: {max_scc_size}")

    if cyclic_sccs:
        print("\nCyclic Strongly Connected Components:")
        for idx, scc in enumerate(cyclic_sccs, start=1):
            print(f"  SCC #{idx} (size {len(scc)}): {', '.join(scc)}")
    else:
        print("\nCyclic Strongly Connected Components: none (pure DAG)")

    hubs = sorted(
        modules,
        key=lambda m: (-(in_deg[m] + out_deg[m]), -in_deg[m], -out_deg[m], m),
    )[:10]
    print("\nTop Coupling Hubs (in + out degree):")
    print(f"  {'Module':<16} {'In':>4} {'Out':>4} {'Total':>6}")
    for m in hubs:
        print(f"  {m:<16} {in_deg[m]:>4} {out_deg[m]:>4} {in_deg[m] + out_deg[m]:>6}")

    cyclic_nodes = {n for scc in cyclic_sccs for n in scc}
    acyclic_nodes = sorted(m for m in modules if m not in cyclic_nodes)
    print(f"\nAcyclic Modules ({len(acyclic_nodes)}): {', '.join(acyclic_nodes) or '(none)'}")


def parse_args(argv: List[str]) -> argparse.Namespace:
    default_src = pathlib.Path(__file__).resolve().parent.parent / "src"
    parser = argparse.ArgumentParser(
        description="Check Orca's src/lib.rs module dependency graph via Tarjan's SCC algorithm."
    )
    parser.add_argument(
        "--src",
        type=pathlib.Path,
        default=default_src,
        help=f"Path to crate src/ directory (default: {default_src})",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print detailed SCC, edge-count, and coupling-hub report.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any cyclic SCC (size > 1) exists.",
    )
    parser.add_argument(
        "--max-sccs",
        type=int,
        default=None,
        metavar="N",
        help="Exit non-zero if the number of cyclic SCCs (size > 1) exceeds N.",
    )
    parser.add_argument(
        "--max-scc-size",
        type=int,
        default=None,
        metavar="N",
        help="Exit non-zero if the largest cyclic SCC size exceeds N (0 enforces pure DAG).",
    )
    args = parser.parse_args(argv)
    if args.max_sccs is not None and args.max_sccs < 0:
        parser.error("--max-sccs must be >= 0")
    if args.max_scc_size is not None and args.max_scc_size < 0:
        parser.error("--max-scc-size must be >= 0")
    return args


def main(argv: List[str]) -> int:
    args = parse_args(argv)
    modules = discover_lib_modules(args.src)
    graph = build_dependency_graph(args.src, modules)
    all_sccs = tarjan_scc(modules, graph)
    cyclic_sccs = sorted(
        (scc for scc in all_sccs if len(scc) > 1),
        key=lambda scc: (-len(scc), scc),
    )

    total_edges = sum(len(v) for v in graph.values())
    num_cyclic = len(cyclic_sccs)
    max_scc_size = max((len(scc) for scc in cyclic_sccs), default=0)

    if args.report:
        print_report(modules, graph, cyclic_sccs)
    else:
        print(
            f"Module DAG: {len(modules)} modules, {total_edges} edges, "
            f"{num_cyclic} cyclic SCC(s), max cyclic SCC size = {max_scc_size}"
        )

    failures: List[str] = []
    if args.strict and num_cyclic > 0:
        failures.append(
            f"--strict violated: found {num_cyclic} cyclic SCC(s) (largest size {max_scc_size})"
        )
    if args.max_sccs is not None and num_cyclic > args.max_sccs:
        failures.append(
            f"--max-sccs violated: {num_cyclic} cyclic SCC(s) > limit {args.max_sccs}"
        )
    if args.max_scc_size is not None and max_scc_size > args.max_scc_size:
        failures.append(
            f"--max-scc-size violated: largest cyclic SCC size {max_scc_size} > limit {args.max_scc_size}"
        )

    if failures:
        print("\nModule DAG gate FAILED:", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        if not args.report and cyclic_sccs:
            for idx, scc in enumerate(cyclic_sccs, start=1):
                print(
                    f"  SCC #{idx} (size {len(scc)}): {', '.join(scc)}",
                    file=sys.stderr,
                )
        return 1

    has_gate = (
        args.strict or args.max_sccs is not None or args.max_scc_size is not None
    )
    if has_gate:
        limits: List[str] = []
        if args.strict:
            limits.append("strict=DAG")
        if args.max_sccs is not None:
            limits.append(f"cyclic_sccs={num_cyclic}<={args.max_sccs}")
        if args.max_scc_size is not None:
            limits.append(f"max_scc_size={max_scc_size}<={args.max_scc_size}")
        print(f"\nModule DAG gate PASSED ({', '.join(limits)}).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
