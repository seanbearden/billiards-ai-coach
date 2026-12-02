"""Compare two JSON data files of the report shot by shot.

    python keyed_compare.py REFERENCE.json NEW.json [--min-rel 0.001] [--lines 400] [--by-size]

compare.py matches list entries by position, so a list that holds one shot fewer on one side throws every later entry
against the wrong shot. Here a list of records that all carry a shot number "n" is matched by block and shot number
(the block is the text under "block" or "b" where there is one). Every other list is matched by position, and only
when both sides are equally long. The printout has one line per field: how many values were compared, how many
differ, the median and the largest difference, and the shot with the largest one. The lines come in the order of the
field names, or with --by-size from the largest difference relative to the value down. Nothing is written.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict


def record_key(rec: dict) -> tuple:
    block = rec.get("block", rec.get("b"))
    return (block if isinstance(block, str) else "", rec["n"])


def at(path: str, where: str) -> str:
    return f"{path} ({where})" if where else path


def keyed(items: list) -> dict | None:
    """The list as {(block, n): record} when every entry is a record with its own shot number, else None."""
    if not items or not all(isinstance(e, dict) and "n" in e for e in items):
        return None
    out = {record_key(e): e for e in items}
    return out if len(out) == len(items) else None


class Result:
    def __init__(self) -> None:
        self.fields: dict[str, list] = defaultdict(list)       # path: [(difference or None, where, reference, new)]
        self.same: dict[str, int] = defaultdict(int)
        self.one_side: list[str] = []
        self.lengths: list[str] = []

    def leaf(self, path: str, where: str, a: object, b: object) -> None:
        number = (int, float)
        if isinstance(a, number) and isinstance(b, number) and not isinstance(a, bool) and not isinstance(b, bool):
            if a == b or (math.isnan(a) and math.isnan(b)):
                self.same[path] += 1
            else:
                self.fields[path].append((abs(a - b), where, a, b))
        elif a == b:
            self.same[path] += 1
        else:
            self.fields[path].append((None, where, a, b))

    def walk(self, a: object, b: object, path: str, where: str) -> None:
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                if k not in a or k not in b:
                    self.one_side.append(f"{at(path + '.' + k, where)}: only in the {'new file' if k not in a else 'reference'}")
                else:
                    self.walk(a[k], b[k], f"{path}.{k}", where)
        elif isinstance(a, list) and isinstance(b, list):
            ka, kb = keyed(a), keyed(b)
            if ka is not None and kb is not None:
                for key in sorted(set(ka) | set(kb), key=str):
                    name = f"{key[0]} {key[1]}".strip()
                    if key not in ka or key not in kb:
                        self.one_side.append(f"{path}[] shot {name}: only in the {'new file' if key not in ka else 'reference'}")
                    else:
                        self.walk(ka[key], kb[key], f"{path}[]", name)
            elif len(a) != len(b):
                self.lengths.append(f"{at(path, where)}: {len(a)} entries in the reference, {len(b)} in the new file")
            else:
                for i, (x, y) in enumerate(zip(a, b)):
                    self.walk(x, y, f"{path}[]", where or f"entry {i}")
        else:
            self.leaf(path, where, a, b)


def show(v: object) -> str:
    return f"{v:.6g}" if isinstance(v, float) else str(v)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("reference")
    ap.add_argument("new")
    ap.add_argument("--min-rel", type=float, default=0.001, help="list a field only when a value differs by more than this share (default 0.001)")
    ap.add_argument("--lines", type=int, default=400, help="most field lines to print")
    ap.add_argument("--by-size", action="store_true", help="largest relative difference first, not by field name")
    args = ap.parse_args()
    with open(args.reference) as fa, open(args.new) as fb:
        a, b = json.load(fa), json.load(fb)
    res = Result()
    res.walk(a, b, "", "")
    n_same = sum(res.same.values())
    n_diff = sum(len(v) for v in res.fields.values())
    print(f"{args.reference} against {args.new}")
    print(f"   {n_same + n_diff} values compared in {len(set(res.same) | set(res.fields))} fields: {n_same} the same, {n_diff} differ, in {len(res.fields)} fields")
    print(f"   {len(res.one_side)} entries on one side only, {len(res.lengths)} lists of unequal length (not compared)")
    for line in res.one_side + res.lengths:
        print("   ", line)
    rows, small = [], 0
    for path, diffs in res.fields.items():
        nums = [d for d in diffs if d[0] is not None]
        other = [d for d in diffs if d[0] is None]
        total = len(diffs) + res.same.get(path, 0)
        rel = max((d[0] / max(abs(d[2]), abs(d[3]), 1e-12) for d in nums), default=0.0)
        if not other and not rel > args.min_rel:
            small += 1
            continue
        text = f"   {path}: {len(diffs)} of {total} differ"
        if nums:
            top = max(nums, key=lambda d: d[0])
            text += f"; median {statistics.median(d[0] for d in nums):.4g}, largest {top[0]:.4g} ({top[1]}: {show(top[2])} / {show(top[3])})"
        if other:
            text += f"; {len(other)} not numbers on both sides, for example {other[0][1]}: {show(other[0][2])} / {show(other[0][3])}"
        rows.append((path, math.inf if other else rel, text))
    print(f"   {small} fields differ by no more than {args.min_rel:g} of the value and are not listed; the others (reference / new):")
    rows.sort(key=(lambda r: (-r[1], r[0])) if args.by_size else (lambda r: r[0]))
    for _, _, text in rows[: args.lines]:
        print(text)
    if len(rows) > args.lines:
        print(f"   ... and {len(rows) - args.lines} more fields")
    return 0


if __name__ == "__main__":
    sys.exit(main())
