#!/usr/bin/env python3
"""Condenses a result file of compare.py (--json) into a short report.

  python compare_digest.py <compare.json> [--detail data.json,data2.json] [--lines 60]

compare.py says what differs in every file. When two runs differ in hundreds of files, as two machines can, that is too
long to read. This prints:

  1. the count per verdict;
  2. one line per folder and file type: how many files, how many differ, and the largest absolute and relative
     difference in the group with the file it is in;
  3. one line per summary file at the top level that differs;
  4. for each file named with --detail: the differing values grouped by field. A field is the value's path with every
     list index replaced by [], so "shots[3].tip" and "shots[8].tip" are the field "shots[].tip"; in a .csv file a
     field is a column ("column 5", counted from 0, for the cells r1c5, r2c5, ...). Per field: how many values differ,
     the largest absolute and relative difference, and the value that differs most. Fields are sorted by the largest
     absolute difference, and --lines limits how many are printed.

Part 4 can only show what compare.py kept: run compare.py with --where 0 so that it keeps every differing value.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
from dataclasses import dataclass


@dataclass
class Field:
    """The differing values of one field of a .json or .csv file."""

    n: int = 0
    max_abs: float = 0.0
    max_rel: float = 0.0
    worst: str = ""


def parse_where(line: str) -> tuple[str, float, float]:
    """(path, absolute difference, relative difference) of one 'path: a vs b' line of compare.py. Values that are not
    both numbers, and values present on one side only, count as an infinite difference."""
    path, _, rest = line.partition(": ")
    a, sep, b = rest.rpartition(" vs ")
    if not sep:
        return path, math.inf, math.inf
    try:
        va, vb = ast.literal_eval(a), ast.literal_eval(b)
    except (ValueError, SyntaxError):
        return path, math.inf, math.inf
    numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (va, vb))
    if not numbers or not math.isfinite(va - vb):
        return path, math.inf, math.inf
    d = abs(va - vb)
    return path, d, d / max(abs(va), abs(vb))


def by_field(where: list[str]) -> dict[str, Field]:
    """Groups compare.py's 'path: a vs b' lines by field: the path with list indexes replaced by [], or the column of a
    .csv cell."""
    out: dict[str, Field] = {}
    for line in where:
        path, d_abs, d_rel = parse_where(line)
        name = re.sub(r"^r\d+c(\d+)$", r"column \1", re.sub(r"\[\d+\]", "[]", path))
        f = out.setdefault(name, Field())
        f.n += 1
        if d_abs >= f.max_abs:
            f.max_abs, f.worst = d_abs, line
        f.max_rel = max(f.max_rel, d_rel)
    return out


def num(v: float | None) -> str:
    """A difference as text: 4 significant digits, 'other' for a difference that is not a number."""
    if v is None:
        return "-"
    return "other" if math.isinf(v) else f"{v:.4g}"


def digest(report: dict, detail: list[str], lines: int) -> list[str]:
    files = report["files"]
    out = [f"A = {report['a']}", f"B = {report['b']}",
           f"{len(files)} files: " + ", ".join(f"{v} {k}" for k, v in sorted(report["count"].items())), ""]

    groups: dict[tuple[str, str], list[dict]] = {}
    for r in files:
        folder = r["path"].split("/")[0] if "/" in r["path"] else "(top level)"
        groups.setdefault((folder, os.path.splitext(r["path"])[1] or "(none)"), []).append(r)
    out.append(f"{'folder':14s} {'type':6s} {'files':>5s} {'same':>5s} {'differ':>6s} {'one side':>8s}  {'max abs':>9s} {'max rel':>9s}  largest in")
    for (folder, ext), rs in sorted(groups.items()):
        diff = [r for r in rs if r["status"] == "differs"]
        same = sum(r["status"] in ("identical", "same values") for r in rs)
        one = sum(r["status"].startswith("only in") for r in rs)
        other = len(rs) - same - one - len(diff)                       # unreadable
        worst = max(diff, key=lambda r: r["max_abs"] if r["max_abs"] is not None else -1.0, default=None)
        out.append(f"{folder:14s} {ext:6s} {len(rs):5d} {same:5d} {len(diff):6d} {one:8d}  "
                   f"{num(worst['max_abs']) if worst else '-':>9s} {num(max((r['max_rel'] for r in diff if r['max_rel'] is not None), default=None)):>9s}  "
                   f"{worst['path'] if worst else ''}" + (f"  ({other} unreadable)" if other else ""))

    top = [r for r in files if "/" not in r["path"] and r["status"] == "differs"]
    if top:
        out += ["", "Summary files at the top level that differ:"]
        out += [f"  {r['path']:28s} {r['n_diff'] if r['n_diff'] is not None else '?':>6} of {r['n_total'] if r['n_total'] is not None else '?':>6} values"
                f"   max abs {num(r['max_abs']):>9s}   max rel {num(r['max_rel']):>9s}" for r in top]
    one_side = [r for r in files if r["status"].startswith("only in") or r["status"] == "unreadable"]
    if one_side:
        out += ["", "On one side only, or unreadable:"] + [f"  {r['status']:10s} {r['path']}" for r in one_side[:40]]
        if len(one_side) > 40:
            out.append(f"  ... and {len(one_side) - 40} more")

    for name in detail:
        for r in (r for r in files if r["path"] == name or os.path.basename(r["path"]) == name):
            out.append("")
            if r["status"] != "differs":
                out.append(f"{r['path']}: {r['status']}")
                continue
            fields = by_field(r["where"])
            kept = sum(f.n for f in fields.values())
            out.append(f"{r['path']}: {r['n_diff']} of {r['n_total']} values differ, in {len(fields)} fields"
                       + ("" if kept == r["n_diff"] else f" (compare.py kept {kept} of them: run it with --where 0)"))
            out.append(f"  {'field':44s} {'values':>6s} {'max abs':>9s} {'max rel':>9s}  the value that differs most")
            ranked = sorted(fields.items(), key=lambda kv: (-kv[1].max_abs, kv[0]))
            out += [f"  {k[:44]:44s} {f.n:6d} {num(f.max_abs):>9s} {num(f.max_rel):>9s}  {f.worst[:110]}" for k, f in ranked[:lines]]
            if len(ranked) > lines:
                out.append(f"  ... and {len(ranked) - lines} more fields")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Condense a compare.py --json file into a short report")
    ap.add_argument("report", help="the file compare.py wrote with --json")
    ap.add_argument("--detail", default="", help="files to list field by field, by name, separated by commas")
    ap.add_argument("--lines", type=int, default=60, help="fields listed per --detail file (default 60)")
    args = ap.parse_args()
    with open(args.report) as fh:
        print("\n".join(digest(json.load(fh), [d for d in args.detail.split(",") if d], args.lines)))
