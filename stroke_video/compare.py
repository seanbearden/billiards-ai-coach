#!/usr/bin/env python3
"""Compares the results of two runs of the analysis, file by file.

  python compare.py <reference folder> <new folder> [--json report.json] [--all] [--where N] [--skip tmp,logs]

Give two folders that hold the same kind of content: two out/ folders, or two report/ folders. Every file below them is
matched by its relative path and compared by content, not by date:

  .npz / .npy   array by array: equal (NaN counts as equal to NaN), or the largest absolute difference
  .json         leaf by leaf: how many values differ and the largest absolute and relative difference
  .csv          bytes first, then cell by cell (numbers by value)
  .jpg / .png   bytes first, then pixel by pixel in every channel (transparency included): largest difference and the
                share of pixels that differ by more than 8; another image mode (grey against colour) is a difference
  other files   bytes

A file is reported as one of
  identical     the same bytes
  same values   different bytes but the same decoded content (for example an .npz written at another time)
  differs       decoded content differs; the size of the difference is given
  only in A / only in B

For a .json or .csv file that differs, the values that differ most are listed (4 on screen, 6 in the --json file);
--where N lists up to N of them, and --where 0 lists them all.

The exit code is 0 when no file differs and none is missing, else 1, so the script can serve as a check after a re-run.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from dataclasses import asdict, dataclass, field

import numpy as np

MAX_WHERE = 6                         # differing values kept per .json or .csv file, largest first; 0 keeps all (--where)


@dataclass
class Result:
    path: str
    status: str                       # identical | same values | differs | only in A | only in B | unreadable
    detail: str = ""
    max_abs: float | None = None
    max_rel: float | None = None
    n_diff: int | None = None
    n_total: int | None = None
    where: list[str] = field(default_factory=list)


def sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def array_diff(a: np.ndarray, b: np.ndarray) -> tuple[int, float, float]:
    """(number of differing elements, largest absolute difference, largest relative difference) of two arrays."""
    if a.shape != b.shape:
        return max(a.size, b.size), math.inf, math.inf
    if a.dtype.kind in "OUS" or b.dtype.kind in "OUS":
        n = int(np.sum(a.astype(str) != b.astype(str)))
        return n, (math.inf if n else 0.0), (math.inf if n else 0.0)
    x, y = a.astype(float), b.astype(float)
    both_nan = np.isnan(x) & np.isnan(y)
    neq = ~((x == y) | both_nan)
    if not neq.any():
        return 0, 0.0, 0.0
    d = np.abs(x - y)[neq]
    d = np.where(np.isfinite(d), d, math.inf)          # a value on one side and NaN on the other
    scale = np.maximum(np.abs(x[neq]), np.abs(y[neq]))
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(scale > 0, d / scale, 0.0)
    rel = np.where(np.isfinite(rel), rel, math.inf)
    return int(neq.sum()), float(d.max()), float(rel.max())


def cmp_npz(pa: str, pb: str, r: Result) -> None:
    A, B = np.load(pa, allow_pickle=True), np.load(pb, allow_pickle=True)
    if not hasattr(A, "files"):                      # .npy
        A, B = {"array": A}, {"array": B}
        keys_a = keys_b = ["array"]
    else:
        keys_a, keys_b = list(A.files), list(B.files)
    n_diff, n_total, mx, mr = 0, 0, 0.0, 0.0
    for k in sorted(set(keys_a) | set(keys_b)):
        if k not in keys_a or k not in keys_b:
            r.where.append(f"{k}: only in {'A' if k in keys_a else 'B'}")
            n_diff += 1
            mx = mr = math.inf
            continue
        a, b = np.asarray(A[k]), np.asarray(B[k])
        n, da, dr = array_diff(a, b)
        n_total += max(a.size, b.size)
        if n:
            n_diff += n
            mx, mr = max(mx, da), max(mr, dr)
            shape = f"shape {a.shape} vs {b.shape}" if a.shape != b.shape else f"{n} of {a.size}"
            r.where.append(f"{k}: {shape}, max abs {da:.4g}")
    r.n_diff, r.n_total, r.max_abs, r.max_rel = n_diff, n_total, mx, mr
    r.status = "differs" if n_diff else "same values"


def leaves(o: object, path: str = "") -> dict[str, object]:
    if isinstance(o, dict):
        out: dict[str, object] = {}
        for k, v in o.items():
            out.update(leaves(v, f"{path}.{k}" if path else str(k)))
        return out
    if isinstance(o, list):
        out = {}
        for i, v in enumerate(o):
            out.update(leaves(v, f"{path}[{i}]"))
        return out
    return {path: o}


def value_diff(a: object, b: object) -> tuple[bool, float, float]:
    """(differs, absolute difference, relative difference) of two leaf values."""
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if num(a) and num(b):
        fa, fb = float(a), float(b)
        if fa == fb or (math.isnan(fa) and math.isnan(fb)):
            return False, 0.0, 0.0
        d = abs(fa - fb)
        if not math.isfinite(d):
            return True, math.inf, math.inf
        return True, d, d / max(abs(fa), abs(fb))
    return (a != b), (math.inf if a != b else 0.0), (math.inf if a != b else 0.0)


def cmp_leaves(la: dict[str, object], lb: dict[str, object], r: Result) -> None:
    n_diff, mx, mr = 0, 0.0, 0.0
    worst: list[tuple[float, str]] = []
    for k in la.keys() | lb.keys():
        if k not in la or k not in lb:
            n_diff += 1
            mx = mr = math.inf
            worst.append((math.inf, f"{k}: only in {'A' if k in la else 'B'}"))
            continue
        d, da, dr = value_diff(la[k], lb[k])
        if d:
            n_diff += 1
            mx, mr = max(mx, da), max(mr, dr)
            worst.append((dr, f"{k}: {la[k]!r} vs {lb[k]!r}"))
    worst.sort(key=lambda t: -t[0])
    r.where = [w for _, w in (worst[:MAX_WHERE] if MAX_WHERE else worst)]
    r.n_diff, r.n_total, r.max_abs, r.max_rel = n_diff, len(la.keys() | lb.keys()), mx, mr
    r.status = "differs" if n_diff else "same values"


def cmp_json(pa: str, pb: str, r: Result) -> None:
    with open(pa) as fa, open(pb) as fb:
        cmp_leaves(leaves(json.load(fa)), leaves(json.load(fb)), r)


def cmp_csv(pa: str, pb: str, r: Result) -> None:
    def cells(p: str) -> dict[str, object]:
        out: dict[str, object] = {}
        with open(p, newline="") as fh:
            for i, row in enumerate(csv.reader(fh)):
                for j, v in enumerate(row):
                    try:
                        out[f"r{i}c{j}"] = float(v)
                    except ValueError:
                        out[f"r{i}c{j}"] = v
        return out

    cmp_leaves(cells(pa), cells(pb), r)


def cmp_image(pa: str, pb: str, r: Result) -> None:
    from PIL import Image

    ia, ib = Image.open(pa), Image.open(pb)
    if ia.mode != ib.mode:                           # grey against colour, or with against without transparency
        r.status, r.detail, r.max_abs = "differs", f"image mode {ia.mode} vs {ib.mode}", math.inf
        return
    if ia.mode not in ("1", "L", "RGB", "RGBA", "I", "I;16", "F"):      # palette and other modes: compare what they show
        ia, ib = ia.convert("RGBA"), ib.convert("RGBA")
    a, b = np.asarray(ia, float), np.asarray(ib, float)
    if a.shape != b.shape:
        r.status, r.detail = "differs", f"size {a.shape[1]}x{a.shape[0]} vs {b.shape[1]}x{b.shape[0]}"
        r.max_abs = math.inf
        return
    d = np.abs(a - b)
    if d.ndim == 3:                                  # the largest difference over the channels, transparency included
        d = d.max(axis=2)
    r.n_total, r.n_diff, r.max_abs = int(d.size), int((d > 8).sum()), float(d.max())
    r.status = "differs" if d.max() > 0 else "same values"
    if d.max() > 0:
        r.detail = f"largest pixel difference {d.max():.0f} of 255, mean {d.mean():.3f}, {100 * (d > 8).mean():.3f}% of pixels differ by more than 8"


READERS = {".npz": cmp_npz, ".npy": cmp_npz, ".json": cmp_json, ".csv": cmp_csv, ".jpg": cmp_image, ".jpeg": cmp_image, ".png": cmp_image}


def compare_file(pa: str, pb: str, rel: str) -> Result:
    r = Result(rel, "identical")
    if os.path.getsize(pa) == os.path.getsize(pb) and sha(pa) == sha(pb):
        return r
    reader = READERS.get(os.path.splitext(rel)[1].lower())
    if reader is None:
        r.status, r.detail = "differs", f"{os.path.getsize(pa)} vs {os.path.getsize(pb)} bytes"
        return r
    try:
        reader(pa, pb, r)
    except Exception as e:  # noqa: BLE001           a file that cannot be decoded, whatever the reason, is reported, not skipped
        r.status, r.detail = "unreadable", f"{type(e).__name__}: {e}"
    if r.status == "differs" and not r.detail:
        r.detail = f"{r.n_diff} of {r.n_total} values, max abs {r.max_abs:.4g}, max rel {r.max_rel:.3g}"
    return r


def walk(root: str, skip: set[str]) -> set[str]:
    out = set()
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in skip]
        for f in files:
            out.add(os.path.relpath(os.path.join(d, f), root))
    return out


def compare(a: str, b: str, skip: set[str]) -> list[Result]:
    fa, fb = walk(a, skip), walk(b, skip)
    res = [Result(p, "only in A") for p in sorted(fa - fb)] + [Result(p, "only in B") for p in sorted(fb - fa)]
    res += [compare_file(os.path.join(a, p), os.path.join(b, p), p) for p in sorted(fa & fb)]
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Compare the results of two runs, file by file")
    ap.add_argument("a", help="reference folder")
    ap.add_argument("b", help="new folder")
    ap.add_argument("--json", help="write every result to this file")
    ap.add_argument("--all", action="store_true", help="list every file, not only those that differ")
    ap.add_argument("--where", type=int, default=None, help="list up to this many differing values per file (0: all)")
    ap.add_argument("--skip", default="tmp,logs,__pycache__", help="folder names to leave out (default tmp,logs,__pycache__)")
    args = ap.parse_args()
    if args.where is not None:
        MAX_WHERE = args.where
    shown = 4 if args.where is None else (args.where or None)
    results = compare(args.a, args.b, set(args.skip.split(",")))
    count: dict[str, int] = {}
    for r in results:
        count[r.status] = count.get(r.status, 0) + 1
    for r in results:
        if args.all or r.status not in ("identical", "same values"):
            print(f"{r.status:12s} {r.path}  {r.detail}")
            for w in r.where[:shown]:
                print(f"{'':14s}{w[:170]}")
    print(f"\n{len(results)} files:", ", ".join(f"{v} {k}" for k, v in sorted(count.items())))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"a": os.path.abspath(args.a), "b": os.path.abspath(args.b), "count": count, "files": [asdict(r) for r in results]}, fh, indent=1)
    sys.exit(0 if set(count) <= {"identical", "same values"} else 1)
