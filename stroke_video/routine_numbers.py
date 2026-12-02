#!/usr/bin/env python3
"""Prints the numbers the page's sentences quote from the routine and the timing of the stroke.

  python routine_numbers.py [report folder]      default: $STROKE_REPORT or ../report

The page's charts and tables redraw themselves from data.json and data2.json. Its sentences were typed. This prints
what those sentences quote from the routine readings of routine2.py (the page's sections 02, 03 and 06, the verdict, the
tiles, and the checklist items on warm-up strokes, the pause and the acceleration), so that the text can be read
against it after a run that changes a data file. prose_numbers.py does the same for the tip height at contact.

A statement that rests on a measurement the session has twice is printed for both. The ball's speed on the long stop
is read from the picture and from the sound, so the two sentences that set the lead-up against the speed (warm-up
strokes on the long stop, and seconds over the ball in all six blocks) come out once for each reading. The two do not
carry them equally, which is the reason to print them side by side.

It reads the two data files and writes nothing.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Callable
from itertools import combinations
from typing import Any

import numpy as np
from scipy import stats

Shot = dict[str, Any]
FIRM = ("stop", "adraw", "ddraw")          # the page's "long stops and draws"
SHUFFLES = 20000                           # shuffles of the times inside the blocks (time_against_speed)


def fin(x: Any) -> bool:
    return x is not None and isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def known(shots: list[Shot], key: str) -> list[Shot]:
    return [s for s in shots if fin(s.get(key))]


def off_median(v: np.ndarray) -> np.ndarray:
    """How far each value lies from the median of all, in percent of the median, rounded to 9 decimals.

    The rounding matters for rank statistics. With an even count the median is the mean of the two middle values, so
    those two are equally far from it by construction, and two other shots can tie by chance (long stops 7 and 10).
    Without the rounding, which of two tied shots ranks higher is decided by the sixteenth digit: |v - m| / m and
    |v / m - 1| then give rank correlations of -0.19 and -0.14 on the same eight slow follows. Rounded, a tie is a tie
    and both shots get the mean rank."""
    return np.round(np.abs(v / np.median(v) - 1) * 100, 9)


def exact_p(high: np.ndarray, low: np.ndarray) -> tuple[int, int]:
    """Exact one-sided permutation test of mean(high) - mean(low): of all ways to split the values into two groups of
    these sizes, how many give a difference at least as large as the one observed. Returns (that count, all splits)."""
    x = np.r_[high, low]
    observed = high.mean() - low.mean()
    hits = total = 0
    for pick in combinations(range(len(x)), len(high)):
        mask = np.zeros(len(x), bool)
        mask[list(pick)] = True
        total += 1
        hits += bool(x[mask].mean() - x[~mask].mean() >= observed - 1e-12)
    return hits, total


def warmups_against_speed(stops: list[Shot], speed: dict[int, float], split: int = 3) -> dict[str, Any] | None:
    """Long stops: how far a shot's ball speed lay from the block's median, in percent, for the shots with fewer than
    `split` warm-up strokes and for those with `split` or more. `speed` maps the shot number to a ball speed."""
    rows = [(s["n_warm"], speed[s["n"]]) for s in stops if fin(s.get("n_warm")) and fin(speed.get(s["n"]))]
    if len(rows) < 4:
        return None
    warm, v = np.array(rows, float).T
    off = off_median(v)
    few, many = off[warm < split], off[warm >= split]
    if not len(few) or not len(many):
        return None
    rho = stats.spearmanr(warm, off)
    hits, total = exact_p(few, many)
    return {"n": len(rows), "few": float(few.mean()), "n_few": len(few), "many": float(many.mean()), "n_many": len(many),
            "rho": float(rho.statistic), "rho_p": float(rho.pvalue), "perm": hits, "splits": total}


def time_against_speed(ok: list[Shot], speed: Callable[[Shot], Any], shuffles: int = SHUFFLES) -> dict[str, Any] | None:
    """All blocks: seconds over the ball against how far the ball speed lay from the usual, each shot taken against the
    medians of its own block and the blocks then pooled (the page's chart "Time over the ball against how far speed
    was from your usual"). `speed` gives a shot's ball speed.

    Two p values come back for the pooled rank correlation: the usual one, which treats the pooled shots as one
    sample, and the share of `shuffles` random reorderings of the times inside each block that give a correlation at
    least as far from zero. The second keeps what the first ignores: a slow block scatters more than a firm one.
    The shuffles are seeded, so the number repeats."""
    x_all: list[float] = []
    y_all: list[float] = []
    block_of: list[str] = []
    per: dict[str, tuple[float, int]] = {}
    for b in sorted({s["block"] for s in ok}):
        rows = [(s["t_over"], speed(s)) for s in ok if s["block"] == b and fin(s.get("t_over")) and fin(speed(s))]
        if len(rows) < 3:
            continue
        t, v = np.array(rows, float).T
        off = off_median(v)
        per[b] = (float(stats.spearmanr(t, off).statistic), len(rows))
        x_all += list(t - np.median(t))
        y_all += list(off)
        block_of += [b] * len(rows)
    if len(x_all) < 6:
        return None
    x, y, blocks = np.array(x_all), np.array(y_all), np.array(block_of)
    rho = stats.spearmanr(x, y)
    rank_x, rank_y = stats.rankdata(x), stats.rankdata(y)
    observed = float(np.corrcoef(rank_x, rank_y)[0, 1])
    members = [np.flatnonzero(blocks == b) for b in per]
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(shuffles):
        shuffled = rank_x.copy()
        for idx in members:
            shuffled[idx] = rank_x[rng.permutation(idx)]
        hits += bool(abs(np.corrcoef(shuffled, rank_y)[0, 1]) >= abs(observed) - 1e-12)
    longer, shorter = y[x > 0], y[x < 0]
    return {"n": len(x), "rho": float(rho.statistic), "rho_p": float(rho.pvalue), "shuffle_p": hits / shuffles if shuffles else float("nan"),
            "per": per, "slope": float(np.polyfit(x, y, 1)[0]), "longer": float(np.median(longer)), "n_longer": len(longer),
            "shorter": float(np.median(shorter)), "n_shorter": len(shorter), "at_median": int((x == 0).sum())}


def report(d1: dict[str, Any], d2: dict[str, Any]) -> list[str]:
    """The printout as a list of lines."""
    shots: list[Shot] = d2["shots"]
    names: dict[str, str] = d2["names"]
    ok = [s for s in shots if s.get("ok")]
    lines = ["== 03 the routine before the stroke"]
    left = [f"{names[s['block']]} {s['n']}" for s in shots if not s.get("ok")]
    lines.append(f"  shots with a routine reading: {len(ok)} of {len(shots)}; without: {', '.join(left) or 'none'}")
    warm = [int(s["n_warm"]) for s in known(ok, "n_warm")]
    if warm:
        counts = ", ".join(f"{k}: {warm.count(k)}" for k in sorted(set(warm)))
        lines.append(f"  warm-up strokes: on {sum(w >= 1 for w in warm)} of {len(warm)} shots, from {min(warm)} to {max(warm)}; shots per count: {counts}")
    over = [s["t_over"] for s in known(ok, "t_over")]
    if over:
        lines.append(f"  seconds over the ball: {min(over):.1f} to {max(over):.1f}")
    pause = [s["set_pause"] for s in known(ok, "set_pause")]
    if pause:
        lines.append(f"  pause before the final backswing 0.25 s or longer: {sum(p >= 0.25 for p in pause)} of {len(pause)}; median {float(np.median(pause)):.2f} s")

    lines.append("== 02 and 06 the stroke: acceleration at contact, and speed by block")
    acc = known(ok, "a_c")
    lines.append(f"  still accelerating at contact: {sum(s['a_c'] > 0 for s in acc)} of {len(acc)}")
    firm = [s for s in acc if s["block"] in FIRM]
    lines.append(f"  of them long stops and draws: {sum(s['a_c'] > 0 for s in firm)} of {len(firm)}")
    peak = known(ok, "peak_ms")
    lines.append(f"  top speed within 2 ms of contact: {sum(not abs(s['peak_ms']) > 2 for s in peak)} of {len(peak)}")
    for summ in d2.get("summ", {}).values():
        lines.append(f"  {summ['name']:19s} shots {summ.get('n_ok')} of {summ.get('n')}; ball speed {summ.get('v')} m/s, spread {summ.get('v_cv')}%; "
                     f"cue speed at contact {summ.get('vc')} m/s, spread {summ.get('vc_cv')}%; acceleration at contact {summ.get('a_c')} m/s2")

    lines.append("== 03 warm-up strokes against speed on the long stop (how far the ball speed lay from the block's median)")
    stops = [s for s in ok if s["block"] == "stop"]
    for label, key in (("speed from the picture", "v"), ("speed from the sound", "v_audio")):
        speed = {s["n"]: s.get(key) for s in d1["shots"]}
        w = warmups_against_speed(stops, speed)
        if w is None:
            lines.append(f"  {label}: too few shots")
            continue
        lines.append(f"  {label}: one or two strokes {w['few']:.1f}% off ({w['n_few']} shots), three or more {w['many']:.1f}% off ({w['n_many']} shots); "
                     f"exact one-sided permutation p = {w['perm']}/{w['splits']} = {w['perm'] / w['splits']:.3f}; rank correlation {w['rho']:+.2f}, p = {w['rho_p']:.3f}")
    lines.append("  (until 2026-11-30 the page quoted -0.76, p = 0.004 for the picture: the same data with its two ties broken by rounding error)")

    lines.append("== 03 seconds over the ball against speed, all blocks (each shot against the medians of its own block)")
    audio = {s["n"]: s.get("v_audio") for s in d1["shots"]}
    readings: tuple[tuple[str, Callable[[Shot], Any]], ...] = (
        ("speed from the picture", lambda s: s.get("v")),
        ("speed from the sound on the long stops", lambda s: audio.get(s["n"]) if s["block"] == "stop" else s.get("v")))
    for label, speed_of in readings:
        t = time_against_speed(ok, speed_of)
        if t is None:
            lines.append(f"  {label}: too few shots")
            continue
        per = ", ".join(f"{names[b]} {r:+.2f} ({n})" for b, (r, n) in t["per"].items())
        lines.append(f"  {label}: pooled rank correlation {t['rho']:+.2f}, p = {t['rho_p']:.3f}, n = {t['n']}; times shuffled inside the blocks: "
                     f"p = {t['shuffle_p']:.3f}; fitted line {t['slope']:+.1f} points per second")
        lines.append(f"    shots longer than their block's median time: {t['longer']:.1f}% off in the median ({t['n_longer']} shots); shorter: "
                     f"{t['shorter']:.1f}% ({t['n_shorter']}); at the median: {t['at_median']}")
        lines.append(f"    per block: {per}")
    return lines


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("report", nargs="?", default=os.environ.get("STROKE_REPORT", os.path.join(here, "..", "report")))
    args = ap.parse_args()
    with open(os.path.join(args.report, "data.json")) as f1, open(os.path.join(args.report, "data2.json")) as f2:
        d1, d2 = json.load(f1), json.load(f2)
    print("\n".join(report(d1, d2)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
