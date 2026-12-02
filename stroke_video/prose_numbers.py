#!/usr/bin/env python3
"""Prints the numbers the page's sentences quote from the tip height at contact, so the text can be read against them.

  python prose_numbers.py [report folder] [--out OUT]      default: $STROKE_REPORT or ../report, and out/

The page's charts and tables redraw themselves from data.json and data2.json. Its sentences were typed. This prints,
section by section, what those sentences quote wherever the number depends on the tip height at contact: the long-stop
statistics and the stop model (section 04 of the page), the table of the six shot types and the notes under it
(section 05), the speed ratio and the lever (sections 04 and 06), the first test (section 14) and the cue's line
around the hit (section 15, from the keys "kick" and "ratio.check" of data2.json). It also holds six
correlations that were first worked out by hand at a prompt and stood in no script: draw distance against contact
height and against speed, the three about the dip of the long draw, head movement against tip rise, and the lead-up
against how far a shot's contact height lay from its block's mean.

Set and rise. The page's chart of the scatter shows the standard deviations of the set height, the rise and the
contact height, and contact = set - rise. The correlation of the set height with the rise is not a safe guide to
whether a lower set brings a bigger rise: the rise is worked out as set minus contact, so any error in the set
reading, and any part of the set's scatter that does not reach the ball, enters both with the same sign and makes
that correlation positive on its own. What is free of this is the contact height against the set height, which are
read on different frames: `follows_set` gives its correlation and slope, and the slope's shortfall from 1 equals
cov(set, rise) / var(set).

It reads the two data files, out/adraw.json and out/side_extra.json and writes nothing. A shot without a trusted contact height
(contact_height.py, settings.CONTACT_UNTRUSTED) has none in the data files, and is left out here as it is there.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from itertools import combinations
from typing import Any

import numpy as np
from scipy import stats

R_BALL = 28.575          # mm
G = 9.81
MU = 0.2                 # sliding friction of the stop model (the page's section 04)
TIP_FACTOR = 0.76        # rounded tip: the contact point lies closer to the centre than the shaft line
BLOCKS = ("afollow", "dfollow", "stop", "dstop", "adraw", "ddraw")                # the order of the page's table
SHORT = {"reached": 0, "short 1": 1, "short 2": 2, "short 3": 3, "no draw": 4}    # long draw: diamonds short of the cushion

Shot = dict[str, Any]


def fin(x: Any) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def col(shots: list[Shot], key: str) -> np.ndarray:
    return np.array([s[key] if fin(s.get(key)) else np.nan for s in shots], float)


def spearman(x: np.ndarray, y: np.ndarray) -> str:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4:
        return f"n {int(ok.sum())}: too few"
    r = stats.spearmanr(x[ok], y[ok])
    return f"rho {r[0]:+.2f} (p {r[1]:.2g}, n {int(ok.sum())})"


def t_half_width(sd: float, n: int) -> float:
    """Half width of the 95% interval of a mean from n values, Student's t."""
    return float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n))


def sd_interval(sd: float, n: int) -> tuple[float, float]:
    """95% interval of a standard deviation estimated from n values of a normal variable (chi-square)."""
    return (sd * math.sqrt((n - 1) / stats.chi2.ppf(0.975, n - 1)), sd * math.sqrt((n - 1) / stats.chi2.ppf(0.025, n - 1)))


def follows_set(shots: list[Shot]) -> tuple[int, float, tuple[float, float], float, float]:
    """How far the contact height follows the set height on the shots that have both: n, r, the 95% interval of r
    (Fisher's z), and the least-squares slope of contact against set (mm per mm) with its standard error."""
    q = [s for s in shots if fin(s.get("addr")) and fin(s.get("contact"))]
    fit = stats.linregress(col(q, "addr"), col(q, "contact"))
    z, half = math.atanh(fit.rvalue), 1.96 / math.sqrt(len(q) - 3)
    return len(q), float(fit.rvalue), (math.tanh(z - half), math.tanh(z + half)), float(fit.slope), float(fit.stderr)


def stop_line_mm(v: float, dist: float) -> float:
    """Tip offset below centre at which the backspin lasts exactly dist metres at ball speed v."""
    k = dist * MU * G / (v * v)
    return (1 - math.sqrt(1 - 2 * k)) / TIP_FACTOR * R_BALL


def shares(mean: float, sd: float, lo: float, hi: float) -> tuple[float, float, float]:
    """Forward, stopped, back: shares of a normal scatter of contact heights against the stop window lo..hi."""
    f, b = phi((lo - mean) / sd), 1 - phi((hi - mean) / sd)
    return 100 * f, 100 * (1 - f - b), 100 * b


def long_stop(d1: dict[str, Any]) -> None:
    shots: list[Shot] = d1["shots"]
    st = d1["stats"]
    dist = 0.578
    hit = [s for s in shots if fin(s["contact"])]
    both = [s for s in hit if fin(s["addr"])]
    unt = [(s["n"], s.get("contact_untrusted")) for s in shots if not fin(s["contact"])]
    rise = col(both, "addr") - col(both, "contact")
    con = col(hit, "contact")
    print("== 04 long stop")
    print(f"  shots {len(shots)}; with a contact height {len(hit)}; with set and contact {len(both)}; no trusted contact height: {unt or 'none'}")
    print(f"  rise {rise.mean():.2f} +- {rise.std(ddof=1):.2f} mm (n {len(rise)}), smallest {rise.min():.1f}, largest {rise.max():.1f};"
          f" 95% of the mean: +-{t_half_width(rise.std(ddof=1), len(rise)):.2f} (t), +-{1.96 * rise.std(ddof=1) / math.sqrt(len(rise)):.2f} (1.96 se)")
    print(f"  those {len(both)} shots: set {col(both, 'addr').mean():.2f}, contact {col(both, 'contact').mean():.2f} mm below centre")
    sd = con.std(ddof=1)
    lo_sd, hi_sd = sd_interval(sd, len(con))
    print(f"  all {len(con)} contact heights: mean {con.mean():.2f}, SD {sd:.2f} mm (95% interval of the SD {lo_sd:.2f} to {hi_sd:.2f})")
    fwd, rest = [s for s in hit if s["group"] == "forward"], [s for s in hit if s["group"] != "forward"]
    print(f"  forward {len(fwd)} shots at {col(fwd, 'contact').mean():.2f} mm, the other {len(rest)} at {col(rest, 'contact').mean():.2f} mm;"
          f" permutation p {st['perm_p']} over {st.get('perm_n', math.comb(len(hit), len(rest)))} splits; AUC of the backspin distance {st['auc_d']}, of the height {st['auc_h']}")
    fits, misfits = 0, []
    for s in hit:
        margin = s["contact"] - stop_line_mm(s["v"], dist)                       # + = on the draw side of the stop line
        if (s["d_spin"] < dist) == (s["group"] == "forward"):
            fits += 1
        else:
            misfits.append(f"shot {s['n']} ({s['call']}, {margin:+.1f} mm from the line)")
    print(f"  stop line sorts {fits} of {len(hit)} calls; not: {', '.join(misfits) or 'none'}")
    stopped = col([s for s in hit if s["group"] == "stopped"], "contact")
    lo, hi = float(stopped.min()), float(stopped.max())
    sd1, now = round(sd, 1), round(float(con.mean()), 1)                         # the chart p-cap rounds both like this
    print(f"  the {len(stopped)} stopped shots: {lo:.1f} to {hi:.1f} mm low, a window of {hi - lo:.1f} mm; C_p = {hi - lo:.1f} / (6 x {sd1}) = {(hi - lo) / (6 * sd1):.2f}"
          f" (unrounded {(hi - lo) / (6 * sd):.3f})")
    for label, m in (("today", now), ("set 2 mm lower", round(now + 2, 1)), ("best average", (lo + hi) / 2)):
        f, s_, b = shares(m, sd1, lo, hi)
        print(f"  model at {m:.2f} mm ({label}), scatter {sd1}: forward {f:.0f}%, stopped {s_:.0f}%, back {b:.0f}%")
    print(f"  with 1 mm scatter the best stopped share is {shares((lo + hi) / 2, 1.0, lo, hi)[1]:.0f}%")
    n, r, (r_lo, r_hi), slope, se = follows_set(shots)
    tq = float(stats.t.ppf(0.975, n - 2))
    print(f"  contact height against set height: r {r:+.2f} ({r_lo:+.2f} to {r_hi:+.2f}), r^2 {r * r:.2f}, slope {slope:.2f} +- {se:.2f} mm per mm"
          f" (95% {slope - tq * se:.2f} to {slope + tq * se:.2f}), n {n}")
    m = now + 2 * slope
    f, s_, b = shares(m, sd1, lo, hi)
    print(f"  model at {m:.2f} mm (set 2 mm lower, the hit following by that slope: {2 * slope:.1f} mm), scatter {sd1}: forward {f:.0f}%, stopped {s_:.0f}%, back {b:.0f}%")
    first_test(sum(s["group"] == "forward" for s in shots), len(shots),
               {"one for one": shares(round(now + 2, 1), sd1, lo, hi)[0] / 100, "by the slope": f / 100, "nothing changed": shares(now, sd1, lo, hi)[0] / 100},
               moved="by the slope", same="nothing changed", sd=sd, n_today=len(con), shifts={"one for one": 2.0, "by the slope": 2 * slope})
    rate = st["rate_mean"]
    print(f"  still rising at {rate} mm per ms at contact: 4 ms is {4 * rate:.2f} mm, the window is crossed in {(hi - lo) / rate:.0f} ms")
    calls = {g: sum(s["group"] == g for s in shots) for g in ("forward", "stopped", "back")}
    print(f"  calls of all {len(shots)}: {calls}")


def first_test(forward_today: int, n: int, scenarios: dict[str, float], moved: str, same: str,
               sd: float, n_today: int, shifts: dict[str, float]) -> None:
    """The first test (the same long stop, set 2 mm lower, n shots).

    The count at the table: how few forward rolls it takes to call the change real against today's count (Fisher's
    exact test, one-sided), how often each scenario's forward share gives that few, how many it takes to say the hit
    did not move (fewer than 5% of blocks under the scenario `moved`), and what each count in between is worth as
    evidence (the likelihood ratio of `moved` against `same`).

    The measurement from the video: the block's mean contact height against today's, with today's scatter sd on both
    sides: the standard error of the difference, the power of a one-sided t-test at 5% for each expected shift, and
    how well one block tells the shifts apart."""
    p_of = {k: float(stats.fisher_exact([[forward_today, n - forward_today], [k, n - k]], alternative="greater")[1]) for k in range(n + 1)}
    limit = max(k for k, p in p_of.items() if p < 0.05)
    print(f"  first test, {n} shots against today's {forward_today} forward of {n}: Fisher's exact test, one-sided, p = "
          + ", ".join(f"{p_of[k]:.3f} at {k} forward" for k in range(max(limit - 1, 0), limit + 3)) + f"; so {limit} or fewer forward calls it")
    for name, share in scenarios.items():
        print(f"    forward share {100 * share:.0f}% ({name}): {n * share:.1f} forward expected, {limit} or fewer in {100 * stats.binom.cdf(limit, n, share):.0f}% of blocks")
    upper = min(k for k in range(n + 1) if stats.binom.sf(k - 1, n, scenarios[moved]) < 0.05)
    print(f"    {upper} or more forward: {100 * stats.binom.sf(upper - 1, n, scenarios[moved]):.0f}% of blocks under '{moved}', "
          f"{100 * stats.binom.sf(upper - 1, n, scenarios[same]):.0f}% under '{same}'")
    print(f"    likelihood of a count under '{moved}' over '{same}': "
          + ", ".join(f"{k} forward {stats.binom.pmf(k, n, scenarios[moved]) / stats.binom.pmf(k, n, scenarios[same]):.2g}" for k in range(limit, upper + 1)))
    se = sd * math.sqrt(1 / n_today + 1 / n)
    df = n_today + n - 2
    crit = float(stats.t.ppf(0.95, df))
    print(f"    from the video: mean contact height of {n} shots against today's {n_today}, scatter {sd:.2f} mm on both: the difference is known to "
          f"{se:.2f} mm (one block's mean to {sd / math.sqrt(n):.2f}); a move of 2 mm at the set position is then known to {se / 2:.2f} mm per mm")
    for name, shift in shifts.items():
        print(f"      shift {shift:.2f} mm ({name}): {shift / se:.1f} standard errors, one-sided t-test at 5% finds it in {100 * stats.nct.sf(crit, df, shift / se):.0f}% of blocks")
    a, b = list(shifts.values())[:2]
    print(f"      the two shifts differ by {abs(a - b):.2f} mm, {abs(a - b) / se:.1f} standard errors: one block does not tell them apart")


def blocks(d1: dict[str, Any], d2: dict[str, Any], adraw_out: list[Shot] | None) -> None:
    var, summ, names = d2["var"], d2["summ"], d2["names"]
    print("== 05 six shot types (set and contact in mm below centre, so a follow is negative)")
    total = 0
    for b in BLOCKS:
        v = var[b]
        total += v["n"]
        th = t_half_width(v["rise_sd"], v["n"])
        steadier = "set" if v["addr_sd"] < v["rise_sd"] else "rise"
        print(f"  {names[b]:19s} n {v['n']:2d}  ball {summ[b]['v']:.2f} m/s  set {v['addr']:6.2f}  contact {v['contact']:6.2f} ({abs(v['contact']) / R_BALL:.2f} R)"
              f"  rise {v['rise']:5.2f} +- {v['rise_sd']:.2f}  95% of the mean {v['rise'] - th:.1f} to {v['rise'] + th:.1f} (t; 1.96 se gives +-{v['rise_ci']:.2f})"
              f"  SD set {v['addr_sd']:.2f} rise {v['rise_sd']:.2f} contact {v['contact_sd']:.2f} (independent: {math.hypot(v['addr_sd'], v['rise_sd']):.2f})"
              f"  r(set, rise) {v['r']:+.2f}  steadier: {steadier}")
    print(f"  shots with a set and a contact height: {total}")
    print("  contact height against set height (r, its 95% interval, slope +- se in mm per mm, n):")
    for b in BLOCKS:
        n, r, (r_lo, r_hi), slope, se = follows_set([s for s in d2["shots"] if s["block"] == b])
        print(f"    {names[b]:19s} r {r:+.2f} ({r_lo:+.2f} to {r_hi:+.2f})  slope {slope:5.2f} +- {se:.2f}  n {n:2d}   [1 - slope = {1 - slope:.2f};"
              f" r(set, rise) x SD rise / SD set = {var[b]['r'] * var[b]['rise_sd'] / var[b]['addr_sd']:.2f}]")
    for a_, b_ in (("stop", "dstop"),):
        t = stats.ttest_ind_from_stats(var[a_]["rise"], var[a_]["rise_sd"], var[a_]["n"], var[b_]["rise"], var[b_]["rise_sd"], var[b_]["n"], equal_var=False)
        print(f"  rise, {names[a_]} against {names[b_]}: {var[a_]['rise']:.2f} against {var[b_]['rise']:.2f} mm, Welch's t {t.statistic:.2f}, p {t.pvalue:.2g} (two-sided)")
    a, dd = var["adraw"]["contact"], var["ddraw"]["contact"]
    print(f"  long draw hit {dd - a:.2f} mm higher than side-pocket draw ({a:.2f} against {dd:.2f}): {100 * (1 - a / dd):.0f}% less spin at equal speed")
    ds: list[Shot] = d1["dstop"]
    for call in sorted({s["call"] for s in ds}):
        q = [s for s in ds if s["call"] == call and fin(s["contact"])]
        print(f"  side-pocket stop, called {call}: {len(q)} shots, mean contact {col(q, 'contact').mean():.2f} mm low: " + ", ".join(f"{s['n']}: {s['contact']:.1f}" for s in q))
    for key, name in (("adraw", "long draw"), ("afollow", "slow follow")):
        q = d1[key]
        unt = [(s["n"], round(s["contact_untrusted"], 1)) for s in q if not fin(s["contact"]) and fin(s.get("contact_untrusted"))]
        at100 = [s["h"][int(np.argmin(np.abs(np.array(s["t_ms"]) + 100)))] for s in q if not (key == "adraw" and s["n"] == 11)]
        at100 = [h for h in at100 if fin(h)]
        print(f"  {name}: cue line 100 ms before contact {-np.mean(at100):.1f} mm below centre (mean of {len(at100)}); no trusted contact height: {unt or 'none'}")
    ad: list[Shot] = d1["adraw"]
    short = np.array([SHORT[s["call"]] for s in ad], float)
    print(f"  long draw, contact height against how short the draw came up: {spearman(col(ad, 'contact'), short)}; ball speed against it: {spearman(col(ad, 'v'), short)}")
    if adraw_out is not None:
        rr = col(adraw_out, "rise_rate")
        print(f"  long draw, still rising at {np.nanmean(rr):.3f} mm per ms at contact (mean of {int(np.isfinite(rr).sum())}, median {np.nanmedian(rr):.3f})")
    s2 = {(s["block"], s["n"]): s for s in d2["shots"]}
    rows = [(s2[("adraw", q["n"])], q) for q in ad if s2[("adraw", q["n"])].get("ok") and fin(q.get("dip")) and fin(s2[("adraw", q["n"])].get("contact"))]
    back, dip = np.array([s.get("back", np.nan) for s, _ in rows], float), np.array([q["dip"] for _, q in rows], float)
    butt, con = np.array([s["butt_top"] if fin(s.get("butt_top")) else np.nan for s, _ in rows], float), np.array([s["contact"] for s, _ in rows], float)
    print(f"  long draw, backswing length against depth of the dip: {spearman(back, dip)}; against the butt's rise at the top: {spearman(back, butt)};"
          f" depth of the dip against contact height: {spearman(dip, con)}")


def body_and_routine(d2: dict[str, Any]) -> None:
    shots: list[Shot] = d2["shots"]
    print("== 09 head movement at contact against tip rise, inside each block")
    for b, name in d2["names"].items():
        q = [s for s in shots if s["block"] == b and fin(s.get("addr")) and fin(s.get("contact"))]
        rise, head, sh = col(q, "addr") - col(q, "contact"), col(q, "head_c"), col(q, "sh_c")
        ok = np.isfinite(head) & (np.abs(head) < 120) & np.isfinite(sh)
        print(f"  {name:19s} head {spearman(head[ok], rise[ok])}; shoulder {spearman(sh[ok], rise[ok])}")
    print("== 03 the lead-up against how far a shot's contact height lay from its block's mean (in block SDs), all blocks pooled")
    rows = []
    for b in d2["names"]:
        q = [s for s in shots if s["block"] == b and s.get("ok") and fin(s.get("contact")) and fin(s.get("v"))]
        if len(q) < 3:
            continue
        c = col(q, "contact")
        dev = np.abs(c - c.mean()) / c.std(ddof=1)
        z = [(col(q, k) - col(q, k).mean()) / (col(q, k).std(ddof=1) or 1) for k in ("t_over", "n_warm", "set_pause")]
        rows += list(zip(dev, *z))
    arr = np.array(rows, float)
    for j, name in ((1, "seconds over the ball"), (2, "warm-up strokes"), (3, "pause before the final backswing")):
        print(f"  {name}: {spearman(arr[:, j], arr[:, 0])}")


def ratio_and_lever(d2: dict[str, Any]) -> None:
    rt, lv, arm = d2["ratio"], d2["lever"], d2["arm"]

    def curve(b: float) -> float:
        return (1 + rt["e"]) / (1 + rt["mr"] + 2.5 * (rt["k"] * b / R_BALL) ** 2)

    print("== 06 ball speed over cue speed against tip offset")
    print(f"  {len(rt['pts'])} shots, fitted e {rt['e']}, rank correlation {rt['spearman']} (p {rt['p']:.1g}); curve {curve(0):.2f} at centre, {curve(13):.2f} at 13 mm")
    # three decimals as saved: rounding a saved 1.315 once more would print 1.31 where the mean of the shots is 1.3152
    print("  by block (mean, SD, n): " + ", ".join(f"{d2['names'][b]} {v[0]:.3f} +- {v[1]:.3f} ({v[2]})" for b, v in rt["by"].items()))
    print("== 04 the lever")
    print(f"  tip rise against band drop: slope {lv['slope']} +- {lv['se']}, intercept {lv['intercept']} mm, r {lv['r']}, {len(lv['pts'])} shots;"
          f" rigid lever {lv['geo']} (middle half {lv['geo_q'][0]} to {lv['geo_q'][1]}); slope minus rigid lever = {(lv['slope'] - lv['geo']) / lv['se']:.1f} se")
    g = arm["lever_grip"]
    print(f"  tip rise against the drop of the cue's axis at the grip: slope {g['slope']:.2f} ({g['slope_ci'][0]:.2f} to {g['slope_ci'][1]:.2f}),"
          f" intercept {g['intercept']:.1f} mm ({g['intercept_ci'][0]:.1f} to {g['intercept_ci'][1]:.1f}), r {g['r']:.2f}, {g['n']} shots")
    f = arm["fit"]
    within = ", ".join(f"{d2['names'][b]} {w['r']:+.2f} (n {w['n']})" for b, w in f["within"].items())
    print(f"== 05 tip rise against elbow movement at contact: r {f['r']:.2f}, Spearman {f['spearman']:.2f}, {f['n']} shots; slope {f['slope']:.2f}"
          f" ({f['slope_ci'][0]:.2f} to {f['slope_ci'][1]:.2f}) mm per mm; intercept {f['intercept']:.1f} ({f['intercept_ci'][0]:.1f} to {f['intercept_ci'][1]:.1f}) mm")
    print(f"  inside each block: {within}")
    ab = arm["blocks"]
    print("  tip rise on the shots of the arm table, median (middle half): " + ", ".join(
        f"{d2['names'][b]} {ab[b]['rise']['med']:.1f} ({ab[b]['rise']['q1']:.1f} to {ab[b]['rise']['q3']:.1f}; n {ab[b]['rise']['n']})" for b in BLOCKS))


def bridge_at_d(d2: dict[str, Any], side_extra: list[Shot] | None) -> None:
    """The bridge on the side-pocket shots (position D) against the long shots (position A), and how much of a
    smaller rise the shorter lever accounts for (sections 05 and 07 of the page).

    The lever's share. A rigid cue that turns about the bridge lifts the tip by g * drop, where g is the lever ratio
    (pivot to ball over band to pivot) and drop is how far the band came down. Between two blocks the difference of
    g * drop splits exactly into (g1 - g2) * (drop1 + drop2) / 2, the lever's share, and (g1 + g2) / 2 * (drop1 - drop2),
    the share of the drop."""
    print("== 07 the bridge at position D against position A")
    if side_extra is None:
        print("  out/side_extra.json is not there: no per-shot pivots")
    else:
        piv = {b: np.array([q["bridge_to_ball"] for q in side_extra if q["block"] == b and q.get("ok") and fin(q.get("bridge_to_ball"))]) for b in BLOCKS}
        a, d = (np.concatenate([piv[b] for b in g]) for g in (("stop", "adraw", "afollow"), ("dstop", "dfollow", "ddraw")))
        u = stats.mannwhitneyu(a, d, alternative="two-sided")
        print(f"  pivot to ball, every shot: A median {np.median(a):.0f} mm (n {len(a)}), D median {np.median(d):.0f} mm (n {len(d)}); Mann-Whitney p {u.pvalue:.2g}")
        for b in ("dstop", "dfollow", "ddraw"):
            u = stats.mannwhitneyu(a, piv[b], alternative="two-sided")
            print(f"    {d2['names'][b]:19s} median {np.median(piv[b]):.0f} mm (n {len(piv[b])}), {np.median(a) - np.median(piv[b]):.0f} mm shorter than A; p {u.pvalue:.2g}")
    pts = d2["lever"]["pts"]
    for long_b, side_b in (("stop", "dstop"), ("adraw", "ddraw")):
        x, y = ([q for q in pts if q["block"] == b] for b in (long_b, side_b))
        rise, drop = (np.mean([q["rise"] for q in x]), np.mean([q["rise"] for q in y])), (np.mean([q["drop"] for q in x]), np.mean([q["drop"] for q in y]))
        print(f"  {d2['names'][long_b]} against {d2['names'][side_b]} ({len(x)} and {len(y)} shots of the lever chart): rise {rise[0]:.2f} and {rise[1]:.2f} mm"
              f" (difference {rise[0] - rise[1]:.2f}), band drop {drop[0]:.2f} and {drop[1]:.2f} mm")
        for name, f in (("mean", np.mean), ("median", np.median)):
            g = (float(f([q["geo"] for q in x])), float(f([q["geo"] for q in y])))
            lever, by_drop = (g[0] - g[1]) * (drop[0] + drop[1]) / 2, (g[0] + g[1]) / 2 * (drop[0] - drop[1])
            print(f"    lever ratio, {name} of the shots: {g[0]:.3f} and {g[1]:.3f}; rigid lever {g[0] * drop[0]:.2f} and {g[1] * drop[1]:.2f} mm;"
                  f" of their difference the lever accounts for {lever:.2f} mm and the drop for {by_drop:.2f} mm")


def after_the_hit(d2: dict[str, Any]) -> None:
    """The cue's line around the hit and the check against the speed ratio (section 15 of the page). Only a run with
    the reading that leaves the frames after the hit out saves these."""
    k, chk = d2.get("kick"), d2["ratio"].get("check")
    if k is None or chk is None:
        print("== 15 the cue after the hit: not in this run's data (the run read the contact height the first way)")
        return
    print(f"== 15 the cue after the hit: {k['n_lines']} shots whose frames before contact lie on a line")
    for b in k["bins"]:
        print(f"  {b['lo']:6.2f} to {b['hi']:5.2f} ms: median {b['median']:+.2f} mm (middle half {b['q1']:+.2f} to {b['q3']:+.2f}), {b['n']} frames, {b['away']} away from centre, {b['toward']} toward")
    f, r = k["fit"], k["rank"]
    print(f"  first frame after contact: {k['first']['away']} of {k['first']['n']} away from centre, sign test p {k['first']['p']:.1g}")
    print(f"  distance 2 to 8 ms after contact, {len(k['shots'])} shots: rank correlation with u {r['u'][0]:+.2f} (p {r['u'][1]:.1g}), with the offset {r['offset'][0]:+.2f} (p {r['offset'][1]:.1g}),"
          f" with ball speed {r['v'][0]:+.2f} (p {r['v'][1]:.2g}); fit {f['intercept']:+.2f} (+-{f['intercept_se']:.2f}) mm + {f['slope']:.2f} (+-{f['slope_se']:.2f}) mm per m/s")
    for b, q in k["by_block"].items():
        inside = "" if q["rho"] is None else f"; inside the block rho {q['rho']:+.2f} (p {q['p']:.2g})"
        print(f"    {d2['names'][b]:19s} n {q['n']:2d}, u {q['u_lo']:.2f} to {q['u_hi']:.2f} m/s, mean distance from the fit {q['residual']:+.2f} +- {q['residual_se']:.2f} mm{inside}")
    print(f"  first reading minus corrected, away from centre: median {k['late']['median']} mm on the {k['late']['n']} shots with a frame at or after the contact time among its frames,"
          f" {k['other']['median']} mm on the other {k['other']['n']}")
    print(f"  left in the corrected reading by the last half frame before contact: median {k['left']['median']} mm on {k['left']['n']} shots, {k['left']['away']} away from centre, Wilcoxon p {k['left']['p']:.2g}")
    for name, c in chk.items():
        print(f"  speed ratio against |height|, {name} ({c['n']} shots): first reading {c['rho_first']:+.3f}, corrected {c['rho_proposed']:+.3f}, between the two {c['rho_between']:.3f};"
              f" Steiger Z {c['z']:.2f}, p {c['p']:.2g}; bootstrap of the difference {c['boot_median']:+.3f} ({c['boot_lo']:+.3f} to {c['boot_hi']:+.3f}), corrected stronger in {100 * c['boot_share']:.0f}%")


def check_permutation(d1: dict[str, Any]) -> None:
    """The exact permutation test again, as a check on the saved p: every way to pick the non-forward shots."""
    hit = [s for s in d1["shots"] if fin(s["contact"])]
    c = col(hit, "contact")
    rest = np.array([s["group"] != "forward" for s in hit])
    k, seen = int(rest.sum()), c[rest].mean() - c[~rest].mean()
    n_at_least = total = 0
    for pick in combinations(range(len(c)), k):
        m = np.zeros(len(c), bool)
        m[list(pick)] = True
        total += 1
        n_at_least += c[m].mean() - c[~m].mean() >= seen - 1e-12
    print(f"  check: gap {seen:.2f} mm; {n_at_least} of {total} splits give a gap at least that large, p = {n_at_least / total:.3f} (one-sided)")


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("report", nargs="?", default=os.environ.get("STROKE_REPORT") or os.path.normpath(os.path.join(here, "..", "report")))
    ap.add_argument("--out", default=os.path.join(here, "out"), help="the run's out/ folder (for out/adraw.json and out/side_extra.json)")
    a = ap.parse_args()
    with open(os.path.join(a.report, "data.json")) as fh:
        d1: dict[str, Any] = json.load(fh)
    with open(os.path.join(a.report, "data2.json")) as fh:
        d2: dict[str, Any] = json.load(fh)
    adraw_out = side_extra = None
    if os.path.exists(os.path.join(a.out, "adraw.json")):
        with open(os.path.join(a.out, "adraw.json")) as fh:
            adraw_out = json.load(fh)
    if os.path.exists(os.path.join(a.out, "side_extra.json")):
        with open(os.path.join(a.out, "side_extra.json")) as fh:
            side_extra = json.load(fh)
    reading = d1["shots"][0].get("contact_reading") or ("before_hit" if "contact_ok" in d1["shots"][0] else "first")
    print(f"report folder {a.report}; tip height at contact read as: {reading}")
    long_stop(d1)
    check_permutation(d1)
    blocks(d1, d2, adraw_out)
    body_and_routine(d2)
    ratio_and_lever(d2)
    bridge_at_d(d2, side_extra)
    after_the_hit(d2)


if __name__ == "__main__":
    main()
