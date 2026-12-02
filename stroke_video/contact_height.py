"""Side views: the height of the cue's line at the cue ball at the moment of contact ("tip height at contact").

One shot is given by h, the height of the cue's line at the ball's centre in every frame (mm, + above centre), by c,
the first frame in which the ball has moved, and by cs, the contact time as a frame number with a fraction
(analyze.contact_frame returns c and cs).

The report was first published with `first_reading`. `reading`, called the proposed reading throughout this file,
replaced it on 2026-11-30: the published numbers are its numbers, and block.py and stop_table.py use it unless a run is
started with STROKE_CONTACT_READING=first (settings.CONTACT_READING). With it they save beside each height how many
frames lay on the line (`saved_fields`).

  python contact_height.py [out folder]            the two readings side by side on a run's saved tracks
  python contact_height.py <out folder> <another>  how far each reading moves between two runs of the same shots

The reading the report was first made with (`first_reading`; block.py, stop_table.py) is a least-squares line through the 8
frames c-8 .. c-1, read at cs. Two things weigh on it.

1. A frame after the hit. cs lies up to 0.65 frame before frame c-1. On 26 of the 70 shots of 2026-11-28 frame c-1 was
   taken after the contact time, and after the hit the cue's line lies farther from the ball's centre. Against the
   line through the frames a full frame or more before contact (64 shots have such a line; side-pocket follow 3, where
   the camera zoomed, is left out of this part) it lies, at the median, 0.5 mm farther out in the first quarter frame
   after contact, 1.5 mm in the second quarter, 2.4 mm from half a frame to one frame, 3.0 mm from one to two frames
   and 1.8 mm from two to three. In the first frame after contact it lies away from the centre on 59 of the 64 shots
   (sign test p = 9e-13): lower on stop and draw shots, higher on follow shots. The last half frame before cs already
   shows 0.3 mm (30 of 37 frames away). That fits too: cs is where the ball's later straight movement points back to,
   which is the middle of the push, not its start. The proposed reading uses those frames, so a little of the push
   is left in it: on the 35 trusted shots with a frame in that last half frame it lies 0.12 mm farther from the centre
   at the median than the same line without that frame (24 of 35, Wilcoxon p = 0.005; `kick_summary`, key "left").

   This is the hit itself. A hit at the offset b gives the ball the speed v and the spin w = 5 v b / (2 R^2), so by the
   time the tip leaves, the ball's surface under the tip moves across the cue's line, away from the centre, at
   u = w R cos(t) with sin(t) = b / R: 2.8 m/s on the long draw (4 m/s, 8.4 mm). A tip that does not slip is carried
   along for the 1 to 2 ms that the contact lasts (drdavepoolinfo.com/faq/cue-tip/contact-time/). The distance
   measured half a frame to two frames after contact follows u: rank correlation +0.78 over 61 shots (p = 1e-13),
   against +0.62 with the offset alone and +0.10 with the ball's speed alone. It grows by 1.6 mm per m/s of u (+-0.2),
   which is the cue's front end moving at u for 1.6 ms, and nothing is left over at u = 0 (0.0 +-0.3 mm).
   `kick_summary` gives these numbers, and export2.py saves them for the report's charts.

   u is not the whole of it. Four blocks lie on that line within 0.1 mm on average, but the long draws lie 1.1 mm
   above it (+-0.3) and the side-pocket draws 1.3 mm below (+-0.4), although the side-pocket draws have the larger u.
   The two differ in camera position, bridge length (373 against 329 mm from pivot to ball) and offset (0.29 against
   0.45 of the radius), which one session cannot separate. Inside a block the distance follows u where u varies
   enough: rank correlation +0.71 on the long stop, +0.83 on the long draw, +0.74 on the side-pocket stop.

   A least-squares line through 8 evenly spaced frames, read at the place x0 (frames 1 .. 8), gives its last frame the
   weight 1/8 + (x0 - 4.5) * 3.5 / 42: 5/12 at the last frame itself and 0.36 when the contact time lies 0.65 frame
   before it. So the first reading takes over about 0.4 of that frame's distance. On the 26 shots it lies 0.51 mm
   farther from the centre than the proposed reading at the median, on the other 43 shots (side-pocket follow 3 left
   out) 0.03 mm.

   A measurement that does not come from the cue's line leans the same way, without settling it. The ball's speed
   over the cue's speed falls as the hit moves away from centre, so it should follow |height|. Its rank correlation
   with the proposed heights is -0.72 against -0.69 with the first reading's on the 54 shots with a trusted height
   (Steiger's test p = 0.18; the proposed reading is the stronger in 90% of bootstrap resamples) and -0.72 against
   -0.67 on all 57 shots with both speeds (p = 0.05; 95%). `against_outside` gives these numbers, and export2.py saves
   them as ratio.check of data2.json.

2. A bad frame among the 8. A least-squares line follows it.

The proposed reading (`reading`) is a Theil-Sen line through the last 8 frames that lie before cs, read at cs. Its
slope is the median of the slopes between all pairs of frames and its level the median of what is left, so two bad
frames of 8 cannot carry it away (they are in 13 of the 28 pairs). With plain noise it costs little: 10 percent more
scatter than least squares on the same frames, and 30 to 35 percent more when frame c-1 is left out, because the line
is then read one frame beyond its last frame (test_contact_height.py). A shot with fewer than 6 of its frames within
1 mm of the line has no trustworthy height by any line: long stop 2 and 5, slow follow 1, 3 and 7.

What it changes on the saved run, block medians, first / proposed:

                        contact, mm below centre      tip rise, mm
  long stop                  2.31 /  2.37             6.24 / 6.25
  side-pocket stop           4.66 /  4.27             4.03 / 4.32
  side-pocket follow        -8.91 / -7.89             5.86 / 5.36
  side-pocket draw          12.75 / 12.39             0.07 / 0.14
  long draw                  8.42 /  8.30             2.93 / 3.13
  slow follow              -10.52 / -9.38             6.96 / 6.57

The proposed values scatter less within every block (1.1 to 2.1 mm against 1.5 to 2.7 mm, as 1.4826 x the median
distance from the block's median). The two readings differ by more than 0.5 mm on 22 shots and by more than 1 mm on 8.
How well a line predicts at all: on frames well before the hit, a line through 8 frames gives the next frame's height
to 0.38 mm at the median on the 65 trusted shots. That puts the uncertainty of one shot's reading at about 0.35 mm
(one standard deviation), and more where frames are bad.

Limits. cs comes from the ball's movement and is itself uncertain by a fraction of a frame. The cue's line is fitted
along the shaft and read at the ball: it is not the tip, and a shaft that bends is followed only in part. That the
distance after the hit is the cue carried by the ball is supported by its timing, its direction and its size. It is
not proven: an effect of the tracking when the cue reaches the ball is not excluded.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

FRAMES = 8                # frames in a line, as in the first reading
LOOK_BACK = 12            # the frames are taken from this many frames before c (some can be missing)
MIN_FRAMES = 4            # fewer frames give no reading, as in the first reading
NEAR_MM = 1.0             # a frame within this distance of the line lies on it
MIN_NEAR = 6              # with fewer frames on the line the shot has no trustworthy contact height
BALL_RADIUS_MM = 28.575
BLOCKS = {"stop": "long stop", "dstop": "side-pocket stop", "dfollow": "side-pocket follow",
          "ddraw": "side-pocket draw", "adraw": "long draw", "afollow": "slow follow"}


@dataclass(frozen=True)
class Reading:
    """The cue line's height at contact, from the frames before the hit."""

    height: float         # mm above the ball's centre at the contact time (the report gives -height: mm below centre)
    slope: float          # mm per frame
    frames: int           # frames in the line
    near: int             # of them within NEAR_MM of the line
    spread: float         # 1.4826 x the median distance of the frames from the line, mm

    @property
    def ok(self) -> bool:
        """False when too few frames lie on the line for the height to be trusted."""
        return self.near >= MIN_NEAR


@dataclass(frozen=True)
class Shot:
    """One saved side-view shot."""

    block: str
    n: int
    h: np.ndarray         # mm above centre, per frame
    c: int
    cs: float
    addr: float | None    # mm below centre at the set position, as the run saved it
    v: float | None       # cue-ball speed, m/s


def theil_sen(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Slope and level of the Theil-Sen line: the median of the slopes between all pairs of points, then the median of
    y - slope * x."""
    i, j = np.triu_indices(len(x), 1)
    slope = float(np.median((y[j] - y[i]) / (x[j] - x[i])))
    return slope, float(np.median(y - slope * x))


def first_reading(h: np.ndarray, c: int, cs: float) -> float | None:
    """The reading the report was made with: least squares through the frames c-8 .. c-1, read at cs. In mm above
    centre (block.py and stop_table.py store the negative)."""
    kk = np.arange(c - FRAMES, c)
    ok = np.isfinite(h[kk])
    if ok.sum() < MIN_FRAMES:
        return None
    return float(np.polyval(np.polyfit(kk[ok], h[kk][ok], 1), cs))


def late_frames(h: np.ndarray, c: int, cs: float) -> int:
    """How many of the frames of the first reading (c-8 .. c-1, those with a height) were taken at or after the
    contact time."""
    kk = np.arange(c - FRAMES, c)
    return int((kk[np.isfinite(h[kk])] >= cs).sum())


def frames_before(h: np.ndarray, c: int, cs: float, gap: float = 0.0) -> np.ndarray:
    """The last FRAMES frames with a height that lie more than `gap` frames before the contact time."""
    kk = np.arange(max(0, c - LOOK_BACK), c)
    return kk[(kk < cs - gap) & np.isfinite(h[kk])][-FRAMES:]


def reading(h: np.ndarray, c: int, cs: float) -> Reading | None:
    """The proposed reading: a Theil-Sen line through the last 8 frames before the contact time, read at cs."""
    kk = frames_before(h, c, cs)
    if len(kk) < MIN_FRAMES:
        return None
    x, y = kk.astype(float), h[kk]
    slope, level = theil_sen(x, y)
    off = np.abs(y - (slope * x + level))
    return Reading(slope * cs + level, slope, len(x), int((off <= NEAR_MM).sum()), 1.4826 * float(np.median(off)))


def saved_fields(r: Reading | None, first_mm_below: float | None) -> dict[str, object]:
    """What a run with the reading before_hit (the default) saves beside a shot's contact height: the reading's
    name, the first reading for comparison (mm below centre), the frames in the line, how many of them lie within
    NEAR_MM of it, whether the height can be trusted, and, when it cannot, the height the line gives all the same
    (mm below centre)."""
    return {"contact_reading": "before_hit", "contact_first": first_mm_below, "contact_frames": 0 if r is None else r.frames,
            "contact_near": 0 if r is None else r.near, "contact_ok": bool(r is not None and r.ok),
            "contact_untrusted": None if r is None or r.ok else -r.height}


def for_the_run(r: Reading | None, untrusted: str = "leave_out") -> Reading | None:
    """The reading a run saves as the shot's contact height: none when the shot has no line, and none when the line
    cannot be trusted, unless the run keeps such shots (settings.CONTACT_UNTRUSTED = "keep")."""
    return r if r is not None and (r.ok or untrusted == "keep") else None


def last_frame_before(cs: float) -> int:
    """The last frame taken before the contact time. On 28 of the 70 shots of 2026-11-28 this is one frame earlier than
    c-1, the last frame in which the ball has not moved yet."""
    return int(np.ceil(cs)) - 1


def line_at_contact(line: np.ndarray, h: np.ndarray, c: int, cs: float, ball: tuple[float, float], px_per_mm: float,
                    below_mm: float) -> tuple[float, float] | None:
    """For a picture: the cue's line at the contact time as slope and intercept in image pixels (y = slope * x +
    intercept, y downwards). Its direction comes from a Theil-Sen line through the cue's slope in the frames the
    height is read on (`line[:, 0]`), and it is placed so that it passes `below_mm` mm below the ball's centre, which is
    the height the run saved, so that the picture and the number are the same thing. None with too few frames."""
    kk = frames_before(h, c, cs)
    if len(kk) < MIN_FRAMES:
        return None
    slope, level = theil_sen(kk.astype(float), line[kk, 0])
    a = slope * cs + level
    return a, ball[1] + below_mm * float(np.hypot(a, 1)) * px_per_mm - a * ball[0]


def next_frame_errors(h: np.ndarray, c: int) -> list[float]:
    """How well a line predicts, on frames well before the hit: for each frame k from c-12 to c-4, the height the
    Theil-Sen line through the 8 frames before k gives for frame k, minus the height measured in frame k (mm)."""
    errors = []
    for k in range(c - 12, c - 3):
        kk = np.arange(k - FRAMES, k)
        if k - FRAMES >= 0 and np.isfinite(h[kk]).all() and np.isfinite(h[k]):
            slope, level = theil_sen(kk.astype(float), h[kk])
            errors.append(slope * k + level - float(h[k]))
    return errors


def after_the_hit(h: np.ndarray, c: int, cs: float) -> list[tuple[float, float]]:
    """For the frames from one frame before contact to c+2: (time after contact in frames, distance of the cue's line
    from the line before contact in mm, + = away from the ball's centre). The line before contact goes through the
    frames a full frame or more before cs, so none of the frames returned helped to make it. Empty when the frames
    before contact do not lie on a line."""
    kk = frames_before(h, c, cs, gap=1.0)
    if len(kk) < MIN_NEAR:
        return []
    x, y = kk.astype(float), h[kk]
    slope, level = theil_sen(x, y)
    if 1.4826 * float(np.median(np.abs(y - (slope * x + level)))) > NEAR_MM:
        return []
    side = float(np.sign(slope * cs + level))
    return [(k - cs, float(h[k] - (slope * k + level)) * side)
            for k in range(c - 3, min(c + 3, len(h))) if k - cs > -1.0 and np.isfinite(h[k])]


def surface_speed(v: float, offset_mm: float) -> float:
    """Sideways speed of the ball's surface at the tip when the tip leaves, in m/s: a hit at the offset b gives the ball
    the spin w = 5 v b / (2 R^2), and the point of the surface under the tip moves across the cue's line at
    w R cos(t) with sin(t) = b / R."""
    x = min(abs(offset_mm) / BALL_RADIUS_MM, 1.0)
    return 2.5 * v * x * float(np.sqrt(1 - x * x))


def rank_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman's rank correlation: the correlation of the ranks, with tied values sharing their mean rank."""
    from scipy import stats

    return float(np.corrcoef(stats.rankdata(x), stats.rankdata(y))[0, 1])


def steiger_z(r_a: float, r_b: float, r_ab: float, n: int) -> tuple[float, float]:
    """Steiger's (1980, Psychological Bulletin 87, 245-251) test of two correlations that share one variable and come
    from the same n cases: r_a = cor(y, a), r_b = cor(y, b), r_ab = cor(a, b). Returns Z (+ when r_a is the larger) and
    its two-sided p. With z = atanh(r) and r the mean of r_a and r_b,

        Z = (z_a - z_b) * sqrt((n - 3) / (2 - 2 c)),   c = (r_ab (1 - 2 r^2) - r^2 (1 - 2 r^2 - r_ab^2) / 2) / (1 - r^2)^2

    c is the correlation of z_a and z_b when the two population correlations are equal. Made for Pearson correlations of
    normal data; with rank correlations it is an approximation, which is why `against_outside` adds a bootstrap."""
    from scipy import stats

    if r_a == r_b:
        return 0.0, 1.0
    r = (r_a + r_b) / 2
    c = (r_ab * (1 - 2 * r * r) - r * r * (1 - 2 * r * r - r_ab * r_ab) / 2) / (1 - r * r) ** 2
    z = float((np.arctanh(r_a) - np.arctanh(r_b)) * np.sqrt((n - 3) / (2 - 2 * c)))
    return z, float(2 * stats.norm.sf(abs(z)))


def against_outside(first: np.ndarray, proposed: np.ndarray, outside: np.ndarray, n_boot: int = 20000,
                    seed: int = 7) -> dict[str, float]:
    """Which of two sets of contact heights follows a measurement that does not come from the cue's line more closely.
    `first` and `proposed` are the heights of the same shots by the two readings (mm from centre, either sign) and
    `outside` is the other measurement of those shots (the ball's speed over the cue's speed).

      n             shots
      rho_first     rank correlation of |first| with outside
      rho_proposed  rank correlation of |proposed| with outside
      rho_between   rank correlation of |first| with |proposed|
      z, p          `steiger_z` of rho_proposed against rho_first (+ = the proposed reading correlates more positively)
      boot_median, boot_lo, boot_hi   rho_proposed - rho_first over n_boot resamples of the shots: median and the
                    middle 95%
      boot_share    share of the resamples in which |rho_proposed| is the larger
    """
    a, b, y = np.abs(np.asarray(first, float)), np.abs(np.asarray(proposed, float)), np.asarray(outside, float)
    r_a, r_b, r_ab = rank_correlation(a, y), rank_correlation(b, y), rank_correlation(a, b)
    z, p = steiger_z(r_b, r_a, r_ab, len(y))
    rng = np.random.default_rng(seed)
    diff, stronger = [], 0
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        ra, rb = rank_correlation(a[i], y[i]), rank_correlation(b[i], y[i])
        diff.append(rb - ra)
        stronger += abs(rb) > abs(ra)
    lo, mid, hi = np.percentile(diff, [2.5, 50, 97.5])
    return {"n": len(y), "rho_first": r_a, "rho_proposed": r_b, "rho_between": r_ab, "z": z, "p": p,
            "boot_median": float(mid), "boot_lo": float(lo), "boot_hi": float(hi), "boot_share": stronger / n_boot}


ZOOMED = {("dfollow", 3)}                     # the camera zoomed during this clip, so its heights in mm are not to be used
KICK_BINS = ((-1.0, -0.5), (-0.5, 0.0), (0.0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 3.0))   # frames after contact


def kick_summary(shots: list[Shot]) -> dict[str, Any]:
    """The cue's line in the frames around the hit against the line through the frames a full frame or more before
    contact: what `main` prints about it, and what the report's two charts of it draw (export2.py saves it as the key
    "kick" of data2.json in a run with the reading of this module). Times are in frames, distances in mm. The shots
    of ZOOMED are left out, as they are in the report.

      frames   one row per frame: block, n, t (time after contact), d (distance of the cue's line from the line before
               contact, + = away from the ball's centre)
      n_lines  shots whose frames before contact lie on a line (the others have no row)
      bins     for each stretch of KICK_BINS: lo, hi, n (frames), q1, median, q3 of d, and how many frames lie away
               from and toward the centre
      first    the first frame after contact of each shot: away (from the centre), n, and p of the sign test
      shots    one row per shot with a trusted contact height, a ball speed and a frame 0.5 to 2 frames after contact:
               block, n, offset (of the contact height from centre), v (ball speed, m/s), u (`surface_speed`, m/s),
               d (mean distance over those frames)
      rank     rank correlation of that d with offset, v and u, each as (value, p)
      fit      least-squares line of d against u: intercept, slope and their standard errors
      by_block for each block with at least 3 such shots: n, u_lo, u_hi (the range of u), residual and residual_se (mean
               distance of its shots from that line and its standard error), and rho, p (rank correlation of d with
               u inside the block; None with fewer than 4 shots)
      late     the shots with a frame at or after the contact time among the frames of the first reading (`late_frames`):
               n, and the median of first reading minus proposed reading (+ = the first lies farther from the centre)
      other    the same for the other shots
      left     what may be left of the push in the proposed reading: on the shots with a trusted height and a frame in
               the last half frame before the contact time, the proposed reading minus the same line without that
               frame (+ = farther from the centre): n, median, away, and p of Wilcoxon's signed-rank test
    """
    from scipy import stats

    shots = [s for s in shots if (s.block, s.n) not in ZOOMED]
    after = {(s.block, s.n): after_the_hit(s.h, s.c, s.cs) for s in shots}
    frames = [{"block": b, "n": n, "t": t, "d": x} for (b, n), rows in after.items() for t, x in rows]
    a = np.array([(f["t"], f["d"]) for f in frames])
    bins = []
    for lo, hi in KICK_BINS:
        x = a[(a[:, 0] >= lo) & (a[:, 0] < hi), 1]
        if len(x):
            q = np.percentile(x, [25, 50, 75])
            bins.append({"lo": lo, "hi": hi, "n": len(x), "q1": float(q[0]), "median": float(q[1]), "q3": float(q[2]),
                         "away": int((x > 0).sum()), "toward": int((x < 0).sum())})
    first = [next((x for t, x in rows if t >= 0), None) for rows in after.values()]
    first_d = np.array([x for x in first if x is not None])
    away = int((first_d > 0).sum())
    rows_u = []
    for s in shots:
        r = reading(s.h, s.c, s.cs)
        x = [x for t, x in after[(s.block, s.n)] if 0.5 <= t <= 2.0]
        if x and s.v is not None and r is not None and r.ok and first_reading(s.h, s.c, s.cs) is not None:
            rows_u.append({"block": s.block, "n": s.n, "offset": abs(r.height), "v": s.v, "u": surface_speed(s.v, r.height),
                           "d": float(np.mean(x))})
    d = np.array([r["d"] for r in rows_u])
    rank = {}
    for key in ("offset", "v", "u"):
        sp = stats.spearmanr(np.array([r[key] for r in rows_u]), d)
        rank[key] = (float(sp.statistic), float(sp.pvalue))
    fit = stats.linregress(np.array([r["u"] for r in rows_u]), d)
    by_block = {}
    for block in dict.fromkeys(r["block"] for r in rows_u):
        ub = np.array([r["u"] for r in rows_u if r["block"] == block])
        db = np.array([r["d"] for r in rows_u if r["block"] == block])
        if len(ub) < 3:
            continue
        res = db - (fit.intercept + fit.slope * ub)
        sp = stats.spearmanr(ub, db) if len(ub) > 3 else None
        by_block[block] = {"n": len(ub), "u_lo": float(ub.min()), "u_hi": float(ub.max()), "residual": float(res.mean()),
                           "residual_se": float(res.std(ddof=1) / np.sqrt(len(ub))),
                           "rho": None if sp is None else float(sp.statistic), "p": None if sp is None else float(sp.pvalue)}
    both = [(late_frames(s.h, s.c, s.cs) > 0, first_reading(s.h, s.c, s.cs), reading(s.h, s.c, s.cs)) for s in shots]
    out_by = {flag: [(f - r.height) * float(np.sign(r.height)) for late, f, r in both if late is flag and f is not None and r is not None]
              for flag in (True, False)}
    left = []
    for s in shots:
        r = reading(s.h, s.c, s.cs)
        kk = frames_before(s.h, s.c, s.cs, gap=0.5)
        if r is not None and r.ok and len(kk) >= MIN_NEAR and s.cs - frames_before(s.h, s.c, s.cs)[-1] < 0.5:
            slope, level = theil_sen(kk.astype(float), s.h[kk])
            left.append((r.height - (slope * s.cs + level)) * float(np.sign(r.height)))
    return {"frames": frames, "n_lines": sum(bool(rows) for rows in after.values()), "bins": bins,
            "left": {"n": len(left), "median": float(np.median(left)) if left else None, "away": sum(x > 0 for x in left),
                     "p": float(stats.wilcoxon(left).pvalue) if len(left) > 5 and any(left) else None},
            "late": {"n": len(out_by[True]), "median": float(np.median(out_by[True])) if out_by[True] else None},
            "other": {"n": len(out_by[False]), "median": float(np.median(out_by[False])) if out_by[False] else None},
            "first": {"away": away, "n": len(first_d), "p": float(stats.binomtest(away, len(first_d), 0.5).pvalue)},
            "shots": rows_u, "rank": rank, "by_block": by_block,
            "fit": {"intercept": float(fit.intercept), "intercept_se": float(fit.intercept_stderr), "slope": float(fit.slope),
                    "slope_se": float(fit.stderr)}}


def saved_shots(out: str) -> list[Shot]:
    """The 70 side-view shots of a run's out/ folder, with h built as stop_table.py and block.py build it."""
    from analyze import contact_frame

    shots = []
    with open(out + "stop_results.json") as fh:
        stops = json.load(fh)
    with open(out + "stop_side_results.csv", newline="") as fh:
        addr = {int(r["shot"]): r["tip_mm_below_centre_address"] for r in csv.DictReader(fh)}
    for i, o in enumerate(stops, 1):
        d = np.load(f"{out}stop-{i}.npz")
        line = d["line"]
        c, cs, _ = contact_frame(d["lead"], 240.0, "global")
        bx, by, _ = o["ball_fit"]
        radius_px = 28.9 * 0.989 / o["mm_per_px"]
        h = -((line[:, 0] * bx + line[:, 1]) - by) / np.hypot(line[:, 0], 1) / radius_px * BALL_RADIUS_MM
        shots.append(Shot("stop", i, h, int(c), float(cs), float(addr[i]) if addr[i] else None, o["v_cb"]))
    for block in list(BLOCKS)[1:]:
        if not os.path.exists(f"{out}{block}.json"):
            continue                                       # a run of some blocks only
        with open(f"{out}{block}.json") as fh:
            rows = json.load(fh)
        for r in rows:
            line = np.load(f"{out}{block}/{r['n']}.npz")["line"]
            bx, by, _ = r["ball"]
            h = -((line[:, 0] * bx + line[:, 1]) - by) / np.hypot(line[:, 0], 1) * r["mm"]
            v = r["v"] if r["v"] is not None and np.isfinite(r["v"]) and r["v"] > 0 else None
            shots.append(Shot(block, r["n"], h, r["c"], r["cs"], r["addr"], v))
    return shots


def _spread(values: list[float]) -> float:
    a = np.array(values)
    return 1.4826 * float(np.median(np.abs(a - np.median(a))))


def main(out: str) -> None:
    shots = saved_shots(out)
    both = [(s, first_reading(s.h, s.c, s.cs), reading(s.h, s.c, s.cs)) for s in shots]
    both = [(s, f, r) for s, f, r in both if f is not None and r is not None]
    late = [late_frames(s.h, s.c, s.cs) for s, _, _ in both]
    print(f"{len(shots)} shots, {len(both)} with both readings; {sum(n > 0 for n in late)} have a frame at or after the "
          "contact time among the frames of the first reading\n")
    print("                        contact, mm below centre   tip rise, mm        scatter in the block, mm")
    print("block                n    first  proposed          first  proposed     first  proposed")
    for block, name in BLOCKS.items():
        q = [(s, f, r) for s, f, r in both if s.block == block]
        w = [(s, f, r) for s, f, r in q if s.addr is not None]
        contact = np.median([-f for _, f, _ in q]), np.median([-r.height for _, _, r in q])
        rise = np.median([s.addr + f for s, f, _ in w]), np.median([s.addr + r.height for s, _, r in w])
        scatter = _spread([f for _, f, _ in q]), _spread([r.height for _, _, r in q])
        print(f"{name:19s} {len(q):2d}   {contact[0]:6.2f}   {contact[1]:6.2f}          {rise[0]:6.2f}   {rise[1]:6.2f}"
              f"      {scatter[0]:5.2f}   {scatter[1]:6.2f}")
    out_by = np.array([(f - r.height) * np.sign(r.height) for _, f, r in both])       # + = first reading farther from centre
    hit = np.array(late) > 0
    print(f"\nfirst reading minus proposed, away from the centre: median {np.median(out_by[hit]):+.2f} mm on the "
          f"{hit.sum()} shots with a frame after contact, {np.median(out_by[~hit]):+.2f} mm on the other {(~hit).sum()}")
    d = np.abs(out_by)
    print(f"the two readings differ by more than 0.3 mm on {(d > 0.3).sum()} shots, 0.5 mm on {(d > 0.5).sum()}, "
          f"1 mm on {(d > 1).sum()}:")
    print("  " + ", ".join(f"{BLOCKS[s.block]} {s.n} ({-f:.2f} / {-r.height:.2f})" for s, f, r in both if abs(f - r.height) > 1))
    print("no trustworthy contact height (fewer than 6 frames within 1 mm of the line):")
    print("  " + ", ".join(f"{BLOCKS[s.block]} {s.n} ({r.near} of {r.frames})" for s, _, r in both if not r.ok))
    e = np.abs([x for s, _, r in both if r.ok for x in next_frame_errors(s.h, s.c)])
    print(f"the other {sum(r.ok for _, _, r in both)} shots, frames well before the hit: a line through 8 frames gives the next "
          f"frame's height to {np.median(e):.2f} mm at the median, {np.percentile(e, 90):.2f} mm at the 90th percentile ({len(e)} frames)")

    k = kick_summary(shots)
    print("\nthe cue's line against the line through the frames a full frame or more before contact "
          f"({k['n_lines']} shots with such a line)")
    print("time after contact, frames    frames   median, mm away from centre   quartiles        away / toward")
    for b in k["bins"]:
        print(f"  {b['lo']:+5.2f} to {b['hi']:+5.2f}            {b['n']:4d}     {b['median']:+6.2f}                       "
              f"{b['q1']:+5.2f} {b['q3']:+5.2f}      {b['away']:3d} / {b['toward']}")
    f = k["first"]
    print(f"first frame after contact: {f['away']} of {f['n']} away from the centre (sign test p = {f['p']:.1e})")
    print(f"\ndistance 0.5 to 2 frames after contact ({len(k['shots'])} shots), rank correlation with")
    for key, name in (("offset", "the tip's offset"), ("v", "the ball's speed"), ("u", "the sideways speed of the ball's surface at the tip")):
        print(f"  {name:52s} {k['rank'][key][0]:+.2f}  (p = {k['rank'][key][1]:.1e})")
    fit = k["fit"]
    print(f"distance = {fit['intercept']:.2f} (+-{fit['intercept_se']:.2f}) mm + {fit['slope']:.2f} (+-{fit['slope_se']:.2f}) mm "
          "per m/s of that speed")


def two_runs(out_a: str, out_b: str) -> None:
    """How far each reading moves between two runs of the same shots, for example two rule sets or two machines."""
    a = {(s.block, s.n): s for s in saved_shots(out_a)}
    b = {(s.block, s.n): s for s in saved_shots(out_b)}
    rows = []
    for key in sorted(set(a) & set(b)):
        fa, fb = first_reading(a[key].h, a[key].c, a[key].cs), first_reading(b[key].h, b[key].c, b[key].cs)
        ra, rb = reading(a[key].h, a[key].c, a[key].cs), reading(b[key].h, b[key].c, b[key].cs)
        if None not in (fa, fb, ra, rb):
            rows.append((key, abs(fa - fb), abs(ra.height - rb.height), ra.ok and rb.ok))
    moved = [r for r in rows if r[1] > 1e-9 or r[2] > 1e-9]
    print(f"{len(rows)} shots in both runs, {len(moved)} with another track")
    for name, j in (("first reading", 1), ("proposed reading", 2)):
        d = np.array([r[j] for r in moved])
        print(f"  {name:17s} moves by {np.median(d):.2f} mm at the median, {d.max():.2f} mm at most "
              f"(over 0.3 mm: {(d > 0.3).sum()}, over 1 mm: {(d > 1).sum()})")
    print("  shots that move by more than 0.3 mm in either (first, proposed, proposed trusted in both runs):")
    print("  " + ", ".join(f"{BLOCKS[k[0]]} {k[1]} ({x:.2f}, {y:.2f}, {'yes' if ok else 'no'})" for k, x, y, ok in moved if max(x, y) > 0.3))


if __name__ == "__main__":
    import paths

    folders = [os.path.join(f, "") for f in sys.argv[1:]]
    if len(folders) == 2:
        two_runs(*folders)
    else:
        main(folders[0] if folders else paths.OUT)
