"""Cross-instrument skill model for the BU training system.

Purpose
-------
Different drills measure the same underlying skill on different scoring
instruments (BU Exam I progressives, SFBA ladders, VEPP drills).  This
module aligns them:

1.  SKILL FAMILIES.  Every ladder drill maps to one of five families
    (stop, follow, draw, cut, stun).  Within a family each drill code is
    treated as its own *instrument* with its own difficulty offset.

2.  JOINT LOGISTIC FIT (IRLS, pure stdlib).  Per family we fit
        P(success | x, i) = sigmoid(a_i + b * x)
    with a shared discrimination slope b and per-instrument intercepts
    a_i.  The 50% frontier on instrument i is theta_i = -a_i / b; the
    instrument offset delta_i = theta_i - theta_ref expresses, in ladder
    levels, how much harder/easier instrument i is than the reference
    (the instrument with the most shots).

3.  ALIGNED SESSION TRAJECTORY.  Each shot's difficulty is shifted onto
    the reference scale (x' = x - delta_i), then a single logistic per
    session gives a comparable per-session frontier for the family.

4.  EXAM LEVERAGE.  For each Exam I progressive (F1-F5) the ladder is a
    Markov chain; we compute the expected official score under the
    fitted success curve and its sensitivity dE/dtheta.  Families are
    ranked by expected Exam I points gained per +1 level of skill --
    the "train this next" signal.

5.  V156 <-> S10 CROSSWALK.  VEPP drill 156 (6-point break) and BU Exam
    II S10 (5-point break) share criteria only partially.  The crosswalk
    derives the S10-equivalent letters that are *provable* from a V156
    row so break practice feeds the BU exam trend without a separate
    scored session.

Input: a single BU_shots CSV, or a directory of per-session shards
(`BU_shots_Snnn.csv`) as stored in Drive; load_ladder_shots accepts either
and ignores archived shards / the retired monolithic master.

Zero third-party dependencies; runs under test_bu_scoring.py's runner.
"""
from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from bu_scoring import list_shards  # stdlib-only sibling module

# --------------------------------------------------------------------------
# skill taxonomy
# --------------------------------------------------------------------------

LADDER_FAMILIES: dict[str, str] = {"A": "stop", "B": "follow", "C": "draw",
                                   "D": "cut"}
EXAM_I_FAMILY: dict[str, str] = {"F2": "stop", "F3": "follow", "F4": "draw",
                                 "F1": "cut", "F5": "stun"}
# required-skill and resource map, from BU_Exam_Instructions.pdf p.3
FAMILY_RESOURCES: dict[str, str] = {
    "cut": "aiming/stroke — BU-DVD I-4..7, II-F1; VEPS I-1; VEPP I-2",
    "stop": "stop control — BU-DVD II-F2; VEPS I-2; VEPP I-4",
    "follow": "follow control — BU-DVD II-F3; VEPS I-3; VEPP I-5",
    "draw": "draw control — BU-DVD II-F4; VEPS I-4; VEPP I-6",
    "stun": "stun/speed — BU-DVD II-F5; VEPS I-2, II-14; VEPP II-8",
}
LEVEL_RANGE = range(1, 8)          # ladder difficulty axis, diamonds-ish

# Live shard titles (BU_shots_S007.csv, or a session's numbered parts
# BU_shots_S008_p1.csv ...) are recognised by bu_scoring.list_shards, the
# single source of truth for the Drive layout: archived shards
# (BU_shots_S007_archive_*.csv) and the retired monolithic BU_shots.csv are
# ignored, so a directory load sees each session exactly once.


def family_of(drill: str) -> str | None:
    """Skill family for a ladder drill code, else None."""
    if drill in EXAM_I_FAMILY:
        return EXAM_I_FAMILY[drill]
    if len(drill) == 2 and drill[0] in "12345" and drill[1] in LADDER_FAMILIES:
        return LADDER_FAMILIES[drill[1]]
    return None


# --------------------------------------------------------------------------
# tiny linear algebra (no numpy)
# --------------------------------------------------------------------------

def _solve(mat: list[list[float]], vec: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting; small SPD systems."""
    n = len(vec)
    a = [row[:] + [vec[i]] for i, row in enumerate(mat)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-12:
            raise ValueError("singular system")
        a[col], a[piv] = a[piv], a[col]
        div = a[col][col]
        a[col] = [v / div for v in a[col]]
        for r in range(n):
            if r != col and a[r][col]:
                f = a[r][col]
                a[r] = [v - f * w for v, w in zip(a[r], a[col], strict=False)]
    return [a[i][n] for i in range(n)]


def _sigmoid(z: float) -> float:
    if z >= 0:
        e = math.exp(-z)
        return 1.0 / (1.0 + e)
    e = math.exp(z)
    return e / (1.0 + e)


# --------------------------------------------------------------------------
# joint logistic fit
# --------------------------------------------------------------------------

@dataclass
class FamilyFit:
    family: str
    slope: float                       # b (shared)
    intercepts: dict[str, float]       # a_i per instrument
    n: dict[str, int]                  # shots per instrument
    ref: str                           # reference instrument
    theta_ref: float                   # 50% frontier on ref scale
    se_theta_ref: float
    offsets: dict[str, float] = field(default_factory=dict)  # delta_i

    def theta(self, instrument: str) -> float:
        return -self.intercepts[instrument] / self.slope

    def p_success(self, instrument: str, x: float) -> float:
        return _sigmoid(self.intercepts[instrument] + self.slope * x)


def fit_family(shots: list[tuple[str, int, bool]],
               max_iter: int = 200) -> FamilyFit | None:
    """IRLS for P = sigmoid(a_i + b x) over (instrument, level, hit) rows.

    Returns None when the family is unfittable (single instrument with
    separation, or no variation).
    """
    instruments = sorted({s[0] for s in shots})
    counts = {i: sum(1 for s in shots if s[0] == i) for i in instruments}
    ref = max(instruments, key=lambda i: counts[i])
    hits = [float(s[2]) for s in shots]
    if sum(hits) in (0.0, float(len(hits))):
        return None
    idx = {ins: k for k, ins in enumerate(instruments)}
    p_dim = len(instruments) + 1                     # a_i ... , b
    beta = [0.0] * p_dim                             # neutral start, p=1/2
    for _ in range(max_iter):
        xtx = [[0.0] * p_dim for _ in range(p_dim)]
        xtz = [0.0] * p_dim
        for ins, lvl, hit in shots:
            row = [0.0] * p_dim
            row[idx[ins]] = 1.0
            row[-1] = float(lvl)
            eta = beta[idx[ins]] + beta[-1] * lvl
            p = min(max(_sigmoid(eta), 1e-9), 1 - 1e-9)
            w = max(p * (1 - p), 1e-6)
            z = eta + (float(hit) - p) / w
            for r in range(p_dim):
                if row[r] == 0.0:
                    continue
                xtz[r] += w * row[r] * z
                for c in range(p_dim):
                    if row[c] != 0.0:
                        xtx[r][c] += w * row[r] * row[c]
        try:
            new = _solve(xtx, xtz)
        except ValueError:
            return None
        delta = [n - b for n, b in zip(new, beta, strict=False)]
        step = max(abs(d) for d in delta)
        if step > 2.0:                               # trust region: IRLS can
            scale = 2.0 / step                       # overshoot from far starts
            delta = [d * scale for d in delta]
        beta = [b + d for b, d in zip(beta, delta, strict=False)]
        if step < 1e-9:
            break
    b = beta[-1]
    if not math.isfinite(b) or abs(b) < 1e-6 or abs(b) > 50:
        return None
    intercepts = {ins: beta[idx[ins]] for ins in instruments}
    # delta-method SE for theta_ref = -a_ref/b
    xtx = [[0.0] * p_dim for _ in range(p_dim)]
    for ins, lvl, _ in shots:
        eta = intercepts[ins] + b * lvl
        p = min(max(_sigmoid(eta), 1e-9), 1 - 1e-9)
        w = p * (1 - p)
        row = [0.0] * p_dim
        row[idx[ins]] = 1.0
        row[-1] = float(lvl)
        for r in range(p_dim):
            if row[r] == 0.0:
                continue
            for c in range(p_dim):
                if row[c] != 0.0:
                    xtx[r][c] += w * row[r] * row[c]
    try:
        cols = [_solve(xtx, [1.0 if r == c else 0.0 for r in range(p_dim)])
                for c in range(p_dim)]
        cov = [[cols[c][r] for c in range(p_dim)] for r in range(p_dim)]
        g = [0.0] * p_dim
        g[idx[ref]] = -1.0 / b
        g[-1] = intercepts[ref] / b ** 2
        var = sum(g[r] * cov[r][c] * g[c]
                  for r in range(p_dim) for c in range(p_dim))
        se = math.sqrt(var) if var > 0 else float("nan")
    except ValueError:
        se = float("nan")
    fit = FamilyFit(family="", slope=b, intercepts=intercepts, n=counts,
                    ref=ref, theta_ref=-intercepts[ref] / b,
                    se_theta_ref=se)
    fit.offsets = {i: fit.theta(i) - fit.theta_ref for i in instruments}
    return fit


def session_thetas(shots: list[tuple[str, str, int, bool]],
                   fit: FamilyFit) -> dict[str, tuple[float, float, int]]:
    """Per-session frontier on the reference scale.

    shots: (session_id, instrument, level, hit).  Each shot's level is
    shifted by the instrument offset, then a plain logistic is fitted
    per session.  Returns {session: (theta, se, n)}.
    """
    out: dict[str, tuple[float, float, int]] = {}
    by_sess: dict[str, list[tuple[str, int, bool]]] = defaultdict(list)
    for sid, ins, lvl, hit in shots:
        by_sess[sid].append((ins, lvl, hit))
    for sid, rows in sorted(by_sess.items()):
        adj = [("ref", lvl - fit.offsets.get(ins, 0.0), hit)
               for ins, lvl, hit in rows]
        sub = fit_family([(i, round(x), h) for i, x, h in adj])
        if sub is None:
            out[sid] = (float("nan"), float("nan"), len(rows))
        else:
            out[sid] = (sub.theta_ref, sub.se_theta_ref, len(rows))
    return out


# --------------------------------------------------------------------------
# Exam I ladder chain: expected official score and leverage
# --------------------------------------------------------------------------

def expected_exam_score(p_at: dict[int, float], shots: int = 10,
                        start: int = 4) -> float:
    """Expected Exam I progressive score under P(success | position).

    Rules: +1 / -1, clamp [1, 7]; every success attempted from 7 adds a
    bonus point; score = min(final position + bonus, 10).  Exact forward
    pass over the (position, bonus) chain.
    """
    dist: dict[tuple[int, int], float] = {(start, 0): 1.0}
    for _ in range(shots):
        nxt: dict[tuple[int, int], float] = defaultdict(float)
        for (pos, bonus), mass in dist.items():
            p = p_at[pos]
            up = min(7, pos + 1)
            dn = max(1, pos - 1)
            nb = bonus + (1 if pos == 7 else 0)
            nxt[(up, nb)] += mass * p
            nxt[(dn, bonus)] += mass * (1 - p)
        dist = nxt
    return sum(mass * min(pos + bonus, 10.0)
               for (pos, bonus), mass in dist.items())


def exam_leverage(fit: FamilyFit, exam_drill: str,
                  dtheta: float = 0.5) -> tuple[float, float]:
    """(current expected score, dE/dtheta) for an Exam I progressive.

    Uses the family curve on the exam drill's own instrument scale when
    that instrument was fitted, else the reference scale.  dE/dtheta is
    a centred finite difference: shifting the whole curve by +-dtheta
    levels (a pure skill shift) and re-running the chain.
    """
    ins = exam_drill if exam_drill in fit.intercepts else fit.ref
    a, b = fit.intercepts[ins], fit.slope

    def escore(shift: float) -> float:
        p = {x: min(max(_sigmoid(a - b * shift + b * x), 1e-6), 1 - 1e-6)
             for x in LEVEL_RANGE}
        # note: skill up by `shift` == curve moves right == a - b*shift
        # with b < 0 this raises P at every level.
        return expected_exam_score(p)

    return escore(0.0), (escore(dtheta) - escore(-dtheta)) / (2 * dtheta)


# --------------------------------------------------------------------------
# V156 <-> S10 crosswalk
# --------------------------------------------------------------------------

# provable implications, VEPP-156 letter -> S10 letter
_V156_TO_S10 = {"c": "b",   # no cushion contact  -> CB not driven to cushion
                "z": "c",   # CB in center zone   -> CB stays in 4-diamond zone
                "p": "d"}   # ball(s) pocketed    -> 1+ balls pocketed
GOLDEN_V156 = frozenset("rcszpl")


def s10_equivalent(letters: frozenset[str] | set[str] | str,
                   scratch: bool = False,
                   golden: bool = False) -> tuple[frozenset[str], int, str]:
    """Provable S10 letters and minimum points from a V156 break row.

    Returns (letters, min_points, note).  Every S10 criterion requires
    no scratch, so a scratch maps to zero regardless of V156 letters.
    'e' (3+ OBs pocketed and/or past the head string) is never provable
    from V156 letters, so min_points is a lower bound whenever a ball
    was pocketed.
    """
    if scratch:
        return frozenset(), 0, "scratch: all S10 criteria void"
    got = set(letters) | (set(GOLDEN_V156) if golden else set())
    s10 = {"a"}                                  # no scratch established
    s10 |= {_V156_TO_S10[v] for v in got if v in _V156_TO_S10}
    note = "lower bound: 'e' not derivable from V156 letters" \
        if "p" in got else "exact unless 3+ OBs crossed the head string"
    return frozenset(s10), len(s10), note


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------

def _shot_files(path: str | Path) -> list[str]:
    """One CSV, or the live shards in a directory (session order)."""
    p = Path(path)
    if p.is_dir():
        try:
            names = list_shards(str(p))     # whole shards or numbered parts
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        return [str(p / n) for n in names]
    return [str(p)]


def load_ladder_shots(path: str | Path) -> dict[str, list[tuple[str, str, int, bool]]]:
    """{family: [(session, instrument, level, hit), ...]} from the shot log.

    `path` is a single CSV or a directory of per-session shards. Shots in
    drill instances ruled `unscored` in notes are excluded: those are not
    valid instances of the ladder for frontier estimation.
    """
    fams: dict[str, list[tuple[str, str, int, bool]]] = defaultdict(list)
    for f in _shot_files(path):
        with open(f, newline="") as fh:
            for row in csv.DictReader(fh):
                fam = family_of(row["drill"])
                if fam is None:
                    continue
                if "unscored" in (row.get("notes") or "").lower():
                    continue
                fams[fam].append((row["session_id"], row["drill"],
                                  int(row["item"]),
                                  row["outcome"] == "success"))
    return fams


def main(shots_path: str = "shards") -> None:
    fams = load_ladder_shots(shots_path)
    print("=== Cross-instrument skill model ===")
    ranked: list[tuple[float, str, FamilyFit]] = []
    for fam in ("stop", "follow", "draw", "cut", "stun"):
        rows = fams.get(fam, [])
        if not rows:
            continue
        fit = fit_family([(ins, lvl, hit) for _, ins, lvl, hit in rows])
        if fit is None:
            print(f"\n{fam}: unfittable (n={len(rows)})")
            continue
        fit.family = fam
        print(f"\n{fam}  (n={len(rows)}, ref={fit.ref})")
        print(f"  frontier theta_ref = {fit.theta_ref:5.2f} "
              f"+- {fit.se_theta_ref:4.2f}   slope b = {fit.slope:+.2f}")
        offs = ", ".join(f"{i}:{fit.offsets[i]:+.1f}({fit.n[i]})"
                         for i in sorted(fit.offsets))
        print(f"  instrument offsets (levels vs ref): {offs}")
        for sid, (th, se, n) in session_thetas(rows, fit).items():
            print(f"    {sid}: theta={th:5.2f} +- {se:4.2f}  n={n}")
        exam_drill = {v: k for k, v in EXAM_I_FAMILY.items()}[fam]
        cur, lev = exam_leverage(fit, exam_drill)
        print(f"  {exam_drill} expected score now: {cur:4.1f}/10, "
              f"dE/dtheta = {lev:+.2f} pts per level")
        print(f"  resources: {FAMILY_RESOURCES[fam]}")
        ranked.append((lev, fam, fit))
    print("\n=== Training priority (Exam I points per +1 level) ===")
    for lev, fam, fit in sorted(ranked, reverse=True):
        shaky = (not math.isfinite(fit.se_theta_ref)
                 or fit.se_theta_ref > 1.5 or abs(fit.slope) > 5)
        flag = "  [UNRELIABLE - need data, exclude from planning]" if shaky else ""
        print(f"  {fam:6s}  {lev:+.2f} pts/level   "
              f"(theta {fit.theta_ref:.1f} +- {fit.se_theta_ref:.1f}){flag}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "shards")
