"""Tests for bu_skill_model.py — zero-dependency runner included."""
from __future__ import annotations

import math
import random

from bu_skill_model import (
    GOLDEN_V156,
    FamilyFit,
    exam_leverage,
    expected_exam_score,
    family_of,
    fit_family,
    s10_equivalent,
    session_thetas,
)


def test_family_of() -> None:
    assert family_of("1B") == "follow"
    assert family_of("5D") == "cut"
    assert family_of("F5") == "stun"
    assert family_of("F1") == "cut"
    assert family_of("101A") is None
    assert family_of("V156") is None


def test_fit_recovers_synthetic_frontier() -> None:
    rng = random.Random(7)
    shots = []
    for _ in range(4000):
        lvl = rng.randint(1, 7)
        p = 1 / (1 + math.exp(0.9 * (lvl - 4.0)))
        shots.append(("1B", lvl, rng.random() < p))
    fit = fit_family(shots)
    assert fit is not None
    assert abs(fit.theta_ref - 4.0) < 0.15
    assert abs(fit.slope + 0.9) < 0.15


def test_fit_recovers_instrument_offset() -> None:
    rng = random.Random(11)
    shots = []
    for _ in range(4000):
        lvl = rng.randint(1, 7)
        p = 1 / (1 + math.exp(0.9 * (lvl - 4.0)))
        shots.append(("1B", lvl, rng.random() < p))
    for _ in range(2000):
        lvl = rng.randint(1, 7)
        p = 1 / (1 + math.exp(0.9 * (lvl - 2.5)))     # harder instrument
        shots.append(("F3", lvl, rng.random() < p))
    fit = fit_family(shots)
    assert fit is not None
    assert fit.ref == "1B"
    assert abs(fit.offsets["F3"] - (-1.5)) < 0.3
    assert abs(fit.offsets["1B"]) < 1e-9


def test_fit_degenerate_returns_none() -> None:
    assert fit_family([("1B", 4, True)] * 20) is None
    assert fit_family([("1B", 4, False)] * 20) is None


def test_expected_score_deterministic_limits() -> None:
    always = {x: 1 - 1e-12 for x in range(1, 8)}
    never = {x: 1e-12 for x in range(1, 8)}
    # all hits: 4->5->6->7 then 7 successes each +1 bonus from 7,
    # position pinned at 7, bonus 7 -> min(7+7,10)=10
    assert abs(expected_exam_score(always) - 10.0) < 1e-6
    # all misses: sink to 1 and stay
    assert abs(expected_exam_score(never) - 1.0) < 1e-6


def test_expected_score_midrange_monotone() -> None:
    lo = expected_exam_score({x: 0.35 for x in range(1, 8)})
    hi = expected_exam_score({x: 0.65 for x in range(1, 8)})
    assert 1.0 < lo < hi < 10.0


def test_exam_leverage_positive() -> None:
    fit = FamilyFit(family="follow", slope=-0.8, intercepts={"F3": 3.2},
                    n={"F3": 40}, ref="F3", theta_ref=4.0,
                    se_theta_ref=0.4, offsets={"F3": 0.0})
    cur, lev = exam_leverage(fit, "F3")
    assert 1.0 < cur < 10.0
    assert lev > 0.0                       # more skill -> more points


def test_session_thetas_shapes() -> None:
    rng = random.Random(3)
    shots = []
    for sid, th in (("S001", 3.0), ("S002", 5.0)):
        for _ in range(600):
            lvl = rng.randint(1, 7)
            p = 1 / (1 + math.exp(0.9 * (lvl - th)))
            shots.append((sid, "1B", lvl, rng.random() < p))
    fit = fit_family([(i, lv, h) for _, i, lv, h in shots])
    assert fit is not None
    out = session_thetas(shots, fit)
    assert set(out) == {"S001", "S002"}
    assert out["S001"][0] < out["S002"][0]


def test_s10_crosswalk_golden() -> None:
    letters, pts, _ = s10_equivalent(frozenset(), golden=True)
    assert letters == frozenset("abcd")
    assert pts == 4                        # 'e' never provable


def test_s10_crosswalk_scratch_voids_all() -> None:
    letters, pts, note = s10_equivalent(GOLDEN_V156, scratch=True)
    assert letters == frozenset() and pts == 0
    assert "scratch" in note


def test_s10_crosswalk_partial() -> None:
    letters, pts, _ = s10_equivalent({"r", "c", "l"})
    assert letters == frozenset("ab") and pts == 2
    letters, pts, _ = s10_equivalent({"z", "p"})
    assert letters == frozenset("acd") and pts == 3


# --------------------------------------------------------------------------
# Sharded loader: a directory of BU_shots_Snnn.csv loads like one master,
# and archived shards / the retired monolith are ignored.
# --------------------------------------------------------------------------

def test_load_ladder_shots_from_directory_ignores_archives() -> None:
    import os
    import tempfile

    from bu_skill_model import load_ladder_shots

    header = ("session_id,date,exam,level,drill,seq,item,sub_attempt,"
              "outcome,value,fail_detail,notes\n")
    s001 = header + "\n".join(
        f"S001,2026-08-26,X,,1B,{i},4,1,success,,,pocket=foot-left"
        for i in range(1, 4)) + "\n"
    s002 = header + "\n".join(
        f"S002,2026-08-27,X,,1B,{i},4,1,miss_pot,,,pocket=foot-left"
        for i in range(1, 4)) + "\n"
    with tempfile.TemporaryDirectory() as d:
        for name, text in (("BU_shots_S001.csv", s001),
                           ("BU_shots_S002.csv", s002),
                           # decoys that must NOT be read:
                           ("BU_shots_S001_archive_20260101_0000.csv", s001),
                           ("BU_shots.csv", s001)):
            with open(os.path.join(d, name), "w") as fh:
                fh.write(text)
        fams = load_ladder_shots(d)
        follow = fams["follow"]
        assert len(follow) == 6                     # S001 + S002 only, once
        assert {s for s, *_ in follow} == {"S001", "S002"}


def _run() -> None:
    import sys
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except AssertionError as exc:            # pragma: no cover
            failed += 1
            print(f"FAIL {name}: {exc}")
    print(f"{len(tests) - failed} passed, {failed} failed of {len(tests)} tests")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    _run()
