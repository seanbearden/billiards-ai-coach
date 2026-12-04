"""Tests for bu_scoring, anchored to the worked examples in the official BU docs.

Runs under pytest when available, or standalone with zero dependencies:

    python test_bu_scoring.py

The standalone path exists because some sandboxes (voice-mode sessions in
particular) ship without pytest and without network access to install it;
the self-check contract requires this suite to pass either way.
"""

try:
    import pytest
except ModuleNotFoundError:  # zero-dependency fallback (see __main__ runner)
    import re as _re
    from contextlib import contextmanager as _contextmanager
    from types import SimpleNamespace as _SimpleNamespace

    @_contextmanager
    def _raises(exc_type, match=None):
        try:
            yield
        except exc_type as exc:
            if match is not None and not _re.search(match, str(exc)):
                raise AssertionError(
                    f"{exc_type.__name__} message {str(exc)!r} does not "
                    f"match {match!r}"
                ) from exc
        else:
            raise AssertionError(f"{exc_type.__name__} was not raised")

    pytest = _SimpleNamespace(raises=_raises)

from bu_scoring import (
    ShotRecord,
    bu_diploma,
    bu_rating,
    dmx_cell,
    official_log_row,
    placement,
    replay_rds,
    score_drill,
    simulate_progressive,
)

SID, DATE = "s1", "2026-08-26"


# ---------------------------------------------------------------------------
# Exam I — progressive mechanics
# ---------------------------------------------------------------------------

def test_all_makes_caps_at_ten():
    r = simulate_progressive([True] * 10)
    assert r.attempted_positions == [4, 5, 6, 7, 7, 7, 7, 7, 7, 7]
    assert r.positions_after == [5, 6, 7, 7, 7, 7, 7, 7, 7, 7]
    assert (r.final_position, r.bonus, r.score) == (7, 7, 10)


def test_all_misses_floor_at_one():
    r = simulate_progressive([False] * 10)
    assert r.attempted_positions == [4, 3, 2, 1, 1, 1, 1, 1, 1, 1]
    assert (r.final_position, r.bonus, r.score) == (1, 0, 1)


# Starting at 4, the attempted position on shot 10 is always odd unless the
# clamp at 7 (or 1) breaks parity; this base touches 7 so shot 10 is at 6.
_BASE_TO_SIX_ON_TEN = [True, True, True, True, False, False, True, False, True]


def test_rules_example_make_tenth_at_six():
    r = simulate_progressive(_BASE_TO_SIX_ON_TEN + [True])
    assert r.attempted_positions[-1] == 6
    assert r.final_position == 7


def test_rules_example_miss_tenth_at_six():
    r = simulate_progressive(_BASE_TO_SIX_ON_TEN + [False])
    assert r.attempted_positions[-1] == 6
    assert r.final_position == 5


def test_guaranteed_ten_after_first_eight_makes():
    r = simulate_progressive([True] * 8)
    assert (r.guaranteed_after_shot, r.bonus, r.score) == (8, 5, 10)
    assert r.complete
    r10 = simulate_progressive([True] * 8 + [False, False])
    assert (r10.final_position, r10.score) == (5, 10)


def test_no_guarantee_after_seven_makes():
    r = simulate_progressive([True] * 7)
    assert r.guaranteed_after_shot is None and not r.complete


def test_f5_no_early_stop():
    r = simulate_progressive([True] * 8, allow_early_stop=False)
    assert r.guaranteed_after_shot == 8 and not r.complete


def _prog_shots(drill: str, outcomes: list[str]) -> list[ShotRecord]:
    sim = simulate_progressive([o == "success" for o in outcomes])
    return [
        ShotRecord(SID, DATE, "I", "", drill, i + 1, pos, 1, out)
        for i, (pos, out) in enumerate(zip(sim.attempted_positions, outcomes))
    ]


def test_score_drill_progressive_roundtrip():
    outs = ["success", "miss_pot", "success", "success", "miss_position",
            "success", "success", "success", "miss_pot", "success"]
    d = score_drill(_prog_shots("F3", outs))
    sim = simulate_progressive([o == "success" for o in outs])
    assert (d.score, d.final_position, d.bonus) == (sim.score,
                                                    sim.final_position,
                                                    sim.bonus)


def test_score_drill_detects_position_logging_error():
    shots = _prog_shots("F2", ["success"] * 10)
    shots[3].item = 2
    with pytest.raises(ValueError, match="disagree"):
        score_drill(shots)


def test_exam_i_counting():
    shots = [ShotRecord(SID, DATE, "I", "", "F7", i + 1, (i // 2) + 1,
                        (i % 2) + 1, "success" if i % 3 else "miss_position")
             for i in range(20)]
    d = score_drill(shots)
    assert d.max == 20 and d.score == sum(1 for i in range(20) if i % 3)


# ---------------------------------------------------------------------------
# Exam II
# ---------------------------------------------------------------------------

def _run_row(drill, level, item, value, outcome="miss_pot", seq=None):
    return ShotRecord(SID, DATE, "II", level, drill, seq or item, item, 1,
                      outcome, value)


def test_s1_best_of_two_and_perfect_first():
    d = score_drill([_run_row("S1", "B", 1, 2), _run_row("S1", "B", 2, 4,
                                                         "success")])
    assert (d.score, d.max) == (4, 4)
    d = score_drill([_run_row("S1", "D", 1, 10, "success")])
    assert d.score == 10 and d.notes == ""          # perfect 1st: 2nd optional
    d = score_drill([_run_row("S1", "M", 1, 5)])
    assert "INCOMPLETE" in d.notes                   # non-perfect single attempt


def test_s2_value_bounds_by_level():
    with pytest.raises(ValueError, match="0-7"):
        score_drill([_run_row("S2", "B", 1, 8)])
    assert score_drill([_run_row("S2", "D", 1, 15, "success")]).max == 15


def test_s3_lowest_plus_second_lowest():
    shots = [_run_row("S3", "M", 1, 6, "success"), _run_row("S3", "M", 2, 3),
             _run_row("S3", "M", 3, 5)]
    d = score_drill(shots)
    assert (d.score, d.max) == (3 + 5, 12)


def test_s5_safety_counts():
    shots = [ShotRecord(SID, DATE, "II", "B", "S5", i + 1, i // 2 + 1,
                        i % 2 + 1, "success" if i % 2 else "miss_position")
             for i in range(6)]
    d = score_drill(shots)
    assert (d.score, d.max, d.n_shots) == (3, 6, 6)


def test_s10_break_median_and_criteria_check():
    rows = [ShotRecord(SID, DATE, "II", "D", "S10", i, i, 1,
                       "success", v, fd)
            for i, (v, fd) in enumerate([(5, "a,b,c,d,e"), (1, "a"),
                                         (3, "a,b,d")], start=1)]
    d = score_drill(rows)
    assert (d.score, d.max) == (3, 5)
    rows[1].value = 2                      # letters say 1, value says 2
    with pytest.raises(ValueError, match="disagree"):
        score_drill(rows)


def test_exam_ii_requires_level():
    with pytest.raises(ValueError, match="level"):
        ShotRecord(SID, DATE, "II", "", "S1", 1, 1, 1, "success", 4)


# ---------------------------------------------------------------------------
# Exam III
# ---------------------------------------------------------------------------

def _a_shot(drill, outcomes):
    return [ShotRecord(SID, DATE, "III", "", drill, i, 1, i, o)
            for i, o in enumerate(outcomes, start=1)]


def test_advanced_shot_points():
    assert score_drill(_a_shot("A1", ["success"])).score == 4
    assert score_drill(_a_shot("A2", ["miss_pot", "success"])).score == 2
    assert score_drill(_a_shot("A3", ["miss_pot", "foul", "success"])).score == 1
    d = score_drill(_a_shot("A4", ["miss_pot", "miss_pot", "miss_pot"]))
    assert d.score == 0 and d.notes == ""
    assert "INCOMPLETE" in score_drill(_a_shot("A5", ["miss_pot"])).notes


def test_advanced_shot_rejects_attempts_after_success():
    with pytest.raises(ValueError, match="after a success"):
        score_drill(_a_shot("A6", ["success", "miss_pot"]))


# ---------------------------------------------------------------------------
# Exam IV — RDS ladder
# ---------------------------------------------------------------------------

def test_rds_advance_stay_drop():
    # 2/3 at 7 -> up; 1/3 at 8 -> stay; 0/3 at 8 -> down. Ends at 7.
    racks = [(7, True), (7, False), (7, True),
             (8, False), (8, True), (8, False),
             (8, False), (8, False), (8, False)]
    res = replay_rds(racks)
    assert res.ending_level == 7 and res.rating == "C-"
    assert res.block_state == "resolved"


def test_rds_early_advance_and_optional_third_rack():
    assert replay_rds([(5, True), (5, True), (6, False)]).ending_level == 6
    # playing the moot third rack at the same level is also legal
    assert replay_rds([(5, True), (5, True), (5, False),
                       (6, True)]).ending_level == 6


def test_rds_illegal_jump_rejected():
    with pytest.raises(ValueError, match="illegal"):
        replay_rds([(5, True), (7, True)])
    with pytest.raises(ValueError, match="illegal"):
        replay_rds([(5, False), (5, False), (4, True)])  # only 2 losses


def test_rds_clamps_and_pending_transition():
    assert replay_rds([(16, True), (16, True)]).ending_level == 16
    assert replay_rds([(1, False), (1, False), (1, False)]).ending_level == 1
    r = replay_rds([(9, True), (9, True)])       # session ends on 2 straight
    assert r.ending_level == 10 and r.rating == "B-"
    r = replay_rds([(9, True)])
    assert r.ending_level == 9 and r.block_state == "incomplete"


def test_rds_score_drill():
    shots = [ShotRecord(SID, DATE, "IV", "", "RDS", i + 1, lvl, 1,
                        "success" if ok else "miss_pot")
             for i, (lvl, ok) in enumerate([(10, True), (10, True)])]
    d = score_drill(shots)
    assert d.score == 11 and "B" in d.notes


# ---------------------------------------------------------------------------
# Exam V — PPC
# ---------------------------------------------------------------------------

def _ppc(deds):
    return [ShotRecord(SID, DATE, "V", "", "PPC", i, i, 1,
                       "success" if d == 0 else "miss_pot", d)
            for i, d in enumerate(deds, start=1)]


def test_ppc_score():
    deds = [0] * 12 + [2, 0, 1, 0, 3, 0]
    assert score_drill(_ppc(deds)).score == 100 - 6


def test_ppc_deduction_bounds():
    deds = [0] * 18
    deds[0] = 6                      # Bachelors layout holds only 5 balls
    with pytest.raises(ValueError, match="0-5"):
        score_drill(_ppc(deds))


# ---------------------------------------------------------------------------
# Exam VI — Safety Challenge
# ---------------------------------------------------------------------------

def test_safety_challenge_scale():
    shots = [ShotRecord(SID, DATE, "VI", "", "SC", i + 1, i // 2 + 1,
                        i % 2 + 1, "success" if i < 30 else "miss_position")
             for i in range(40)]
    d = score_drill(shots)
    assert d.score == 2.5 * 30 == 75.0 and d.max == 100


# ---------------------------------------------------------------------------
# Exam VII — Draw Matrix
# ---------------------------------------------------------------------------

def test_dmx_scaling():
    shots = []
    seq = 0
    for cb in (1, 2, 3, 4):
        for dr in (1, 2, 3, 4):
            for t in (1, 2, 3):
                seq += 1
                ok = seq <= 30
                shots.append(ShotRecord(SID, DATE, "VII", "", "DMX", seq,
                                        dmx_cell(cb, dr), t,
                                        "success" if ok else "miss_position"))
    d = score_drill(shots)
    assert d.score == round(30 * 25 / 12, 1) == 62.5
    full = [s for s in shots]
    for s in full:
        s.outcome = "success"
    assert score_drill(full).score == 100.0


def test_dmx_cell_codes():
    assert dmx_cell(2, 3) == 23
    with pytest.raises(ValueError):
        dmx_cell(0, 3)


# ---------------------------------------------------------------------------
# Ratings & aggregation
# ---------------------------------------------------------------------------

def test_placement_bands():
    assert placement(49) == "Bachelors"
    assert placement(50) == "Masters"
    assert placement(70) == "Doctorate"


def test_bu_rating_bands_from_spreadsheet_formula():
    assert bu_rating(19) == "beg-0"
    assert bu_rating(54) == "beg-3"
    assert bu_rating(55) == "int-1"
    assert bu_rating(109) == "int-3"
    assert bu_rating(160) == "semi pro"
    assert bu_rating(180) == "pro"


def test_bu_diploma_bands_from_spreadsheet_formula():
    assert bu_diploma(54) == ""
    assert bu_diploma(55) == "Bachelors"
    assert bu_diploma(99) == "Bachelors w/ Honors"
    assert bu_diploma(100) == "Masters"
    assert bu_diploma(179) == "Doctorate"
    assert bu_diploma(180) == "Doctorate w/ Honors"


def test_official_log_rows():
    i_scores = {d: 7 for d in ("F1", "F2", "F3", "F4", "F5", "F6")}
    i_scores |= {"F7": 12, "F8": 11}
    assert official_log_row(i_scores, DATE)[-1] == 65
    ii_scores = {f"S{k}": 3 for k in range(1, 11)}
    assert official_log_row(ii_scores, DATE, exam="II")[-1] == 30
    with pytest.raises(ValueError):
        official_log_row({"F1": 7}, DATE)


# ---------------------------------------------------------------------------
# Supplemental — Follow Matrix (exam X)
# ---------------------------------------------------------------------------

def test_fmx_scaling_matches_spreadsheet():
    from bu_scoring import fmx_cell
    shots = []
    seq = 0
    for cb in (1, 2, 3, 4, 5):
        for fw in (1, 2, 3, 4, 5):
            for t in (1, 2, 3):
                seq += 1
                shots.append(ShotRecord(SID, DATE, "VIII", "", "FMX", seq,
                                        fmx_cell(cb, fw), t,
                                        "success" if seq <= 50
                                        else "miss_position"))
    d = score_drill(shots)
    assert (d.score, d.max, d.n_shots) == (round(50 * 4 / 3, 1), 100, 75)
    assert d.score == 66.7                      # matches the xlsx test row
    for s in shots:
        s.outcome = "success"
    assert score_drill(shots).score == 100.0


def test_fmx_cell_codes_and_validation():
    from bu_scoring import dmx_cell, fmx_cell
    assert fmx_cell(5, 2) == 52
    with pytest.raises(ValueError):
        fmx_cell(6, 2)
    with pytest.raises(ValueError):
        dmx_cell(5, 2)                          # DMX stops at 4 diamonds
    with pytest.raises(ValueError, match="invalid"):
        ShotRecord(SID, DATE, "VIII", "", "DMX", 1, 11, 1, "success")


# ---------------------------------------------------------------------------
# Supplemental — SFBA progressive ladders (exam X, drills 1A-5D)
# ---------------------------------------------------------------------------

def _sfba(drill, start, outcomes):
    from bu_scoring import SFBA_DRILLS, clamp
    top, pos, shots = SFBA_DRILLS[drill], start, []
    for i, ok in enumerate(outcomes, 1):
        shots.append(ShotRecord(SID, DATE, "X", "", drill, i, pos, 1,
                                "success" if ok else "miss_pot"))
        pos = clamp(pos + (1 if ok else -1), 1, top)
    return shots


def test_sfba_ladder_score_is_final_level():
    d = score_drill(_sfba("3C", 1, [True, True, True, False, True]))
    assert (d.score, d.max, d.final_position) == (4, 7, 4)
    d = score_drill(_sfba("1A", 4, [True] * 10))
    assert d.score == 7 and "start 4" in d.notes        # clamps at the top


def test_sfba_5b_has_eight_levels():
    d = score_drill(_sfba("5B", 6, [True, True, True]))
    assert (d.score, d.max) == (8, 8)
    with pytest.raises(ValueError, match="outside 1-7"):
        score_drill([ShotRecord(SID, DATE, "X", "", "2C", 1, 8, 1, "success")])


def test_sfba_replay_mismatch_and_unknown_drill():
    shots = _sfba("4D", 2, [True, False, True])
    shots[2].item = 5
    with pytest.raises(ValueError, match="disagrees"):
        score_drill(shots)
    with pytest.raises(ValueError, match="invalid"):
        ShotRecord(SID, DATE, "X", "", "6A", 1, 1, 1, "success")


def _clinic(drill, vals):
    return [
        ShotRecord(SID, DATE, "X", "", drill, i, i, 1,
                   "success" if v == 5 else "miss_pot", value=v)
        for i, v in enumerate(vals, 1)
    ]


def test_clinic_full_set_scores_total():
    ds = score_drill(_clinic("101A", [4, 5, 3, 5, 2]))
    assert (ds.score, ds.max, ds.n_shots) == (19, 25, 5)
    assert "INCOMPLETE" not in ds.notes


def test_clinic_partial_set_flagged_incomplete():
    ds = score_drill(_clinic("101A", [4, 5]))
    assert (ds.score, ds.max, ds.n_shots) == (9, 25, 2)
    assert "INCOMPLETE" in ds.notes


def test_clinic_value_outcome_consistency():
    bad = _clinic("101A", [4])
    bad[0].outcome = "success"          # 4 balls cannot be a success
    with pytest.raises(ValueError, match="disagrees"):
        score_drill(bad)
    bad2 = _clinic("101B", [5])
    bad2[0].outcome = "miss_pot"        # 5 balls must be a success
    with pytest.raises(ValueError, match="disagrees"):
        score_drill(bad2)


def test_clinic_try_numbering_and_bounds():
    gap = _clinic("101C", [3, 3])
    gap[1].item = 3                     # tries must be 1..n with no gap
    with pytest.raises(ValueError, match="tries"):
        score_drill(gap)
    with pytest.raises(ValueError, match="tries"):
        score_drill(_clinic("101C", [5, 5, 5, 5, 5, 5]))  # > 5 tries
    with pytest.raises(ValueError, match="value"):
        score_drill(_clinic("101D", [6]))                 # > 5 balls
    with pytest.raises(ValueError, match="invalid"):
        ShotRecord(SID, DATE, "X", "", "104A", 1, 1, 1, "success")


# ---------------------------------------------------------------------------
# VEPP Vol. V drill 156 — six-point break (exam X, drill V156)
# ---------------------------------------------------------------------------

def _v156(specs):
    """specs: list of (value, outcome, fail_detail)."""
    return [ShotRecord(SID, DATE, "X", "", "V156", i, i, 1, outc, v, fd)
            for i, (v, outc, fd) in enumerate(specs, 1)]


def test_v156_median_of_three_and_letters():
    ds = score_drill(_v156([(4, "success", "r,c,z,p"),
                            (6, "success", "r,c,s,z,p,l"),
                            (2, "success", "r,p")]))
    assert (ds.score, ds.max, ds.n_shots) == (4, 6, 3)
    assert "INCOMPLETE" not in ds.notes


def test_v156_golden_break_scores_six():
    ds = score_drill(_v156([(6, "success", "golden")]))
    assert (ds.score, ds.max) == (6, 6)
    assert "INCOMPLETE" in ds.notes
    with pytest.raises(ValueError, match="golden"):
        score_drill(_v156([(5, "success", "golden")]))


def test_v156_scratch_caps_at_one():
    ds = score_drill(_v156([(1, "foul", "scratch; r")]))
    assert ds.score == 1
    with pytest.raises(ValueError, match="scratch"):
        score_drill(_v156([(2, "foul", "scratch")]))
    with pytest.raises(ValueError, match="scratch"):
        score_drill(_v156([(3, "success", "scratch r,c,z")]))


def test_v156_validation():
    with pytest.raises(ValueError, match="disagree"):
        score_drill(_v156([(3, "success", "r,c")]))
    with pytest.raises(ValueError, match="value"):
        score_drill(_v156([(7, "success", "")]))
    with pytest.raises(ValueError, match="breaks"):   # items out of order
        rows = _v156([(3, "success", ""), (3, "success", "")])
        rows[1] = ShotRecord(SID, DATE, "X", "", "V156", 2, 3, 1,
                             "success", 3, "")
        score_drill(rows)


def test_v156_any_number_of_breaks_median_of_all():
    # ruling S009 (2026-09-04): items 1..N, median of all, INCOMPLETE < 3
    ds = score_drill(_v156([(3, "success", "")] * 10))
    assert (ds.score, ds.n_shots) == (3, 10)
    assert ds.notes == "VEPP 156 break, median of 10"
    ds = score_drill(_v156([(5, "success", "r,c,s,z,l"), (3, "success", "r,s,l"),
                            (1, "foul", "scratch; r"), (3, "success", "r,s,p")]))
    assert (ds.score, ds.n_shots) == (3, 4)          # median of 1,3,3,5
    assert "INCOMPLETE" not in ds.notes
    ds = score_drill(_v156([(2, "success", ""), (5, "success", ""),
                            (3, "success", ""), (4, "success", "")]))
    assert ds.score == 3                             # even count: floor(3.5)
    ds = score_drill(_v156([(4, "success", ""), (2, "success", "")]))
    assert "INCOMPLETE (2 of 3 breaks)" in ds.notes
    with pytest.raises(ValueError, match="golden break cannot scratch"):
        score_drill(_v156([(6, "foul", "golden scratch")]))


# ---------------------------------------------------------------------------
# Zero-dependency runner: `python test_bu_scoring.py`
# ---------------------------------------------------------------------------

# --- V162 combination/carom drill -----------------------------------------

def _v162_shot(item, points, shots, outcome=None, detail=None):
    return ShotRecord(
        session_id="T", date="2026-08-31", exam="X", level="", drill="V162",
        seq=item, item=item, sub_attempt=1,
        outcome=outcome or ("success" if points else "miss_pot"),
        value=points, fail_detail=detail if detail is not None
        else f"shots={shots}", notes="",
    )


def test_v162_totals_and_efficiency():
    d = score_drill([_v162_shot(1, 10, 22), _v162_shot(2, 14, 24)])
    assert d.score == 24 and d.max == 46
    assert "0.52/shot" in d.notes


def test_v162_requires_shot_count():
    try:
        score_drill([_v162_shot(1, 10, 22, detail="")])
    except ValueError as e:
        assert "shots=" in str(e)
    else:
        raise AssertionError("missing shots= should raise")


def test_v162_points_cannot_exceed_shots():
    try:
        score_drill([_v162_shot(1, 9, 5)])
    except ValueError as e:
        assert "impossible" in str(e)
    else:
        raise AssertionError("points > shots should raise")


def test_v162_outcome_must_match_value():
    try:
        score_drill([_v162_shot(1, 0, 6, outcome="success")])
    except ValueError as e:
        assert "disagrees" in str(e)
    else:
        raise AssertionError("zero-point success should raise")


def test_v162_runs_must_be_ordered():
    try:
        score_drill([_v162_shot(1, 3, 6), _v162_shot(3, 3, 6)])
    except ValueError as e:
        assert "in order" in str(e)
    else:
        raise AssertionError("gap in run numbers should raise")


# --- S3B: SFBA clinic Station 3 break drill --------------------------------

def _s3b(specs):
    """specs: list of (value, fail_detail[, outcome])."""
    rows = []
    for i, spec in enumerate(specs, 1):
        v, fd = spec[0], spec[1]
        outc = spec[2] if len(spec) > 2 else ("success" if v else "miss_pot")
        rows.append(ShotRecord(SID, DATE, "X", "", "S3B", i, i, 1, outc, v, fd,
                               "clinic Station 3 break"))
    return rows


def test_s3b_sums_ten_breaks_to_sixty_max():
    specs = [(4, "CR CZ BP AS"), (1, "SP"), (1, "BP"), (0, ""), (1, "CR"),
             (2, "CR BP"), (4, "CR BP AS SP"), (3, "CR BP AS"),
             (6, "9B"), (0, "", "foul")]
    d = score_drill(_s3b(specs))
    assert (d.score, d.max, d.n_shots) == (22, 60, 10)
    assert d.notes == "SFBA clinic Station 3 break; 10 breaks"


def test_s3b_partial_sheet_flagged_incomplete():
    d = score_drill(_s3b([(3, "CR CZ AS"), (2, "CR SP")]))
    assert (d.score, d.max) == (5, 60)
    assert "INCOMPLETE (2 of 10 breaks)" in d.notes
    with pytest.raises(ValueError, match="in order"):
        score_drill(_s3b([(1, "CR")] * 11))


def test_s3b_validation():
    with pytest.raises(ValueError, match="disagree"):
        score_drill(_s3b([(3, "CR CZ")]))              # 2 codes, value 3
    with pytest.raises(ValueError, match="9 on the break"):
        score_drill(_s3b([(5, "9B")]))                 # 9B is always 6
    with pytest.raises(ValueError, match="foul scores 0"):
        score_drill(_s3b([(2, "CR BP", "foul")]))
    with pytest.raises(ValueError, match="disagrees"):
        score_drill(_s3b([(0, "", "success")]))        # 0 points is a miss
    with pytest.raises(ValueError, match="value"):
        score_drill(_s3b([(7, "")]))
    # lowercase free text never counts as a criterion code
    d = score_drill(_s3b([(2, "CR BP, as it rolled")]))
    assert d.score == 2


# --- GH9: Dr. Dave 9-ball ghost, handicapped -------------------------------

def _gh9(specs):
    """specs: list of (value, remove[, outcome])."""
    from bu_scoring import gh9_rack_max
    rows = []
    for i, spec in enumerate(specs, 1):
        v, k = spec[0], spec[1]
        outc = (spec[2] if len(spec) > 2
                else "success" if v == gh9_rack_max(k) else "miss_pot")
        rows.append(ShotRecord(SID, DATE, "X", "", "GH9", i, i, 1, outc, v,
                               f"remove={k}",
                               "9-ball ghost, lowest removed, 9 respots"))
    return rows


def test_gh9_rack_max_and_totals():
    from bu_scoring import gh9_rack_max
    assert gh9_rack_max(6) == 4 and gh9_rack_max(5) == 5 and gh9_rack_max(0) == 10
    # S007 run 1 of record: remove-6 racks 1-9 (one run-out), remove-5 rack 10
    d = score_drill(_gh9([(1, 6), (1, 6), (1, 6), (0, 6), (0, 6), (2, 6),
                          (1, 6), (2, 6), (4, 6), (1, 5)]))
    assert (d.score, d.max, d.n_shots) == (13, 41, 10)
    assert d.notes == "9-ball ghost, handicapped; 10 racks"


def test_gh9_handicap_can_move_between_racks():
    d = score_drill(_gh9([(4, 6), (5, 5), (2, 4)]))
    assert (d.score, d.max) == (11, 4 + 5 + 6)


def test_gh9_validation():
    with pytest.raises(ValueError, match="remove="):
        score_drill([ShotRecord(SID, DATE, "X", "", "GH9", 1, 1, 1,
                                "miss_pot", 1, "", "")])
    with pytest.raises(ValueError, match="0-4"):
        score_drill(_gh9([(5, 6)]))                    # above rack max
    with pytest.raises(ValueError, match="disagrees"):
        score_drill(_gh9([(4, 6, "miss_pot")]))        # run-out must succeed
    with pytest.raises(ValueError, match="disagrees"):
        score_drill(_gh9([(3, 6, "success")]))         # short of a run-out
    with pytest.raises(ValueError, match="in order"):
        score_drill(_gh9([(1, 6), (1, 6)])[1:])        # racks must start at 1
    with pytest.raises(ValueError, match="outside 0-8"):
        score_drill(_gh9([(1, 9)]))


# --- Shot-log replay: grouping, unscored rulings, sharding -----------------

_SHOTS_TEXT = "\n".join([
    "session_id,date,exam,level,drill,seq,item,sub_attempt,outcome,value,"
    "fail_detail,notes",
    # S6 Bachelors run 1 (2/3) and run 2 (3/3)
    "S004,2026-08-29,II,B,S6,1,1,1,success,,,pocket=head-right",
    "S004,2026-08-29,II,B,S6,2,2,1,miss_pot,,,pocket=head-right",
    "S004,2026-08-29,II,B,S6,3,3,1,success,,,pocket=head-right",
    "S004,2026-08-29,II,B,S6,1,1,1,success,,,pocket=head-right; run=2",
    "S004,2026-08-29,II,B,S6,2,2,1,success,,,pocket=head-right; run=2",
    "S004,2026-08-29,II,B,S6,3,3,1,success,,,pocket=head-right; run=2",
    # a ladder whose position log breaks the rule, ruled unscored
    "S007,2026-09-01,I,,F5,1,4,1,miss_pot,,,unscored by ruling S007",
    "S007,2026-09-01,I,,F5,2,4,1,miss_pot,,,unscored by ruling S007",
    # a normal F5 run 2 that scores
    "S007,2026-09-01,I,,F5,1,4,1,success,,,\"pocket=head-right; run=2\"",
    "S007,2026-09-01,I,,F5,2,5,1,miss_pot,,almost,pocket=head-right; run=2",
]) + "\n"


def test_replay_groups_by_run_and_skips_unscored():
    from bu_scoring import derive_drill_scores, parse_shots_csv
    shots = parse_shots_csv(_SHOTS_TEXT)
    assert len(shots) == 10 and shots[8].notes == "pocket=head-right; run=2"
    scores, skipped = derive_drill_scores(shots)
    assert skipped == [("S007", "I", "", "F5", 1)]
    keyed = {(d.session_id, d.drill, d.notes): d.score for d in scores}
    assert keyed == {("S004", "S6", ""): 2, ("S004", "S6", "run=2"): 3,
                     ("S007", "F5", "INCOMPLETE; run=2"): 4}


def test_replay_rejects_half_tagged_ruling():
    from bu_scoring import derive_drill_scores, parse_shots_csv
    text = _SHOTS_TEXT.replace(
        "S007,2026-09-01,I,,F5,2,4,1,miss_pot,,,unscored by ruling S007",
        "S007,2026-09-01,I,,F5,2,3,1,miss_pot,,,")
    with pytest.raises(ValueError, match="every row"):
        derive_drill_scores(parse_shots_csv(text))


def test_replay_csv_roundtrip_and_header_check():
    from bu_scoring import derive_drill_scores, drill_scores_csv, parse_shots_csv
    scores, _ = derive_drill_scores(parse_shots_csv(_SHOTS_TEXT))
    out = drill_scores_csv(scores).splitlines()
    assert out[0].startswith("session_id,date,exam,level,drill,score,max")
    assert out[1] == "S004,2026-08-29,II,B,S6,2,3,,,3,"
    assert out[2] == "S004,2026-08-29,II,B,S6,3,3,,,3,run=2"
    assert out[3] == "S007,2026-09-01,I,,F5,4,10,4,0,2,INCOMPLETE; run=2"
    with pytest.raises(ValueError, match="header"):
        parse_shots_csv("a,b,c\n1,2,3\n")


def test_split_shots_csv_is_lossless(tmp_path=None):
    import os
    import tempfile

    from bu_scoring import load_shots, shard_title, split_shots_csv
    shards = split_shots_csv(_SHOTS_TEXT)
    assert sorted(shards) == ["S004", "S007"]
    header = _SHOTS_TEXT.splitlines(keepends=True)[0]
    assert all(t.startswith(header) for t in shards.values())
    rebuilt = header + "".join(t[len(header):] for _, t in sorted(shards.items()))
    assert rebuilt == _SHOTS_TEXT
    with tempfile.TemporaryDirectory() as d:
        for sid, text in shards.items():
            with open(os.path.join(d, shard_title(sid)), "w") as fh:
                fh.write(text)
        # archives and the old monolithic master must be ignored
        for decoy in ("BU_shots_S004_archive_20260901_2038.csv",
                      "BU_shots.csv", "BU_shots_archive_20260901_2038.csv"):
            with open(os.path.join(d, decoy), "w") as fh:
                fh.write(_SHOTS_TEXT)
        assert len(load_shots(d)) == 10
        assert [s.session_id for s in load_shots(d)][0] == "S004"


# --- Shard parts: a session too large for one Drive write ---------------

def _s007_text():
    from bu_scoring import split_shots_csv
    return split_shots_csv(_SHOTS_TEXT)["S007"]     # 4 rows, 2 instances


def test_shard_parts_fit_returns_input_unchanged():
    from bu_scoring import split_shard_parts
    text = _s007_text()
    assert split_shard_parts(text, max_bytes=len(text.encode())) == [text]


def test_shard_parts_break_between_drill_instances_and_roundtrip():
    from bu_scoring import parse_shots_csv, split_shard_parts
    text = _s007_text()
    lines = text.splitlines(keepends=True)
    header, rows = lines[0], lines[1:]
    n = lambda *ls: sum(len(x.encode()) for x in ls)     # noqa: E731
    # room for the header + the 2-row unscored instance, but not for the
    # first row of the next instance too -> the cut lands on the boundary
    limit = n(header, rows[0], rows[1]) + n(rows[2]) - 1
    parts = split_shard_parts(text, max_bytes=limit)
    assert len(parts) == 2
    assert parts[0] == header + rows[0] + rows[1]
    assert parts[1] == header + rows[2] + rows[3]
    assert all(len(p.encode()) <= limit for p in parts)
    assert header + "".join(p[len(header):] for p in parts) == text
    assert len(parse_shots_csv(parts[0])) == 2 and len(parse_shots_csv(parts[1])) == 2


def test_shard_parts_split_an_oversize_instance_by_rows():
    from bu_scoring import split_shard_parts
    text = _s007_text()
    lines = text.splitlines(keepends=True)
    header = lines[0]
    limit = len(header.encode()) + max(len(r.encode()) for r in lines[1:])
    parts = split_shard_parts(text, max_bytes=limit)     # one row per part
    assert len(parts) == 4
    assert all(p.startswith(header) and p.count("\n") == 2 for p in parts)
    assert header + "".join(p[len(header):] for p in parts) == text
    with pytest.raises(ValueError, match="one session"):
        split_shard_parts(_SHOTS_TEXT)                   # S004 + S007 mixed
    with pytest.raises(ValueError, match="no room"):
        split_shard_parts(text, max_bytes=10)


def test_parts_load_in_order_and_layout_is_validated():
    import os
    import tempfile

    from bu_scoring import list_shards, load_shots, shard_title, split_shard_parts, split_shots_csv
    assert shard_title("S008", 3) == "BU_shots_S008_p3.csv"
    with pytest.raises(ValueError, match="from 1"):
        shard_title("S008", 0)
    shards = split_shots_csv(_SHOTS_TEXT)
    header = _SHOTS_TEXT.splitlines(keepends=True)[0]
    s7_rows = _s007_text().splitlines(keepends=True)[1:]
    with tempfile.TemporaryDirectory() as d:
        def put(name, text):
            with open(os.path.join(d, name), "w") as fh:
                fh.write(text)
        put(shard_title("S004"), shards["S004"])
        # S007 as eleven parts: p10 must sort after p2 (numeric, not lexical)
        for k in range(1, 12):
            row = s7_rows[(k - 1) % len(s7_rows)]
            put(shard_title("S007", k), header + row)
        put("BU_shots_S007_p1_archive_20260902_0900.csv", header)  # ignored
        names = list_shards(d)
        assert names[0] == "BU_shots_S004.csv"
        assert names[1:3] == ["BU_shots_S007_p1.csv", "BU_shots_S007_p2.csv"]
        assert names[-1] == "BU_shots_S007_p11.csv"
        shots = load_shots(d)
        assert len(shots) == 6 + 11
        assert [s.session_id for s in shots[:6]] == ["S004"] * 6
        # a whole shard AND parts for one session would load rows twice
        put(shard_title("S007"), _s007_text())
        with pytest.raises(ValueError, match="both"):
            list_shards(d)
        os.remove(os.path.join(d, shard_title("S007")))
        os.remove(os.path.join(d, shard_title("S007", 5)))   # gap: 1-4, 6-11
        with pytest.raises(ValueError, match="no gaps"):
            load_shots(d)
    # the parts of a real split load back identically
    parts = split_shard_parts(_s007_text(), max_bytes=200)
    with tempfile.TemporaryDirectory() as d:
        for k, p in enumerate(parts, 1):
            with open(os.path.join(d, shard_title("S007", k)), "w") as fh:
                fh.write(p)
        assert [s.seq for s in load_shots(d)] == [1, 2, 1, 2]


# --- Cross-file consistency check --------------------------------------------

_S004_ROW = "S004,2026-08-29,,II,B,practice,S6;S6-r2,9,10,1,,,kick drill twice"
_S007_ROW = "S007,2026-09-01,,I,,practice,F5;F5-r2,9,5,2,,,run 1 ruled unscored"


def _consistent_dir(d, sharded_sessions=False):
    """Write shards + both masters that agree with each other into dir d.

    `sharded_sessions=True` stores the sessions master as two parts (one
    row each) instead of the monolithic BU_sessions.csv.
    """
    import os

    from bu_scoring import (
        DRILL_SCORES_FILE,
        SESSIONS_FILE,
        SESSIONS_HEADER,
        derive_drill_scores,
        drill_scores_csv,
        parse_shots_csv,
        sessions_title,
        shard_title,
        split_shots_csv,
    )
    for sid, text in split_shots_csv(_SHOTS_TEXT).items():
        with open(os.path.join(d, shard_title(sid)), "w") as fh:
            fh.write(text)
    scores, _ = derive_drill_scores(parse_shots_csv(_SHOTS_TEXT))
    with open(os.path.join(d, DRILL_SCORES_FILE), "w") as fh:
        fh.write(drill_scores_csv(scores))
    if sharded_sessions:
        for k, row in enumerate((_S004_ROW, _S007_ROW), start=1):
            with open(os.path.join(d, sessions_title(k)), "w") as fh:
                fh.write(SESSIONS_HEADER + "\n" + row + "\n")
        return
    sessions = SESSIONS_HEADER + "\n" + "\n".join([_S004_ROW, _S007_ROW]) + "\n"
    with open(os.path.join(d, SESSIONS_FILE), "w") as fh:
        fh.write(sessions)


def _session_row(**over):
    """A sessions-master row dict for S004 of _SHOTS_TEXT, with overrides."""
    from bu_scoring import SESSIONS_HEADER
    row = dict(zip(SESSIONS_HEADER.split(","), _S004_ROW.split(",")))
    row.update(over)
    return row


def _edit(d, name, old, new):
    import os
    p = os.path.join(d, name)
    text = open(p).read()
    assert text.count(old) == 1, (name, old)
    open(p, "w").write(text.replace(old, new))


def test_check_consistency_passes_on_agreeing_files():
    import tempfile

    from bu_scoring import check_consistency, instance_labels, parse_shots_csv
    shots = parse_shots_csv(_SHOTS_TEXT)
    assert instance_labels([s for s in shots if s.session_id == "S007"]) == ["F5", "F5-r2"]
    with tempfile.TemporaryDirectory() as d:
        _consistent_dir(d)
        assert check_consistency(d) == []


def test_session_fields_and_rebuild_scores_are_derived_not_typed():
    import os
    import tempfile

    from bu_scoring import (
        DRILL_SCORES_FILE,
        check_consistency,
        merge_drill_scores,
        parse_shots_csv,
        session_fields,
        split_shots_csv,
    )
    shots = parse_shots_csv(_SHOTS_TEXT)
    s7 = [s for s in shots if s.session_id == "S007"]
    assert session_fields(s7) == {"session_id": "S007", "date": "2026-09-01",
                                  "exam": "I", "level": "",
                                  "drills_run": "F5;F5-r2"}
    s4 = [s for s in shots if s.session_id == "S004"]
    assert session_fields(s4)["exam"] == "II" and session_fields(s4)["level"] == "B"
    with pytest.raises(ValueError, match="one session"):
        session_fields(shots)
    # rebuild: a hand-mangled S007 block is replaced by its replay, S004 kept
    with tempfile.TemporaryDirectory() as d:
        _consistent_dir(d)
        live = open(os.path.join(d, DRILL_SCORES_FILE)).read()
        mangled = live.replace("S007,2026-09-01,I,,F5,4,10,4,0,2,INCOMPLETE; run=2",
                               "S007,2026-09-01,I,,F5,9,10,4,,2,\"; run=2\"")
        assert mangled != live
        assert merge_drill_scores(mangled, s7) == live          # S007 re-derived
        assert merge_drill_scores(live, s7) == live             # idempotent
        # a session with no shard in the merge is kept verbatim
        assert "S004,2026-08-29,II,B,S6,2,3,,,3," in merge_drill_scores(mangled, s7)
        # end to end: rebuilt file passes the check
        open(os.path.join(d, DRILL_SCORES_FILE), "w").write(merge_drill_scores(mangled, shots))
        assert check_consistency(d) == []
    # a re-save of an amended shard never duplicates its rows
    shards = split_shots_csv(_SHOTS_TEXT)
    twice = merge_drill_scores(merge_drill_scores(live, s7), s7)
    assert twice.count("S007,") == 1
    assert shards["S007"].count("\n") == 5


def test_check_consistency_catches_each_kind_of_drift():
    import tempfile

    from bu_scoring import DRILL_SCORES_FILE, SESSIONS_FILE, check_consistency

    def findings(name, old, new):
        with tempfile.TemporaryDirectory() as d:
            _consistent_dir(d)
            _edit(d, name, old, new)
            return check_consistency(d)

    def errors(f):
        return [x for x in f if x.startswith("ERROR")]

    def warns(f):
        return [x for x in f if x.startswith("WARN")]

    s004 = "S004,2026-08-29,,II,B,practice,S6;S6-r2,9,10,1,,,kick drill twice\n"
    s007 = "S007,2026-09-01,,I,,practice,F5;F5-r2,9,5,2,,,run 1 ruled unscored\n"
    s6_r1 = "S004,2026-08-29,II,B,S6,2,3,,,3,\n"
    s6_r2 = "S004,2026-08-29,II,B,S6,3,3,,,3,run=2\n"

    # a session saved in shards but missing from BU_sessions.csv
    f = findings(SESSIONS_FILE, s007, "")
    assert any("S007: shard present but no row" in x for x in errors(f))
    # a routine save has only the new shard: other sessions are skipped
    # (WARN), unless --full, where a missing shard is an ERROR
    import os
    with tempfile.TemporaryDirectory() as d:
        _consistent_dir(d)
        os.remove(os.path.join(d, "BU_shots_S004.csv"))
        part = check_consistency(d)
        assert not errors(part) and any("not checked" in x for x in warns(part))
        assert any("['S004']" in x for x in errors(check_consistency(d, full=True)))
    # drills_run disagrees with the shard (a run forgotten / invented)
    f = findings(SESSIONS_FILE, "S6;S6-r2", "S6;S6-r2;S6-r3")
    assert any("drills_run" in x for x in errors(f))
    # same set, different order -> warning only
    f = findings(SESSIONS_FILE, "S6;S6-r2", "S6-r2;S6")
    assert not errors(f) and any("order" in x for x in warns(f))
    # exam / level / date fields
    f = findings(SESSIONS_FILE, ",,II,B,", ",,II;X,B,")
    assert any("exam field" in x for x in errors(f))
    f = findings(SESSIONS_FILE, ",,II,B,", ",,II,M,")
    assert any("level field" in x for x in errors(f))
    f = findings(SESSIONS_FILE, "S007,2026-09-01", "S007,2026-09-02")
    assert any("date" in x for x in errors(f))
    # a hand-edited score, a missing drill row, and a stray row
    f = findings(DRILL_SCORES_FILE, s6_r1, s6_r1.replace(",2,3,", ",3,3,"))
    assert any("score='3'->'2'" in x for x in errors(f))
    f = findings(DRILL_SCORES_FILE, s6_r2, "")
    assert any("missing instance S004 S6 run 2" in x for x in errors(f))
    f = findings(DRILL_SCORES_FILE, s6_r2,
                 s6_r2 + "S007,2026-09-01,I,,F5,4,10,4,0,2,INCOMPLETE\n")
    assert any("no shots behind it" in x for x in errors(f))
    # note drift is cosmetic
    f = findings(DRILL_SCORES_FILE, ",3,run=2\n", ",3,run=2; paused\n")
    assert not errors(f) and any("note" in x for x in warns(f))
    # derived numbers typed into sessions prose (quoted: the note has commas)
    f = findings(SESSIONS_FILE, s004,
                 s004.replace("kick drill twice",
                              '"kick drill twice (2/3/3), 4 scratches in 6 shots"'))
    assert not errors(f) and sum("derivable" in x for x in warns(f)) == 2
    # a drill instance whose rows carry different pocket tags
    row = "S004,2026-08-29,II,B,S6,2,2,1,miss_pot,,,pocket=head-right\n"
    f = findings("BU_shots_S004.csv", row, row.replace("head-right", "head-left"))
    assert any("mixed pocket tags" in x for x in errors(f))


# --- Sessions master in parts -------------------------------------------------

def _touch(d, *names):
    import os

    from bu_scoring import SESSIONS_HEADER
    for n in names:
        with open(os.path.join(d, n), "w") as fh:
            fh.write(SESSIONS_HEADER + "\n")


def test_list_session_files_layouts():
    import tempfile

    from bu_scoring import SESSIONS_RE, list_session_files

    assert SESSIONS_RE.match("BU_sessions.csv").group(1) is None
    assert SESSIONS_RE.match("BU_sessions_p12.csv").group(1) == "12"
    assert not SESSIONS_RE.match("BU_sessions_archive_2026-09-07.csv")
    assert not SESSIONS_RE.match("BU_shots_S001.csv")
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(ValueError, match="no BU_sessions"):
            list_session_files(d)
        _touch(d, "BU_sessions_archive_old.csv")        # archives never count
        with pytest.raises(ValueError, match="no BU_sessions"):
            list_session_files(d)
        _touch(d, "BU_sessions.csv")
        assert list_session_files(d) == ["BU_sessions.csv"]
        _touch(d, "BU_sessions_p1.csv")
        with pytest.raises(ValueError, match="both"):   # two layouts at once
            list_session_files(d)
    with tempfile.TemporaryDirectory() as d:
        _touch(d, "BU_sessions_p2.csv", "BU_sessions_p1.csv", "BU_sessions_p3.csv")
        assert list_session_files(d) == [
            "BU_sessions_p1.csv", "BU_sessions_p2.csv", "BU_sessions_p3.csv"]
    with tempfile.TemporaryDirectory() as d:
        _touch(d, "BU_sessions_p1.csv", "BU_sessions_p3.csv")
        with pytest.raises(ValueError, match="no gaps"):
            list_session_files(d)


def test_load_sessions_concatenates_and_validates():
    import os
    import tempfile

    from bu_scoring import SESSIONS_HEADER, load_sessions, sessions_csv

    with tempfile.TemporaryDirectory() as d:
        _consistent_dir(d, sharded_sessions=True)
        rows = load_sessions(d)
        assert [r["session_id"] for r in rows] == ["S004", "S007"]
        assert rows[1]["notes"] == "run 1 ruled unscored"
        # writer round-trips what the loader read
        assert sessions_csv(rows) == "\n".join([SESSIONS_HEADER, _S004_ROW,
                                                _S007_ROW]) + "\n"
        # a header that drifts in any part is refused
        with open(os.path.join(d, "BU_sessions_p2.csv"), "w") as fh:
            bad = SESSIONS_HEADER.replace("fatigue_1to5", "fatigue")
            fh.write(bad + "\n" + _S007_ROW + "\n")
        with pytest.raises(ValueError, match="header"):
            load_sessions(d)
        # the same session in two parts is refused
        with open(os.path.join(d, "BU_sessions_p2.csv"), "w") as fh:
            fh.write(SESSIONS_HEADER + "\n" + _S004_ROW + "\n")
        with pytest.raises(ValueError, match="S004: duplicate"):
            load_sessions(d)


def test_sessions_csv_quotes_like_esc():
    from bu_scoring import SESSIONS_HEADER, sessions_csv
    row = _session_row(notes='said "fine", left early')
    text = sessions_csv([row])
    assert text.splitlines()[0] == SESSIONS_HEADER
    assert text.endswith(',"said ""fine"", left early"\n')
    with pytest.raises(ValueError, match="keys"):
        sessions_csv([{"session_id": "S999"}])


def test_check_consistency_passes_on_sharded_sessions():
    import tempfile

    from bu_scoring import check_consistency
    with tempfile.TemporaryDirectory() as d:
        _consistent_dir(d, sharded_sessions=True)
        assert check_consistency(d) == []
        assert check_consistency(d, full=True) == []


def test_check_consistency_warns_near_write_ceiling():
    import os
    import tempfile

    from bu_scoring import SHARD_PART_MAX_BYTES, check_consistency, sessions_title
    with tempfile.TemporaryDirectory() as d:
        _consistent_dir(d, sharded_sessions=True)
        pad = "x" * int(SHARD_PART_MAX_BYTES * 0.9)
        with open(os.path.join(d, sessions_title(2)), "a") as fh:
            fh.write(",".join(["S999", "2026-09-09", "", "I", "", "practice",
                               "", "9", "", "", "", "", pad]) + "\n")
        f = check_consistency(d)
        assert not any(x.startswith("ERROR") for x in f)
        assert any("BU_sessions_p2.csv" in x and "write ceiling" in x for x in f)


def test_append_session_row_appends_to_last_part():
    import os
    import tempfile

    from bu_scoring import SESSIONS_HEADER, append_session_row, check_consistency, load_sessions, sessions_title
    with tempfile.TemporaryDirectory() as d:
        _consistent_dir(d, sharded_sessions=True)
        os.remove(os.path.join(d, sessions_title(2)))       # S007 row not yet saved
        row = dict(zip(SESSIONS_HEADER.split(","), _S007_ROW.split(",")))
        title, text = append_session_row(d, row)
        assert title == sessions_title(1)
        assert text == SESSIONS_HEADER + "\n" + _S004_ROW + "\n" + _S007_ROW + "\n"
        assert open(os.path.join(d, title)).read() == text  # written for `check`
        assert [r["session_id"] for r in load_sessions(d)] == ["S004", "S007"]
        assert check_consistency(d) == []
        # the same row twice is refused
        with pytest.raises(ValueError, match="already has a row"):
            append_session_row(d, row)


def test_append_session_row_opens_next_part_on_overflow():
    import os
    import tempfile

    from bu_scoring import SESSIONS_HEADER, append_session_row, check_consistency, sessions_title
    with tempfile.TemporaryDirectory() as d:
        _consistent_dir(d, sharded_sessions=True)
        os.remove(os.path.join(d, sessions_title(2)))
        row = dict(zip(SESSIONS_HEADER.split(","), _S007_ROW.split(",")))
        p1 = open(os.path.join(d, sessions_title(1))).read()
        title, text = append_session_row(d, row, max_bytes=len(p1) + 10)
        assert title == sessions_title(2)
        assert text == SESSIONS_HEADER + "\n" + _S007_ROW + "\n"
        assert open(os.path.join(d, sessions_title(1))).read() == p1  # untouched
        assert check_consistency(d) == []


def test_append_session_row_monolith_overflow_asks_for_rename():
    import os
    import tempfile

    from bu_scoring import SESSIONS_FILE, SESSIONS_HEADER, append_session_row
    with tempfile.TemporaryDirectory() as d:
        _consistent_dir(d)                                  # monolithic layout
        with open(os.path.join(d, SESSIONS_FILE), "w") as fh:
            fh.write(SESSIONS_HEADER + "\n" + _S004_ROW + "\n")
        row = dict(zip(SESSIONS_HEADER.split(","), _S007_ROW.split(",")))
        with pytest.raises(ValueError, match="rename it to BU_sessions_p1.csv"):
            append_session_row(d, row, max_bytes=200)
        # fits: the monolith is simply extended
        title, _ = append_session_row(d, row)
        assert title == SESSIONS_FILE


def test_append_session_row_checks_derived_fields_against_shard():
    import os
    import tempfile

    from bu_scoring import SESSIONS_HEADER, append_session_row, sessions_title
    with tempfile.TemporaryDirectory() as d:
        _consistent_dir(d, sharded_sessions=True)
        os.remove(os.path.join(d, sessions_title(2)))
        with pytest.raises(ValueError, match="S007: drills_run"):
            append_session_row(d, _session_row(
                session_id="S007", date="2026-09-01", exam="I", level="",
                drills_run="F5"))
        with pytest.raises(ValueError, match="S007: exam"):
            append_session_row(d, _session_row(
                session_id="S007", date="2026-09-01", exam="X", level="",
                drills_run="F5;F5-r2"))
        with pytest.raises(ValueError, match="no shard"):
            append_session_row(d, _session_row(session_id="S999"))
        with pytest.raises(ValueError, match="row keys"):
            append_session_row(d, {"session_id": "S007"})
        with pytest.raises(ValueError, match="S004: already"):
            append_session_row(d, _session_row())
        assert sorted(n for n in os.listdir(d) if n.startswith("BU_sessions")) == [
            sessions_title(1)]                               # nothing written
        assert SESSIONS_HEADER.startswith("session_id")


# --- Drill-scores master in parts ----------------------------------------------

def _clone_s004(sid):
    """S004's shard and sessions row relabelled as session `sid`."""
    from bu_scoring import split_shots_csv
    shard = split_shots_csv(_SHOTS_TEXT)["S004"].replace("\nS004,", f"\n{sid},")
    return shard, _S004_ROW.replace("S004,", f"{sid},", 1)


def _scores_dir(d, layout, shards=None):
    """A consistent directory for clones of S004.

    `layout` is a list of session-id lists, one per drill-scores part, or a
    flat list of ids for the monolithic BU_drill_scores.csv. `shards` (default:
    every id in the layout) are the shards written; their sessions rows are
    written to one BU_sessions.csv whatever the drill-scores layout.
    """
    import os

    from bu_scoring import (
        DRILL_SCORES_FILE,
        SESSIONS_FILE,
        SESSIONS_HEADER,
        derive_drill_scores,
        drill_scores_csv,
        drill_scores_title,
        parse_shots_csv,
        shard_title,
    )
    nested = bool(layout) and isinstance(layout[0], list)
    ids = [s for part in layout for s in part] if nested else list(layout)
    shards = ids if shards is None else shards
    rows = []
    for sid in sorted(set(ids) | set(shards)):
        shard, row = _clone_s004(sid)
        rows.append(row)
        if sid in shards:
            with open(os.path.join(d, shard_title(sid)), "w") as fh:
                fh.write(shard)
    with open(os.path.join(d, SESSIONS_FILE), "w") as fh:
        fh.write(SESSIONS_HEADER + "\n" + "\n".join(rows) + "\n")

    def scores(sids):
        out = []
        for sid in sids:
            out += derive_drill_scores(parse_shots_csv(_clone_s004(sid)[0]))[0]
        return drill_scores_csv(out)

    texts = ({drill_scores_title(k): scores(p) for k, p in enumerate(layout, 1)}
             if nested else {DRILL_SCORES_FILE: scores(layout)})
    for name, text in texts.items():
        with open(os.path.join(d, name), "w") as fh:
            fh.write(text)
    return texts


def _concat(texts):
    lines = []
    for i, t in enumerate(texts):
        lines += t.splitlines(keepends=True)[0 if i == 0 else 1:]
    return "".join(lines)


def test_list_drill_score_files_layouts():
    import os
    import tempfile

    from bu_scoring import DRILL_SCORES_HEADER, DRILL_SCORES_RE, drill_scores_title, list_drill_score_files

    def touch(d, *names):
        for n in names:
            with open(os.path.join(d, n), "w") as fh:
                fh.write(DRILL_SCORES_HEADER + "\n")

    assert DRILL_SCORES_RE.match("BU_drill_scores.csv").group(1) is None
    assert DRILL_SCORES_RE.match("BU_drill_scores_p3.csv").group(1) == "3"
    assert not DRILL_SCORES_RE.match("BU_drill_scores_archive_20261107_0500.csv")
    assert not DRILL_SCORES_RE.match("BU_drill_scores_p2_archive_20261107_0500.csv")
    assert drill_scores_title() == "BU_drill_scores.csv"
    assert drill_scores_title(2) == "BU_drill_scores_p2.csv"
    with pytest.raises(ValueError, match="numbered from 1"):
        drill_scores_title(0)
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(ValueError, match="no BU_drill_scores"):
            list_drill_score_files(d)
        touch(d, "BU_drill_scores_archive_20261107_0500.csv")
        with pytest.raises(ValueError, match="no BU_drill_scores"):
            list_drill_score_files(d)
        touch(d, "BU_drill_scores.csv")
        assert list_drill_score_files(d) == ["BU_drill_scores.csv"]
        touch(d, "BU_drill_scores_p1.csv")
        with pytest.raises(ValueError, match="both"):
            list_drill_score_files(d)
    with tempfile.TemporaryDirectory() as d:
        touch(d, "BU_drill_scores_p10.csv", "BU_drill_scores_p2.csv")
        with pytest.raises(ValueError, match="no gaps"):
            list_drill_score_files(d)
        touch(d, *(f"BU_drill_scores_p{k}.csv" for k in (1, 3, 4, 5, 6, 7, 8, 9)))
        assert list_drill_score_files(d)[-2:] == [   # numeric, not lexical
            "BU_drill_scores_p9.csv", "BU_drill_scores_p10.csv"]


def test_rebuild_monolith_that_fits_stays_monolithic():
    import tempfile

    from bu_scoring import DRILL_SCORES_FILE, apply_drill_score_plan, check_consistency, load_shots, plan_drill_scores
    with tempfile.TemporaryDirectory() as d:
        texts = _scores_dir(d, ["S004", "S005"])
        plan = plan_drill_scores(d, load_shots(d))
        assert [(s.action, s.title) for s in plan] == [("unchanged", DRILL_SCORES_FILE)]
        assert plan[0].text == texts[DRILL_SCORES_FILE]
        _edit(d, DRILL_SCORES_FILE, "S005,2026-08-29,II,B,S6,2,", "S005,2026-08-29,II,B,S6,3,")
        plan = plan_drill_scores(d, load_shots(d))
        assert [(s.action, s.title, s.source) for s in plan] == [
            ("replace", DRILL_SCORES_FILE, DRILL_SCORES_FILE)]
        apply_drill_score_plan(d, plan)
        assert check_consistency(d) == []


def test_rebuild_monolith_overflow_splits_by_rename_then_create():
    import os
    import tempfile

    from bu_scoring import (
        DRILL_SCORES_FILE,
        apply_drill_score_plan,
        check_consistency,
        drill_scores_title,
        list_drill_score_files,
        load_shots,
        merge_drill_scores,
        plan_drill_scores,
    )
    with tempfile.TemporaryDirectory() as d:
        # S004-S006 are on the monolith; S008 is the new session being saved
        texts = _scores_dir(d, ["S004", "S005", "S006"],
                            shards=["S004", "S005", "S006", "S008"])
        live = texts[DRILL_SCORES_FILE]
        limit = len(live.encode()) + 10
        shots = load_shots(d)
        plan = plan_drill_scores(d, shots, limit)
        assert [(s.action, s.title, s.source) for s in plan] == [
            ("rename", drill_scores_title(1), DRILL_SCORES_FILE),
            ("create", drill_scores_title(2), "")]
        assert plan[0].text == live                       # p1 is the old file
        assert plan[1].text.count("\nS008,") == 2 and plan[1].rows == 2
        assert all(s.size <= limit for s in plan)
        # storage split only: header-once concatenation == monolithic merge
        assert _concat([s.text for s in plan]) == merge_drill_scores(live, shots)
        apply_drill_score_plan(d, plan)
        assert list_drill_score_files(d) == [drill_scores_title(1),
                                             drill_scores_title(2)]
        assert not os.path.exists(os.path.join(d, DRILL_SCORES_FILE))
        assert check_consistency(d) == [] and check_consistency(d, full=True) == []
        # idempotent: a re-run changes nothing
        again = plan_drill_scores(d, load_shots(d), limit)
        assert [s.action for s in again] == ["unchanged", "unchanged"]


def test_rebuild_parts_routine_save_changes_only_the_last_part():
    import tempfile

    from bu_scoring import apply_drill_score_plan, check_consistency, drill_scores_title, load_shots, plan_drill_scores
    with tempfile.TemporaryDirectory() as d:
        texts = _scores_dir(d, [["S004", "S005"], ["S006", "S007"]],
                            shards=["S004", "S005", "S006", "S007", "S008"])
        p1, p2 = texts[drill_scores_title(1)], texts[drill_scores_title(2)]
        assert len(p1) == len(p2)
        # room left in p2: the new session is appended to it
        plan = plan_drill_scores(d, load_shots(d), 8000)
        assert [(s.action, s.title) for s in plan] == [
            ("unchanged", drill_scores_title(1)), ("replace", drill_scores_title(2))]
        assert plan[1].text.startswith(p2) and plan[1].rows == 6
        # p2 full: p2 is left alone and p3 is opened for the new session
        plan = plan_drill_scores(d, load_shots(d), len(p2.encode()) + 10)
        assert [(s.action, s.title) for s in plan] == [
            ("unchanged", drill_scores_title(1)), ("unchanged", drill_scores_title(2)),
            ("create", drill_scores_title(3))]
        assert plan[0].text == p1 and plan[1].text == p2 and plan[2].rows == 2
        apply_drill_score_plan(d, plan)
        assert check_consistency(d) == []


def test_rebuild_closes_a_part_past_the_fill_line_to_new_sessions():
    import tempfile

    from bu_scoring import (
        CEILING_WARN_FRACTION,
        DRILL_SCORES_FILE,
        apply_drill_score_plan,
        check_consistency,
        drill_scores_title,
        load_shots,
        merge_drill_scores,
        plan_drill_scores,
    )
    with tempfile.TemporaryDirectory() as d:
        texts = _scores_dir(d, ["S004", "S005", "S006"],
                            shards=["S004", "S005", "S006", "S008", "S009"])
        live = texts[DRILL_SCORES_FILE]
        # the monolith is at ~90% of the limit: S008 and S009 would fit,
        # but the full file is closed and both go to a new part
        limit = int(len(live.encode()) / 0.9)
        assert len(live.encode()) > limit * CEILING_WARN_FRACTION
        shots = load_shots(d)
        plan = plan_drill_scores(d, shots, limit)
        assert [(s.action, s.title) for s in plan] == [
            ("rename", drill_scores_title(1)), ("create", drill_scores_title(2))]
        assert plan[1].rows == 4
        assert _concat([s.text for s in plan]) == merge_drill_scores(live, shots)
        apply_drill_score_plan(d, plan)
        f = check_consistency(d)
        assert f == [], f           # closed p1 is not flagged near the ceiling
    with tempfile.TemporaryDirectory() as d:
        # an amend-only rebuild of a full part opens no empty part
        texts = _scores_dir(d, ["S004", "S005"])
        limit = int(len(texts[DRILL_SCORES_FILE].encode()) / 0.9)
        plan = plan_drill_scores(d, load_shots(d), limit)
        assert [(s.action, s.title) for s in plan] == [("unchanged", DRILL_SCORES_FILE)]


def test_rebuild_parts_amend_rederives_in_place_and_cascades():
    import tempfile

    from bu_scoring import (
        apply_drill_score_plan,
        check_consistency,
        drill_scores_title,
        load_shots,
        merge_drill_scores,
        plan_drill_scores,
    )
    with tempfile.TemporaryDirectory() as d:
        texts = _scores_dir(d, [["S004", "S006"], ["S007", "S008"]])
        p1 = texts[drill_scores_title(1)]
        # a hand-mangled score in p1 is re-derived in p1; p2 untouched
        _edit(d, drill_scores_title(1), "S006,2026-08-29,II,B,S6,2,",
              "S006,2026-08-29,II,B,S6,1,")
        plan = plan_drill_scores(d, load_shots(d), 8000)
        assert [(s.action, s.title) for s in plan] == [
            ("replace", drill_scores_title(1)), ("unchanged", drill_scores_title(2))]
        assert plan[0].text == p1
        apply_drill_score_plan(d, plan)
        assert check_consistency(d) == []
    with tempfile.TemporaryDirectory() as d:
        # S005 (shard present, rows missing) belongs inside p1's range; p1
        # then overflows and its last session S006 moves to the front of p2
        texts = _scores_dir(d, [["S004", "S006"], ["S007"]],
                            shards=["S004", "S005", "S006", "S007"])
        p1 = texts[drill_scores_title(1)]
        live = _concat(texts.values())
        shots = load_shots(d)
        plan = plan_drill_scores(d, shots, len(p1.encode()) + 10)
        assert [s.action for s in plan] == ["replace", "replace"]
        sids = [[ln.split(",")[0] for ln in s.text.splitlines()[1:]] for s in plan]
        assert sids == [["S004"] * 2 + ["S005"] * 2, ["S006"] * 2 + ["S007"] * 2]
        assert _concat([s.text for s in plan]) == merge_drill_scores(live, shots)
        apply_drill_score_plan(d, plan)
        assert check_consistency(d) == []


def test_rebuild_parts_splits_one_large_session_by_rows():
    import tempfile

    from bu_scoring import DRILL_SCORES_HEADER, load_shots, plan_drill_scores
    with tempfile.TemporaryDirectory() as d:
        texts = _scores_dir(d, ["S004"])
        one_row = len(DRILL_SCORES_HEADER) + 1 + 40
        plan = plan_drill_scores(d, load_shots(d), one_row)
        assert [(s.action, s.rows) for s in plan] == [("replace", 1), ("create", 1)]
        assert _concat([s.text for s in plan]) == texts["BU_drill_scores.csv"]
        with pytest.raises(ValueError, match="exceeds"):
            plan_drill_scores(d, load_shots(d), len(DRILL_SCORES_HEADER) + 10)


def test_check_consistency_reads_drill_score_parts():
    import os
    import tempfile

    from bu_scoring import SHARD_PART_MAX_BYTES, check_consistency, drill_scores_title
    with tempfile.TemporaryDirectory() as d:
        _scores_dir(d, [["S004"], ["S005"]])
        assert check_consistency(d, full=True) == []
        # a row missing from part 2 / duplicated across parts are both seen
        _edit(d, drill_scores_title(2), "S005,2026-08-29,II,B,S6,3,3,,,3,run=2\n", "")
        f = check_consistency(d)
        assert any("missing instance S005 S6 run 2" in x for x in f)
        _edit(d, drill_scores_title(2), "S005,2026-08-29,II,B,S6,2,3,,,3,\n",
              "S005,2026-08-29,II,B,S6,2,3,,,3,\nS004,2026-08-29,II,B,S6,2,3,,,3,\n")
        assert any("duplicate drill-instance rows" in x for x in check_consistency(d))
    with tempfile.TemporaryDirectory() as d:
        _scores_dir(d, [["S004"], ["S005"]])
        pad = "S005,2026-08-29,II,B,S6,2,3,,,3," + "x" * int(SHARD_PART_MAX_BYTES * 0.9)
        _edit(d, drill_scores_title(2), "S005,2026-08-29,II,B,S6,2,3,,,3,\n", pad + "\n")
        f = check_consistency(d)
        assert not any(x.startswith("ERROR") for x in f)
        assert any("BU_drill_scores_p2.csv" in x and "write ceiling" in x for x in f)
    with tempfile.TemporaryDirectory() as d:
        _scores_dir(d, [["S004"], ["S005"]])
        with open(os.path.join(d, drill_scores_title(1))) as src, \
                open(os.path.join(d, "BU_drill_scores.csv"), "w") as dst:
            dst.write(src.read())
        with pytest.raises(ValueError, match="both"):
            check_consistency(d)


def test_rebuild_scores_cli_writes_parts_and_prints_drive_calls():
    import os
    import subprocess
    import sys
    import tempfile

    import bu_scoring as _eng
    from bu_scoring import DRILL_SCORES_FILE, drill_scores_title
    engine = os.path.abspath(_eng.__file__)
    with tempfile.TemporaryDirectory() as d:
        texts = _scores_dir(d, ["S004", "S005"], shards=["S004", "S005", "S006"])
        limit = len(texts[DRILL_SCORES_FILE].encode()) + 10
        out = subprocess.run([sys.executable, engine, "rebuild-scores", d, str(limit)],
                             capture_output=True, text=True, check=True).stdout
        lines = out.splitlines()
        assert lines[0].startswith(drill_scores_title(1)) and "RENAME" in lines[0]
        assert lines[1].startswith(drill_scores_title(2)) and "CREATE" in lines[1]
        assert lines[-1].startswith("2 Drive change(s)")
        assert "session_id," not in out                    # never CSV on stdout
        chk = subprocess.run([sys.executable, engine, "check", d],
                             capture_output=True, text=True, check=False)
        assert chk.returncode == 0, chk.stdout


# --- Repo layout (git, 2026-12-03): max_bytes 0 = one file, no ceiling ------

def test_rebuild_max_bytes_zero_keeps_one_file_however_large():
    import tempfile

    from bu_scoring import DRILL_SCORES_FILE, apply_drill_score_plan, check_consistency, load_shots, plan_drill_scores
    with tempfile.TemporaryDirectory() as d:
        # the same set-up that splits at a small limit (see the overflow test)
        texts = _scores_dir(d, ["S004", "S005", "S006"],
                            shards=["S004", "S005", "S006", "S008"])
        assert len(texts[DRILL_SCORES_FILE].encode()) > 100
        plan = plan_drill_scores(d, load_shots(d), 0)
        assert [(s.action, s.title) for s in plan] == [("replace", DRILL_SCORES_FILE)]
        assert plan[0].text.count("\nS008,") == 2
        apply_drill_score_plan(d, plan)
        assert check_consistency(d, full=True) == []
        again = plan_drill_scores(d, load_shots(d), 0)
        assert [s.action for s in again] == ["unchanged"]


def test_append_session_row_max_bytes_zero_never_opens_a_part():
    import os
    import tempfile

    from bu_scoring import SESSIONS_FILE, SESSIONS_HEADER, append_session_row
    with tempfile.TemporaryDirectory() as d:
        _consistent_dir(d)                                  # monolithic layout
        with open(os.path.join(d, SESSIONS_FILE), "w") as fh:
            fh.write(SESSIONS_HEADER + "\n" + _S004_ROW + "\n")
        row = dict(zip(SESSIONS_HEADER.split(","), _S007_ROW.split(",")))
        title, text = append_session_row(d, row, max_bytes=0)
        assert title == SESSIONS_FILE
        assert text == SESSIONS_HEADER + "\n" + _S004_ROW + "\n" + _S007_ROW + "\n"
        assert sorted(n for n in os.listdir(d) if n.startswith("BU_sessions")) == [
            SESSIONS_FILE]


def test_add_session_cli_accepts_max_bytes_zero():
    import os
    import subprocess
    import sys
    import tempfile

    import bu_scoring as _eng
    from bu_scoring import SESSIONS_FILE, SESSIONS_HEADER
    engine = os.path.abspath(_eng.__file__)
    with tempfile.TemporaryDirectory() as d:
        _consistent_dir(d)
        with open(os.path.join(d, SESSIONS_FILE), "w") as fh:
            fh.write(SESSIONS_HEADER + "\n" + _S004_ROW + "\n")
        row = os.path.join(d, "row_S007.csv")
        with open(row, "w") as fh:
            fh.write(SESSIONS_HEADER + "\n" + _S007_ROW + "\n")
        out = subprocess.run([sys.executable, engine, "add-session", d, row, "0"],
                             capture_output=True, text=True, check=True).stdout
        assert out.startswith(SESSIONS_FILE + ":") and "2 rows" in out


def test_check_has_no_write_ceiling_for_single_file_masters():
    import os
    import tempfile

    from bu_scoring import SESSIONS_FILE, SESSIONS_HEADER, SHARD_PART_MAX_BYTES, check_consistency
    with tempfile.TemporaryDirectory() as d:
        _consistent_dir(d)                                  # monolithic layout
        big = _S004_ROW.replace("kick drill twice", "kick drill " + "x" * SHARD_PART_MAX_BYTES)
        with open(os.path.join(d, SESSIONS_FILE), "w") as fh:
            fh.write(SESSIONS_HEADER + "\n" + big + "\n" + _S007_ROW + "\n")
        assert os.path.getsize(os.path.join(d, SESSIONS_FILE)) > SHARD_PART_MAX_BYTES
        assert not [f for f in check_consistency(d) if "ceiling" in f]


if __name__ == "__main__":
    import sys
    import traceback

    tests = [(name, fn) for name, fn in list(globals().items())
             if name.startswith("test_") and callable(fn)]
    failures = 0
    for name, fn in tests:
        try:
            fn()
        except Exception:  # noqa: BLE001 — a runner must catch any failure
            failures += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{len(tests) - failures} passed, {failures} failed "
          f"of {len(tests)} tests")
    sys.exit(1 if failures else 0)
