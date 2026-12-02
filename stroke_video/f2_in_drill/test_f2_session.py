"""Pins the numbers quoted to the player on 2026-11-30 for F2 runs 1 to 4."""

import math

import numpy as np
import pytest

import f2_session as f2

SHOTS = f2.read_shots()
REF = f2.in_runs(SHOTS, f2.REFERENCE_RUNS)
LINE = f2.goods_line(REF)


def test_counts():
    assert len(REF) == 40
    assert sum(s.good for s in REF) == 18


def test_goods_line():
    assert LINE.means[2] == pytest.approx(4.625)
    assert LINE.means[3] == pytest.approx(6.3)
    assert LINE.means[4] == pytest.approx(8.75)
    assert LINE.means[5] == pytest.approx(11.5)
    assert LINE.slope == pytest.approx(2.31, abs=0.01)


def test_scatter_and_stop_rate():
    sc = f2.scatter(REF, LINE)
    assert sc.sd == pytest.approx(2.56, abs=0.01)
    assert sc.mean == pytest.approx(-0.59, abs=0.01)
    assert f2.stop_rate(sc.sd) == pytest.approx(0.44, abs=0.01)
    assert f2.stop_rate(sc.sd / 2) == pytest.approx(0.76, abs=0.01)
    assert f2.stop_rate(sc.sd * f2.LEVER_RATIO) == pytest.approx(0.65, abs=0.01)


def test_window_from_the_drills_rule_matches_the_good_shots_spread():
    assert f2.window_from_rule(4.0) == pytest.approx(1.43, abs=0.01)
    assert f2.window_from_rule(3.0) == pytest.approx(1.91, abs=0.01)


def test_far_shots_and_streaks():
    far = f2.far_shots(REF, LINE)
    assert len(far) == 11
    assert sum(d < 0 for _, d in far) == 8
    for shot, delta in far:  # where a call exists, the side of the line agrees with it
        if shot.direction == "forward":
            assert delta < 0
        if shot.direction == "back":
            assert delta > 0
    runs = [(st[0][0].run, st[0][0].n, st[-1][0].n) for st in f2.streaks(REF, LINE)]
    assert runs == [(2, 3, 6), (4, 6, 9)]


def test_travel_distance():
    assert f2.travel_m(4) == pytest.approx(41.5 * 0.0254)


def test_stun_offset_inverts_the_distance_formula():
    b = f2.stun_offset(1.0, 3.0)
    assert (3.0**2 / (f2.SLIDING_FRICTION * f2.G)) * b * (1 - b / 2) == pytest.approx(1.0)


def test_variance_test_on_made_up_data():
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 2.5, 4000)
    same = rng.normal(0, 2.5, 4000)
    tight = rng.normal(0, 1.5, 4000)
    assert f2.variance_test(ref, same)[0] == pytest.approx(1.0, abs=0.1)
    ratio, p = f2.variance_test(ref, tight)
    assert ratio == pytest.approx(0.36, abs=0.05)
    assert p < 1e-6


def test_observed_ratio_keeps_the_reading_error():
    assert f2.observed_ratio(1.0, 2.56) == pytest.approx(1.0)
    assert f2.observed_ratio(0.62, 2.56) == pytest.approx(0.69, abs=0.01)
    assert math.isclose(f2.observed_ratio(0.0, 2.0, reading_sd=1.0), 0.5)
