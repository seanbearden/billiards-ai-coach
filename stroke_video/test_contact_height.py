"""Tests of contact_height.py: the reading of the cue line's height at contact that the report was first made with, and
the one that replaced it (called the proposed reading here), which uses only frames before the hit and a line that
ignores outliers.

Run with `python -m pytest test_contact_height.py` or `python test_contact_height.py`. The traces are made up, except
in one test, which sets the readings against the numbers a run saved and is skipped without an out/ folder.
"""
from __future__ import annotations

import os

import numpy as np

import contact_height as ch
import paths

C = 200                              # first frame in which the ball has moved


def _approach(cs: float, level: float = -9.0, slope: float = 0.6, kick: float = 0.0, noise: float = 0.0,
              seed: int = 1) -> tuple[np.ndarray, float]:
    """A cue line that comes up in a straight line and, from the contact time on, lies `kick` mm farther from the
    ball's centre. Returns the heights per frame and the true height at the contact time."""
    k = np.arange(C + 10, dtype=float)
    h = level + slope * (k - cs)
    h += np.random.default_rng(seed).normal(0.0, noise, len(k)) if noise else 0.0
    h[k >= cs] += kick * np.sign(level)
    return h, level


def test_first_reading_is_the_formula_of_the_run() -> None:
    h, _ = _approach(C - 0.4, noise=0.5)
    h[C - 3] = np.nan
    kk = np.arange(C - 8, C)
    ok = np.isfinite(h[kk])
    as_in_block_py = float(-np.polyval(np.polyfit(kk[ok], h[kk][ok], 1), C - 0.4))
    assert ch.first_reading(h, C, C - 0.4) == -as_in_block_py


def test_a_straight_approach_is_read_alike_by_both() -> None:
    for cs in (C - 1.65, C - 1.0, C - 0.5, C - 0.01):
        h, truth = _approach(cs)
        r = ch.reading(h, C, cs)
        assert r is not None and abs(r.height - truth) < 1e-9 and r.near == r.frames == 8 and r.ok
        if cs >= C - 1:                                                # no frame of the first reading after the hit
            assert abs(ch.first_reading(h, C, cs) - truth) < 1e-9


def test_a_frame_after_the_hit_pulls_the_first_reading_and_not_the_proposed_one() -> None:
    cs = C - 1.5                                                       # frame C-1 was taken half a frame after the hit
    h, truth = _approach(cs, kick=2.5)
    first, r = ch.first_reading(h, C, cs), ch.reading(h, C, cs)
    assert abs((first - truth) - (-2.5 * 0.375)) < 1e-9                # weight of the last of 8 frames, read there: 3/8
    assert r is not None and abs(r.height - truth) < 1e-9
    assert list(ch.frames_before(h, C, cs)) == list(range(C - 9, C - 1))


def test_two_bad_frames_of_eight_do_not_carry_the_line_away_and_three_are_flagged() -> None:
    cs = C - 0.3
    h, truth = _approach(cs)
    h[C - 2] += 10.0
    h[C - 6] -= 7.0
    r = ch.reading(h, C, cs)
    assert r is not None and abs(r.height - truth) < 1e-9 and r.near == 6 and r.ok
    assert abs(ch.first_reading(h, C, cs) - truth) > 1.0
    h[C - 4] += 5.0
    r = ch.reading(h, C, cs)
    assert r is not None and r.near == 5 and not r.ok


def test_missing_frames() -> None:
    cs = C - 0.3
    h, truth = _approach(cs)
    h[[C - 1, C - 3]] = np.nan
    r = ch.reading(h, C, cs)
    assert r is not None and r.frames == 8 and abs(r.height - truth) < 1e-9      # two earlier frames take their place
    h[C - 12:C - 3] = np.nan
    assert ch.reading(h, C, cs) is None and ch.first_reading(h, C, cs) is None    # one frame left


def test_under_plain_noise_the_line_that_ignores_outliers_costs_little() -> None:
    cs, first, new = C - 0.5, [], []
    for seed in range(2000):
        h, truth = _approach(cs, noise=0.3, seed=seed)
        first.append(ch.first_reading(h, C, cs) - truth)
        new.append(ch.reading(h, C, cs).height - truth)
    assert abs(np.mean(first)) < 0.02 and abs(np.mean(new)) < 0.02
    assert 0.19 < np.std(first) < 0.23                                 # 0.3 mm x sqrt(1/8 + 4^2/42) = 0.21 mm
    assert np.std(new) < 1.25 * np.std(first)


def test_after_the_hit_measures_the_kick_on_both_sides_of_the_centre() -> None:
    for level in (-9.0, 9.0):                                          # below the centre (draw), above it (follow)
        cs = C - 1.4
        h, _ = _approach(cs, level=level, kick=2.5)
        rows = ch.after_the_hit(h, C, cs)
        assert [round(t, 1) for t, _ in rows] == [-0.6, 0.4, 1.4, 2.4, 3.4]
        assert abs(rows[0][1]) < 1e-9 and all(abs(x - 2.5) < 1e-9 for _, x in rows[1:])
    h, _ = _approach(C - 1.4, noise=4.0)
    assert ch.after_the_hit(h, C, C - 1.4) == []                       # no line before contact to measure against


def test_kick_summary_finds_a_kick_that_grows_with_the_surface_speed() -> None:
    """Made-up shots at two offsets and three ball speeds whose cue line is carried at the surface speed u for 1.5 ms
    from the contact time on: the summary gives that slope back, puts every frame after contact away from the centre,
    and leaves out a shot without a ball speed."""
    shots = []
    for n, (level, v) in enumerate([(-9.0, 3.0), (-9.0, 4.0), (-4.0, 3.0), (-4.0, 4.5), (9.0, 2.0), (9.0, 2.5), (4.0, 2.5)], 1):
        cs = C - 1.4 + 0.1 * n
        h, _ = _approach(cs, level=level, kick=1.5 * ch.surface_speed(v, level))
        shots.append(ch.Shot("stop", n, h, C, cs, None, v))
    h, _ = _approach(C - 1.2, kick=2.0)
    shots.append(ch.Shot("stop", 8, h, C, C - 1.2, None, None))        # no ball speed: in the frames, not in the fit
    k = ch.kick_summary(shots)
    assert k["n_lines"] == 8 and len(k["shots"]) == 7 and {f["n"] for f in k["frames"]} == set(range(1, 9))
    assert abs(k["fit"]["slope"] - 1.5) < 1e-6 and abs(k["fit"]["intercept"]) < 1e-6
    assert k["rank"]["u"][0] > 0.99 and k["first"] == {"away": 8, "n": 8, "p": 2 * 0.5 ** 8}
    before = [b for b in k["bins"] if b["hi"] <= 0]
    assert before and all(abs(b["median"]) < 1e-9 for b in before)
    assert all(b["away"] == b["n"] and b["toward"] == 0 for b in k["bins"] if b["lo"] >= 0)
    assert sum(b["n"] for b in k["bins"]) == sum(-1.0 <= f["t"] < 3.0 for f in k["frames"])
    assert k["left"]["n"] == 3 and abs(k["left"]["median"]) < 1e-9          # shots 5 to 7 have a frame in the last half frame
    by = k["by_block"]["stop"]                                           # one block: on the line, and following u inside it
    assert by["n"] == 7 and abs(by["residual"]) < 1e-6 and by["rho"] > 0.99 and by["u_lo"] < by["u_hi"]


def test_kick_summary_shows_what_a_push_that_starts_early_leaves_in_the_reading() -> None:
    """Made-up noisy shots whose last frame before the contact time already lies 0.6 mm farther from the centre: the
    proposed reading takes a part of that over, and "left" says how much. Without that displacement nothing is left.
    (Without noise nothing would be left either: one displaced frame of eight does not move a Theil-Sen line.)"""
    def made_up(displaced: float) -> list[ch.Shot]:
        shots = []
        for n in range(1, 41):
            level = [-9.0, -6.0, -3.0, 3.0, 6.0, 9.0, -8.0, 8.0][n % 8]
            cs = C - 0.75 + 0.005 * n                                     # frame C-1 is the last frame before cs,
            h, _ = _approach(cs, level=level, slope=0.5 * float(np.sign(-level)), noise=0.2, seed=n)
            h[C - 1] += displaced * np.sign(level)                        # less than half a frame before cs
            shots.append(ch.Shot("stop", n, h, C, cs, None, 3.0 + 0.02 * n))
        return shots

    left = ch.kick_summary(made_up(0.6))["left"]
    assert left["n"] == 40 and left["away"] >= 35 and 0.08 < left["median"] < 0.4 and left["p"] < 1e-4
    none = ch.kick_summary(made_up(0.0))["left"]
    assert none["n"] == 40 and abs(none["median"]) < 0.05 and none["p"] > 0.05


def test_steiger_z_holds_its_level_when_two_readings_are_equally_good() -> None:
    """Two readings of the same heights with the same noise: the test should call them different at its 5% level in
    about 5% of made-up sessions, and it should not care which reading is named first."""
    rng = np.random.default_rng(3)
    n, runs, called = 57, 4000, 0
    for _ in range(runs):
        x = rng.normal(0.0, 4.0, n)
        y = -0.8 * x + rng.normal(0.0, 3.0, n)
        a, b = x + rng.normal(0.0, 1.5, n), x + rng.normal(0.0, 1.5, n)
        r = np.corrcoef([y, a, b])
        z, p = ch.steiger_z(r[0, 1], r[0, 2], r[1, 2], n)
        called += p < 0.05
        assert abs(z + ch.steiger_z(r[0, 2], r[0, 1], r[1, 2], n)[0]) < 1e-12
    assert 0.035 < called / runs < 0.065
    assert ch.steiger_z(0.5, 0.5, 0.9, 40) == (0.0, 1.0)


def test_against_outside_sides_with_the_reading_that_has_less_error() -> None:
    """Made-up shots: the speed ratio falls with the true offset, the proposed reading has 0.3 mm of error and the
    first reading 2.5 mm."""
    rng = np.random.default_rng(5)
    offset = rng.uniform(0.0, 14.0, 60)
    ratio = 1.33 - 0.02 * offset + rng.normal(0.0, 0.05, 60)
    c = ch.against_outside(-(offset + rng.normal(0.0, 2.5, 60)), -(offset + rng.normal(0.0, 0.3, 60)), ratio, n_boot=2000)
    assert c["n"] == 60 and c["rho_proposed"] < c["rho_first"] < 0
    assert c["z"] < -1.96 and c["p"] < 0.05                      # the proposed reading correlates more negatively
    assert c["boot_lo"] < c["boot_median"] < c["boot_hi"] < 0 and c["boot_share"] > 0.975
    same = ch.against_outside(offset, offset, ratio, n_boot=200)
    assert same["z"] == 0.0 and same["p"] == 1.0 and same["boot_share"] == 0.0 and same["rho_between"] > 0.999999
    # ranks 1, 2.5, 2.5, 4 against 4, 2, 3, 1: -4.5 / sqrt(4.5 * 5)
    assert abs(ch.rank_correlation(np.array([1.0, 2.0, 2.0, 5.0]), np.array([3.0, 1.0, 2.0, 0.0])) + np.sqrt(0.9)) < 1e-12


def test_surface_speed() -> None:
    assert abs(ch.surface_speed(4.0, 8.4) - 2.5 * 4.0 * (8.4 / 28.575) * np.sqrt(1 - (8.4 / 28.575) ** 2)) < 1e-12
    assert abs(ch.surface_speed(4.0, 8.4) - 2.81) < 0.005
    assert ch.surface_speed(4.0, 0.0) == 0.0 and ch.surface_speed(4.0, -8.4) == ch.surface_speed(4.0, 8.4)


def test_what_a_run_saves_beside_the_proposed_reading() -> None:
    cs = C - 0.3
    h, _ = _approach(cs)
    assert ch.saved_fields(ch.reading(h, C, cs), 9.1) == {"contact_reading": "before_hit", "contact_first": 9.1, "contact_frames": 8,
                                                          "contact_near": 8, "contact_ok": True, "contact_untrusted": None}
    h[[C - 2, C - 4, C - 6]] += 5.0
    bad = ch.reading(h, C, cs)
    saved = ch.saved_fields(bad, None)
    assert saved["contact_ok"] is False and saved["contact_untrusted"] == -bad.height      # mm below centre, as the run stores heights
    assert ch.saved_fields(None, None) == {"contact_reading": "before_hit", "contact_first": None, "contact_frames": 0,
                                           "contact_near": 0, "contact_ok": False, "contact_untrusted": None}


def test_a_line_that_cannot_be_trusted_gives_the_run_no_height_unless_it_keeps_them() -> None:
    cs = C - 0.3
    h, _ = _approach(cs)
    good = ch.reading(h, C, cs)
    assert ch.for_the_run(good) is good and ch.for_the_run(good, "keep") is good
    h[[C - 2, C - 4, C - 6]] += 5.0
    bad = ch.reading(h, C, cs)
    assert not bad.ok
    assert ch.for_the_run(bad) is None and ch.for_the_run(bad, "leave_out") is None
    assert ch.for_the_run(bad, "keep") is bad
    assert ch.for_the_run(None) is None and ch.for_the_run(None, "keep") is None


def test_the_run_reads_the_published_way_unless_told_otherwise() -> None:
    import subprocess
    import sys

    def setting(name: str, value: str | None) -> subprocess.CompletedProcess[str]:
        env = {k: v for k, v in os.environ.items() if k not in ("STROKE_CONTACT_READING", "STROKE_CONTACT_UNTRUSTED")}
        if value is not None:
            env["STROKE_" + name] = value
        return subprocess.run([sys.executable, "-c", f"import settings; print(settings.{name})"], env=env,
                              cwd=paths.HERE, capture_output=True, text=True, check=False)

    assert setting("CONTACT_READING", None).stdout.strip() == "before_hit"         # the published reading since 2026-11-30
    assert setting("CONTACT_READING", "first").stdout.strip() == "first"
    assert setting("CONTACT_READING", "before_hit").stdout.strip() == "before_hit"
    wrong = setting("CONTACT_READING", "theil_sen")
    assert wrong.returncode != 0 and "first or before_hit" in wrong.stderr
    assert setting("CONTACT_UNTRUSTED", None).stdout.strip() == "leave_out"
    assert setting("CONTACT_UNTRUSTED", "keep").stdout.strip() == "keep"
    wrong = setting("CONTACT_UNTRUSTED", "drop")
    assert wrong.returncode != 0 and "leave_out or keep" in wrong.stderr


def test_the_readings_give_the_numbers_a_run_saved() -> None:
    """Whatever reading the run in out/ was made with: the heights it saved are the ones this module gives, and a run
    with the proposed reading saved no height where the line cannot be trusted, or kept it if it was told to."""
    if not os.path.exists(paths.OUT + "stop_results.json"):
        if "PYTEST_CURRENT_TEST" in os.environ:
            import pytest

            pytest.skip("no out/ folder with a run's results")
        return
    import csv
    import json

    def num(x: str | None) -> float | None:
        return None if x in ("", None) else float(x)

    shots = ch.saved_shots(paths.OUT)
    assert len(shots) == 70
    saved: dict[tuple[str, int], dict[str, object]] = {}
    with open(paths.OUT + "stop_side_results.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            saved["stop", int(r["shot"])] = {"contact": num(r["tip_mm_below_centre_contact"]), "first": num(r.get("contact_first")),
                                             "untrusted": num(r.get("contact_untrusted")), "new": r.get("contact_reading") == "before_hit"}
    for block in list(ch.BLOCKS)[1:]:
        with open(f"{paths.OUT}{block}.json") as fh:
            for r in json.load(fh):
                saved[block, r["n"]] = {"contact": r["contact"], "first": r.get("contact_first"), "untrusted": r.get("contact_untrusted"),
                                        "new": r.get("contact_reading") == "before_hit"}
    kept = left_out = 0
    for s in shots:
        q = saved[s.block, s.n]
        near = 0.0501 if s.block == "stop" else 1e-9                    # the long-stop table keeps one decimal
        first = ch.first_reading(s.h, s.c, s.cs)
        if not q["new"]:
            assert (first is None and q["contact"] is None) or abs(-first - q["contact"]) < near
            continue
        r = ch.reading(s.h, s.c, s.cs)
        assert (first is None and q["first"] is None) or abs(-first - q["first"]) < near
        if r is None:
            assert q["contact"] is None and q["untrusted"] is None
        elif r.ok:
            assert abs(-r.height - q["contact"]) < near and q["untrusted"] is None
        else:
            assert abs(-r.height - q["untrusted"]) < near
            assert q["contact"] is None or abs(-r.height - q["contact"]) < near
            kept += q["contact"] is not None
            left_out += q["contact"] is None
    assert kept == 0 or left_out == 0, "a run either keeps the shots whose line cannot be trusted or leaves them out"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(len(tests), "tests passed")
