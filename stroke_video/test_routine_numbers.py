"""Tests of routine_numbers.py, the printout of the numbers the page quotes from the routine readings.

Run with `python -m pytest test_routine_numbers.py` or `python test_routine_numbers.py`. The data are made up.
"""
from __future__ import annotations

import numpy as np

import routine_numbers as rn


def _data() -> tuple[dict, dict]:
    """Twelve long stops: the six with one or two warm-up strokes lie farther from the median speed in the picture
    speed, and in the sound speed only two of them do."""
    warm = [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5]
    v = [3.5, 3.6, 3.8, 4.5, 4.4, 4.5, 4.19, 4.21, 4.2, 4.18, 4.22, 4.2]
    v_audio = [3.4, 3.5, 4.0, 4.0, 4.01, 3.99, 4.1, 3.9, 4.0, 3.95, 4.05, 4.0]
    shots = [{"block": "stop", "n": n + 1, "ok": True, "n_warm": w, "t_over": 2.0 + n, "set_pause": 0.2 + 0.1 * n,
              "a_c": 10.0 - 2 * n, "peak_ms": float(n) - 3, "v": v[n]} for n, w in enumerate(warm)]
    shots.append({"block": "stop", "n": 13, "ok": False})                       # no routine reading: counted nowhere
    shots[2]["a_c"] = None                                                      # read, but no acceleration
    d1 = {"shots": [{"n": n + 1, "v": a, "v_audio": b} for n, (a, b) in enumerate(zip(v, v_audio))] + [{"n": 13, "v": 9.0, "v_audio": 9.0}]}
    d2 = {"shots": shots, "names": {"stop": "Long stop"}, "summ": {"stop": {"name": "Long stop", "n": 13, "n_ok": 12, "v": 4.1}}}
    return d1, d2


def test_exact_permutation_count() -> None:
    hits, total = rn.exact_p(np.array([4.0, 5.0, 6.0]), np.array([1.0, 2.0, 3.0]))
    assert (hits, total) == (1, 20)                                             # only the observed split is this far apart
    hits, total = rn.exact_p(np.array([1.0, 6.0]), np.array([2.0, 3.0]))
    assert (hits, total) == (3, 6)                                              # mean 3.5 against 2.5: three of six splits reach it


def test_counts_leave_out_shots_without_a_reading() -> None:
    d1, d2 = _data()
    text = "\n".join(rn.report(d1, d2))
    assert "shots with a routine reading: 12 of 13; without: Long stop 13" in text
    assert "warm-up strokes: on 12 of 12 shots, from 1 to 5; shots per count: 1: 3, 2: 3, 3: 3, 4: 2, 5: 1" in text
    assert "seconds over the ball: 2.0 to 13.0" in text
    assert "pause before the final backswing 0.25 s or longer: 11 of 12" in text
    assert "still accelerating at contact: 4 of 11" in text                     # 10, 8, 4, 2 are positive; the third has none
    assert "top speed within 2 ms of contact: 5 of 12" in text                  # -2, -1, 0, 1, 2


def test_the_warm_up_statement_is_printed_for_both_speeds() -> None:
    d1, d2 = _data()
    stops = [s for s in d2["shots"] if s.get("ok")]
    pic = rn.warmups_against_speed(stops, {s["n"]: s["v"] for s in d1["shots"]})
    snd = rn.warmups_against_speed(stops, {s["n"]: s["v_audio"] for s in d1["shots"]})
    assert pic["n"] == snd["n"] == 12 and pic["n_few"] == pic["n_many"] == 6
    assert pic["few"] > 5 * pic["many"] and pic["perm"] == 1 and pic["splits"] == 924     # every low-count shot lies farther off
    assert snd["perm"] > 20 and snd["rho_p"] > 0.05                             # the second measurement does not carry it
    text = "\n".join(rn.report(d1, d2))
    assert "speed from the picture: one or two strokes" in text and "speed from the sound: one or two strokes" in text
    assert rn.warmups_against_speed(stops[:3], {1: 4.0, 2: 4.1, 3: 4.2}) is None          # too few shots for a statement


def test_shots_equally_far_from_the_median_are_ties() -> None:
    v = np.array([1.703, 2.775, 2.023, 2.216, 2.691, 2.303, 2.599, 3.161])     # eight slow follows: the median is the mean of 2.303 and 2.599
    off = rn.off_median(v)
    assert off[5] == off[6]                                                     # the middle two, equally far by construction
    assert np.allclose(off, np.abs(v - np.median(v)) / np.median(v) * 100)      # the same numbers as the page's chart
    stops = np.array([3.851, 4.142, 4.337, 4.383, 4.134, 3.964, 4.349, 4.223, 4.401, 3.54, 4.376, 3.644])
    off = rn.off_median(stops)
    assert off[5] == off[8]                                                     # long stops 7 and 10 tie by chance: 0.2185 m/s each side


def _two_blocks() -> list[dict]:
    """Two blocks of seven shots. In each, the longer over the ball, the closer the speed to the block's median."""
    part = [0.12, -0.09, 0.07, -0.05, 0.03, -0.01, 0.0]
    return [{"block": b, "n": i + 1, "ok": True, "t_over": t0 + i, "v": base * (1 + e)}
            for b, base, t0 in (("a", 2.0, 1.0), ("b", 4.0, 3.0)) for i, e in enumerate(part)]


def test_time_over_the_ball_against_speed() -> None:
    shots = _two_blocks()
    r = rn.time_against_speed(shots, lambda s: s["v"], shuffles=2000)
    assert r["n"] == 14 and r["per"] == {"a": (-1.0, 7), "b": (-1.0, 7)}
    assert r["rho"] < -0.99 and r["rho_p"] < 1e-6 and r["shuffle_p"] < 0.01 and r["slope"] < 0
    assert (r["n_longer"], r["n_shorter"], r["at_median"]) == (6, 6, 2)
    assert abs(r["longer"] - 1.0) < 1e-6 and abs(r["shorter"] - 9.0) < 1e-6      # medians of 3, 1, 0 and of 12, 9, 7 percent, twice
    again = rn.time_against_speed(shots, lambda s: s["v"], shuffles=2000)
    assert again["shuffle_p"] == r["shuffle_p"]                                 # the shuffles are seeded
    one = rn.time_against_speed(shots, lambda s: s["v"] if s["block"] == "a" else None, shuffles=10)
    assert one["n"] == 7 and list(one["per"]) == ["a"]                          # a block without a speed is left out
    assert rn.time_against_speed(shots[:4], lambda s: s["v"], shuffles=10) is None


def test_the_time_statement_is_printed_for_both_speeds() -> None:
    d1, d2 = _data()
    text = "\n".join(rn.report(d1, d2))
    assert "speed from the picture: pooled rank correlation" in text
    assert "speed from the sound on the long stops: pooled rank correlation" in text


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(len(tests), "tests passed")
