"""Tests of collision.py, the rule that finds the frame of the ball-on-ball collision in the front view.

Run with `python -m pytest test_collision.py` or `python test_collision.py`.

The tracks are made up: an object ball at rest whose detected centre alternates between two places from one frame to
the next, as it does under the hall's 120 Hz lights at 240 frames per second, and which then moves away. `_first_rule`
is the rule as it was until 2026-11-30, kept here to show what the change is for and that nothing else changed.
"""
from __future__ import annotations

import numpy as np

import collision

JUMP_SHOT_6 = (3.43, -6.19)          # px between even and odd frames on cut shot 6, the largest of the ten clips


def _track(n: int = 3000, hit: int = 2001, jump: tuple[float, float] = (0.0, 0.0), noise: float = 0.3,
           placed_at: int = 0, drift: float = 0.0, seed: int = 1) -> np.ndarray:
    """An object-ball track [x, y, r] per frame: at rest at (500, 1600), struck in frame `hit`, then 15 px farther away
    in every frame, gone from the picture 40 frames later. `jump` moves the centre in every odd frame (the flicker),
    `placed_at` lets the ball stand 40 px away until that frame, `drift` moves the rest position by that many px in a
    straight line between the first frame and the hit."""
    rng = np.random.default_rng(seed)
    ob = np.empty((n, 3))
    ob[:, 0], ob[:, 1], ob[:, 2] = 500.0, 1600.0, 85.0
    ob[:, :2] += rng.normal(0.0, noise, (n, 2))
    ob[1::2, 0] += jump[0]
    ob[1::2, 1] += jump[1]
    ob[:hit, 1] += np.linspace(-drift, 0.0, hit)
    ob[:placed_at, 0] += 40.0
    ob[hit:, 0] -= 15.0 * (np.arange(n - hit) + 1)
    ob[hit + 40:] = np.nan
    return ob


def _first_rule(ob: np.ndarray) -> int | None:
    """The rule as it was: 'at rest' judged on single frames, 3 px in both passes."""
    n = len(ob)
    ob0, coll = np.nanmedian(ob[n // 4:], 0), None
    for _ in (0, 1):
        dd = np.hypot(ob[:, 0] - ob0[0], ob[:, 1] - ob0[1])
        for i in range(200, n - 6):
            if np.all(dd[i:i + 5] > 6) and np.all(np.diff(dd[i:i + 5]) > 0) and np.nanmedian(dd[i - 60:i]) < 3:
                coll = i
                break
        if coll:
            ob0 = np.nanmedian(ob[coll - 300:coll - 5], 0)
    return coll


def test_pair_mean_cancels_the_flicker_and_fills_a_missing_frame() -> None:
    x = np.array([[1.0], [np.nan], [3.0], [5.0]])
    assert np.array_equal(collision.pair_mean(x), np.array([[1.0], [3.0], [4.0], [5.0]]))
    flicker = np.tile([[0.0, 0.0], [3.43, -6.19]], (50, 1))
    assert np.allclose(collision.pair_mean(flicker)[:-1], [1.715, -3.095])


def test_without_flicker_both_rules_find_the_hit() -> None:
    ob = _track()
    coll, ob0, rest_px = collision.find(ob)
    assert coll == _first_rule(ob) == 2001
    assert len(rest_px) == 2 and max(rest_px) < 1.0                    # far inside both limits
    assert np.allclose(ob0[:2], [500.0, 1600.0], atol=0.2)


def test_flicker_of_cut_shot_6_the_first_rule_fails_and_the_rule_on_pairs_does_not() -> None:
    found = []
    for seed in range(20):                                             # the first rule sits on its limit: it passes or
        ob = _track(jump=JUMP_SHOT_6, noise=0.8, seed=seed)            # fails with the noise, as it did on two machines
        coll, _, rest_px = collision.find(ob)
        assert coll == 2001
        assert rest_px[0] < collision.LOOSE_PX / 2 and rest_px[1] < collision.STRICT_PX / 2
        found.append(_first_rule(ob))
    assert None in found                                               # some of the 20 find no shot under the first rule


def test_a_ball_placed_late_and_a_drifting_rest_position() -> None:
    assert collision.find(_track(placed_at=1200, jump=(0.5, 2.0)))[0] == 2001
    coll, _, rest_px = collision.find(_track(drift=3.0, jump=(0.5, 2.0)))
    assert coll == 2001 and rest_px[1] < 1.0                           # the second pass measures against the last 300 frames


def test_a_ball_that_is_never_struck() -> None:
    ob = _track(hit=2990, jump=JUMP_SHOT_6)
    ob[2990:] = ob[2980:2990]                                          # it stays where it is to the end of the clip
    coll, _, rest_px = collision.find(ob)
    assert coll is None and rest_px == []


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(len(tests), "tests passed")
