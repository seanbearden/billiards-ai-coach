"""Tests of analyze.contact_frame: the frame in which the cue ball first moves, from the ball's leading edge.

Run with `python -m pytest test_contact_frame.py` or `python test_contact_frame.py`. The traces are made up, except in
the last test, which sets the rule against the contact frames a run saved (it is skipped where there is no out/ folder).

The rule has three searches, each used only where the one before finds nothing. The third was added on 2026-11-30,
after a run on another machine with the final tracker rules found no contact on long stop 11: there the reading of the
resting ball flickers by 1 or 2 px, and one such frame in the 40 before the hit made the second search fail.
"""
from __future__ import annotations

import os

import numpy as np

import paths
import settings
from analyze import BLIP_PX, contact_frame

FPS = 240.0
SPEED = 17.0  # px per frame, about 4 m/s at the long stop's scale


def trace(rest: float = 1000.0, n_rest: int = 400, hit: float = 0.3, n_after: int = 12, before: tuple[float, int] | None = None) -> np.ndarray:
    """The leading edge of a ball that rests at `rest` for n_rest frames and is hit `hit` of a frame after the last
    of them. With before=(x, n) it first rests at x for n frames, as when the zoom changes inside a clip. The readings
    are whole pixels, as the tracker's are."""
    lead = np.full(n_rest, rest)
    flight = rest + SPEED * (np.arange(1, n_after + 1) - hit)
    if before is not None:
        lead = np.r_[np.full(before[1], before[0]), lead]
    return np.r_[lead, np.round(flight)]


def raises(lead: np.ndarray, rest: str) -> bool:
    try:
        contact_frame(lead, FPS, rest)
    except RuntimeError:
        return True
    return False


def test_a_clean_shot_is_found_by_the_main_search() -> None:
    lead = trace()
    for rest in ("local", "global"):
        c, cs, v = contact_frame(lead, FPS, rest)
        assert c == 400                                    # the first frame in which the ball has moved
        assert abs(cs - 399.3) < 0.05                      # the ball was hit 0.3 frame after frame 399
        assert abs(v - SPEED * FPS) < 0.01 * SPEED * FPS


def test_a_rest_that_is_not_the_clip_median_needs_the_second_search() -> None:
    lead = trace(before=(960.0, 2000))                     # the whole-clip median is 960, the ball rests at 1000 before the hit
    c, cs, v = contact_frame(lead, FPS, "global")
    assert c == 2400 and abs(cs - 2399.3) < 0.1 and abs(v - SPEED * FPS) < 0.02 * SPEED * FPS
    assert contact_frame(lead, FPS, "local")[0] == 2400    # the local rule finds it with the main search


def test_flicker_in_the_still_spell_does_not_lose_the_contact() -> None:
    clean = trace(before=(960.0, 2000))
    want = contact_frame(clean, FPS, "global")
    for back, step in ((9, 2.0), (27, 1.0), (1, -2.0), (0, 2.0), (0, 1.0)):   # frames before the last resting frame, px
        lead = clean.copy()
        lead[2399 - back] += step
        got = contact_frame(lead, FPS, "global")
        assert got[0] == want[0], (back, step)
        assert abs(got[2] - want[2]) < 1e-9
        # the contact time is measured from the spell's median, so a blip in the last resting frame does not move it
        # (the second search measures from that frame, and takes a blip of 1 px in it for the rest: 1/17 frame off)
        assert abs(got[1] - want[1]) < (1e-9 if abs(step) >= 1.5 or back else 1.01 / SPEED), (back, step)
    two = clean.copy()
    two[[2380, 2391]] += 2.0
    assert contact_frame(two, FPS, "global")[0] == want[0]


def test_flicker_alone_is_not_a_contact() -> None:
    lead = np.full(1200, 1000.0)
    lead[[300, 301, 640, 900, 901, 902]] += 2.0
    lead[[500, 777]] -= 2.0
    assert raises(lead, "global") and raises(lead, "local")


def test_a_spell_that_is_not_still_is_not_accepted() -> None:
    moving = trace(before=(960.0, 2000))
    moving[2385] += BLIP_PX + 0.5                          # one frame farther off than flicker goes
    assert raises(moving, "global")
    unread = trace(before=(960.0, 2000))
    unread[2362:2376] = np.nan                             # 14 of the 41 frames not read
    unread[2390] += 2.0
    assert raises(unread, "global")
    rolling = trace(before=(960.0, 2000))
    rolling[2360:2400] += 0.2 * np.arange(40)              # the ball creeps 8 px in the 40 frames before the hit
    assert raises(np.round(rolling), "global")


def test_a_reading_that_flickers_in_every_second_frame_is_still_a_resting_ball() -> None:
    clean = trace(before=(960.0, 2000))
    want = contact_frame(clean, FPS, "global")
    noisy = clean.copy()
    noisy[2360:2400:2] += 2.0                              # 20 of the 41 frames read 2 px high
    got = contact_frame(noisy, FPS, "global")
    assert got[0] == want[0] and abs(got[1] - want[1]) < 1e-9 and abs(got[2] - want[2]) < 1e-9


def test_the_third_search_is_used_only_where_the_first_two_find_nothing() -> None:
    """A clip the second search decides keeps its answer although the third would measure from another height: long
    stop 11 as tracked with the final rules has its last resting frame 1 px above the rest."""
    lead = trace(rest=1771.0, before=(1727.0, 2000))
    lead[2399] += 1.0
    lead[2390] += 2.0                                      # 1 px from the last resting frame, so the second search passes
    c, cs, _ = contact_frame(lead, FPS, "global")
    assert c == 2400
    flight = lead[2400] - lead[2399]
    assert abs(cs - (2400 - flight / SPEED)) < 1e-9        # measured from the last resting frame, as the second search does


def test_the_saved_tracks_keep_their_contact_frames() -> None:
    """Every side-view track of the run in out/: the rule gives the contact frame the run saved. The frames set by hand
    (settings.CONTACT_BY_HAND) are not searched for, and a block that was not run is passed over."""
    if not os.path.exists(paths.OUT + "stop_results.json"):
        if "PYTEST_CURRENT_TEST" in os.environ:
            import pytest

            pytest.skip("no out/ folder with a run's results")
        return
    import json

    checked = 0
    with open(paths.OUT + "stop_results.json") as fh:
        for i, o in enumerate(json.load(fh), 1):
            got = contact_frame(np.load(f"{paths.OUT}stop-{i}.npz")["lead"], FPS, "global")
            assert got[0] == o["contact_frame"], ("stop", i)
            checked += 1
    for block in ("dstop", "dfollow", "ddraw", "adraw", "afollow"):
        if not os.path.exists(f"{paths.OUT}{block}.json"):
            continue
        by_hand = settings.CONTACT_BY_HAND.get(block, {})
        with open(f"{paths.OUT}{block}.json") as fh:
            for r in json.load(fh):
                if r["n"] in by_hand:
                    continue
                got = contact_frame(np.load(f"{paths.OUT}{block}/{r['n']}.npz")["lead"], FPS)
                assert got[0] == r["c"], (block, r["n"])
                checked += 1
    assert checked >= 15


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(len(tests), "tests passed")
