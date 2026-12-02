"""Tests of armroom.py, the room between the stroking arm and the body seen from behind.

Run with `python -m pytest test_armroom.py` or `python test_armroom.py`. The pictures are made up: a skin-coloured
bar for the arm, a pink block for the shirt and a khaki block for the trousers, at gaps that are known.
"""
from __future__ import annotations

import cv2
import numpy as np

import armroom

SKIN, SHIRT, CLOTH, CARD = (10, 140, 200), (165, 150, 200), (15, 80, 120), (110, 30, 60)   # hue, saturation, value
SEED = (60, 300, 560, 690)
ARM_X, ARM_Y = (400, 460), (100, 500)     # the arm's columns and rows, upper bounds excluded
GAP = 51                                  # pixels from the trousers' last column to the arm's first


def _bgr(hsv: tuple[int, int, int]) -> np.ndarray:
    return cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0]


def _picture(extra: list[tuple[int, int, int, int, tuple[int, int, int]]] | None = None, arm: bool = True) -> np.ndarray:
    """Arm at columns 400 to 459 down to row 499, trousers ending 51 columns short of it, shirt touching it down to row 439."""
    im = np.zeros((700, 600, 3), np.uint8)
    im[:] = _bgr(CARD)
    im[420:, 50:ARM_X[0] - GAP + 1] = _bgr(CLOTH)
    im[100:440, 250:ARM_X[0]] = _bgr(SHIRT)
    if arm:
        im[ARM_Y[0]:ARM_Y[1], ARM_X[0]:ARM_X[1]] = _bgr(SKIN)
    for x0, x1, y0, y1, colour in extra or []:
        im[y0:y1, x0:x1] = _bgr(colour)
    return im


def test_known_gaps_at_one_mm_per_pixel() -> None:
    o = armroom.measure(_picture(), 1.0, SEED)
    assert o is not None
    assert abs(o["to_trousers"] - GAP) < 0.5
    assert (o["near_x"], o["far_x"]) == (ARM_X[0], ARM_X[0] - GAP)
    assert abs(o["to_shirt"] - 1.0) < 0.5
    assert o["shirt_meets"] == 60.0                                  # the shirt's last row is 439, the hand's is 499
    assert abs(o["hand_x"] - 429.5) < 0.1 and abs(o["hand_y"] - 454.0) < 0.1      # rows 409 to 499: 90 mm up from the bottom row
    assert int(o["masks"]["hand"].sum()) == 91 * 60


def test_readings_scale_with_the_millimetres_per_pixel() -> None:
    o = armroom.measure(_picture(), 0.75, SEED)
    assert o is not None
    assert abs(o["to_trousers"] - GAP * 0.75) < 0.4
    assert o["shirt_meets"] == 60 * 0.75
    assert int(o["masks"]["hand"].sum()) == 121 * 60                 # 90 mm is 120 rows up from the bottom row at this scale


def test_wood_of_the_trousers_colour_is_not_trousers() -> None:
    """A thin strip (the table's trim) and a block that does not reach the seed box (a panel) are left out."""
    strip = (360, 395, 450, 460, CLOTH)                              # ten rows high, five columns from the arm
    panel = (470, 600, 300, 600, CLOTH)                              # right of the arm, ten columns from it
    o = armroom.measure(_picture([strip, panel]), 1.0, SEED)
    assert o is not None
    assert abs(o["to_trousers"] - GAP) < 0.5
    assert not o["masks"]["trousers"][455, 380] and not o["masks"]["trousers"][400, 500]


def test_lit_trousers_are_not_the_arm() -> None:
    """The khaki passes the loose skin rule. The arm is still the part with skin proper, however large the khaki is."""
    o = armroom.measure(_picture(), 1.0, SEED)
    assert o is not None
    arm = o["masks"]["arm"]
    assert arm[300, 430] and not arm[600, 200]
    assert int(arm.sum()) == (ARM_Y[1] - ARM_Y[0]) * (ARM_X[1] - ARM_X[0])


def test_no_arm_gives_no_reading() -> None:
    assert armroom.measure(_picture(arm=False), 1.0, SEED) is None


def test_big_and_seeded_keep_the_right_parts() -> None:
    m = np.zeros((100, 100), bool)
    m[10:20, 10:20], m[50:90, 50:90] = True, True                    # 100 and 1,600 pixels
    assert armroom.big(m, 500).sum() == 1600 and armroom.big(m, 50).sum() == 1700
    assert armroom.seeded(m, (0, 15, 0, 15)).sum() == 100            # x0, x1, y0, y1: only the small part reaches in
    assert armroom.seeded(m, (30, 45, 30, 45)).sum() == 0


def test_nearest_gives_the_distance_and_both_points() -> None:
    a, b = np.zeros((60, 80), bool), np.zeros((60, 80), bool)
    a[10:20, 10:20], b[30:40, 50:60] = True, True                    # corners at (19, 19) and (50, 30)
    hit = armroom.nearest(a, b)
    assert hit is not None
    dist, near, far = hit
    assert abs(dist - np.hypot(31, 11)) < 0.7                        # the distance transform is exact to about 2%
    assert near == (19, 19) and far == (50, 30)
    assert armroom.nearest(a, np.zeros_like(a)) is None


def test_summary_takes_the_shirt_threshold_in_pixels_and_the_minima_in_their_windows() -> None:
    t = armroom.times()
    res = np.full((len(t), len(armroom.KEYS)), np.nan)
    gap, shirt, meets = (armroom.KEYS.index(k) for k in ("to_trousers", "to_shirt", "shirt_meets"))
    res[:, gap], res[:, shirt], res[:, meets] = 60.0, 2.5, 55.0      # 2.5 mm is 3.3 px at 0.75 mm per pixel: not meeting
    down = t >= -4.0
    res[down, shirt] = 2.0                                           # 2.0 mm is 2.7 px: meeting, so the stance starts here
    res[np.argmin(np.abs(t + 4.5)), gap] = 5.0                       # before the stance: counted nowhere
    res[np.argmin(np.abs(t + 3.0)), gap] = 20.0                      # a warm-up stroke
    res[np.argmin(np.abs(t + 0.25)), gap] = 30.0                     # the final stroke
    row = armroom.summary(7, res, 0.75)
    assert row["n"] == 7 and row["frames"] == len(t)
    assert row["stance_s"] == 4.0 and row["shirt_share"] == 1.0 and row["shirt_meets"] == 55.0
    assert (row["stance_min"], row["stance_min_s"]) == (20.0, -3.0)
    assert (row["final_min"], row["final_min_ms"], row["final_min_frame"]) == (30.0, -250, -60)
    assert row["contact"] == 60.0
    assert armroom.summary(7, res, 0.6)["stance_s"] == 5.0           # at 0.6 mm per pixel 2.5 mm is 4.2 px: still apart


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
    print(len(tests), "tests passed")
