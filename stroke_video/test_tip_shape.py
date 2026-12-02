"""Tests of tip_shape.py, the tip's radius from one side photo.

Run with `python -m pytest test_tip_shape.py` or `python test_tip_shape.py`. The photo is made up: a dark card, a
light ferrule 300 pixels wide and a grey tip whose dome is an arc of a known radius.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np
from PIL import Image

import tip_shape as ts

FERRULE_PX, APEX_Y, XC = 300.0, 400.0, 400.0
CARD, TIP, FERRULE = 30, 120, 230


def _photo(radius_px: float, folder: str, shift: float = 0.0) -> str:
    """An 800 x 1000 photo drawn at four times the size and averaged down, so every edge is known to a fraction of
    a pixel. The dome's circle is centred `shift` pixels to the right of the ferrule's axis."""
    k = 4
    y, x = np.mgrid[0:1000 * k, 0:800 * k]
    x, y = (x + 0.5) / k, (y + 0.5) / k
    inside = np.abs(x - XC) <= FERRULE_PX / 2
    dome = np.hypot(x - XC - shift, y - (APEX_Y + radius_px)) <= radius_px
    im = np.full(x.shape, float(CARD))
    im[inside & (y < 600) & (dome | (y > APEX_Y + radius_px))] = TIP
    im[inside & (y >= 600)] = FERRULE
    im = im.reshape(1000, k, 800, k).mean(axis=(1, 3))
    path = os.path.join(folder, "tip.png")
    Image.fromarray(np.round(im).astype(np.uint8)).convert("RGB").save(path)
    return path


def test_crossing_interpolates_between_samples() -> None:
    assert ts.crossing(np.array([0.0, 0.0, 10.0, 20.0]), 5.0) == 1.5
    assert ts.crossing(np.array([0.0, 1.0, 2.0]), 5.0) is None


def test_fit_circle_recovers_a_short_noisy_arc() -> None:
    rng = np.random.default_rng(3)
    a = np.radians(np.linspace(-30, 30, 200))
    x = 50 + 270 * np.sin(a) + rng.normal(0, 0.2, a.size)
    y = 80 - 270 * np.cos(a) + rng.normal(0, 0.2, a.size)
    cx, cy, r, rms = ts.fit_circle(x, y)
    assert abs(cx - 50) < 0.3 and abs(cy - 80) < 3 and abs(r - 270) < 3
    assert 0.1 < rms < 0.3


def test_radius_of_a_made_up_tip() -> None:
    """A dome of 0.9 ferrule widths on a 12 mm ferrule: 10.8 mm, a little flatter than a nickel."""
    with tempfile.TemporaryDirectory() as folder:
        m = ts.measure(_photo(270.0, folder), 12.0)
    assert abs(m["fw"] - FERRULE_PX) < 0.1 and abs(m["tilt"]) < 0.05
    assert abs(m["xc"] - (XC - 0.5)) < 0.1 and abs(m["apex"] - (APEX_Y - 0.5)) < 0.1     # pixel k covers k to k + 1: its centre is k + 0.5
    for f in m["fits"].values():
        assert abs(f["widths"] - 0.9) < 0.01 and abs(f["mm"] - 10.8) < 0.12      # a true circle: the same at every span
    assert m["gaps"]["nickel"] < 0.06 and 0.30 < m["gaps"]["dime"] < 0.43
    assert abs(m["off_axis"]) < 0.02 and m["sym"] < 0.03


def test_a_dime_shaped_tip_reads_as_a_dime() -> None:
    with tempfile.TemporaryDirectory() as folder:
        m = ts.measure(_photo(ts.DIME_MM / 12.0 * FERRULE_PX, folder), 12.0)
    assert abs(m["fits"][ts.SPAN]["mm"] - ts.DIME_MM) < 0.12
    assert m["gaps"]["dime"] < 0.06 < m["gaps"]["nickel"]


def test_a_dome_off_the_axis_shows_in_both_checks() -> None:
    with tempfile.TemporaryDirectory() as folder:
        m = ts.measure(_photo(270.0, folder, shift=10.0), 12.0)                   # 10 px is 0.4 mm
    assert abs(m["off_axis"] - 0.4) < 0.04
    assert m["sym"] > 0.2


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
    print(len(tests), "tests passed")
