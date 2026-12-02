"""Tests of line_colour.py, the measurement behind the colour of the cue line.

Run with `python -m pytest test_line_colour.py` or `python test_line_colour.py`. The pictures are made up.
"""
from __future__ import annotations

import contextlib
import io
import os
import tempfile

import numpy as np
from PIL import Image

import line_colour as lc

WOOD, CLOTH, GLOVE, BALL = (214, 170, 112), (60, 150, 200), (22, 22, 24), (236, 236, 236)
AMBER, VIOLET = (255, 196, 0), (150, 0, 255)


def _dist(a: tuple[int, int, int], b: tuple[int, int, int], vision: str = "normal") -> float:
    return float(np.linalg.norm(lc.seen(np.array(a), vision) - lc.seen(np.array(b), vision)))


def _picture(line: tuple[int, int, int] | None, height: int = 48, width: int = 96) -> np.ndarray:
    """Left half wood, right half glove, and a line three pixels high across both if a colour is given."""
    im = np.zeros((height, width, 3), int)
    im[:, :width // 2], im[:, width // 2:] = WOOD, GLOVE
    if line is not None:
        im[20:23] = line
    return im


def test_oklab_reference_values() -> None:
    assert np.allclose(lc.seen(np.array((255, 255, 255)), "normal"), (100, 0, 0), atol=0.01)
    assert np.allclose(lc.seen(np.array((0, 0, 0)), "normal"), (0, 0, 0), atol=0.01)
    assert np.allclose(lc.seen(np.array((255, 0, 0)), "normal"), (62.796, 22.486, 12.585), atol=0.01)     # Ottosson's table


def test_grey_stays_grey_under_every_vision() -> None:
    grey = lc.seen(np.array((128, 128, 128)), "normal")
    for vision in lc.VISIONS:
        assert np.allclose(lc.seen(np.array((128, 128, 128)), vision), grey, atol=0.05)


def test_red_green_deficiency_shrinks_a_red_green_difference() -> None:
    red, green = (220, 60, 40), (60, 160, 60)
    assert _dist(red, green) > 30
    assert _dist(red, green, "deutan") < 0.2 * _dist(red, green)                # nearly the same colour
    assert _dist(red, green, "protan") < 0.6 * _dist(red, green)                # less so: this red is seen darker, and that remains
    assert _dist(red, green, "tritan") > 0.8 * _dist(red, green)                 # blue-yellow deficiency leaves it alone


def test_surfaces() -> None:
    kinds = lc.surface(np.array([GLOVE, CLOTH, WOOD, BALL, (40, 200, 60)]))
    assert [lc.SURFACES[k] for k in kinds] == ["black and dark", "blue cloth", "wood and skin", "white and grey", "other"]


def test_marks_are_found_on_light_and_on_dark() -> None:
    plain, black, white = _picture(None), _picture((0, 0, 0)), _picture((255, 255, 255))
    line = np.zeros(plain.shape[:2], bool)
    line[20:23] = True
    assert np.array_equal(lc.marks(plain, black, white), line)
    on_wood_only = lc.marks(plain, black, plain)                                # black alone: nothing on the glove
    assert on_wood_only[20:23, :48].all() and not on_wood_only[:, 48:].any()
    assert not lc.marks(plain, plain, plain).any()


def test_surroundings_reach_eight_pixels() -> None:
    mark = np.zeros((40, 40), bool)
    mark[20, 20] = True
    near = lc.surroundings(mark)
    assert near.sum() == 17 * 17 and near[12, 12] and near[28, 28] and not near[11, 20]


def test_the_search_number_prefers_a_colour_far_from_everything() -> None:
    band = np.array([WOOD] * 50 + [CLOTH] * 50)
    kind = lc.surface(band)
    shares = np.bincount(kind, minlength=len(lc.SURFACES)) / len(kind)
    pink = lc.OTHER["pink"]
    r = lc.score(np.array([AMBER, VIOLET, pink]), band, kind, shares)
    wood = lc.SURFACES.index("wood and skin")
    assert abs(r["bg"][0, 0, wood] - _dist(AMBER, WOOD)) < 1e-6                 # one colour per surface: the percentile is the distance
    assert r["dl"][0, 0, wood] < 10 < r["dl"][1, 0, wood]                       # amber is as light as the wood, violet is not
    assert r["rank"][1] > 2 * r["rank"][0]
    assert r["rank"][2] == 0 and r["other"][2, 0] == 0                          # a colour already in use for another mark


def test_as_drawn() -> None:
    under = np.array([WOOD] * 100 + [CLOTH] * 100)
    kind = lc.surface(under)
    rows = {r[0]: r for r in lc.as_drawn(np.array([VIOLET] * 200), under, kind)}
    assert set(rows) == {"blue cloth", "wood and skin", "all"} and rows["all"][1] == 200
    assert abs(rows["wood and skin"][2] - _dist(VIOLET, WOOD)) < 1e-6 and rows["all"][4] == 0.0
    same = {r[0]: r for r in lc.as_drawn(under, under, kind)}                    # a mark of the colour it covers
    assert same["all"][2] == 0.0 and same["all"][4] == 1.0


def test_measure_reads_the_folders() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        for folder, line in (("plain", None), ("black", (0, 0, 0)), ("white", (255, 255, 255)), ("amber", AMBER), ("violet", VIOLET)):
            os.makedirs(os.path.join(tmp, folder))
            Image.fromarray(_picture(line).astype(np.uint8)).save(os.path.join(tmp, folder, "a.jpg"), quality=95)
            Image.fromarray(_picture(None).astype(np.uint8)).save(os.path.join(tmp, folder, "b.jpg"), quality=95)   # no marks
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            lc.measure(tmp, [os.path.join(tmp, "amber"), os.path.join(tmp, "violet")], [(1, 2, 3)], None, 3, False)
    text = out.getvalue()
    assert "1 of 2 pictures carry marks" in text and "1,2,3" in text and text.count("As drawn in") == 2
    wood = [float(line.split()[4]) for line in text.splitlines() if line.strip().startswith("wood and skin") and "%" in line and "of those" not in line]
    assert len(wood) == 2 and wood[0] < lc.FLOOR < wood[1]                       # median on wood as drawn: amber below the floor, violet above


def test_draw_refuses_a_colour_it_cannot_read() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        try:
            lc.draw(os.path.join(tmp, "trial"), ["1,2"])
        except SystemExit as e:
            assert "cannot read the colour" in str(e)
        else:
            raise AssertionError("accepted 1,2")
        assert not os.path.exists(os.path.join(tmp, "trial"))                    # refused before anything was made


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(len(tests), "tests passed")
