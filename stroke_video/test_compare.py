"""Tests of compare.py, the script that certifies a re-run, of compare_digest.py, which condenses its result, and of
keyed_compare.py, which compares two data files shot by shot. Run with `python -m pytest test_compare.py` or
`python test_compare.py`.

compare.py is the instrument, so it gets its own check: a comparison that called two different results equal would
make every "nothing differs" worthless. The cases are the ways results can differ in this analysis.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import asdict

import numpy as np
from PIL import Image

import compare
import compare_digest
import keyed_compare


def _pair() -> tuple[str, str]:
    root = tempfile.mkdtemp(prefix="cmp_")
    a, b = os.path.join(root, "a"), os.path.join(root, "b")
    os.makedirs(a)
    os.makedirs(b)
    return a, b


def _write(path: str, text: str) -> None:
    with open(path, "w") as fh:
        fh.write(text)


def _status(a: str, b: str) -> dict[str, compare.Result]:
    return {r.path: r for r in compare.compare(a, b, {"tmp", "logs"})}


def test_arrays_nan_equals_nan_and_time_of_writing_does_not_matter() -> None:
    a, b = _pair()
    x = np.array([1.0, np.nan, 3.0])
    np.savez(os.path.join(a, "t.npz"), line=x, n=np.array(3))
    np.savez_compressed(os.path.join(b, "t.npz"), line=x.copy(), n=np.array(3))      # other bytes, same content
    assert _status(a, b)["t.npz"].status == "same values"


def test_array_value_against_nan_is_a_difference() -> None:
    a, b = _pair()
    np.save(os.path.join(a, "t.npy"), np.array([1.0, np.nan, 3.0]))
    np.save(os.path.join(b, "t.npy"), np.array([1.0, 2.0, 3.0]))
    r = _status(a, b)["t.npy"]
    assert r.status == "differs" and r.n_diff == 1 and r.max_abs == float("inf")


def test_small_array_difference_is_found_and_sized() -> None:
    a, b = _pair()
    np.savez(os.path.join(a, "t.npz"), v=np.array([10.0, 20.0, 30.0]))
    np.savez(os.path.join(b, "t.npz"), v=np.array([10.0, 20.0, 30.0 + 1e-9]))
    r = _status(a, b)["t.npz"]
    assert r.status == "differs" and r.n_diff == 1 and abs(r.max_abs - 1e-9) < 1e-12 and abs(r.max_rel - 1e-9 / 30) < 1e-12


def test_array_shape_and_missing_key() -> None:
    a, b = _pair()
    np.savez(os.path.join(a, "t.npz"), v=np.zeros(3), w=np.zeros(2))
    np.savez(os.path.join(b, "t.npz"), v=np.zeros(4))
    r = _status(a, b)["t.npz"]
    assert r.status == "differs" and any("shape" in w for w in r.where) and any("only in A" in w for w in r.where)


def test_json_leaves() -> None:
    a, b = _pair()
    ref = {"shots": [{"n": 1, "v": 4.219, "call": "stun", "h": [1.0, None, 3.0]}], "k": 2}
    new = json.loads(json.dumps(ref))
    _write(os.path.join(a, "d.json"), json.dumps(ref, indent=2))
    _write(os.path.join(b, "d.json"), json.dumps(new))                             # other layout, same content
    assert _status(a, b)["d.json"].status == "same values"
    new["shots"][0]["v"] = 4.220
    new["shots"][0]["call"] = "dead"
    new["shots"][0]["h"][1] = 2.0
    _write(os.path.join(b, "d.json"), json.dumps(new))
    r = _status(a, b)["d.json"]
    assert r.status == "differs" and r.n_diff == 3 and r.n_total == 7


def test_all_differing_values_can_be_listed() -> None:
    a, b = _pair()
    _write(os.path.join(a, "d.json"), json.dumps({"v": list(range(20))}))
    _write(os.path.join(b, "d.json"), json.dumps({"v": [x + 1 for x in range(20)]}))
    assert len(_status(a, b)["d.json"].where) == 6                                   # the six largest by default
    compare.MAX_WHERE = 0
    try:
        r = _status(a, b)["d.json"]
    finally:
        compare.MAX_WHERE = 6
    assert r.n_diff == 20 and len(r.where) == 20 and r.where[0].startswith("v[0]")   # 0 against 1: the largest relative difference


def test_csv_cells_compare_numbers_by_value() -> None:
    a, b = _pair()
    _write(os.path.join(a, "t.csv"), "shot,v\n1,4.20\n2,3.9\n")
    _write(os.path.join(b, "t.csv"), "shot,v\n1,4.2\n2,3.9\n")               # 4.20 and 4.2 are the same number
    assert _status(a, b)["t.csv"].status == "same values"
    _write(os.path.join(b, "t.csv"), "shot,v\n1,4.2\n2,3.8\n")
    r = _status(a, b)["t.csv"]
    assert r.status == "differs" and r.n_diff == 1 and abs(r.max_abs - 0.1) < 1e-9


def test_images_by_pixels() -> None:
    a, b = _pair()
    im = np.zeros((20, 30, 3), np.uint8)
    Image.fromarray(im).save(os.path.join(a, "f.png"))
    Image.fromarray(im).save(os.path.join(b, "f.png"), compress_level=1)             # other bytes, same pixels
    assert _status(a, b)["f.png"].status in ("identical", "same values")
    im[5, 5] = (40, 0, 0)
    Image.fromarray(im).save(os.path.join(b, "f.png"))
    r = _status(a, b)["f.png"]
    assert r.status == "differs" and r.max_abs == 40 and r.n_diff == 1


def test_images_transparency_and_mode_count() -> None:
    a, b = _pair()
    im = np.full((10, 10, 4), 255, np.uint8)
    Image.fromarray(im).save(os.path.join(a, "f.png"))
    im[2, 3, 3] = 200                                                                # same colour, other transparency
    Image.fromarray(im).save(os.path.join(b, "f.png"))
    r = _status(a, b)["f.png"]
    assert r.status == "differs" and r.max_abs == 55
    Image.fromarray(np.zeros((10, 10), np.uint8)).save(os.path.join(a, "g.png"))     # grey against colour, same picture
    Image.fromarray(np.zeros((10, 10, 3), np.uint8)).save(os.path.join(b, "g.png"))
    r = _status(a, b)["g.png"]
    assert r.status == "differs" and "mode" in r.detail


def test_files_on_one_side_only_and_skipped_folders() -> None:
    a, b = _pair()
    _write(os.path.join(a, "only_a.txt"), "x")
    _write(os.path.join(b, "only_b.txt"), "x")
    os.makedirs(os.path.join(b, "logs"))
    _write(os.path.join(b, "logs", "run.log"), "not compared")
    s = _status(a, b)
    assert s["only_a.txt"].status == "only in A" and s["only_b.txt"].status == "only in B" and len(s) == 2


def test_other_files_by_bytes() -> None:
    a, b = _pair()
    _write(os.path.join(a, "index.html"), "<p>90 clips</p>")
    _write(os.path.join(b, "index.html"), "<p>90 clips</p>")
    assert _status(a, b)["index.html"].status == "identical"
    _write(os.path.join(b, "index.html"), "<p>89 clips</p>")
    assert _status(a, b)["index.html"].status == "differs"


def test_digest_groups_differing_values_by_field() -> None:
    a, b = _pair()
    shots_a = [{"n": i + 1, "tip": 2.0, "v": 4.0, "call": "stop"} for i in range(5)]
    shots_b = [dict(s) for s in shots_a]
    shots_b[1]["tip"], shots_b[3]["tip"], shots_b[3]["call"] = 2.3, 1.9, "draw"
    _write(os.path.join(a, "data.json"), json.dumps({"shots": shots_a}))
    _write(os.path.join(b, "data.json"), json.dumps({"shots": shots_b}))
    os.makedirs(os.path.join(a, "sub"))
    os.makedirs(os.path.join(b, "sub"))
    np.save(os.path.join(a, "sub", "1.npy"), np.zeros(4))
    np.save(os.path.join(b, "sub", "1.npy"), np.array([0.0, 0.0, 0.5, 0.0]))
    keep, compare.MAX_WHERE = compare.MAX_WHERE, 0                 # keep every differing value, as --where 0 does
    try:
        results = compare.compare(a, b, {"tmp", "logs"})
    finally:
        compare.MAX_WHERE = keep
    count: dict[str, int] = {}
    for r in results:
        count[r.status] = count.get(r.status, 0) + 1
    report = {"a": a, "b": b, "count": count, "files": [asdict(r) for r in results]}
    fields = compare_digest.by_field(next(f for f in report["files"] if f["path"] == "data.json")["where"])
    assert set(fields) == {"shots[].tip", "shots[].call"}
    tip = fields["shots[].tip"]
    assert tip.n == 2 and abs(tip.max_abs - 0.3) < 1e-9 and tip.worst.startswith("shots[1].tip")
    assert math.isinf(fields["shots[].call"].max_abs)             # text against text is a difference without a size
    cells = compare_digest.by_field(["r3c5: 8.2 vs 8.5", "r9c5: 7.5 vs 7.3", "r9c6: 2.5 vs 2.2"])     # .csv cells group by column
    assert {k: f.n for k, f in cells.items()} == {"column 5": 2, "column 6": 1}
    text = "\n".join(compare_digest.digest(report, ["data.json"], 60))
    assert "2 files: 2 differs" in text and "sub " in text and "3 of 20 values differ, in 2 fields" in text


def test_keyed_compare_matches_shots_by_block_and_number() -> None:
    """One side holds one shot fewer. Matching by position would set every later shot against the wrong one. Matched
    by block and shot number, the missing shot is named and the others are found equal."""
    ref = {"shots": [{"block": "stop", "n": n, "tip": 2.0 + n} for n in range(1, 6)], "trace": [1.0, 2.0, 3.0]}
    new = {"shots": [{"block": "stop", "n": n, "tip": 2.0 + n} for n in (1, 2, 4, 5)], "trace": [1.0, 2.0, 3.5]}
    new["shots"][3]["tip"] = None                              # long stop 5 has no value on this side
    res = keyed_compare.Result()
    res.walk(ref, new, "", "")
    assert res.one_side == [".shots[] shot stop 3: only in the reference"]
    assert {k: len(v) for k, v in res.fields.items()} == {".shots[].tip": 1, ".trace[]": 1}
    assert res.fields[".shots[].tip"][0][:2] == (None, "stop 5")       # a number against no value, named by its shot
    assert res.fields[".trace[]"][0][0] == 0.5 and res.same[".shots[].tip"] == 3 and res.same[".trace[]"] == 2


def test_keyed_compare_by_position_where_shots_cannot_be_told_apart() -> None:
    ref = {"a": [{"n": 1, "v": 1}, {"n": 1, "v": 2}], "b": [1, 2, 3], "c": {"x": 1}}
    new = {"a": [{"n": 1, "v": 1}, {"n": 1, "v": 3}], "b": [1, 2], "c": {"y": float("nan")}}
    res = keyed_compare.Result()
    res.walk(ref, new, "", "")
    assert len(res.fields[".a[].v"]) == 1 and res.same[".a[].v"] == 1    # two records with one shot number: by position
    assert res.lengths == [".b: 3 entries in the reference, 2 in the new file"]
    assert res.one_side == [".c.x: only in the reference", ".c.y: only in the new file"]
    same = keyed_compare.Result()
    same.walk({"v": [float("nan"), 1]}, {"v": [float("nan"), 1]}, "", "")
    assert not same.fields and same.same[".v[]"] == 2                  # no value on both sides counts as the same


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(len(tests), "tests passed")
