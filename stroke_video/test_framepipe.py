"""Tests of framepipe.py, the stand-in for cv2.VideoCapture that reads frames through the ffmpeg command line.

Run with `python -m pytest test_framepipe.py` or `python test_framepipe.py`. The tests read cut shot 6 (or the clip
named in FRAMEPIPE_TEST_CLIP), so they need the clips and ffmpeg, and are skipped without them. About a minute, most of
it for reading the whole clip once to count its frames.

The last test is the one to run on a second machine: it holds the SHA-256 of one frame as the first machine returned
it (x86-64, ffmpeg 6.1.1). If it fails elsewhere, the bit-exact conversion is not the same there, and results tracked
through framepipe.py on the two machines cannot be expected to agree byte for byte. On a Mac (ARM, ffmpeg 9.0) the
same checksum came out of the same ffmpeg command on 2026-11-30.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess

import cv2
import numpy as np

import framepipe
import paths

BIT_EXACT = "bicubic+accurate_rnd+bitexact"
FRAME = 2681                         # cut shot 6: the frame of the collision
FRAME_SHA256 = "ab97912cecf1b81f46d2c552cfa18161db368b8f59f5fecabaa1e880ac0f314c"     # first machine, BIT_EXACT


class Skipped(Exception):
    """The clips or ffmpeg are not here."""


def _clip() -> str:
    try:
        clip = os.environ.get("FRAMEPIPE_TEST_CLIP") or paths.clip("cut", 6)
    except FileNotFoundError as err:
        clip, why = "", str(err)
    else:
        why = "no ffmpeg on the PATH" if shutil.which("ffmpeg") is None else ""
    if why:
        if "PYTEST_CURRENT_TEST" in os.environ:
            import pytest

            pytest.skip(why)
        raise Skipped(why)
    return clip


def _frames(cap: object, start: int, count: int) -> list[np.ndarray]:
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    out = []
    for _ in range(count):
        ok, frame = cap.read()
        assert ok
        out.append(frame)
    return out


def _pipe(clip: str, flags: str) -> framepipe.PipeCapture:
    framepipe.FLAGS = flags
    return framepipe.PipeCapture(clip)


def _apart(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference of two frames, in levels of 255."""
    return float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16))))


def test_frames_come_in_opencvs_order_also_after_a_jump() -> None:
    clip = _clip()
    for start in (0, 1200):
        real = _frames(framepipe.REAL(clip), start, 5)                 # frames start .. start+4
        pipe = _frames(_pipe(clip, "default"), start + 1, 3)           # frames start+1 .. start+3
        for k, frame in enumerate(pipe, 1):
            here, before, after = (_apart(frame, real[j]) for j in (k, k - 1, k + 1))
            assert here < 2.0 and here < before and here < after       # the same frame, not a neighbour


def test_a_clip_gives_as_many_frames_as_opencv_counts() -> None:
    clip = _clip()
    cap, n = _pipe(clip, "default"), 0
    while cap.read()[0]:
        n += 1
    assert n == int(framepipe.REAL(clip).get(cv2.CAP_PROP_FRAME_COUNT))


def test_bit_exact_conversion_is_the_same_without_processor_specific_code() -> None:
    clip = _clip()
    pipe = _frames(_pipe(clip, BIT_EXACT), 1200, 3)
    vf = f"select=gte(n\\,1200),scale=flags={BIT_EXACT}"
    cmd = ["ffmpeg", "-v", "error", "-cpuflags", "0", "-i", clip, "-vf", vf,
           "-fps_mode", "passthrough", "-frames:v", "3", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    plain = subprocess.run(cmd, capture_output=True, check=True).stdout
    assert plain == b"".join(f.tobytes() for f in pipe)
    real = _frames(framepipe.REAL(clip), 1200, 3)
    assert all(0.0 < _apart(p, r) < 3.0 for p, r in zip(pipe, real))   # the same pictures as OpenCV's, other rounding


def test_bit_exact_frame_is_the_one_the_first_machine_returned() -> None:
    clip = _clip()
    if os.path.basename(clip) != "IMG_1112.MOV":
        return                                                         # the recorded hash belongs to cut shot 6
    frame = _frames(_pipe(clip, BIT_EXACT), FRAME, 1)[0]
    assert hashlib.sha256(frame.tobytes()).hexdigest() == FRAME_SHA256


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    try:
        for t in tests:
            t()
            print("ok  ", t.__name__)
        print(len(tests), "tests passed")
    except Skipped as why:
        print("skipped:", why)
