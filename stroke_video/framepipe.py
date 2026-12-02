"""Frames through the ffmpeg command line, as a stand-in for cv2.VideoCapture. Not used by run_all.py: the published
numbers were tracked on the frames cv2.VideoCapture returns. This file is the tool of one trial (README.md, section 10).

  python framepipe.py <script.py> [arguments]     runs the script with cv2.VideoCapture replaced, for example
  python framepipe.py cut.py <clip> out/cut/6.npz out/cut/dbg6

Why. cv2.VideoCapture turns the decoded picture (YUV) into B, G, R with processor-specific code in libswscale, and that
code rounds differently on x86 and on ARM: the same clip gives pixel values about one level of 255 apart on two
machines. ffmpeg's scale filter with accurate_rnd+bitexact does the conversion in plain code. FRAMEPIPE_FLAGS chooses
the conversion; FRAMEPIPE_FLAGS=default leaves it to ffmpeg, which on the first machine (x86-64, ffmpeg 6.1.1) returns
the frames of cv2.VideoCapture byte for byte.

Only reading in order and jumping to a frame number are replaced. Every other property is answered by a real
cv2.VideoCapture on the same file. A jump starts ffmpeg again and lets it drop the frames before the target, so the
frame numbers are counted, not looked up by time, and a jump costs the decoding of everything before it.

Checked (test_framepipe.py, on the first machine): the frames come in OpenCV's order, also after a jump; a clip gives
as many frames as OpenCV counts; the bit-exact conversion returns the same bytes with ffmpeg's processor-specific code
switched off. Checked on a second machine (2026-11-30, a Mac with an ARM processor and ffmpeg 9.0, by checksum from the
command line): frame 99 of long stop 1 and frame 2681 of cut shot 6 are the same bytes there with the bit-exact
conversion, and differ with the default one. Not checked: other frames there, and a whole clip tracked on both
machines. The test holds the SHA-256 of the cut-shot frame, so running it on another machine repeats that check.
"""
from __future__ import annotations

import os
import runpy
import subprocess
import sys

import cv2
import numpy as np

REAL = cv2.VideoCapture
FLAGS = os.environ.get("FRAMEPIPE_FLAGS", "bicubic+accurate_rnd+bitexact")
POS_FRAMES = cv2.CAP_PROP_POS_FRAMES


class PipeCapture:
    """cv2.VideoCapture for one file: read(), get(), set(CAP_PROP_POS_FRAMES, n), isOpened(), release()."""

    def __init__(self, path: str, *_: object) -> None:
        self.path = path
        self.meta = REAL(path)
        ok, first = self.meta.read()                        # the frame size as OpenCV returns it (rotation applied)
        self.shape = first.shape if ok else None
        self.pos = 0
        self.proc: subprocess.Popen | None = None

    def isOpened(self) -> bool:                             # OpenCV's name
        return self.shape is not None

    def get(self, prop: int) -> float:
        return float(self.pos) if prop == POS_FRAMES else self.meta.get(prop)

    def set(self, prop: int, value: float) -> bool:
        if prop != POS_FRAMES:
            return self.meta.set(prop, value)
        self._stop()
        self.pos = int(value)
        return True

    def _start(self) -> None:
        vf = [f"select=gte(n\\,{self.pos})"] if self.pos else []
        if FLAGS != "default":
            vf.append(f"scale=flags={FLAGS}")
        cmd = ["ffmpeg", "-v", "error", "-i", self.path, *(["-vf", ",".join(vf)] if vf else []),
               "-fps_mode", "passthrough", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=0)

    def _stop(self) -> None:
        if self.proc is not None:
            self.proc.kill()
            self.proc.wait()
            self.proc = None

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.shape is None:
            return False, None
        if self.proc is None:
            self._start()
        n = int(np.prod(self.shape))
        buf = bytearray()
        while len(buf) < n:
            chunk = self.proc.stdout.read(n - len(buf))
            if not chunk:
                return False, None
            buf += chunk
        self.pos += 1
        return True, np.frombuffer(bytes(buf), np.uint8).reshape(self.shape).copy()

    def release(self) -> None:
        self._stop()
        self.meta.release()

    def __del__(self) -> None:
        self._stop()


def install() -> None:
    cv2.VideoCapture = PipeCapture


if __name__ == "__main__":
    install()
    sys.argv = sys.argv[1:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
    runpy.run_path(sys.argv[0], run_name="__main__")
