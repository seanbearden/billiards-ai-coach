"""28 November data for the film: cuts, tracks, report records and pose, per shot.

Cut frame f of a 28 Nov cut is original frame k0 + f; the cut's frame 720 is the tracker's contact frame c (the first
frame in which the ball has moved). The contact instant cs is a fractional original frame just before c.
"""

from __future__ import annotations

import functools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FILM, SV = ROOT / "film", ROOT / "sv" / "out"
SRC = FILM / "src"
CUTS = json.loads((FILM / "cuts28.json").read_text())
REP = json.loads((ROOT / "full/report/data.json").read_text())
REP2 = json.loads((ROOT / "full/report/data2.json").read_text())
BALL_R_MM, TIP_MM = 28.575, 11.75
SIDE_BLOCKS = ("stop", "adraw", "afollow", "dstop", "dfollow", "ddraw")
BLOCK_NAME = {"stop": "Long stop", "adraw": "Long draw", "afollow": "Slow follow", "dstop": "Side-pocket stop",
              "dfollow": "Side-pocket follow", "ddraw": "Side-pocket draw", "rear": "Fast follow, from behind",
              "cut": "Cut shot, from in front"}


@functools.cache
def _recs() -> dict:
    out = {("stop", s["n"]): s for s in REP["shots"]}
    for b in SIDE_BLOCKS[1:]:
        for s in json.loads((SV / f"{b}.json").read_text()):
            out[(b, s["n"])] = s
    return out


@functools.cache
def _stopres() -> list:
    return json.loads((SV / "stop_results.json").read_text())


@functools.cache
def _contact_frame():
    import sys
    sys.path.insert(0, str(ROOT / "sv" / "code"))
    from analyze import contact_frame
    return contact_frame


def tip_text(mm: float) -> str:
    """Tip widths: two decimals under a quarter tip, one above."""
    v = mm / TIP_MM
    return f"{v:.2f}" if abs(v) < 0.245 else f"{v:.1f}"


def tips_mm(mm: float, low: bool = True) -> str:
    """'0.7 tip low (8.5 mm)'; negative = above centre."""
    side = ("low" if mm >= 0 else "high") if low else ""
    t = tip_text(abs(mm))
    unit = "tips" if float(t) > 1.0 else "tip"
    return f"{t} {unit} {side} ({abs(mm):.1f} mm)".replace("  ", " ")


class Side:
    """One side-view shot."""

    def __init__(self, block: str, n: int):
        self.block, self.n, self.name = block, n, f"{block}_{n:02d}"
        self.cut = CUTS[self.name]
        self.k0, self.c = self.cut["k0"], self.cut["c"]
        self.rec = _recs()[(block, n)]
        self.bx, self.by, self.r = self.rec["ball"]
        self.mm = self.rec["mm"]
        z = np.load(SV / (f"stop-{n}.npz" if block == "stop" else f"{block}/{n}.npz"))
        self.line, self.band, self.ballt = z["line"], z["band"], z["ball"]
        if block == "stop":      # as export.py: the long stops' contact instant comes from the ball's leading edge
            c2, self.cs, _ = _contact_frame()(z["lead"], 240.0, "global")
            assert c2 == self.c, (self.name, c2, self.c)
        else:
            self.cs = self.rec["cs"]
        self.fc = self.cs - self.k0                      # contact instant, cut frames
        self.last = int(math.ceil(self.cs)) - 1 - self.k0  # last cut frame taken before the contact instant
        self.addr, self.contact = self.rec.get("addr"), self.rec.get("contact")

    # paths
    @property
    def hero(self) -> Path:
        return SRC / "hero28" / f"{self.name}.mp4"

    @property
    def crop(self) -> Path:
        return SRC / "crop28" / f"{self.name}.mp4"

    @property
    def wall(self) -> Path:
        return SRC / "wall28" / f"{self.name}.mp4"

    @property
    def crop_xy(self) -> tuple[int, int]:
        return self.cut["crop"][2], self.cut["crop"][3]

    def t_ms(self, f: float) -> float:
        return (self.k0 + f - self.cs) / 240.0 * 1000.0

    def frame_at(self, t_ms: float) -> float:
        return self.cs + t_ms * 0.24 - self.k0

    def _h_px(self, k0: int, k1: int) -> np.ndarray:
        L = self.line[max(0, k0):k1]
        return ((L[:, 0] * self.bx + L[:, 1]) - self.by) / np.hypot(L[:, 0], 1)

    def low_mm(self, f: float, half: int = 2):
        """Height of the cue's line at the ball's centre, mm below centre (+ = low): the median of the per-frame
        heights over +-half frames, which is how the report's traces were made."""
        k = self.k0 + int(round(f))
        h = self._h_px(k - half, k + half + 1)
        if not np.isfinite(h).any():
            return None
        return float(np.nanmedian(h)) / self.r * BALL_R_MM

    def line_at(self, f: float, half: int = 2):
        """Cue line y = a x + b (full-frame px) at cut frame f, and the x of its front end. Slope and height at the
        ball are each the median over +-half frames, so the drawn line shows exactly the height that is read out."""
        k = self.k0 + int(round(f))
        L = self.line[max(0, k - half):k + half + 1]
        h = self._h_px(k - half, k + half + 1)
        if not np.isfinite(h).any():
            return None
        a, hp = float(np.nanmedian(L[:, 0])), float(np.nanmedian(h))
        b = hp * math.hypot(a, 1) + self.by - a * self.bx
        xe = self.line[k, 2] if np.isfinite(self.line[k, 2]) else np.nanmedian(L[:, 2])
        return a, b, float(xe)

    def phases(self) -> dict:
        """Cut frames of the stroke's moments, found as analyze.py finds them: f_addr = cue furthest forward before
        the final backswing (the set), f_back = top of the final backswing. Also the cue's position along its axis
        (mm, 0 at contact) per cut frame."""
        c = self.c
        a = np.nanmedian(self.line[c - 40:c, 0])
        u = np.array([1, a]) / math.hypot(1, a)
        s = (self.band[:, :2] @ u) * self.mm
        idx = np.arange(len(s))
        fin = np.isfinite(s)
        si = np.interp(idx, idx[fin], s[fin])
        ss = np.convolve(si, np.ones(5) / 5, mode="same")
        lo = max(0, c - 360)
        k_back = lo + int(np.nanargmin(ss[lo:c]))
        lo2 = max(0, k_back - 360)
        k_addr = lo2 + int(np.nanargmax(ss[lo2:k_back]))
        return dict(f_addr=k_addr - self.k0, f_back=k_back - self.k0, s=ss[self.k0:self.k0 + 1200] - si[c])

    def pose(self) -> tuple[np.ndarray, int]:
        """(landmarks [i, 33, 4], cut frame of index 0)."""
        p = np.load(SV / (f"pose-{self.n}.npy" if self.block == "stop" else f"{self.block}/pose{self.n}.npy"))
        return p, 240


def sides(block: str) -> list[Side]:
    return [Side(block, n) for n in sorted(n for (b, n) in _recs() if b == block)]


if __name__ == "__main__":
    # the film's heights must be the report's heights
    worst = 0.0
    for b in SIDE_BLOCKS:
        for s in sides(b):
            ts, hs = s.rec["t_ms"], s.rec["h"]
            for t, h in list(zip(ts, hs))[::6]:
                if h is None:
                    continue
                f = s.frame_at(t)
                v = s.low_mm(f)
                if v is not None:
                    worst = max(worst, abs(-h - v))
    print("largest difference between the film's height and the report's trace (mm):", round(worst, 3))
    s = Side("stop", 3)
    print(s.name, "c", s.c, "k0", s.k0, "cs", s.cs, "last", s.last, "addr", s.addr, "contact", s.contact,
          "low at last", round(s.low_mm(s.last), 2), "t_ms(last)", round(s.t_ms(s.last), 1))
    print([round(s.low_mm(f), 2) for f in range(s.last - 14, s.last + 1)])
    print("line", s.line_at(s.last), "ball", s.bx, s.by, s.r)
