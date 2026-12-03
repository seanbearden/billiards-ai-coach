"""The drills filmed on 30 November (camera L, 4K at 120 frames a second): 70 shots of F2, the stop shot drill, and
20 of F4, the draw shot drill.

Cuts: frame 360 of every cut is the hit frame of the published reading (the last frame before the ball moves).
Sizes: wall30 960x540 and full30 1920x1080 are the whole frame scaled down (full30 px = 4K px / 2); crop30 is a
native 1280x720 window with the ball near (880, 300); zoom30 a native 1920x1080 window with the ball near (1700, 480).

Privacy: other people stand behind the table. Their faces are at least 300 native px above the ball's row, so every
view used in the film starts no more than SAFE native px above the ball: nobody's face can be in the picture.
"""

from __future__ import annotations
import os

import csv
import functools
import json
import math
from pathlib import Path

import d28

R30 = Path(os.environ.get("STROKE_CLIPS", "clips")) / "20261130/report-frames"
SRC = d28.SRC
SAFE = 150            # native px above the ball's centre: the top limit of any 30 November picture
F_HIT = 360
FPS = 120.0

_FR = {Path(r["file"]).stem: r for r in json.loads((R30 / "frames.json").read_text())}
_SH = {f"{r['drill']}_r{r['run']}_s{int(r['n']):02d}": r for r in csv.DictReader((R30 / "shots.csv").open())}


def _f(v):
    return float(v) if v not in ("", None) else None


class Shot30:
    def __init__(self, key: str):
        self.key = key
        fr, sh = _FR[key], _SH[key]
        self.meta = json.loads((SRC / "meta30" / f"{key}.json").read_text())
        self.drill, self.run, self.n, self.position = fr["drill"], int(fr["run"]), int(fr["n"]), int(fr["position"])
        self.outcome, self.good = fr["outcome"], fr["outcome"] == "good"
        self.hit_mm, self.set_mm = float(fr["height_mm"]), _f(sh["set_height_mm"])
        self.speed, self.direction, self.stop_mm = _f(sh["speed_m_s"]), sh["direction"], _f(sh["stop_from_contact_mm"])
        self.mm = float(fr["mm_per_px"])                     # mm per native px at the ball
        ox, oy = self.meta["origin"]                         # the still's corner in the 4K frame
        self.ball = (fr["ball_centre_px"][0] + ox, fr["ball_centre_px"][1] + oy)          # 4K px
        self.r = float(fr["ball_radius_px"])
        self.line = None                                                                  # 4K px, at the hit frame
        if fr["cue_line_px"]:
            (x0, y0), (x1, y1) = fr["cue_line_px"]
            self.line = ((x0 + ox, y0 + oy), (x1 + ox, y1 + oy))
        self.crop_xy, self.zoom_xy = tuple(self.meta["crop"][2:4]), tuple(self.meta["zoom"][2:4])

    def path(self, kind: str) -> Path:
        return SRC / kind / f"{self.key}.mp4"

    def in_crop(self, p):
        return (p[0] - self.crop_xy[0], p[1] - self.crop_xy[1])

    def in_full(self, p):
        return (p[0] / 2, p[1] / 2)

    def line_y(self, x: float) -> float:
        """Row of the cue's line (4K px) at column x, at the hit frame."""
        (x0, y0), (x1, y1) = self.line
        return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

    def surface_hit(self) -> tuple[float, float]:
        """Where the cue's line meets the near side of the ball (4K px)."""
        cx, cy = self.ball
        y = self.line_y(cx - self.r)
        for _ in range(6):
            x = cx - math.sqrt(max(self.r ** 2 - (y - cy) ** 2, 0.0))
            y = self.line_y(x)
        return x, y


@functools.cache
def shot(key: str) -> Shot30:
    return Shot30(key)


def keys(drill: str, run: int | None = None) -> list[str]:
    return sorted(k for k, r in _FR.items() if r["drill"] == drill and (run is None or int(r["run"]) == run))


if __name__ == "__main__":
    import numpy as np
    d_surf, d_perp, d_plane = [], [], []
    for k in keys("F2") + keys("F4"):
        s = shot(k)
        if s.line is None:
            print("no cue line:", k); continue
        cx, cy = s.ball
        hs = (s.surface_hit()[1] - cy) * s.mm
        (x0, y0), (x1, y1) = s.line
        a = (y1 - y0) / (x1 - x0)
        hp = (s.line_y(cx) - cy) * s.mm
        d_surf.append(hs - s.hit_mm); d_plane.append(hp - s.hit_mm); d_perp.append(hp / math.hypot(a, 1) - s.hit_mm)
    for nm, d in (("surface", d_surf), ("centre plane", d_plane), ("perpendicular", d_perp)):
        d = np.array(d); print(f"{nm:14s} mean {d.mean():+.2f} sd {d.std():.2f} max |d| {np.abs(d).max():.2f} mm")
    s = shot("F2_r3_s08")
    print(s.key, s.position, s.outcome, s.hit_mm, s.set_mm, s.speed, s.stop_mm, "ball", s.ball, "r", s.r, "mm", s.mm, "in crop", s.in_crop(s.ball), "crop", s.meta["crop"], "zoom", s.meta["zoom"], "meta ball", s.meta["ball"])
    print("mm/px range", min(shot(k).mm for k in keys("F2")), max(shot(k).mm for k in keys("F2")), "F4", min(shot(k).mm for k in keys("F4")), max(shot(k).mm for k in keys("F4")))
    print("ball y (4K) range F2", min(shot(k).ball[1] for k in keys("F2")), max(shot(k).ball[1] for k in keys("F2")), "x", min(shot(k).ball[0] for k in keys("F2")), max(shot(k).ball[0] for k in keys("F2")))
    print("F4 ball", [(k[-6:], round(shot(k).ball[0]), round(shot(k).ball[1]), shot(k).position, shot(k).outcome, shot(k).stop_mm) for k in keys("F4")][:10])


# ---------------------------------------------------------------- the far cushion: the top limit of every picture
@functools.cache
def cushion_line(key: str) -> tuple[float, float, float]:
    """(a, b, share): the top edge of the far cushion's cloth, y = a x + b in full30 px, on the frame before the hit,
    and the share of scanned columns that agree with it to 2 px. Everything above it is rail and room."""
    import cv2
    import numpy as np
    s = shot(key)
    cap = cv2.VideoCapture(str(s.path("full30")))
    cap.set(cv2.CAP_PROP_POS_FRAMES, F_HIT - 2)
    ok, im = cap.read()
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    blue = (hsv[..., 0] >= 88) & (hsv[..., 0] <= 114) & (hsv[..., 1] > 100) & (hsv[..., 2] > 60)
    by = int(round(s.ball[1] / 2))
    pts = []
    for x in range(40, 1880, 10):
        col = blue[:, x]
        y = by + 6
        if not col[y - 2:y + 3].all():
            continue
        while y > 4 and (col[y - 1] or col[y - 2] or col[y - 3]):
            y -= 1
        pts.append((x, y))
    P = np.array(pts, float)
    ii, jj = np.triu_indices(len(P), 1)
    far = (P[jj, 0] - P[ii, 0]) > 250
    a = float(np.median((P[jj, 1] - P[ii, 1])[far] / (P[jj, 0] - P[ii, 0])[far]))
    b = float(np.median(P[:, 1] - a * P[:, 0]))
    share = float(np.mean(np.abs(P[:, 1] - (a * P[:, 0] + b)) <= 2.0))
    return a, b, share
