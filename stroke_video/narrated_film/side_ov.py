"""Overlays for the side views (28 Nov): ball outline, centre line, cue line, set line, tip-height readout."""

from __future__ import annotations

import functools
import json
import math

import cv2
import numpy as np

import d28
import fx
import outline

SKIP = (135.0, 235.0)   # rays on the cue's side of the ball are left out of outline fits and checks
CACHE = d28.FILM / "cache"
CACHE.mkdir(exist_ok=True)


def rest_median(path, frames=range(0, 421, 30)) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    fr = []
    for j in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, j)
        ok, f = cap.read()
        if ok:
            fr.append(f)
    return np.median(np.stack(fr), axis=0).astype(np.uint8)


@functools.cache
def ball_model(name: str, source: str = "hero") -> dict:
    """Outline of the resting cue ball in the coordinates of the given cut ('hero' = full frame, 'crop' = close-up)."""
    p = CACHE / f"outline_{source}_{name}.json"
    if p.exists():
        return json.loads(p.read_text())
    block, n = name.split("_")
    s = d28.Side(block, int(n))
    ox, oy = (0, 0) if source == "hero" else s.crop_xy
    med = rest_median(s.hero if source == "hero" else s.crop)
    m = outline.fit(med, s.bx - ox, s.by - oy, s.r, skip=SKIP)
    m["dy_mm"] = (m["cy"] - (s.by - oy)) * s.mm      # centre of the picture minus the centre the heights use
    m["dx_mm"] = (m["cx"] - (s.bx - ox)) * s.mm
    p.write_text(json.dumps(m))
    return m


class SideOverlay:
    """Draws one side shot's measurements through a View. `off` = (x, y) of the source picture's origin in the full
    frame (0, 0 for the hero cut, the crop's corner for a close-up cut)."""

    def __init__(self, shot: d28.Side, source: str = "hero"):
        self.s, self.source = shot, source
        self.off = (0, 0) if source == "hero" else shot.crop_xy
        self.model = ball_model(shot.name, source)
        self.pts = outline.points(self.model)
        s = shot
        # tip position along the cue: fixed distance in front of the tape band, set where the line meets the ball
        self.tip_d = None
        ln = s.line_at(s.last)
        kc = s.k0 + s.last
        seg = s.band[kc - 6:kc + 1, :2]
        if ln is not None and np.isfinite(seg[:, 0]).sum() >= 4:
            a, b, _ = ln
            u = np.array([1, a]) / math.hypot(1, a)
            along = seg @ u
            fin = np.isfinite(along)
            v, s0 = np.polyfit(np.arange(-6, 1)[fin], along[fin], 1)       # px per frame, position at frame `last`
            band_at_contact = s0 + v * (s.cs - kc)
            h = (a * s.bx + b - s.by) / math.hypot(a, 1)                   # line's distance from the centre, px
            foot_along = np.array([s.bx, s.by]) @ u                         # centre projected on the cue's axis
            self.tip_d = float(foot_along - math.sqrt(max(s.r ** 2 - h ** 2, 0.0)) - band_at_contact)

    def xy(self, x: float, y: float) -> tuple[float, float]:
        return x - self.off[0], y - self.off[1]

    def tip_xy(self, f: float):
        """Tip position (full-frame px) at cut frame f, or None."""
        s = self.s
        ln = s.line_at(f)
        k = s.k0 + int(round(f))
        if ln is None or self.tip_d is None or not np.isfinite(s.band[k, 0]):
            return None
        a, b, _ = ln
        u = np.array([1, a]) / math.hypot(1, a)
        x = (float(s.band[k, :2] @ u) + self.tip_d) * u[0] / (u[0] ** 2 + a * u[1] * u[0]) if False else None
        along = float(s.band[k, :2] @ u) + self.tip_d                       # tip's position along the axis
        # the point of the line y = a x + b with that projection: (x, a x + b) . u = along
        x = (along - b * u[1]) / (u[0] + a * u[1])
        return float(x), float(a * x + b)

    def draw_ball(self, img, view: fx.View, alpha: float = 1.0, centre: bool = True, thick: int = 2) -> None:
        if alpha <= 0.003:
            return
        s = self.s
        fx.poly(img, view.pts(self.pts), fx.WHITE, thick, 0.9 * alpha)
        if centre:
            cx, cy = self.xy(s.bx, s.by)
            r = s.r
            fx.line(img, view.pt(cx - r * 1.25, cy), view.pt(cx + r * 1.25, cy), fx.WHITE, 1, 0.75 * alpha)
            fx.line(img, view.pt(cx, cy - r * 0.12), view.pt(cx, cy + r * 0.12), fx.WHITE, 1, 0.75 * alpha)

    def draw_cue(self, img, view: fx.View, f: float, alpha: float = 1.0, x_from: float | None = None,
                 thick: int = 3, mark: bool = True) -> float | None:
        """The cue's line up to the tip (solid), on to the ball's centre plane (thin), and a dot where it arrives.
        Returns the height read out (mm low)."""
        s = self.s
        ln = s.line_at(f)
        if ln is None or alpha <= 0.003:
            return None
        a, b, _ = ln
        x0 = (s.bx - 16 * s.r) if x_from is None else x_from
        tip = self.tip_xy(f)
        xt = tip[0] if tip else s.bx - s.r
        xt = min(xt, s.bx)
        P = lambda x: view.pt(*self.xy(x, a * x + b))
        fx.line(img, P(x0), P(xt), fx.VIOLET, thick, alpha)
        if xt < s.bx:
            fx.dashed(img, P(xt), P(s.bx), fx.VIOLET, max(1, thick - 1), 9, 6, alpha)
        if mark:
            fx.circle(img, P(s.bx), 5, fx.VIOLET, -1, alpha)
            fx.circle(img, P(s.bx), 6, fx.WHITE, 1, alpha)
        return s.low_mm(f)

    def draw_level(self, img, view: fx.View, low_mm: float, color=fx.GOLD, alpha: float = 1.0, half: float = 1.6,
                   label: str | None = None, side: str = "r", size: int = 26) -> None:
        """A short dashed level on the ball at a height (mm below centre), e.g. where the tip was set."""
        if alpha <= 0.003:
            return
        s = self.s
        cx, cy = self.xy(s.bx, s.by + low_mm / s.mm)
        p0, p1 = view.pt(cx - s.r * half, cy), view.pt(cx + s.r * half, cy)
        fx.dashed(img, p0, p1, color, 2, 10, 7, alpha)
        if label:
            if side == "r":
                fx.text(img, label, p1[0] + 10, p1[1], size, "SemiBold", color, "lm", alpha, stroke=2)
            else:
                fx.text(img, label, p0[0] - 10, p0[1], size, "SemiBold", color, "rm", alpha, stroke=2)


def check_shot(shot: d28.Side, source: str = "hero", frames: tuple[int, ...] | None = None) -> dict:
    """Outline and cue line against the pixels of the cut's frames (px of the cut)."""
    ov = SideOverlay(shot, source)
    cap = cv2.VideoCapture(str(shot.hero if source == "hero" else shot.crop))
    out = dict(name=shot.name, source=source, fit_rms=ov.model["rms"], dy_mm=ov.model["dy_mm"], frames={})
    for f in frames or (shot.last - 200, shot.last - 40, shot.last):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        if not ok:
            continue
        r = dict(ball=outline.check(im, ov.model, skip=SKIP))
        ln = shot.line_at(f, half=0) or shot.line_at(f, half=1)
        tip = ov.tip_xy(f)
        if ln is not None and tip is not None:
            a, b, _ = ln
            x1 = tip[0] - 14 / shot.mm - ov.off[0]        # behind the ferrule
            x0 = x1 - 110 / shot.mm
            r["cue"] = outline.check_line(im, a, b + a * ov.off[0] - ov.off[1], x0, x1, 5.2 / shot.mm)
        out["frames"][int(f)] = r
    return out
