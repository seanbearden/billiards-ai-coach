"""Shared scene parts: privacy bands, the cue-ball face, small live charts, and the list of overlay checks."""

from __future__ import annotations

import math

import numpy as np

import d28
import fx
import outline
import side_ov

TIP, BALL_R = d28.TIP_MM, d28.BALL_R_MM


# ---------------------------------------------------------------- privacy
def nose_x(shot: d28.Side):
    """Function cut frame -> x of the player's nose (full-frame px), from the pose track, smoothed and clamped."""
    P, f0 = shot.pose()
    x = P[:, 0, 0].astype(float)
    ok = np.isfinite(x) & (P[:, 0, 3] > 0.3)
    idx = np.arange(len(x))
    x = np.interp(idx, idx[ok], x[ok]) if ok.sum() > 5 else np.full(len(x), 1000.0)
    k = np.ones(15) / 15
    xs = np.convolve(np.pad(x, 7, mode="edge"), k, mode="valid")
    return lambda f: float(xs[int(fx.clamp(round(f) - f0, 0, len(xs) - 1))])


def side_band(shot: d28.Side, f: float, nose=None) -> list[list[tuple[float, float]]]:
    """Polygons (full-frame px) that hold the people behind the player in the side views: the strip right of the
    player's head, above the far edge of the table."""
    xh = (nose(f) if nose else 1000.0) + 16
    if shot.block in ("stop", "adraw", "afollow"):
        return [[(xh, 280), (1920, 280), (1920, 642), (xh + 150, 642), (xh, 598)]]
    return [[(xh, 250), (1920, 250), (1920, 560), (xh + 420, 588), (xh + 150, 600), (xh, 580)]]


def privacy(img: np.ndarray, view: fx.View, polys, off=(0, 0)) -> None:
    for p in polys:
        q = view.pts(np.asarray(p, float) - off)
        fx.blur_poly(img, q, sigma=max(7.0, 13.0 * view.s), feather=max(4.0, 7.0 * view.s))


def blur_above(img: np.ndarray, view: fx.View, y_src: float) -> None:
    """Blur what lies above source row y_src inside the view's box (the room beyond the table in close views)."""
    bx, by, bw, bh = view.box
    y = min(view.pt(0, y_src)[1], by + bh)
    if y > by + 2:
        fx.blur_poly(img, [(bx, by - 40), (bx + bw, by - 40), (bx + bw, y), (bx, y)], sigma=max(8.0, 12.0 * view.s),
                     feather=max(4.0, 5.0 * view.s))


def legend_w(label: str, size: int = 30) -> float:
    """Width of a legend box."""
    return fx.text_w(label, size, "SemiBold") + 92


def legend(img: np.ndarray, x: float, y: float, color, label: str, size: int = 30, alpha: float = 1.0, anchor: str = "lt",
           dash: bool = False, dot: float = 0, ring: bool = False) -> None:
    """A colour sample (a line, or a dot of radius `dot` for point marks) and white text on a dark box (coloured text
    on dark is hard to read)."""
    if alpha <= 0.003:
        return
    bw, bh = legend_w(label, size), size * 1.22 + 18
    x0 = x - {"l": 0, "m": bw / 2, "r": bw}[anchor[0]]
    y0 = y - {"t": 0, "m": bh / 2, "b": bh}[anchor[1]]
    fx.panel(img, x0, y0, bw, bh, fx.BLACK, 0.72 * alpha, int(bh / 2.6))
    if dot:
        fx.circle(img, (x0 + 38, y0 + bh / 2), dot, color, -1, alpha)
        if ring:
            fx.circle(img, (x0 + 38, y0 + bh / 2), dot + 1, fx.WHITE, 1, alpha)
    else:
        (fx.dashed if dash else fx.line)(img, (x0 + 16, y0 + bh / 2), (x0 + 60, y0 + bh / 2), color, 4, **({"dash": 9, "gap": 6} if dash else {}), alpha=alpha)
    fx.text(img, label, x0 + 74, y0 + bh / 2, size, "SemiBold", fx.FG, "lm", alpha)


def close_view(bx: float, by: float, s: float, ball_x: float, ball_y: float, src_w: float = 1920, box=(0, 0, fx.W, fx.H)) -> fx.View:
    """A view at scale s that puts the ball at (ball_x, ball_y) on screen, moved left if needed so that the
    picture still reaches the right edge of the box."""
    need = box[0] + box[2] - (src_w - bx) * s
    return fx.View(bx, by, s, max(ball_x, need), ball_y, box)


# ---------------------------------------------------------------- the cue-ball face
def face(img: np.ndarray, cx: float, cy: float, R: float, alpha: float = 1.0, ticks: bool = True,
         label: str | None = "seen from behind the cue") -> None:
    """The cue ball as the tip sees it, with a scale in tip widths below centre."""
    if alpha <= 0.003:
        return
    fx.circle(img, (cx, cy), R, fx.bgr("#f4f1ea"), -1, alpha)
    fx.circle(img, (cx, cy), R, fx.bgr("#9aa0aa"), 2, alpha)
    fx.line(img, (cx - R, cy), (cx + R, cy), fx.bgr("#b9bec8"), 1, alpha)
    fx.line(img, (cx, cy - R), (cx, cy + R), fx.bgr("#d5d8de"), 1, alpha)
    if ticks:
        for k, name in ((0.0, "centre"), (0.5, "½ tip"), (1.0, "1 tip"), (1.5, "1½")):
            y = cy + k * TIP / BALL_R * R
            fx.line(img, (cx + R + 8, y), (cx + R + 22, y), fx.MUTED, 2, alpha)
            fx.text(img, name, cx + R + 30, y, 22, "Regular", fx.MUTED, "lm", alpha)
    if label:
        fx.text(img, label, cx, cy - R - 26, 22, "Regular", fx.MUTED, "mm", alpha)


def face_tip(img, cx, cy, R, low_mm: float, color=fx.VIOLET, alpha: float = 1.0, fill: float = 0.22, ring: int = 3,
             side_mm: float = 0.0) -> None:
    """A tip-sized disc on the face at a height (mm below centre) and sideways offset (mm right of centre)."""
    if alpha <= 0.003:
        return
    k = R / BALL_R
    p = (cx + side_mm * k, cy + low_mm * k)
    fx.circle(img, p, TIP / 2 * k, color, -1, fill * alpha)
    fx.circle(img, p, TIP / 2 * k, color, ring, alpha)


def face_level(img, cx, cy, R, low_mm: float, color=fx.GOLD, alpha: float = 1.0, label: str | None = None) -> None:
    if alpha <= 0.003:
        return
    y = cy + low_mm * R / BALL_R
    half = math.sqrt(max(R * R - (y - cy) ** 2, 0.0))
    fx.dashed(img, (cx - half - 16, y), (cx + half + 4, y), color, 2, 10, 7, alpha)
    if label:
        fx.text(img, label, cx - half - 24, y, 22, "SemiBold", color, "rm", alpha)


# ---------------------------------------------------------------- small live chart
class Trace:
    """A line chart in a box: x = time, y = value (drawn downward for + values when flip is set)."""

    def __init__(self, box, xr, yr, flip: bool = False):
        self.box, self.xr, self.yr, self.flip = box, xr, yr, flip

    def pt(self, x: float, y: float) -> tuple[float, float]:
        bx, by, bw, bh = self.box
        u = (x - self.xr[0]) / (self.xr[1] - self.xr[0])
        v = (y - self.yr[0]) / (self.yr[1] - self.yr[0])
        return bx + u * bw, (by + v * bh) if self.flip else (by + bh - v * bh)

    def frame(self, img, alpha: float = 1.0, yticks=(), xticks=(), size: int = 20) -> None:
        bx, by, bw, bh = self.box
        for v, name in yticks:
            p0, p1 = self.pt(self.xr[0], v), self.pt(self.xr[1], v)
            fx.line(img, p0, p1, fx.WHITE, 1, 0.16 * alpha)
            fx.text(img, name, p0[0] - 8, p0[1], size, "Regular", fx.MUTED, "rm", alpha)
        for v, name in xticks:
            p0 = self.pt(v, self.yr[1] if self.flip else self.yr[0])
            fx.line(img, (p0[0], by), (p0[0], by + bh), fx.WHITE, 1, 0.12 * alpha)
            fx.text(img, name, p0[0], by + bh + 8, size, "Regular", fx.MUTED, "mt", alpha)

    def curve(self, img, xs, ys, color, thick: int = 3, alpha: float = 1.0, upto: float | None = None) -> None:
        pts = [self.pt(x, y) for x, y in zip(xs, ys) if y is not None and np.isfinite(y) and (upto is None or x <= upto)
               and self.xr[0] <= x <= self.xr[1]]
        if len(pts) >= 2:
            fx.poly(img, pts, color, thick, alpha, closed=False)

    def dot(self, img, x, y, color, r: float = 6, alpha: float = 1.0) -> None:
        fx.circle(img, self.pt(x, y), r, color, -1, alpha)
        fx.circle(img, self.pt(x, y), r + 1, fx.WHITE, 1, alpha)


# ---------------------------------------------------------------- overlay checks
def check_side(c, shot: d28.Side, source: str, frames) -> None:
    """Record how far the drawn outline and cue line lie from the pixels on the given cut frames."""
    r = side_ov.check_shot(shot, source, tuple(int(f) for f in frames))
    for f, v in r["frames"].items():
        c.check("ball outline", shot=shot.name, source=source, frame=f, median_px=round(v["ball"]["median"], 3),
                p90_px=round(v["ball"]["p90"], 3), n=v["ball"]["n"])
        if "cue" in v and np.isfinite(v["cue"].get("median", np.nan)):
            c.check("cue line", shot=shot.name, source=source, frame=f, median_px=round(v["cue"]["median"], 3), n=v["cue"]["n"])
    c.check("ball centre", shot=shot.name, source=source, dy_mm=round(r["dy_mm"], 3))


def interp(xs, ys, x: float):
    """Linear interpolation through (xs, ys) ignoring None; None outside the range."""
    pts = [(a, b) for a, b in zip(xs, ys) if b is not None]
    if not pts or x < pts[0][0] or x > pts[-1][0]:
        return None
    for (a0, b0), (a1, b1) in zip(pts[:-1], pts[1:]):
        if a0 <= x <= a1:
            return b0 if a1 == a0 else b0 + (b1 - b0) * (x - a0) / (a1 - a0)
    return pts[-1][1]


def head_guard(img: np.ndarray, lm: dict, lo: float = 40.0, hi: float = 190.0, prev=None) -> tuple[tuple | None, dict]:
    """A person standing behind the player's head can be joined to his mask and stay sharp. Seen from the side, the
    edge of his bare skull from the forehead over the crown to the back of the head is found in the picture itself:
    along rays from a point inside the head, the first place where the colour leaves the scalp's (darker, or more
    yellow, or another hue) and stays away. A smooth curve through those places, fitted robustly so that a face or a
    lamp behind some rays cannot pull it, is the skull's edge; nothing outside it along that arc may be kept sharp.
    lm: pose landmarks in pixels (0 nose, 7 and 8 ears); angles are measured from the ear-to-nose direction.
    prev: the curve of an earlier frame (its record's "co" and "span"), used when this frame gives no clean one.
    Returns ((cut, near), record): cut marks the region to blur whatever the mask says, near the surroundings of the
    head, where the mask is used as it is and not grown; None when there is no curve to go by."""
    import cv2
    nose = np.array(lm[0], np.float64)
    ear = max((np.array(lm[k], np.float64) for k in (7, 8)), key=lambda q: float(np.hypot(*(q - nose))))   # the ear in view
    d = float(np.hypot(*(nose - ear)))
    phi_e = math.atan2(-(nose[1] - ear[1]), nose[0] - ear[0])              # direction ear -> nose, y up
    rec = dict(ok=False, d=round(d, 1), phi=round(phi_e, 4), lo=lo, hi=hi)
    h, w = img.shape[:2]
    a0 = phi_e + math.radians(100)
    c = ear + 0.6 * d * np.array([math.cos(a0), -math.sin(a0)])            # a point inside the skull, above the ear
    if d < 40 or not (1.7 * d < c[0] < w - 1.7 * d and 1.5 * d < c[1]):
        return None, rec
    k = d / 118.0
    x0, y0 = int(c[0] - 1.7 * d), max(0, int(c[1] - 1.7 * d))
    sub = cv2.GaussianBlur(img[y0:int(c[1] + 1.7 * d), x0:int(c[0] + 1.7 * d)], (0, 0), 1.0 * k)
    lab = cv2.cvtColor(sub.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    s = np.arange(0.40 * d, 1.45 * d, 0.5 * k)
    inner = (s >= 0.42 * d) & (s <= 0.56 * d)
    run_n = 8
    rels = np.arange(lo, hi + 0.01, 2.0)
    rad = np.full(len(rels), np.nan)
    for i, rel in enumerate(rels):
        v = outline._ray(lab, c[0] - x0, c[1] - y0, -(phi_e + math.radians(rel)), s)
        ref = np.median(v[inner], axis=0)
        dL, da, db = v[:, 0] - ref[0], v[:, 1] - ref[1], v[:, 2] - ref[2]
        off = ((dL < -13) | ((db > 10) & (dL < -3)) | (np.abs(da) > 14)) & (s > 0.56 * d)
        idx = np.flatnonzero(np.convolve(off.astype(np.float32), np.ones(run_n, np.float32), "valid") >= run_n - 0.5)
        if idx.size:
            rad[i] = s[idx[0]]
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    got = np.isfinite(rad)
    rec.update(c=[round(float(q), 1) for q in c], rays=int(len(rels)), found=int(got.sum()))
    co, span = None, None
    if got.sum() >= 0.8 * len(rels):
        x, y = (rels[got] - mid) / half, rad[got]
        keep = np.ones(len(x), bool)
        for tol in (10.0, 7.0, 5.0, 4.0, 4.0, 4.0, 4.0):      # the edge is found to a pixel or two; a face behind is 10 to 40 off
            co = np.polyfit(x[keep], y[keep], 4)
            res = y - np.polyval(co, x)
            new = np.abs(res) < tol * k
            if new.sum() < 0.6 * len(x) or (tol == 4.0 and (new == keep).all()):
                break
            keep = new
        span = (float(x[keep].min()), float(x[keep].max()))     # the curve is trusted only between the rays that carry it
        fit = np.polyval(co, np.linspace(span[0], span[1], 41))
        rms = float(np.sqrt(np.mean(res[keep] ** 2)))
        rec.update(r=[round(float(fit.min()), 1), round(float(fit.max()), 1)], used=int(keep.sum()), rms=round(rms, 2))
        if not (0.45 * d < fit.min() and fit.max() < 1.25 * d and rms < 2.0 * k and keep.sum() >= 0.7 * len(x)
                and span[1] - span[0] >= 1.5):
            co = None
    if co is None:
        if prev is None:
            return None, rec                               # no clean edge and none before it: leave the mask as it is
        co, span = np.asarray(prev["co"]) * d, tuple(prev["span"])       # the last clean curve, in units of the ear-nose distance
        rec.update(prev=True)
    rec.update(co=[float(q) / d for q in co], span=[round(span[0], 4), round(span[1], 4)])
    gx0, gx1 = max(0, int(c[0] - 2.6 * d)), min(w, int(c[0] + 2.6 * d))
    gy0, gy1 = max(0, int(c[1] - 2.6 * d)), min(h, int(c[1] + 2.6 * d))
    gx, gy = np.meshgrid(np.arange(gx0, gx1, dtype=np.float64), np.arange(gy0, gy1, dtype=np.float64))
    ga = np.degrees(np.arctan2(-(gy - c[1]), gx - c[0]) - phi_e) % 360.0
    gr = np.hypot(gx - c[0], gy - c[1])
    cut = np.zeros((h, w), np.uint8)
    gu = np.clip((ga - mid) / half, span[0], span[1])        # past the last ray that found the edge it keeps its radius
    cut[gy0:gy1, gx0:gx1] = ((ga > lo) & (ga < hi) & (gr < 2.5 * d) & (gr > np.polyval(co, gu))).astype(np.uint8)
    near = np.zeros((h, w), np.uint8)
    near[gy0:gy1, gx0:gx1] = (gr < 2.0 * d).astype(np.uint8)
    rec.update(ok=True)
    return (cut, near), rec


# ---------------------------------------------------------------- background softening (people behind the player)
class Soften:
    """Blur and slightly dim everything above row y_cut that is not the player, as the report's figures do. The
    player's mask comes from the pose model (MediaPipe), run on each frame and smoothed over time."""

    _shared = None
    HOLD = 6            # frames for which the last measured head edge stands in when a frame gives none

    def __init__(self, y_cut: float | None, sigma: float = 18, dim: float = 0.86, grow: int = 4, feather: float = 4,
                 keep: tuple = (), ema: float = 0.5, head_guard: bool = False, far: tuple | None = None):
        """far = (x0, y): right of column x0 the cut row is y instead of y_cut (the next table, beyond the player's)."""
        self.y_cut, self.sigma, self.dim, self.grow, self.feather, self.keep, self.ema = y_cut, sigma, dim, grow, feather, keep, ema
        self.far = far
        self._pose, self._last, self._prev, self._masks = None, (None, None), None, {}
        self.head_guard, self._lm, self._arc, self._hold, self.guard_log = head_guard, None, None, None, []

    def _mask(self, fr: np.ndarray) -> np.ndarray | None:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        if self._pose is None:
            if Soften._shared is None:               # single images, no memory between calls: one model serves every view
                opt = vision.PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(d28.ROOT / "sv/code/models/pose.task")),
                    running_mode=vision.RunningMode.IMAGE, output_segmentation_masks=True)
                Soften._shared = vision.PoseLandmarker.create_from_options(opt)
            self._pose = Soften._shared
        k = 0.5 if fr.shape[1] >= 1000 else 1.0     # the mask's rows must be a multiple of 16 bytes (4 px) wide
        small = cv2.resize(fr, (max(4, int(fr.shape[1] * k) // 4 * 4), int(fr.shape[0] * k)), interpolation=cv2.INTER_AREA)
        r = self._pose.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
        if not r.segmentation_masks:
            self._lm = None
            return None
        lm = r.pose_landmarks[0]
        self._lm = {k: (lm[k].x * fr.shape[1], lm[k].y * fr.shape[0]) for k in (0, 7, 8, 11, 12, 13, 14, 15, 16)}
        m = r.segmentation_masks[0].numpy_view().astype(np.float32)
        return cv2.resize(m, (fr.shape[1], fr.shape[0]), interpolation=cv2.INTER_LINEAR)

    def __call__(self, fr: np.ndarray, key=None, line=None, mkey=None, ramp: float = 24.0) -> np.ndarray:
        """line = (a, b, x0, x1): keep a band round the cue's line y = a x + b sharp between x0 and x1.
        mkey: the player's mask is kept under this key and used again, so a looping clip is only searched once."""
        import cv2
        if key is not None and self._last[0] == key:
            return self._last[1]
        h, w = fr.shape[:2]
        bg = np.ones((h, w), np.float32)
        if self.y_cut is not None:
            yy = np.arange(h, dtype=np.float32)[:, None]
            cut = self.y_cut
            if self.far is not None:
                xx = np.arange(w, dtype=np.float32)[None, :]
                cut = self.y_cut + (self.far[1] - self.y_cut) * np.clip((xx - self.far[0]) / 60.0, 0, 1)
            bg = bg * np.clip((cut - yy) / ramp, 0, 1)
        if mkey is not None and mkey in self._masks:
            m = self._masks[mkey].astype(np.float32) / 255.0
        else:
            m = self._mask(fr)
            if m is None:
                m = self._prev
            elif self._prev is not None and self.ema > 0:
                m = self.ema * self._prev + (1 - self.ema) * m
            if mkey is not None and m is not None:
                self._masks[mkey] = np.clip(m * 255.0, 0, 255).astype(np.uint8)
        self._prev = m
        person = np.zeros((h, w), np.float32)
        if m is not None:
            k = 2 * self.grow + 1
            on = (m > 0.4).astype(np.uint8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
            if n > 2:        # anyone else the model marked is a separate region: keep only the largest, the player
                on = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
            cut = None
            if self.head_guard:
                g = dict(ok=False, nolm=True)
                if self._lm is not None:
                    cut, g = head_guard(fr, self._lm, prev=self._arc)
                held = self._hold
                if cut is not None and not g.get("prev"):            # measured in this frame
                    self._arc = dict(co=g["co"], span=g["span"])
                    self._hold = dict(cut=cut, c=g["c"], d=g["d"], age=0)
                elif held is not None and held["age"] < self.HOLD and (
                        "c" not in g or math.hypot(g["c"][0] - held["c"][0], g["c"][1] - held["c"][1]) < 0.6 * held["d"]):
                    # no clean edge here: the edge measured a moment ago, where it was in the picture (between two
                    # frames the head moves less than the landmarks jump)
                    cut, held["age"] = held["cut"], held["age"] + 1
                    g = dict(g, ok=True, prev=True, held=True)
                self.guard_log.append(g)
            big = cv2.dilate(on, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            if cut is not None:      # round the head: the mask as it is, not grown
                big = np.where(cut[1] > 0, on, big)
                self._cut_hit = int((on[cut[0] > 0] > 0).sum())
            person = cv2.GaussianBlur(big.astype(np.float32), (0, 0), self.feather)
            if cut is not None:      # and nothing outside the skull's edge, with a narrow rim: whoever stands there is close
                person *= 1 - cv2.GaussianBlur(cut[0].astype(np.float32), (0, 0), 1.5)
            bg *= 1 - person
        if line is not None:
            a, b, x0, x1 = line
            xx = np.arange(w, dtype=np.float32)[None, :]
            yy = np.arange(h, dtype=np.float32)[:, None]
            band = np.clip((16 - np.abs(yy - (a * xx + b))) / 6.0, 0, 1) * ((xx >= x0) & (xx <= x1))
            bg *= 1 - band
            person = np.maximum(person, band)
        for x0, y0, x1, y1 in self.keep:
            kk = np.zeros((h, w), np.float32)
            kk[max(0, int(y0)):int(y1), max(0, int(x0)):int(x1)] = 1
            bg *= 1 - cv2.GaussianBlur(kk, (0, 0), 10)
        # blur the background only: the player's colours must not bleed into it (normalised convolution)
        s = max(2, int(self.sigma // 3))
        wgt = cv2.resize(1 - np.clip(person * 1.5, 0, 1), (w // s, h // s), interpolation=cv2.INTER_AREA) + 1e-3
        sm = cv2.resize(fr, (w // s, h // s), interpolation=cv2.INTER_AREA).astype(np.float32) * wgt[..., None]
        num = cv2.GaussianBlur(sm, (0, 0), self.sigma / s)
        den = cv2.GaussianBlur(wgt, (0, 0), self.sigma / s)
        bl = cv2.resize(num / den[..., None], (w, h), interpolation=cv2.INTER_LINEAR) * self.dim
        a_ = bg[..., None]
        out = np.clip(fr.astype(np.float32) * (1 - a_) + bl * a_, 0, 255).astype(np.uint8)
        self._last, self._bg = (key, out), bg
        return out

    def guard_summary(self) -> dict:
        """How the head's edge was found over the frames drawn: measured in the frame, carried over from a frame
        just before (as it lay in the picture, or its curve set on this frame's landmarks), or not at all (the mask
        was then used as it came)."""
        g = self.guard_log
        rms = [r["rms"] for r in g if r.get("ok") and not r.get("prev") and "rms" in r]
        return dict(frames=len(g), measured=sum(1 for r in g if r.get("ok") and not r.get("prev")),
                    carried=sum(1 for r in g if r.get("ok") and r.get("prev")), none=sum(1 for r in g if not r.get("ok")),
                    rms_px_median=round(float(np.median(rms)), 2) if rms else None, rms_px_worst=round(float(max(rms)), 2) if rms else None)
