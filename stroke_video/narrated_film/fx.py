"""Film engine. Frames are BGR uint8 arrays composed with OpenCV (shapes) and Pillow (text) and piped to ffmpeg.

Coordinates are output pixels unless a View is used: a View maps source pixels of a clip to output pixels, and
every overlay that belongs to the picture is drawn through the same View, so picture and overlay cannot drift apart.
"""

from __future__ import annotations

import functools
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 30
FONT = "/usr/share/fonts/opentype/inter/Inter-{}.otf"
SH = 4
SC = 1 << SH


def bgr(hexs: str) -> tuple[int, int, int]:
    hexs = hexs.lstrip("#")
    return (int(hexs[4:6], 16), int(hexs[2:4], 16), int(hexs[0:2], 16))


BG, PANEL, FG, MUTED, DIM = bgr("#121418"), bgr("#1c2027"), bgr("#f2f2f2"), bgr("#b4bac4"), bgr("#6b7280")
GOOD, BAD, OTHER = bgr("#2a9d8f"), bgr("#e76f51"), bgr("#8d99ae")
VIOLET = (255, 0, 150)   # the cue's line, RGB (150, 0, 255)
GOLD = bgr("#ffd166")    # where the tip was set
SKY = bgr("#7cc4ff")
WHITE, BLACK = (255, 255, 255), (0, 0, 0)


# ---------------------------------------------------------------- timing helpers
def clamp(x: float, a: float = 0.0, b: float = 1.0) -> float:
    return a if x < a else b if x > b else x


def ease(u: float) -> float:
    u = clamp(u)
    return u * u * (3 - 2 * u)


def ease_out(u: float) -> float:
    u = clamp(u)
    return 1 - (1 - u) ** 3


def ramp(t: float, t0: float, dur: float = 0.4) -> float:
    """0 before t0, 1 after t0 + dur, smooth in between."""
    return ease((t - t0) / dur) if dur > 0 else float(t >= t0)


def window(t: float, t0: float, t1: float, fade: float = 0.3) -> float:
    """1 between t0 and t1, with a fade of `fade` seconds at each end (inside the window)."""
    return min(ramp(t, t0, fade), 1 - ramp(t, t1 - fade, fade))


def lerp(a, b, u):
    return a + (b - a) * u


# ---------------------------------------------------------------- text
@functools.cache
def _font(weight: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT.format(weight), size)


def text_w(s: str, size: int = 36, weight: str = "SemiBold") -> float:
    return _font(weight, size).getlength(s)


@functools.lru_cache(maxsize=20000)
def _patch(s: str, size: int, weight: str, color: tuple, stroke: int):
    f = _font(weight, size)
    asc, desc = f.getmetrics()
    pad = 2 + stroke
    w, h = int(math.ceil(f.getlength(s))) + 2 * pad, asc + desc + 2 * pad
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).text((pad, pad), s, font=f, fill=255)
    a_fill = np.asarray(im, np.float32) / 255.0
    a_all = a_fill
    if stroke:
        im2 = Image.new("L", (w, h), 0)
        ImageDraw.Draw(im2).text((pad, pad), s, font=f, fill=255, stroke_width=stroke, stroke_fill=255)
        a_all = np.asarray(im2, np.float32) / 255.0
    pm = a_fill[..., None] * np.array(color, np.float32)   # premultiplied fill over a black stroke
    return pm, a_all[..., None], (w, h, asc, pad)


def _blit(img: np.ndarray, pm: np.ndarray, a: np.ndarray, x0: int, y0: int, op: float) -> None:
    h, w = a.shape[:2]
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(img.shape[1], x0 + w), min(img.shape[0], y0 + h)
    if xb <= xa or yb <= ya:
        return
    sx, sy = xa - x0, ya - y0
    roi = img[ya:yb, xa:xb]
    aa = a[sy:sy + yb - ya, sx:sx + xb - xa] * op
    roi[:] = (roi * (1 - aa) + pm[sy:sy + yb - ya, sx:sx + xb - xa] * op + 0.5).astype(np.uint8)


def text(img: np.ndarray, s: str, x: float, y: float, size: int = 36, weight: str = "SemiBold", color=FG,
         anchor: str = "lt", alpha: float = 1.0, stroke: int = 0) -> float:
    """Draw one line. anchor = x (l, m, r) + y (t top of line, m middle of capitals, s baseline, b bottom of line)."""
    if alpha <= 0.003 or not s:
        return 0.0
    pm, a, (w, h, asc, pad) = _patch(s, int(size), weight, tuple(color), stroke)
    tw = w - 2 * pad
    x0 = x - {"l": 0, "m": tw / 2, "r": tw}[anchor[0]] - pad
    y0 = y - {"t": 0, "m": asc - 0.36 * size, "s": asc, "b": h - 2 * pad}[anchor[1]] - pad
    _blit(img, pm, a, int(round(x0)), int(round(y0)), alpha)
    return tw


def para(img: np.ndarray, lines: list[str], x: float, y: float, size: int = 34, weight: str = "Regular", color=FG,
         anchor: str = "lt", alpha: float = 1.0, lh: float = 1.32, stroke: int = 0) -> None:
    for i, ln in enumerate(lines):
        text(img, ln, x, y + i * size * lh, size, weight, color, anchor, alpha, stroke)


def wrap(s: str, width: float, size: int, weight: str = "Regular") -> list[str]:
    out, cur = [], ""
    for word in s.split():
        trial = (cur + " " + word).strip()
        if text_w(trial, size, weight) <= width or not cur:
            cur = trial
        else:
            out.append(cur)
            cur = word
    return out + ([cur] if cur else [])


# ---------------------------------------------------------------- shapes
def _roi(img: np.ndarray, x0: float, y0: float, x1: float, y1: float):
    xa, ya = max(0, int(math.floor(x0))), max(0, int(math.floor(y0)))
    xb, yb = min(img.shape[1], int(math.ceil(x1)) + 1), min(img.shape[0], int(math.ceil(y1)) + 1)
    if xb <= xa or yb <= ya:
        return None
    return xa, ya, img[ya:yb, xa:xb]


def _p(x: float, y: float, ox: int, oy: int) -> tuple[int, int]:
    return int(round((x - ox) * SC)), int(round((y - oy) * SC))


def _draw(img, box, fn, alpha):
    r = _roi(img, *box)
    if r is None or alpha <= 0.003:
        return
    ox, oy, roi = r
    if alpha >= 0.997:
        fn(roi, ox, oy)
    else:
        tmp = roi.copy()
        fn(tmp, ox, oy)
        cv2.addWeighted(tmp, alpha, roi, 1 - alpha, 0, dst=roi)


def line(img, p0, p1, color, thick: int = 2, alpha: float = 1.0) -> None:
    pad = thick + 2
    box = (min(p0[0], p1[0]) - pad, min(p0[1], p1[1]) - pad, max(p0[0], p1[0]) + pad, max(p0[1], p1[1]) + pad)
    _draw(img, box, lambda im, ox, oy: cv2.line(im, _p(*p0, ox, oy), _p(*p1, ox, oy), color, thick, cv2.LINE_AA, SH), alpha)


def dashed(img, p0, p1, color, thick: int = 2, dash: float = 14, gap: float = 10, alpha: float = 1.0) -> None:
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    n = math.hypot(dx, dy)
    if n < 1e-6:
        return
    ux, uy, s = dx / n, dy / n, 0.0
    segs = []
    while s < n:
        e = min(n, s + dash)
        segs.append(((p0[0] + ux * s, p0[1] + uy * s), (p0[0] + ux * e, p0[1] + uy * e)))
        s += dash + gap
    pad = thick + 2
    box = (min(p0[0], p1[0]) - pad, min(p0[1], p1[1]) - pad, max(p0[0], p1[0]) + pad, max(p0[1], p1[1]) + pad)

    def fn(im, ox, oy):
        for a, b in segs:
            cv2.line(im, _p(*a, ox, oy), _p(*b, ox, oy), color, thick, cv2.LINE_AA, SH)
    _draw(img, box, fn, alpha)


def circle(img, c, r: float, color, thick: int = 2, alpha: float = 1.0) -> None:
    """thick < 0 fills."""
    pad = abs(thick) + 2
    box = (c[0] - r - pad, c[1] - r - pad, c[0] + r + pad, c[1] + r + pad)
    _draw(img, box, lambda im, ox, oy: cv2.circle(im, _p(*c, ox, oy), int(round(r * SC)), color, thick, cv2.LINE_AA, SH), alpha)


def poly(img, pts, color, thick: int = 2, alpha: float = 1.0, closed: bool = True, fill: bool = False) -> None:
    p = np.asarray(pts, np.float64)
    pad = abs(thick) + 2
    box = (p[:, 0].min() - pad, p[:, 1].min() - pad, p[:, 0].max() + pad, p[:, 1].max() + pad)

    def fn(im, ox, oy):
        q = np.round((p - (ox, oy)) * SC).astype(np.int32)
        if fill:
            cv2.fillPoly(im, [q], color, cv2.LINE_AA, SH)
        else:
            cv2.polylines(im, [q], closed, color, thick, cv2.LINE_AA, SH)
    _draw(img, box, fn, alpha)


def rect(img, x, y, w, h, color, alpha: float = 1.0, thick: int = -1) -> None:
    poly(img, [(x, y), (x + w, y), (x + w, y + h), (x, y + h)], color, max(thick, 1), alpha, True, thick < 0)


@functools.lru_cache(maxsize=1024)
def _rr_mask(w: int, h: int, r: int) -> np.ndarray:
    s = 4
    im = Image.new("L", (w * s, h * s), 0)
    ImageDraw.Draw(im).rounded_rectangle((0, 0, w * s - 1, h * s - 1), r * s, fill=255)
    return (np.asarray(im.resize((w, h), Image.LANCZOS), np.float32) / 255.0)[..., None]


def panel(img, x: float, y: float, w: float, h: float, color=BLACK, alpha: float = 0.62, radius: int = 14) -> None:
    x, y, w, h = int(round(x)), int(round(y)), int(round(w)), int(round(h))
    if w <= 2 or h <= 2 or alpha <= 0.003:
        return
    m = _rr_mask(w, h, min(radius, w // 2, h // 2))
    pm = m * np.array(color, np.float32)
    _blit(img, pm, m, x, y, alpha)


def chip(img, s: str, x: float, y: float, size: int = 30, weight: str = "SemiBold", color=FG, bg=BLACK,
         bg_alpha: float = 0.66, anchor: str = "lt", alpha: float = 1.0, padx: int = 16, pady: int = 9) -> float:
    """Text on a rounded dark box. (x, y) anchors the box."""
    if alpha <= 0.003:
        return 0.0
    tw = text_w(s, size, weight)
    bw, bh = tw + 2 * padx, size * 1.22 + 2 * pady
    x0 = x - {"l": 0, "m": bw / 2, "r": bw}[anchor[0]]
    y0 = y - {"t": 0, "m": bh / 2, "b": bh}[anchor[1]]
    panel(img, x0, y0, bw, bh, bg, bg_alpha * alpha, int(bh / 2.6))
    text(img, s, x0 + padx, y0 + bh / 2, size, weight, color, "lm", alpha)
    return bw


def arrow(img, p0, p1, color, thick: int = 3, head: float = 14, alpha: float = 1.0) -> None:
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    n = math.hypot(dx, dy)
    if n < 1e-6:
        return
    ux, uy = dx / n, dy / n
    base = (p1[0] - ux * head, p1[1] - uy * head)
    line(img, p0, base, color, thick, alpha)
    poly(img, [p1, (base[0] - uy * head * 0.5, base[1] + ux * head * 0.5),
               (base[0] + uy * head * 0.5, base[1] - ux * head * 0.5)], color, 1, alpha, True, True)


def fade(img: np.ndarray, a: float, color=BG) -> None:
    """a = 1 leaves the frame, a = 0 gives the plain colour."""
    if a >= 0.997:
        return
    bg = np.empty_like(img)
    bg[:] = color
    cv2.addWeighted(img, a, bg, 1 - a, 0, dst=img)


def canvas(color=BG) -> np.ndarray:
    im = np.empty((H, W, 3), np.uint8)
    im[:] = color
    return im


def paste(img: np.ndarray, patch: np.ndarray, x: int, y: int, alpha: float = 1.0) -> None:
    h, w = patch.shape[:2]
    xa, ya, xb, yb = max(0, x), max(0, y), min(img.shape[1], x + w), min(img.shape[0], y + h)
    if xb <= xa or yb <= ya or alpha <= 0.003:
        return
    src = patch[ya - y:yb - y, xa - x:xb - x]
    if alpha >= 0.997:
        img[ya:yb, xa:xb] = src
    else:
        cv2.addWeighted(src, alpha, img[ya:yb, xa:xb], 1 - alpha, 0, dst=img[ya:yb, xa:xb])


def paste_rgba(img: np.ndarray, rgba: np.ndarray, x: int, y: int, alpha: float = 1.0) -> None:
    """rgba: float32 premultiplied BGR + alpha in [0, 1] (see load_rgba)."""
    _blit(img, rgba[..., :3], rgba[..., 3:4], x, y, alpha)


def load_rgba(path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32)
    if im.shape[2] == 3:
        return np.dstack([im, np.ones(im.shape[:2], np.float32)])
    a = im[..., 3:4] / 255.0
    return np.dstack([im[..., :3] * a, a])


# ---------------------------------------------------------------- views
class View:
    """Source pixels -> output pixels: the source point (cx, cy) lands on (ox, oy), `s` output px per source px."""

    def __init__(self, cx: float, cy: float, s: float, ox: float = W / 2, oy: float = H / 2,
                 box: tuple[int, int, int, int] = (0, 0, W, H)):
        self.cx, self.cy, self.s, self.ox, self.oy, self.box = cx, cy, s, ox, oy, box

    def pt(self, x: float, y: float) -> tuple[float, float]:
        return (self.ox + (x - self.cx) * self.s, self.oy + (y - self.cy) * self.s)

    def pts(self, p) -> np.ndarray:
        p = np.asarray(p, np.float64)
        return np.c_[self.ox + (p[:, 0] - self.cx) * self.s, self.oy + (p[:, 1] - self.cy) * self.s]

    def inv(self, x: float, y: float) -> tuple[float, float]:
        return (self.cx + (x - self.ox) / self.s, self.cy + (y - self.oy) / self.s)

    def local(self) -> View:
        """The same view in the coordinates of its own box (draw into roi(img) to clip overlays to the box)."""
        bx, by, bw, bh = self.box
        return View(self.cx, self.cy, self.s, self.ox - bx, self.oy - by, (0, 0, bw, bh))

    def roi(self, img: np.ndarray) -> np.ndarray:
        bx, by, bw, bh = self.box
        return img[by:by + bh, bx:bx + bw]

    def mix(self, other: View, u: float) -> View:
        s = math.exp(lerp(math.log(self.s), math.log(other.s), u))
        return View(lerp(self.cx, other.cx, u), lerp(self.cy, other.cy, u), s, lerp(self.ox, other.ox, u),
                    lerp(self.oy, other.oy, u), self.box)

    def draw(self, img: np.ndarray, src: np.ndarray) -> None:
        """Warp the source picture into the view's box of the output frame."""
        bx, by, bw, bh = self.box
        s = self.s
        # the centre of source pixel (i, j) sits at (i + 0.5, j + 0.5) in both spaces
        if s < 0.8:   # shrink with area averaging first
            k = max(1, int(1 / s))
            if k > 1:
                src = cv2.resize(src, (src.shape[1] // k, src.shape[0] // k), interpolation=cv2.INTER_AREA)
            sk, off = s * k, 0.5 * (s * k) - 0.5
            M = np.array([[sk, 0, self.ox - bx - self.cx * s + off], [0, sk, self.oy - by - self.cy * s + off]], np.float64)
            flag = cv2.INTER_AREA if sk < 0.95 else cv2.INTER_LINEAR
        else:
            off = 0.5 * s - 0.5
            M = np.array([[s, 0, self.ox - bx - self.cx * s + off], [0, s, self.oy - by - self.cy * s + off]], np.float64)
            flag = cv2.INTER_CUBIC if s > 1.2 else cv2.INTER_LINEAR
        out = cv2.warpAffine(src, M, (bw, bh), flags=flag, borderMode=cv2.BORDER_CONSTANT, borderValue=BG)
        img[by:by + bh, bx:bx + bw] = out


def fit_view(src_w: float, src_h: float, box=(0, 0, W, H), cover: bool = True) -> View:
    bx, by, bw, bh = box
    s = max(bw / src_w, bh / src_h) if cover else min(bw / src_w, bh / src_h)
    return View(src_w / 2, src_h / 2, s, bx + bw / 2, by + bh / 2, box)


# ---------------------------------------------------------------- clips
def _gain(cur: np.ndarray, prev: np.ndarray, nxt: np.ndarray) -> np.ndarray:
    h, w = cur.shape[:2]
    c = cv2.resize(cur, (w // 8, h // 8), interpolation=cv2.INTER_AREA).astype(np.float32).sum(2)
    p = cv2.resize(prev, (w // 8, h // 8), interpolation=cv2.INTER_AREA).astype(np.float32).sum(2)
    n = cv2.resize(nxt, (w // 8, h // 8), interpolation=cv2.INTER_AREA).astype(np.float32).sum(2)
    r = (c + 3) / (0.5 * (p + n) + 3)
    g = cv2.resize(r, (max(8, w // 20), max(8, h // 20)), interpolation=cv2.INTER_AREA)
    g = cv2.medianBlur(g, 5)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    return cv2.resize(np.sqrt(np.clip(g, 0.5, 2.0)), (w, h), interpolation=cv2.INTER_LINEAR)


class Clip:
    """Sequential reader with a small window. deflicker: 240 fps clips under 120 Hz lighting alternate in brightness
    from frame to frame, by a different amount in different parts of the picture; every frame is brought halfway to
    its two neighbours with a smooth gain map."""

    def __init__(self, path, deflicker: bool = False):
        self.path, self.deflicker = str(path), deflicker
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise FileNotFoundError(self.path)
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.w, self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.pos, self.buf, self.fixed = 0, {}, (-1, None)

    def _raw(self, i: int) -> np.ndarray:
        i = max(0, min(self.n - 1, i))
        if i in self.buf:
            return self.buf[i]
        if i < self.pos:
            self.cap.release()
            self.cap = cv2.VideoCapture(self.path)
            self.pos, self.buf = 0, {}
        while self.pos < i:
            self.cap.grab()
            self.pos += 1
        ok, f = self.cap.read()
        if not ok:
            if self.buf:
                return self.buf[max(self.buf)]
            raise RuntimeError(f"cannot read frame {i} of {self.path}")
        self.pos += 1
        self.buf[i] = f
        for k in [k for k in self.buf if k < i - 3]:
            del self.buf[k]
        return f

    def get(self, i: float) -> np.ndarray:
        i = max(0, min(self.n - 1, int(round(i))))
        if not self.deflicker:
            return self._raw(i)
        if self.fixed[0] == i:
            return self.fixed[1]
        lo, hi = max(0, i - 1), min(self.n - 1, i + 1)
        if lo == i:
            lo = hi
        if hi == i:
            hi = lo
        prev, cur, nxt = self._raw(lo), self._raw(i), self._raw(hi)
        g = _gain(cur, prev, nxt)
        out = np.clip(cur.astype(np.float32) / g[..., None], 0, 255).astype(np.uint8)
        self.fixed = (i, out)
        return out


class TMap:
    """Scene time (s) -> source frame, piecewise linear. Speeds are relative to real time (1/8 = eight times slower)."""

    def __init__(self, fps_src: float, start_frame: float, t0: float = 0.0):
        self.fps, self.k = fps_src, [(t0, float(start_frame))]

    def play(self, to_frame: float, speed: float = 1.0) -> TMap:
        t, f = self.k[-1]
        self.k.append((t + abs(to_frame - f) / (self.fps * speed), float(to_frame)))
        return self

    def hold(self, seconds: float) -> TMap:
        t, f = self.k[-1]
        if seconds > 0:
            self.k.append((t + seconds, f))
        return self

    def hold_until(self, t_abs: float) -> TMap:
        return self.hold(t_abs - self.k[-1][0])

    @property
    def end(self) -> float:
        return self.k[-1][0]

    def _seg(self, t: float) -> int:
        k = self.k
        for i in range(len(k) - 1):      # the first segment that ends after t: zero-length ones (jumps) are passed over
            if t < k[i + 1][0]:
                return i
        return len(k) - 2 if len(k) > 1 else 0

    def src(self, t: float) -> float:
        k = self.k
        if len(k) == 1 or t <= k[0][0]:
            return k[0][1]
        if t >= k[-1][0]:
            return k[-1][1]
        i = self._seg(t)
        (t0, f0), (t1, f1) = k[i], k[i + 1]
        if t1 <= t0:
            return f1
        return f0 + (f1 - f0) * (t - t0) / (t1 - t0)

    def speed(self, t: float) -> float:
        k = self.k
        if len(k) == 1 or t < k[0][0] or t >= k[-1][0]:
            return 0.0
        i = self._seg(t)
        (t0, f0), (t1, f1) = k[i], k[i + 1]
        if t1 <= t0:
            return 0.0
        return (f1 - f0) / (t1 - t0) / self.fps


def speed_label(v: float) -> str:
    if abs(v) < 1e-6:
        return "paused"
    if abs(v - 1) < 0.02:
        return "real time"
    return f"{round(1 / v)}× slower" if v < 1 else f"{v:.0f}× faster"


# ---------------------------------------------------------------- privacy blur
def blur_poly(img: np.ndarray, pts, sigma: float = 14, feather: float = 9) -> None:
    """Blur the inside of a polygon (output px) with a soft edge."""
    p = np.asarray(pts, np.float64)
    pad = int(feather * 3 + 2)
    xa, ya = max(0, int(p[:, 0].min()) - pad), max(0, int(p[:, 1].min()) - pad)
    xb, yb = min(img.shape[1], int(p[:, 0].max()) + pad), min(img.shape[0], int(p[:, 1].max()) + pad)
    if xb - xa < 4 or yb - ya < 4:
        return
    roi = img[ya:yb, xa:xb]
    k = max(1, int(sigma // 4))   # blur at reduced size: faster and just as soft
    small = cv2.resize(roi, (max(2, roi.shape[1] // k), max(2, roi.shape[0] // k)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    soft = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_LINEAR)
    m = np.zeros(roi.shape[:2], np.float32)
    cv2.fillPoly(m, [np.round((p - (xa, ya)) * SC).astype(np.int32)], 1.0, cv2.LINE_AA, SH)
    m = cv2.GaussianBlur(m, (0, 0), feather)[..., None]
    roi[:] = (roi * (1 - m) + soft * m + 0.5).astype(np.uint8)


# ---------------------------------------------------------------- encoder
class Encoder:
    def __init__(self, path, crf: int = 18, preset: str = "veryfast", size: tuple[int, int] = (W, H)):
        self.path = str(path)
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
             "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
             "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-colorspace", "bt709", "-color_primaries", "bt709",
             "-color_trc", "bt709", "-movflags", "+faststart", self.path], stdin=subprocess.PIPE)

    def write(self, img: np.ndarray) -> None:
        self.p.stdin.write(np.ascontiguousarray(img).tobytes())

    def close(self) -> None:
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {self.path}")


def duration(path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         check=True, capture_output=True, text=True)
    return float(out.stdout)
