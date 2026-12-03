"""The ball's outline as it appears in the picture, and checks of drawn overlays against the pixels.

A glossy white ball on blue cloth does not show as a clean disc: its flanks and underside mirror the cloth, so the
white part of the picture is narrower than the ball's silhouette, and a circle through the side rims sits too high
and too small. The outline drawn in the film is therefore measured, not assumed:

- upper arc and flanks: where the colour is halfway between the ball just inside and the background just outside
  (in linear light), along rays from the centre;
- underside: the darkest line under the ball (the ball's own shaded rim meets its contact shadow there);
- a smooth closed curve r(theta) (Fourier, order 2) through those points, fitted robustly, so a cue tip or a shadow
  on some rays cannot pull it.

check() repeats the edge search on any frame and returns how far the drawn curve lies from the edges found, so the
build can fail when an overlay is off.
"""

from __future__ import annotations

import cv2
import numpy as np

LUM = np.array([0.0722, 0.7152, 0.2126], np.float32)
ORDER = 2


def lin(img: np.ndarray) -> np.ndarray:
    return (img.astype(np.float32) / 255.0) ** 2.2


def _ray(L: np.ndarray, cx: float, cy: float, th: float, s: np.ndarray) -> np.ndarray:
    xs = (cx + s * np.cos(th)).astype(np.float32)[None]
    ys = (cy + s * np.sin(th)).astype(np.float32)[None]
    return cv2.remap(L, xs, ys, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)[0]


def _half_mix(v: np.ndarray, s: np.ndarray, inner: np.ndarray, outer: np.ndarray, guess: float) -> float:
    ci, co = np.median(v[inner], axis=0), np.median(v[outer], axis=0)
    d = ci - co
    nn = float(d @ d)
    if nn < 0.03 ** 2:
        return np.nan
    f = (v - co) @ d / nn
    idx = np.flatnonzero((f[:-1] >= 0.5) & (f[1:] < 0.5))
    if idx.size == 0:
        return np.nan
    k = idx[np.argmin(np.abs(s[idx] - guess))]
    return float(s[k] + (s[k + 1] - s[k]) * (f[k] - 0.5) / (f[k] - f[k + 1]))


def edges(img: np.ndarray, cx: float, cy: float, r: float, step_deg: float = 5.0,
          skip: tuple[float, float] | None = None) -> np.ndarray:
    """Edge points round the ball as rows (theta, radius, kind): kind 0 = half-mix rim, 1 = dark line underneath.
    theta is measured in image coordinates (0 = right, 90 deg = down). skip = (from, to) degrees left out (cue side)."""
    L = cv2.GaussianBlur(lin(img), (0, 0), 0.6)
    k = max(r / 73.0, 0.3)
    s = np.arange(r - 20 * k, r + 20 * k + 0.01, 0.2)
    inner, outer = (s >= r - 13 * k) & (s <= r - 5 * k), (s >= r + 5 * k) & (s <= r + 13 * k)
    out = []
    for deg in np.arange(0, 360, step_deg):
        if skip is not None and ((deg - skip[0]) % 360) <= ((skip[1] - skip[0]) % 360):
            continue
        th = np.radians(deg)
        down = abs(((deg - 90 + 180) % 360) - 180)          # degrees away from straight down
        if down <= 14:
            s2 = np.arange(r - 9 * k, r + 16 * k + 0.01, 0.2)
            lum = cv2.GaussianBlur((_ray(L, cx, cy, th, s2) @ LUM)[None], (0, 0), 6 * k)[0]
            j = int(np.argmin(lum))
            if 5 < j < len(lum) - 6:
                den = lum[j - 5] - 2 * lum[j] + lum[j + 5]
                off = 0.0 if den <= 0 else 0.5 * (lum[j - 5] - lum[j + 5]) / den
                out.append((th, s2[j] + off * 1.0, 1))
        elif down >= 62:
            e = _half_mix(_ray(L, cx, cy, th, s), s, inner, outer, r)
            if np.isfinite(e):
                out.append((th, e, 0))
    return np.array(out, np.float64).reshape(-1, 3)


def _design(th: np.ndarray) -> np.ndarray:
    cols = [np.ones_like(th)]
    for k in range(1, ORDER + 1):
        cols += [np.cos(k * th), np.sin(k * th)]
    return np.stack(cols, axis=1)


def fit(img: np.ndarray, cx: float, cy: float, r: float, skip: tuple[float, float] | None = None,
        tol: float = 1.2) -> dict:
    """Outline model of the resting ball. Returns centre, Fourier coefficients, and the fit's scatter (px)."""
    for _ in range(2):   # second pass from the first pass's centre
        e = edges(img, cx, cy, r, skip=skip)
        if len(e) < 12:
            raise RuntimeError(f"only {len(e)} edge points")
        A, y = _design(e[:, 0]), e[:, 1]
        keep = np.ones(len(y), bool)
        for _ in range(4):
            coef = np.linalg.lstsq(A[keep], y[keep], rcond=None)[0]
            res = y - A @ coef
            scale = max(tol, 2.5 * 1.4826 * float(np.median(np.abs(res[keep]))))
            keep = np.abs(res) < scale
        # move the centre to the curve's centroid, keep the radius term
        th = np.radians(np.arange(0, 360, 2.0))
        rr = _design(th) @ coef
        px, py = cx + rr * np.cos(th), cy + rr * np.sin(th)
        cx, cy, r = float(px.mean()), float(py.mean()), float(coef[0])
    e = edges(img, cx, cy, r, skip=skip)
    A, y = _design(e[:, 0]), e[:, 1]
    keep = np.ones(len(y), bool)
    for _ in range(4):
        coef = np.linalg.lstsq(A[keep], y[keep], rcond=None)[0]
        res = y - A @ coef
        keep = np.abs(res) < max(tol, 2.5 * 1.4826 * float(np.median(np.abs(res[keep]))))
    return dict(cx=cx, cy=cy, coef=[float(c) for c in coef], n=int(keep.sum()), n_all=int(len(y)),
                rms=float(np.sqrt(np.mean(res[keep] ** 2))), r=float(coef[0]),
                top=float(cy - radius(dict(coef=coef), -np.pi / 2)[0]), bottom=float(cy + radius(dict(coef=coef), np.pi / 2)[0]))


def radius(model: dict, th) -> np.ndarray:
    return _design(np.atleast_1d(np.asarray(th, np.float64))) @ np.asarray(model["coef"])


def points(model: dict, n: int = 180) -> np.ndarray:
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rr = radius(model, th)
    return np.c_[model["cx"] + rr * np.cos(th), model["cy"] + rr * np.sin(th)]


def check(img: np.ndarray, model: dict, skip: tuple[float, float] | None = None) -> dict:
    """How far the outline lies from the edges found in this picture (px of this picture)."""
    e = edges(img, model["cx"], model["cy"], model["r"], skip=skip)
    if len(e) < 8:
        return dict(n=int(len(e)), median=float("nan"), p90=float("nan"))
    res = np.abs(e[:, 1] - radius(model, e[:, 0]))
    return dict(n=int(len(e)), median=float(np.median(res)), p90=float(np.percentile(res, 90)),
                n_rim=int((e[:, 2] == 0).sum()), n_under=int((e[:, 2] == 1).sum()))


def check_line(img: np.ndarray, a: float, b: float, x0: float, x1: float, half: float, n: int = 9) -> dict:
    """Is y = a x + b the middle of the shaft between x0 and x1? The shaft is pale against saturated cloth, shaded or
    not, so the test uses colour saturation: across the shaft at n places, the two crossings halfway between the
    shaft's saturation and the cloth's on either side; their middle is compared with the line (px, + = below)."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 0.8), cv2.COLOR_BGR2HSV)
    S = hsv[..., 1].astype(np.float32)
    nx, ny = -a / np.hypot(a, 1), 1 / np.hypot(a, 1)
    d = np.arange(-2.6 * half, 2.6 * half + 0.01, 0.2)
    core, up, dn = np.abs(d) < 0.4 * half, d < -1.9 * half, d > 1.9 * half
    off = []
    for x in np.linspace(x0, x1, n):
        y = a * x + b
        xs, ys = (x + d * nx).astype(np.float32)[None], (y + d * ny).astype(np.float32)[None]
        v = cv2.remap(S, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
        si, su, sd = np.median(v[core]), np.median(v[up]), np.median(v[dn])
        if su - si < 40 or sd - si < 40:
            continue
        mid = len(d) // 2
        iu = np.flatnonzero((v[:mid][:-1] >= (si + su) / 2) & (v[:mid][1:] < (si + su) / 2))
        idn = np.flatnonzero((v[mid:][:-1] < (si + sd) / 2) & (v[mid:][1:] >= (si + sd) / 2))
        if iu.size and idn.size:
            off.append(0.5 * (d[iu[-1]] + d[mid + idn[0]]))
    if len(off) < 3:
        return dict(n=len(off), median=float("nan"))
    return dict(n=len(off), median=float(np.median(off)), spread=float(np.std(off)))
