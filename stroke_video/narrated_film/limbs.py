"""Limbs of a resting ball in a front-view rest frame: top rim (half-mix against the cloth above), bottom (the darkest
line under the ball: the ball's own underside and the cloth just in front of the contact point are both darkest at the
rim), and the left/right rims of the white part. Returns the centre and radius of the ball's silhouette."""
from __future__ import annotations

import cv2
import numpy as np


def lin(img: np.ndarray) -> np.ndarray:
    return (img.astype(np.float32) / 255.0) ** 2.2


def _half_mix(v, pos, lo, hi, guess):
    ci, co = np.median(v[lo], axis=0), np.median(v[hi], axis=0)
    d = ci - co
    nn = float(d @ d)
    if nn < 0.02 ** 2:
        return np.nan
    f = (v - co) @ d / nn
    idx = np.flatnonzero((f[:-1] >= 0.5) & (f[1:] < 0.5))
    if idx.size == 0:
        return np.nan
    k = idx[np.argmin(np.abs(pos[idx] - guess))]
    return pos[k] + (pos[k + 1] - pos[k]) * (f[k] - 0.5) / (f[k] - f[k + 1])


def limbs(med: np.ndarray, cx: float, cy: float, r: float, cols: int = 9, need_cloth_above: bool = True) -> dict:
    L = cv2.GaussianBlur(lin(med), (0, 0), 0.7)
    lumw = np.array([0.0722, 0.7152, 0.2126], np.float32)
    k = r / 73.0                                   # band widths scale with the ball
    s = np.arange(r - 20 * k, r + 20 * k + 0.01, 0.25)
    inner, outer = (s >= r - 13 * k) & (s <= r - 6 * k), (s >= r + 6 * k) & (s <= r + 13 * k)
    # left/right rims of the white part on rows near the centre -> centre column
    mids, halves = [], []
    for dy in range(-10, 11, 2):
        half = np.sqrt(r * r - dy * dy)
        ss = s - r + half
        row = lambda xs: cv2.remap(L, xs.astype(np.float32)[None], np.full((1, len(xs)), cy + dy, np.float32), cv2.INTER_CUBIC)[0]
        er = _half_mix(row(cx + ss), cx + ss, inner, outer, cx + half)
        el = _half_mix(row(cx - ss), cx - ss, inner, outer, cx - half)
        if np.isfinite(er) and np.isfinite(el):
            mids.append((el + er) / 2)
            halves.append(np.hypot((er - el) / 2, dy))
    xc, a = float(np.median(mids)), float(np.median(halves))
    tops, bots = [], []
    for dx in range(-cols, cols + 1, 3):
        x = xc + dx
        col = lambda ys: cv2.remap(L, np.full((1, len(ys)), x, np.float32), ys.astype(np.float32)[None], cv2.INTER_CUBIC)[0]
        v = col(cy - s)
        co = np.median(v[outer], axis=0)
        if (co[0] > co[2] * 2.5 and co[0] > 0.2) or not need_cloth_above:
            e = _half_mix(v, cy - s, inner, outer, cy - r)
            if np.isfinite(e):
                tops.append((dx, e))
        s2 = np.arange(r - 10 * k, r + 18 * k + 0.01, 0.25)
        lum = cv2.GaussianBlur((col(cy + s2) @ lumw)[None], (0, 0), 2.0)[0]
        j = int(np.argmin(lum))
        if 4 < j < len(lum) - 5:
            den = lum[j - 4] - 2 * lum[j] + lum[j + 4]
            off = 0.0 if den <= 0 else 0.5 * (lum[j - 4] - lum[j + 4]) / den   # parabola through 3 points 1 px apart
            bots.append((dx, cy + s2[j] + off))
    tops, bots = np.array(tops), np.array(bots)
    out = dict(xc=xc, a=a, n_top=len(tops), n_bot=len(bots))
    if len(tops) >= 2 and len(bots) >= 2:
        rr = r
        for _ in range(3):                         # rim rows at column dx lie rr - sqrt(rr^2 - dx^2) inside the extreme
            t = np.median(tops[:, 1] - (rr - np.sqrt(rr * rr - tops[:, 0] ** 2)))
            b = np.median(bots[:, 1] + (rr - np.sqrt(rr * rr - bots[:, 0] ** 2)))
            rr = (b - t) / 2
        out.update(top=float(t), bottom=float(b), yc=float((t + b) / 2), r=float(rr),
                   top_sd=float(np.std(tops[:, 1] - (rr - np.sqrt(rr * rr - tops[:, 0] ** 2)))),
                   bot_sd=float(np.std(bots[:, 1] + (rr - np.sqrt(rr * rr - bots[:, 0] ** 2)))))
    return out
