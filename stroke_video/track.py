"""Side-view stroke tracker: cue ball, shaft line/tip, rear tape band.

Usage: python track.py <clip.mov> <out.npz>
Per frame it stores ball centre/radius, shaft line (slope, intercept), tip x, and
rear-band centroid. Analysis happens in analyze.py.

Settings come from environment variables, so one script serves every side-view camera position:

  RSCALE     picture scale relative to camera position A, where the ball's radius is about 30 px (default 1)
  CLOTH=1    accept a shaft column only where open cloth shows just above it, and fit the line from the stretch
             nearest the ball outwards (for a view where the hand and bridge overlap the shaft)
  BANDSPAN   if set, the rear tape band must lie within this many px left of the search limit

Three rules were changed while the clips of 2026-11-28 were first being tracked. The defaults are the final rules. The
earlier ones can be switched back on, and settings.py does so for the clips that were tracked under them, so that those
tracks come out again exactly as they were:

  BAND_DARK  number of sides of the rear band on which the dark wrap must show: 1 (default), 2 in the first rule
  LOCK_XMIN  the resting ball is locked onto only right of this picture column: 1400 (default), 0 in the first rule
  RELOCK     1 (default): after 30 frames without a ball look over the whole right half again, and lock again when the
             ball rests more than 3 px from where it was locked (a re-spotted ball, a zoom change); 0: lock once
"""
from __future__ import annotations

import sys

import os

import cv2
import numpy as np

BANDSPAN = float(os.environ.get('BANDSPAN', '0'))  # if set, the rear band must lie within this many px left of x_max
BAND_DARK = int(os.environ.get('BAND_DARK', '1'))  # sides of the rear band on which the dark wrap must show
LOCK_XMIN = float(os.environ.get('LOCK_XMIN', '1400'))  # the resting ball is locked onto only right of this column
RELOCK = os.environ.get('RELOCK', '1') == '1'  # look again after a lost ball, lock again on a ball resting elsewhere
CLOTH_CHECK = os.environ.get('CLOTH', '0') == '1'
K = float(os.environ.get('RSCALE', '1'))  # framing scale relative to the first side view (ball radius ~30 px)


def find_ball(hsv: np.ndarray, roi: tuple[int, int, int, int] | None = None):
    """Return (cx, cy, r) of the cue ball: a white, round blob on the cloth."""
    h, w = hsv.shape[:2]
    x0, y0, x1, y1 = roi if roi else (w // 2, h // 3, w, h)
    sub = hsv[y0:y1, x0:x1]
    mask = ((sub[..., 1] < 95) & (sub[..., 2] > 100)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5) if K > 0.8 else (3, 3), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
    best = None
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if not (900 * K * K < a < 6000 * K * K):
            continue
        if not (0.75 < bw / bh < 1.4):
            continue
        fill = a / (np.pi * (bw / 2) * (bh / 2))
        if fill < 0.8:
            continue
        # width is the reliable diameter (the underside is in shadow); centre y = top + r
        r = bw / 2
        cx = cent[i][0]
        cy = stats[i, cv2.CC_STAT_TOP] + r - y0 * 0
        cy = cy  # top is in ROI coordinates; shifted below
        score = fill
        if best is None or score > best[0]:
            best = (score, cx + x0, cy + y0, r)
    return None if best is None else best[1:]


def shaft_line(hsv: np.ndarray, bx: float, by: float, r: float, bgr: np.ndarray | None = None):
    """Fit the shaft centreline over the cloth behind the ball.

    Returns (slope, intercept, tip_x) or None. Shaft = bright, low-saturation run
    6..22 px tall in a column, near the ball's height.
    """
    xs, ys = [], []
    x_hi = int(bx - r - 2)
    x_lo = max(0, x_hi - 420)
    y0, y1 = int(by - 90), int(by + 60)
    sub = hsv[y0:y1, x_lo:x_hi]
    sat = sub[..., 1].astype(np.float32)
    thr = 100.0
    m = (sat < thr) & (sub[..., 2] > 110)
    cloth = (sub[..., 0] > 88) & (sub[..., 0] < 112) & (sub[..., 1] > 120)
    for j in range(m.shape[1]):
        col = np.flatnonzero(m[:, j])
        if col.size < max(3, int(5 * K)):
            continue
        splits = np.split(col, np.flatnonzero(np.diff(col) > 1) + 1)
        lo_n, hi_n = max(3, int(5 * K)), max(10, int(24 * K))
        if CLOTH_CHECK:
            cands = [q for q in splits if lo_n <= q.size <= hi_n and q[0] >= 4 and q[-1] <= m.shape[0] - 5 and cloth[q[0] - 3, j]]
            if not cands:
                continue
            run = max(cands, key=len)
        else:
            run = max(splits, key=len)
        if not (lo_n <= run.size <= hi_n):
            continue
        t0, t1 = run[0], run[-1]
        if t0 < 1 or t1 > m.shape[0] - 2:
            continue
        # sub-pixel crossings of the saturation threshold at the upper and lower edge
        su, sl_ = sat[t0 - 1, j], sat[t0, j]
        top = (t0 - 1) + (su - thr) / max(su - sl_, 1e-3) if su > thr else t0 - 0.5
        sd, sl2 = sat[t1 + 1, j], sat[t1, j]
        bot = (t1 + 1) - (sd - thr) / max(sd - sl2, 1e-3) if sd > thr else t1 + 0.5
        xs.append(j + x_lo)
        ys.append((top + bot) / 2 + y0)
    if len(xs) < 25:
        return None
    xs, ys = np.array(xs, float), np.array(ys, float)
    # robust line fit (two passes)
    if CLOTH_CHECK:
        # seed on the clean stretch nearest the ball (shaft over open cloth), then grow along it
        seed = xs > xs.max() - 110
        if seed.sum() < 15:
            return None
        a, b = np.polyfit(xs[seed], ys[seed], 1)
        r0 = ys[seed] - (a * xs[seed] + b)
        if (np.abs(r0) < 1.5).sum() >= 15:
            a, b = np.polyfit(xs[seed][np.abs(r0) < 1.5], ys[seed][np.abs(r0) < 1.5], 1)
        for tol in (3.0, 2.0):
            keep = np.abs(ys - (a * xs + b)) < tol
            if keep.sum() >= 25:
                a, b = np.polyfit(xs[keep], ys[keep], 1)
        res = ys - (a * xs + b)
        keep = np.abs(res) < 2
    else:
        a, b = np.polyfit(xs, ys, 1)
        res = ys - (a * xs + b)
        keep = np.abs(res) < 3
    if keep.sum() < 25:
        return None
    a, b = np.polyfit(xs[keep], ys[keep], 1)
    xk = np.sort(xs[keep])
    # tip = right end of the contiguous shaft run nearest the ball
    gaps = np.flatnonzero(np.diff(xk) > 6)
    tip_x = xk[-1]
    # require the last segment to be long enough; otherwise fall back a segment
    seg_start = xk[gaps[-1] + 1] if gaps.size else xk[0]
    if tip_x - seg_start < 12 and gaps.size:
        tip_x = xk[gaps[-1]]
    return a, b, tip_x


def find_band(hsv: np.ndarray, a: float, b: float, x_max: float, prev=None):
    """Rear tape band: blue blob on the cue line, left of x_max, flanked by dark wrap."""
    h, w = hsv.shape[:2]
    if prev is not None:
        px, py = prev
        x0, x1 = int(max(0, px - 90)), int(min(w, px + 90))
        y0, y1 = int(max(0, py - 40)), int(min(h, py + 40))
    else:
        x0, x1, y0, y1 = 0, int(x_max), 0, h
    sub = hsv[y0:y1, x0:x1]
    m = ((sub[..., 0] > 96) & (sub[..., 0] < 118) & (sub[..., 1] > 90) & (sub[..., 2] > 80)).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    best = None
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if not (120 * K * K < area < 2500 * K * K):
            continue
        cx, cy = cent[i][0] + x0, cent[i][1] + y0
        d = abs(cy - (a * cx + b)) / np.hypot(a, 1)
        if d > 14:
            continue
        if BANDSPAN and not (x_max - BANDSPAN < cx < x_max):
            continue
        # dark wrap on both sides along the cue
        bw = stats[i, cv2.CC_STAT_WIDTH]
        ok = 0
        for sgn in (-1, 1):
            xx = int(cx + sgn * (bw / 2 + 14 * K))
            yy = int(cy + a * sgn * (bw / 2 + 14 * K))
            if 0 <= xx < w and 0 <= yy < h and hsv[yy, xx, 2] < 90:
                ok += 1
        if ok < BAND_DARK:
            continue
        if best is None or area > best[0]:
            best = (area, cx, cy, bw)
    return None if best is None else best[1:]


def main(path: str, out: str) -> None:
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    ball = np.full((n, 3), np.nan)
    line = np.full((n, 3), np.nan)
    band = np.full((n, 3), np.nan)
    lead = np.full(n, np.nan)
    acc = None
    nacc = 0
    ball0 = None
    prev_band = None
    miss = 0
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok or i >= n:
            break
        hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
        if ball0 is None:
            bl = find_ball(hsv)
        else:
            bx, by, r = ball0
            roi = (int(bx - 80), int(by - 60), min(fr.shape[1], int(bx + 400)), int(by + 60))
            bl = find_ball(hsv, roi)
        if RELOCK:
            if bl is None and ball0 is not None:
                miss += 1
                if miss > 30:  # lost (zoom change or re-spot): look over the whole right half again
                    bl = find_ball(hsv)
            if bl is not None:
                miss = 0
                ball[i] = bl
                still = i > 5 and bl[0] > LOCK_XMIN and np.all(np.abs(ball[i - 5 : i, 0] - bl[0]) < 1.0) and np.all(np.abs(ball[i - 5 : i, 1] - bl[1]) < 1.0)
                if still and (ball0 is None or np.hypot(bl[0] - ball0[0], bl[1] - ball0[1]) > 3):
                    ball0 = bl  # (re-)lock on the resting ball; restart the mean image used for the circle fit
                    acc, nacc = None, 0
        elif bl is not None:  # the rule before the re-lock: lock once, on the first ball that has stood still for 5 frames
            ball[i] = bl
            if ball0 is None and bl[0] > LOCK_XMIN and i > 5 and np.all(np.abs(ball[i - 5 : i, 0] - bl[0]) < 1.0):
                ball0 = bl
        if ball0 is not None:
            bx, by, r = ball0
            ya, yb = int(by - 0.6 * r), int(by + 0.5 * r)
            xa = int(bx - r - 4)
            strip = hsv[ya:yb, xa:]
            wm = (strip[..., 1] < 95) & (strip[..., 2] > 100)
            cols = np.flatnonzero(wm.mean(0) > 0.6)
            if cols.size:
                lead[i] = cols.max() + xa
            if bl is not None and abs(bl[0] - bx) < 1.0:
                roi_s = hsv[int(by) - 50 : int(by) + 50, int(bx) - 50 : int(bx) + 50, 1].astype(np.float64)
                acc = roi_s if acc is None else acc + roi_s
                nacc += 1
            sl = shaft_line(hsv, *ball0, bgr=fr)
            if sl is not None:
                line[i] = sl
                bd = find_band(hsv, sl[0], sl[1], ball0[0] - 900, prev_band)
                if bd is None and prev_band is not None:
                    bd = find_band(hsv, sl[0], sl[1], ball0[0] - 900, None)
                if bd is not None:
                    band[i] = bd
                    prev_band = bd[:2]
                else:
                    prev_band = None
        i += 1
    np.savez(out, ball=ball[:i], line=line[:i], band=band[:i], lead=lead[:i], ball_s=(acc / max(nacc, 1)) if acc is not None else np.zeros((1, 1)), ball0=np.array(ball0 if ball0 is not None else [np.nan] * 3), fps=fps)
    print(path, "frames", i, "ball frames", int(np.isfinite(ball[:i, 0]).sum()),
          "line", int(np.isfinite(line[:i, 0]).sum()), "band", int(np.isfinite(band[:i, 0]).sum()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
