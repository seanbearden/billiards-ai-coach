"""Rear view, first pass (position B, 10 fast follows): per-shot summary of the forearm's tilt and the grip hand's
sideways path, from the skin-outline track of rear.py. Reads out/rear/<n>.npy and the shot log; writes out/rear.json.

Scale: the forearm outline from its top to the bottom of the hand is taken as 360 mm. Times run from 1.5 s before the
tip click (frame 0) to 0.25 s after it (frame 420); the tip click is frame 360.

  tilt_addr, tilt_c       forearm's tilt from vertical at the set position (first 80 frames) and at contact, degrees
  hand_back, hand_c       the hand's sideways position at its furthest back and at contact, mm from the set position
  hand_v                  its sideways speed at contact, m/s
  elbow_dx_c, elbow_drop_c, elbow_drop_40    the elbow point's sideways shift and drop at contact and 40 ms after, mm

Usage: python rear_sum.py
"""
import csv
import json

import numpy as np

import paths

K = ["tilt", "ex", "ey", "topy", "wx", "wy", "hx", "hy", "ww", "fw", "bot"]      # columns of out/rear/<n>.npy (rear.KEYS)
calls = [r for r in csv.DictReader(open(paths.SHOT_LOG)) if r["block"] == "fast_follow"]
kk = np.arange(348, 360)


def clean(y, w=7):
    """Drop points more than 6 from a running median, then a 5-point median."""
    y = y.copy()
    m = np.array([np.nanmedian(y[max(0, j - w):j + w + 1]) for j in range(len(y))])
    y[np.abs(y - m) > 6] = np.nan
    return np.array([np.nanmedian(y[max(0, j - 2):j + 3]) if np.isfinite(y[max(0, j - 2):j + 3]).any() else np.nan for j in range(len(y))])


def atc(y):
    """Value at the contact frame from a line through the 12 frames before it."""
    m = np.isfinite(y[kk])
    return float(np.polyval(np.polyfit(kk[m], y[kk][m], 1), 360)) if m.sum() >= 5 else np.nan


def slope(y):
    m = np.isfinite(y[kk])
    return float(np.polyfit(kk[m], y[kk][m], 1)[0]) if m.sum() >= 5 else np.nan


out = []
for i in range(1, 11):
    R = np.load(f"out/rear/{i}.npy")
    g = lambda k: R[:, K.index(k)].copy()
    Lpx = np.nanmedian((g("bot") - g("topy"))[0:80])
    mm = 360.0 / Lpx
    hx, tilt, top, ex, hy = clean(g("hx")), clean(g("tilt"), 7), clean(g("topy")), clean(g("ex")), clean(g("hy"))
    a = lambda y: np.nanmedian(y[0:80])
    hxm = (hx - a(hx)) * mm
    r = dict(n=i, hit=calls[i - 1]["hit_on_2"], call=calls[i - 1]["cue_ball"], mm=mm, tilt_addr=float(a(tilt)), tilt_min=float(np.nanmin(tilt[150:356])), tilt_c=atc(tilt),
             hand_back=float(np.nanmin(hxm[150:356])), hand_c=atc(hxm), hand_v=slope(hxm) * 240 / 1000, elbow_dx_c=atc((ex - a(ex)) * mm), elbow_drop_c=atc((top - a(top)) * mm),
             elbow_drop_40=float(np.nanmedian((top - a(top))[368:372]) * mm),
             t=[round((j - 360) / 240 * 1000, 1) for j in range(0, 372, 3)], hx=[None if not np.isfinite(hxm[j]) else round(float(hxm[j]), 1) for j in range(0, 372, 3)],
             tilt=[None if not np.isfinite(tilt[j]) else round(float(tilt[j]), 2) for j in range(0, 372, 3)],
             hy=[None if not np.isfinite(hy[j]) else round(float((hy[j] - a(hy)) * mm), 1) for j in range(0, 372, 3)])
    out.append(r)
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k not in ("t", "hx", "tilt", "hy")})
json.dump(out, open("out/rear.json", "w"))
for k in ("tilt_addr", "tilt_min", "tilt_c", "hand_back", "hand_c", "hand_v", "elbow_dx_c", "elbow_drop_c", "elbow_drop_40"):
    v = np.array([r[k] for r in out])
    print(k, "mean", round(float(np.nanmean(v)), 2), "sd", round(float(np.nanstd(v, ddof=1)), 2))
