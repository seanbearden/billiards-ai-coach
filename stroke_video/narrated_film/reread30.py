"""Tip heights of the 30 November shots read against the ball's measured outline (native crops, hit frame).

For each shot: the outline fitted on the resting ball, its centre and half-height; the published cue line; the height
of the line where it meets the near side of the ball, below the outline's centre, in mm (28.575 mm = the half-height).
The set height keeps the published rise (set minus hit, in px) on the new scale. Writes cache/reread30.json."""
import json
import math

import cv2
import numpy as np

import d30
import outline

BALL_R = 28.575


def circle_fit(x, y):
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    b = x ** 2 + y ** 2
    (a, c, d), *_ = np.linalg.lstsq(A, b, rcond=None)
    return a, c, math.sqrt(d + a * a + c * c)


rows = []
for k in d30.keys("F2") + d30.keys("F4"):
    s = d30.shot(k)
    cap = cv2.VideoCapture(str(s.path("crop30")))
    fr = []
    for f in range(d30.F_HIT - 20, d30.F_HIT + 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        fr.append(im)
    rest = np.median(np.stack(fr[:16]), axis=0).astype(np.uint8)
    bc = s.in_crop(s.ball)
    m = outline.fit(rest, bc[0], bc[1], s.r, skip=(135.0, 235.0))
    e = outline.edges(rest, m["cx"], m["cy"], m["r"], skip=(135.0, 235.0))
    rim = e[e[:, 2] == 0]
    ex, ey = m["cx"] + rim[:, 1] * np.cos(rim[:, 0]), m["cy"] + rim[:, 1] * np.sin(rim[:, 0])
    res = np.abs(rim[:, 1] - outline.radius(m, rim[:, 0]))
    keep = res < 1.0
    ca, cb, cr = circle_fit(ex[keep], ey[keep])
    half = (m["bottom"] - m["top"]) / 2
    mid = (m["bottom"] + m["top"]) / 2
    row = dict(key=k, drill=s.drill, position=s.position, good=s.good, direction=s.direction, mm_pub=s.mm, r_pub=s.r,
               cy_pub=bc[1], cx_pub=bc[0], cx=m["cx"], cy=m["cy"], mid=mid, half=half, r0=m["r"], arc_cy=cb, arc_cx=ca, arc_r=cr,
               n_rim=int(keep.sum()), hit_pub=s.hit_mm, set_pub=s.set_mm)
    if s.line is not None:
        (x0, y0), (x1, y1) = s.line
        cx0, cy0 = s.crop_xy
        a = (y1 - y0) / (x1 - x0)
        b = (y0 - cy0) - a * (x0 - cx0)
        out = {}
        for name, (ccx, ccy, rr) in dict(fit=(m["cx"], m["cy"], half), mid=(m["cx"], mid, half), arc=(ca, cb, cr),
                                         pub=(bc[0], bc[1], s.r)).items():
            y = a * (ccx - rr) + b
            for _ in range(8):
                x = ccx - math.sqrt(max(rr * rr - (y - ccy) ** 2, 0.0))
                y = a * x + b
            out[name] = (y - ccy) * BALL_R / rr
            if name == "fit":
                row.update(hit_x=x, hit_y=y, slope=a)
        row.update(hit_fit=out["fit"], hit_mid=out["mid"], hit_arc=out["arc"], hit_pubgeo=out["pub"])
        if s.set_mm is not None:
            rise_px = (s.set_mm - s.hit_mm) / s.mm
            row["set_fit"] = out["fit"] + rise_px * BALL_R / half
    rows.append(row)
json.dump(rows, open("cache/reread30.json", "w"), indent=1)
R = [r for r in rows if "hit_fit" in r]
def st(v):
    v = np.array(v, float)
    return "mean %+.2f sd %.2f min %+.2f max %+.2f" % (v.mean(), v.std(), v.min(), v.max())
print("n", len(rows), "with line", len(R))
print("centre y: fit - published (px):", st([r["cy"] - r["cy_pub"] for r in rows]))
print("centre y: mid(top,bottom) - fit (px):", st([r["mid"] - r["cy"] for r in rows]))
print("centre y: rim-arc circle - fit (px):", st([r["arc_cy"] - r["cy"] for r in rows]))
print("half-height - published r (px):", st([r["half"] - r["r_pub"] for r in rows]))
print("rim-arc circle r - half-height (px):", st([r["arc_r"] - r["half"] for r in rows]))
print("hit: published-geometry recompute - published (mm):", st([r["hit_pubgeo"] - r["hit_pub"] for r in R]))
print("hit: fit - published (mm):", st([r["hit_fit"] - r["hit_pub"] for r in R]))
print("hit: mid - published (mm):", st([r["hit_mid"] - r["hit_pub"] for r in R]))
print("hit: arc - published (mm):", st([r["hit_arc"] - r["hit_pub"] for r in R]))
print("set: fit - published (mm):", st([r["set_fit"] - r["set_pub"] for r in R if "set_fit" in r]))
