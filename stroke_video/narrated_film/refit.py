"""Re-fit of the cue ball's outline in the front view from the rest frames (median of 15 frames, as front2.py builds them).

Edge rule: on each ray from the centre the pixel colour, in linear light, is a mix of the ball's colour just inside the rim
and the cloth's (or the shadow's) colour just outside; the edge is where the mix is half and half. That point does not move
when one side is tinted or shaded, which is what pulled the saturation mid-level inward on the ball's underside."""
from __future__ import annotations
import os

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SV = HERE.parent / "sv"
MED = Path(os.environ.get("STROKE_CLIPS", "clips")) / "film-cuts/refit"


def lin(img: np.ndarray) -> np.ndarray:
    return (img.astype(np.float32) / 255.0) ** 2.2


def circle_fit(p: np.ndarray, w: np.ndarray | None = None):
    keep = np.ones(len(p), bool)
    for _ in range(6):
        q = p[keep]
        A = np.c_[2 * q[:, 0], 2 * q[:, 1], np.ones(len(q))]
        sol = np.linalg.lstsq(A, (q ** 2).sum(1), rcond=None)[0]
        r = np.sqrt(sol[2] + sol[0] ** 2 + sol[1] ** 2)
        res = np.hypot(p[:, 0] - sol[0], p[:, 1] - sol[1]) - r
        sd = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        new = np.abs(res) < max(0.6, 3.0 * sd)
        if (new == keep).all():
            break
        keep = new
    return float(sol[0]), float(sol[1]), float(r), res, keep


def mix_edge(L: np.ndarray, cx: float, cy: float, r0: float, angles: np.ndarray, span: float = 20.0, step: float = 0.25,
             band: tuple[float, float] = (6.0, 13.0), min_contrast: float = 0.02):
    """Half-mix radius on each ray. Returns (angle, radius, contrast) rows."""
    rr = np.arange(r0 - span, r0 + span + step, step)
    out = []
    for a in angles:
        xx, yy = (cx + rr * np.cos(a)).astype(np.float32), (cy + rr * np.sin(a)).astype(np.float32)
        v = cv2.remap(L, xx[None], yy[None], cv2.INTER_CUBIC)[0]
        ci = np.median(v[(rr >= r0 - band[1]) & (rr <= r0 - band[0])], axis=0)
        co = np.median(v[(rr >= r0 + band[0]) & (rr <= r0 + band[1])], axis=0)
        d = ci - co
        nn = float(d @ d)
        if nn < min_contrast ** 2:
            continue
        f = (v - co) @ d / nn
        idx = np.flatnonzero((f[:-1] >= 0.5) & (f[1:] < 0.5))
        if idx.size == 0:
            continue
        k = idx[np.argmin(np.abs(rr[idx] - r0))]
        out.append((a, rr[k] + step * (f[k] - 0.5) / (f[k] - f[k + 1]), np.sqrt(nn)))
    return np.array(out)


def fit_ball(med: np.ndarray, cx: float, cy: float, r: float, angles_deg: np.ndarray):
    L = cv2.GaussianBlur(lin(med), (0, 0), 0.8)
    ang = np.radians(angles_deg)
    for _ in range(6):
        e = mix_edge(L, cx, cy, r, ang)
        p = np.c_[cx + e[:, 1] * np.cos(e[:, 0]), cy + e[:, 1] * np.sin(e[:, 0])]
        cx, cy, r, res, keep = circle_fit(p)
    return cx, cy, r, e, res, keep


if __name__ == "__main__":
    cal = {s["n"]: s for s in json.loads((SV / "out/front_cal.json").read_text())["shots"]}
    rows = {}
    for n in range(1, 11):
        med = cv2.imread(str(MED / f"med_{n:02d}.png"))
        d = np.load(SV / f"out/front/{n}.npz")
        ox, oy, orr = d["CBR"]
        # every direction except the sector where the shaft sits behind the top of the ball
        ang = np.r_[np.arange(-62, 242, 2)]
        cx, cy, r, e, res, keep = fit_ball(med, ox, oy, orr + 2, ang)
        deg = np.degrees(e[:, 0])
        rows[n] = dict(old=[float(ox), float(oy), float(orr)], new=[cx, cy, r], sd=float(res[keep].std()), n=int(keep.sum()),
                       n_all=len(keep), r_std=cal[n]["cb_r_std"])
        seg = lambda a, b: float(np.mean(res[(deg >= a) & (deg < b) & keep])) if ((deg >= a) & (deg < b) & keep).any() else np.nan
        print(f"shot {n:2d}  old ({ox:7.2f},{oy:8.2f}) r {orr:5.2f} | new ({cx:7.2f},{cy:8.2f}) r {r:5.2f}  d=({cx-ox:+.2f},{cy-oy:+.2f},{r-orr:+.2f})"
              f"  sd {res[keep].std():.2f} n {keep.sum()}/{len(keep)}  model r {cal[n]['cb_r_std']:.2f} | resid R {seg(-50,50):+.2f} bottom {seg(50,130):+.2f} L {seg(130,242):+.2f}")
        np.save(HERE / f"chk/edge_{n}.npy", np.c_[e, res, keep])
    json.dump(rows, open(HERE / "refit_cb.json", "w"), indent=1)
