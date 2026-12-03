"""Is the ball's picture round? Width (left and right rims at the widest rows) against height (top rim to the dark
contact line under the ball) for the cue ball and the 1 ball in the ten front-view rest frames."""
import os
import json
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SV = HERE.parent / "sv"
MED = Path(os.environ.get("STROKE_CLIPS", "clips")) / "film-cuts/refit"


def lin(img):
    return (img.astype(np.float32) / 255.0) ** 2.2


def half_mix(v, pos, lo, hi, guess):
    """v: (n,3) linear colours along a ray, pos: coordinate. Inner band lo, outer band hi (index slices). Returns edge coordinate."""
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


def measure(L, cx, cy, r):
    out = {}
    # horizontal rims on rows near the centre
    ws = []
    for dy in range(-10, 11, 2):
        y = cy + dy
        half = np.sqrt(max(r * r - dy * dy, 1.0))
        row = lambda xs: cv2.remap(L, xs.astype(np.float32)[None], np.full((1, len(xs)), y, np.float32), cv2.INTER_CUBIC)[0]
        s = np.arange(half - 20, half + 20.01, 0.25)
        xr = cx + s
        er = half_mix(row(xr), xr, (s >= half - 13) & (s <= half - 6), (s >= half + 6) & (s <= half + 13), cx + half)
        xl = cx - s
        el = half_mix(row(xl), xl, (s >= half - 13) & (s <= half - 6), (s >= half + 6) & (s <= half + 13), cx - half)
        ws.append((dy, el, er))
    ws = np.array(ws)
    g = np.isfinite(ws[:, 1]) & np.isfinite(ws[:, 2])
    # width at the widest row from a circle through each row's chord: a_i = sqrt(half_i^2 + dy^2)
    half_w = (ws[g, 2] - ws[g, 1]) / 2
    a_each = np.sqrt(half_w ** 2 + ws[g, 0] ** 2)
    out["a"] = float(np.median(a_each)); out["a_sd"] = float(a_each.std()); out["xc"] = float(np.median((ws[g, 1] + ws[g, 2]) / 2))
    # top rim: half-mix on columns near the centre where the outside is cloth
    tops, bots = [], []
    for dx in range(-24, 25, 3):
        x = cx + dx
        half = np.sqrt(max(r * r - dx * dx, 1.0))
        col = lambda ys: cv2.remap(L, np.full((1, len(ys)), x, np.float32), ys.astype(np.float32)[None], cv2.INTER_CUBIC)[0]
        s = np.arange(half - 20, half + 20.01, 0.25)
        yt = cy - s
        v = col(yt)
        co = np.median(v[(s >= half + 6) & (s <= half + 13)], axis=0)
        if co[0] > co[2] * 2.5 and co[0] > 0.2:           # outside is blue cloth (B well above R)
            e = half_mix(v, yt, (s >= half - 13) & (s <= half - 6), (s >= half + 6) & (s <= half + 13), cy - half)
            if np.isfinite(e):
                tops.append((dx, e, np.sqrt((cy - e) ** 2 + dx * dx)))
        # bottom: steepest fall of brightness above the dark contact line
        s2 = np.arange(half - 14, half + 16.01, 0.25)
        yb = cy + s2
        lum = col(yb) @ np.array([0.0722, 0.7152, 0.2126], np.float32)
        lum = cv2.GaussianBlur(lum[None], (0, 0), 2.0)[0]          # 0.5 px at quarter-pixel sampling
        kmin = int(np.argmin(lum))
        if 8 < kmin < len(lum) - 4:
            gseg = np.diff(lum[: kmin + 1])
            k = int(np.argmin(gseg))
            # half point between the level 2 px above the steepest fall and the minimum
            top_lv = lum[max(0, k - 12)]
            thr = 0.5 * (top_lv + lum[kmin])
            j = np.flatnonzero((lum[k - 12:kmin] >= thr) & (lum[k - 11:kmin + 1] < thr))
            if j.size:
                jj = k - 12 + j[-1]
                e = yb[jj] + 0.25 * (lum[jj] - thr) / (lum[jj] - lum[jj + 1])
                bots.append((dx, e, np.sqrt((e - cy) ** 2 + dx * dx), yb[kmin]))
    tops, bots = np.array(tops), np.array(bots)
    if len(tops) >= 3 and len(bots) >= 3:
        # vertical semi-axis and centre from a parabola/circle through the top and bottom points at dx near 0:
        # for an ellipse x^2/a^2 + (y-yc)^2/b^2 = 1 the rim at column dx is yc -/+ b*sqrt(1-dx^2/a^2)
        a = out["a"]
        ft = np.sqrt(np.clip(1 - (tops[:, 0] + cx - out["xc"]) ** 2 / a ** 2, 0, 1))
        fb = np.sqrt(np.clip(1 - (bots[:, 0] + cx - out["xc"]) ** 2 / a ** 2, 0, 1))
        A = np.r_[np.c_[np.ones(len(ft)), -ft], np.c_[np.ones(len(fb)), fb]]
        yv = np.r_[tops[:, 1], bots[:, 1]]
        sol, *_ = np.linalg.lstsq(A, yv, rcond=None)
        res = yv - A @ sol
        out.update(yc=float(sol[0]), b=float(sol[1]), v_sd=float(res.std()), n_top=len(tops), n_bot=len(bots),
                   top=float(sol[0] - sol[1]), bottom=float(sol[0] + sol[1]), dark=float(np.median(bots[:, 3] )))
    return out


rows = {}
for n in range(1, 11):
    med = cv2.imread(str(MED / f"med_{n:02d}.png"))
    L = cv2.GaussianBlur(lin(med), (0, 0), 0.7)
    d = np.load(SV / f"out/front/{n}.npz")
    res = {}
    for name, (x, y, r) in (("cb", d["CBR"]), ("ob", d["OBR"])):
        m = measure(L, float(x), float(y), float(r))
        res[name] = m
        if "b" in m:
            print(f"shot {n:2d} {name}: old ({x:.1f},{y:.1f}) r {r:.2f} | width/2 a {m['a']:.2f} (sd {m['a_sd']:.2f}) xc {m['xc']:.2f} | height/2 b {m['b']:.2f} yc {m['yc']:.2f} "
                  f"(top {m['top']-y:+.2f}, bottom {m['bottom']-y:+.2f}, sd {m['v_sd']:.2f}, n {m['n_top']}+{m['n_bot']}) | b/a {m['b']/m['a']:.4f}")
        else:
            print(f"shot {n:2d} {name}: a {m.get('a')} no vertical fit")
    rows[n] = res
json.dump(rows, open(HERE / "ballshape.json", "w"), indent=1)
for name in ("cb", "ob"):
    q = np.array([rows[n][name]["b"] / rows[n][name]["a"] for n in rows if "b" in rows[n][name]])
    print(name, "b/a mean", q.mean().round(4), "sd", q.std().round(4), "n", len(q))
