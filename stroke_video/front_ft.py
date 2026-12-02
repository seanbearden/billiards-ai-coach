"""Front view: shaft centre line through the follow-through (frames after contact), same row-wise edge method as
front2.py. Writes out/front/ft{n}.npz with F (frame numbers) and LN (p, q, n rows, rms). Usage: python front_ft.py <n>"""
import sys
import cv2, numpy as np

n = int(sys.argv[1])
import paths
clip = paths.clip("cut", n)
d = np.load(f"out/front/{n}.npz")
cx, cy, r = d["CBR"]
c = int(d["c"])
cap = cv2.VideoCapture(clip)
F = np.arange(c - 12, c + 61)
LN = np.full((len(F), 4), np.nan)
ytop, ybot = int(cy - r - 330), int(cy - r * 0.55)
x_lo, x_hi = int(cx - 260), int(cx + 260)
cap.set(1, int(F[0]))
for i, k in enumerate(F):
    ok, fr = cap.read()
    if not ok:
        break
    roi = fr[ytop:ybot, x_lo:x_hi]
    h2 = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    W = cv2.GaussianBlur(h2[:, :, 2].astype(np.float32) - h2[:, :, 1].astype(np.float32), (0, 0), 0.8)
    hh = h2[:, :, 0]
    shaft = (W > 128) & (h2[:, :, 2] > 190) & ((hh < 34) | (h2[:, :, 1] < 40))
    rows = []
    for y in range(0, roi.shape[0], 2):
        yy = ytop + y
        if yy > cy - r - 3:
            break
        m = shaft[y]
        if m.sum() < 8:
            continue
        dd = np.diff(np.r_[0, m.astype(np.int8), 0])
        st, en = np.flatnonzero(dd == 1), np.flatnonzero(dd == -1)
        w = en - st
        j = np.argmax(w)
        if not (12 <= w[j] <= 48):
            continue
        a, e = st[j], en[j]
        if a < 3 or e > roi.shape[1] - 3:
            continue
        prof = W[y]

        def cross(i0, i1):
            v0, v1 = prof[i0], prof[i1]
            return i0 + (128 - v0) / (v1 - v0) * (i1 - i0) if v1 != v0 else (i0 + i1) / 2

        xl, xr = cross(a - 1, a), cross(e - 1, e)
        rows.append((yy, x_lo + (xl + xr) / 2, xr - xl))
    if len(rows) >= 30:
        R_ = np.array(rows)
        yv, xv, wv = R_[:, 0] - cy, R_[:, 1], R_[:, 2]
        keep = np.abs(wv - np.median(wv)) < 6
        for _ in range(4):
            if keep.sum() < 20:
                break
            pp = np.polyfit(yv[keep], xv[keep], 1)
            res = xv - np.polyval(pp, yv)
            keep = (np.abs(res) < max(0.8, 2.5 * res[keep].std())) & (np.abs(wv - np.median(wv)) < 6)
        if keep.sum() >= 25:
            LN[i] = pp[0], pp[1], keep.sum(), res[keep].std()
np.savez(f"out/front/ft{n}.npz", F=F, LN=LN, c=c)
g = np.isfinite(LN[:, 0])
print(n, "frames with a line", int(g.sum()), "of", len(F), "after contact", int(g[F > c].sum()), "q rel", np.round(LN[::8, 1] - np.nanmedian(LN[:10, 1]), 1).tolist())
