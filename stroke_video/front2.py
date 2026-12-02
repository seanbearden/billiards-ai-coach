"""Front (aiming-line) view, re-measured with edge-based fits. Usage: python front2.py <n>
Writes out/front/{n}.npz and a debug image out/front/{n}_dbg.jpg.

Rest geometry: cue ball and object ball circles from the radial saturation edge on a median image (top sector of the cue
ball left out because the tip is there). Per frame, 8 s before contact to contact: shaft centre line from row-wise edge
pairs between the bridge hand and the cue ball, and the lower end of the ferrule (stroke phase). After contact: cue-ball
left/right edges per frame until the collision, for the travel line.
"""
import sys

import cv2
import numpy as np

n = int(sys.argv[1])
import paths
clip = paths.clip("cut", n)
d0 = np.load(f"out/cut/{n}.npz")
c, coll = int(d0["c"]), int(d0["coll"])
cb0 = d0["rest"][:2]
ob0 = np.nanmedian(d0["OB"][max(0, c - 400):c], axis=0)[:2]
cap = cv2.VideoCapture(clip)
N = int(cap.get(7))


def grab(k):
    cap.set(1, int(k))
    ok, f = cap.read()
    return f if ok else None


def circle_fit(p):
    A = np.c_[2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))]
    for _ in range(4):
        sol = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)[0]
        r = np.sqrt(sol[2] + sol[0] ** 2 + sol[1] ** 2)
        res = np.hypot(p[:, 0] - sol[0], p[:, 1] - sol[1]) - r
        keep = np.abs(res) < max(1.2, 2.5 * res.std())
        if keep.all():
            break
        p, A = p[keep], A[keep]
    return float(sol[0]), float(sol[1]), float(r), float(res.std()), len(p)


def radial_edge(chan, cx, cy, r_guess, angles, thr, rising=True, span=22):
    """Sub-pixel radius where chan crosses thr along each ray (searching outward)."""
    pts = []
    h, w = chan.shape
    rr = np.arange(r_guess - span, r_guess + span, 0.5)
    for a in angles:
        xx, yy = cx + rr * np.cos(a), cy + rr * np.sin(a)
        if xx.min() < 1 or yy.min() < 1 or xx.max() > w - 2 or yy.max() > h - 2:
            continue
        v = cv2.remap(chan, xx.astype(np.float32)[None], yy.astype(np.float32)[None], cv2.INTER_LINEAR)[0].astype(float)
        cr = np.flatnonzero((v[:-1] < thr) & (v[1:] >= thr)) if rising else np.flatnonzero((v[:-1] >= thr) & (v[1:] < thr))
        if cr.size:
            k = cr[0]
            re = rr[k] + 0.5 * (thr - v[k]) / (v[k + 1] - v[k] if v[k + 1] != v[k] else 1e-6)
            pts.append((cx + re * np.cos(a), cy + re * np.sin(a)))
    return np.array(pts)


def radial_mid(chan, cx, cy, r_guess, angles, span=16, lo_max=75, hi_min=125):
    """Sub-pixel radius where chan crosses the midpoint between its inner (ball) and outer (cloth) level on each ray.
    Rays whose inner level is not white (a red spot on the training ball) or whose outer level is not cloth are dropped."""
    pts = []
    h, w = chan.shape
    rr = np.arange(r_guess - span, r_guess + span, 0.5)
    for a in angles:
        xx, yy = cx + rr * np.cos(a), cy + rr * np.sin(a)
        if xx.min() < 1 or yy.min() < 1 or xx.max() > w - 2 or yy.max() > h - 2:
            continue
        v = cv2.remap(chan, xx.astype(np.float32)[None], yy.astype(np.float32)[None], cv2.INTER_LINEAR)[0].astype(float)
        inner, outer = v[: 10].mean(), v[-10:].mean()
        if inner > lo_max or outer < hi_min:
            continue
        thr = 0.5 * (inner + outer)
        cr = np.flatnonzero((v[:-1] < thr) & (v[1:] >= thr))
        if cr.size != 1:
            continue
        k = cr[0]
        re = rr[k] + 0.5 * (thr - v[k]) / (v[k + 1] - v[k])
        pts.append((cx + re * np.cos(a), cy + re * np.sin(a)))
    return np.array(pts)


# ---- rest geometry from a median of frames in the last 1.2 s before the final backswing
ks = [c - 420 + 12 * i for i in range(15)]
stack = np.stack([grab(k) for k in ks])
med = np.median(stack, axis=0).astype(np.uint8)
hsv = cv2.cvtColor(med, cv2.COLOR_BGR2HSV)
S = cv2.GaussianBlur(hsv[:, :, 1], (0, 0), 1.6).astype(np.float32)
# cue ball: white (low S) inside, blue cloth (high S) outside. The underside picks up blue from the cloth, so use the
# steepest rise of saturation along each ray instead of a fixed level; leave out the top sector where the tip is.
ang_cb = np.radians(np.r_[np.arange(-50, 51, 2), np.arange(130, 231, 2)])  # both sides; not the top (tip) or the shaded underside
cx, cy, r = float(cb0[0]), float(cb0[1]), 72.0
for _ in range(5):
    p = radial_mid(S, cx, cy, r, ang_cb)
    cx, cy, r, sd_cb, n_cb = circle_fit(p)
CBR = (cx, cy, r)
# object ball: orange/yellow, cloth blue. Use a "blueness" channel: hue distance from the cloth hue
Hc = hsv[:, :, 0].astype(float)
cloth_h = np.median(Hc[int(ob0[1]) + 140:int(ob0[1]) + 200, int(ob0[0]) - 200:int(ob0[0]) + 200])
blue = (np.abs(Hc - cloth_h) < 12) & (hsv[:, :, 1] > 110)
Bl = cv2.GaussianBlur(blue.astype(np.float32) * 255, (0, 0), 1.2)
ox, oy, orr = float(ob0[0]), float(ob0[1]), 100.0
ang_ob = np.radians(np.r_[np.arange(-170, -10, 3), np.arange(-10, 30, 3), np.arange(150, 190, 3)])  # top and sides, not the shadowed bottom
for _ in range(3):
    p = radial_edge(Bl, ox, oy, orr, ang_ob, 128, rising=True, span=26)
    ox, oy, orr, sd_ob, n_ob = circle_fit(p)
OBR = (ox, oy, orr)
print(f"clip {n}: CB ({cx:.1f},{cy:.1f}) r {r:.2f} sd {sd_cb:.2f} n {n_cb} | OB ({ox:.1f},{oy:.1f}) r {orr:.2f} sd {sd_ob:.2f} n {n_ob} | cloth hue {cloth_h:.0f}")

# ---- per frame: shaft centre line above the cue ball
f0 = max(0, c - 1920)
F = np.arange(f0, c + 1)
LN = np.full((len(F), 5), np.nan)  # p (dx/dy), q (x at y=cy), n rows, rms, ferrule end y
WD = np.full((len(F), 3), np.nan)  # shaft width px, first and last row used (relative to the ball centre)
ytop, ybot = int(cy - r - 330), int(cy - r * 0.55)
x_lo, x_hi = int(cx - 260), int(cx + 260)
cap.set(1, f0)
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
        if yy > cy - r - 3:  # inside the ball image the white ball hides the edge
            break
        m = shaft[y]
        if m.sum() < 8:
            continue
        d = np.diff(np.r_[0, m.astype(np.int8), 0])
        st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        w = en - st
        j = np.argmax(w)
        if not (12 <= w[j] <= 44):
            continue
        a, e = st[j], en[j]
        if a < 3 or e > roi.shape[1] - 3:
            continue
        prof = W[y]
        def cross(i0, i1):
            v0, v1 = prof[i0], prof[i1]
            return i0 + (128 - v0) / (v1 - v0) * (i1 - i0) if v1 != v0 else (i0 + i1) / 2
        xl = cross(a - 1, a)
        xr = cross(e - 1, e)
        rows.append((yy, x_lo + (xl + xr) / 2, xr - xl))
    if len(rows) >= 30:
        R_ = np.array(rows)
        yv, xv, wv = R_[:, 0] - cy, R_[:, 1], R_[:, 2]
        keep = np.abs(wv - np.median(wv)) < 5
        for _ in range(4):
            pp = np.polyfit(yv[keep], xv[keep], 1)
            res = xv - np.polyval(pp, yv)
            keep = (np.abs(res) < max(0.8, 2.5 * res[keep].std())) & (np.abs(wv - np.median(wv)) < 5)
        if keep.sum() >= 25:
            LN[i, :4] = pp[0], pp[1], keep.sum(), res[keep].std()
            WD[i] = np.median(wv[keep]), yv[keep].min(), yv[keep].max()
    # lowest visible point of the shaft above the ball top (the tip itself is hidden behind the ball at address; it shows on backswings)
    if np.isfinite(LN[i, 0]):
        col_y = np.arange(int(cy - r - 160), int(cy - r - 2))
        xs = np.clip(np.round(LN[i, 1] + LN[i, 0] * (col_y - cy)).astype(int) - x_lo, 4, roi.shape[1] - 5)
        ry = col_y - ytop
        on = np.array([shaft[a_, b_ - 3:b_ + 4].mean() > 0.5 for a_, b_ in zip(ry, xs)])
        if on.any():
            LN[i, 4] = col_y[np.flatnonzero(on)[-1]]

# ---- after contact: cue-ball edges until the collision
G = np.arange(c - 6, min(N, coll + 12))
TR = np.full((len(G), 5), np.nan)  # x_left, x_right, y_centroid, width, area
TO = np.full((len(G), 3), np.nan)  # object ball centroid x, y, area
cap.set(1, int(G[0]))
for i, k in enumerate(G):
    ok, fr = cap.read()
    if not ok:
        break
    h2 = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    m = ((h2[:, :, 1] < 95) & (h2[:, :, 2] > 150)).astype(np.uint8)
    m[: int(cy - r - 6)] = 0  # ignore the shaft above the ball's start position
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    nl, lab, st, cen = cv2.connectedComponentsWithStats(m)
    best = None
    for j in range(1, nl):
        if st[j, 4] > 6000 and (best is None or st[j, 4] > st[best, 4]):
            best = j
    if best is not None:
        x, y, w, h, a = st[best]
        blob = lab[y:y + h, x:x + w] == best
        wrow = blob.sum(1)
        # sub-pixel left/right edges over the rows within 80% of the max width, on the saturation profile
        sel = np.flatnonzero(wrow > 0.9 * wrow.max())
        yy0 = y + int(np.median(sel))
        prof = cv2.GaussianBlur(h2[:, :, 1], (0, 0), 1.0)[yy0 - 3:yy0 + 4].mean(0).astype(float)
        xs = np.arange(len(prof))
        cxb = x + w / 2
        try:
            il = int(cxb)
            while il > 2 and prof[il] < 105:
                il -= 1
            xl = il + (105 - prof[il]) / (prof[il + 1] - prof[il])
            ir = int(cxb)
            while ir < len(prof) - 2 and prof[ir] < 105:
                ir += 1
            xr = ir - 1 + (105 - prof[ir - 1]) / (prof[ir] - prof[ir - 1])
            TR[i] = xl, xr, y + (np.arange(h) * wrow).sum() / wrow.sum(), xr - xl, a
        except Exception:
            pass
    mo = ((np.abs(h2[:, :, 0].astype(np.int16) - 21) < 10) & (h2[:, :, 1] > 140) & (h2[:, :, 2] > 110)).astype(np.uint8)
    mo = cv2.morphologyEx(mo, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    nl, lab, st, cen = cv2.connectedComponentsWithStats(mo)
    if nl > 1:
        j = 1 + int(np.argmax(st[1:, 4]))
        if st[j, 4] > 8000:
            TO[i] = cen[j][0], cen[j][1], st[j, 4]
np.savez(f"out/front/{n}.npz", CBR=CBR, OBR=OBR, sd=(sd_cb, sd_ob), F=F, LN=LN, WD=WD, G=G, TR=TR, TO=TO, c=c, coll=coll, cloth_h=cloth_h)
# debug image
dbg = med.copy()
cv2.circle(dbg, (int(round(cx)), int(round(cy))), int(round(r)), (0, 0, 255), 1)
cv2.circle(dbg, (int(round(ox)), int(round(oy))), int(round(orr)), (0, 0, 255), 1)
i = np.flatnonzero(np.isfinite(LN[:, 0]))
if len(i):
    j = i[-200] if len(i) > 200 else i[0]
    pp = LN[j]
    for yy in (cy - r - 280, cy + 40):
        pass
    cv2.line(dbg, (int(pp[1] + pp[0] * (-r - 280)), int(cy - r - 280)), (int(pp[1] + pp[0] * 60), int(cy + 60)), (0, 255, 255), 1)
cv2.imwrite(f"out/front/{n}_dbg.jpg", dbg[int(cy - r - 320):int(oy + orr + 40), int(cx - 300):int(cx + 300)], [cv2.IMWRITE_JPEG_QUALITY, 88])
print("line frames", int(np.isfinite(LN[:, 0]).sum()), "of", len(F), "median rms", np.nanmedian(LN[:, 3]), "post frames", int(np.isfinite(TR[:, 0]).sum()), "ob", int(np.isfinite(TO[:, 0]).sum()))
