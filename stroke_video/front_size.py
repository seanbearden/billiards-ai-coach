"""Front view: ball size against image row, each ball on its own track (cue ball before the collision, object ball after).
For balls on one table, apparent radius is linear in the image row of the centre, r = alpha * (y - y_h), with one horizon
row y_h for every ball and alpha proportional to the ball's real radius. Usage: python front_size.py <n>"""
import sys, json
import cv2, numpy as np

n = int(sys.argv[1])
import paths
clip = paths.clip("cut", n)
d = np.load(f"out/front/{n}.npz")
CBR, OBR, G, TR, TO, c, coll = d["CBR"], d["OBR"], d["G"], d["TR"], d["TO"], int(d["c"]), int(d["coll"])
cloth_h = float(d["cloth_h"])
cap = cv2.VideoCapture(clip)
N = int(cap.get(7))


def circle_fit(p):
    A = np.c_[2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))]
    for _ in range(5):
        sol = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)[0]
        r = np.sqrt(sol[2] + sol[0] ** 2 + sol[1] ** 2)
        res = np.hypot(p[:, 0] - sol[0], p[:, 1] - sol[1]) - r
        keep = np.abs(res) < max(1.5, 2.5 * res.std())
        if keep.all() or keep.sum() < 12:
            break
        p, A = p[keep], A[keep]
    return float(sol[0]), float(sol[1]), float(r), float(res.std()), len(p)


def radial_mid(chan, cx, cy, r_guess, angles, span=18, inner_max=None, outer_min=None, n_in=8, n_out=8):
    """Edge radius on each ray where chan crosses the midpoint of its inner and outer plateau levels."""
    pts = []
    h, w = chan.shape
    rr = np.arange(r_guess - span, r_guess + span, 0.5)
    for a in angles:
        xx, yy = cx + rr * np.cos(a), cy + rr * np.sin(a)
        if xx.min() < 1 or yy.min() < 1 or xx.max() > w - 2 or yy.max() > h - 2:
            continue
        v = cv2.remap(chan, xx.astype(np.float32)[None], yy.astype(np.float32)[None], cv2.INTER_LINEAR)[0].astype(float)
        inner, outer = v[:n_in].mean(), v[-n_out:].mean()
        if inner_max is not None and inner > inner_max:
            continue
        if outer_min is not None and outer < outer_min:
            continue
        if outer - inner < 60:
            continue
        thr = 0.5 * (inner + outer)
        cr = np.flatnonzero((v[:-1] < thr) & (v[1:] >= thr))
        if cr.size != 1:
            continue
        k = cr[0]
        pts.append((cx + (rr[k] + 0.5 * (thr - v[k]) / (v[k + 1] - v[k])) * np.cos(a), cy + (rr[k] + 0.5 * (thr - v[k]) / (v[k + 1] - v[k])) * np.sin(a)))
    return np.array(pts)


ang_cb = np.radians(np.r_[np.arange(-55, 56, 2), np.arange(125, 236, 2)])  # both sides of the cue ball
ang_ob = np.radians(np.r_[np.arange(-170, -10, 3), np.arange(-10, 40, 3), np.arange(140, 190, 3)])  # top and sides of the object ball
rows_cb, rows_ob = [], []
obx, oby, obr = OBR
k0, k1 = c - 6, min(N - 1, coll + 70)
cap.set(1, k0)
cx, cy, r = CBR
ox, oy, orr = OBR
for k in range(k0, k1):
    ok, fr = cap.read()
    if not ok:
        break
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    S = cv2.GaussianBlur(hsv[:, :, 1], (0, 0), 1.2).astype(np.float32)
    if k <= coll + 1:
        i = k - int(G[0])
        if 0 <= i < len(TR) and np.isfinite(TR[i, 0]):
            cx0, w0 = 0.5 * (TR[i, 0] + TR[i, 1]), TR[i, 3]
            # start from the fixed-threshold edges; centre row from the blob is contaminated by the shaft, so iterate the fit
            gx, gy, gr = cx0, cy + (w0 / 2 - r) / 0.047 if k > c else cy, w0 / 2
            good = None
            for _ in range(4):
                p = radial_mid(S, gx, gy, gr, ang_cb, inner_max=95, outer_min=140)
                if len(p) < 30:
                    break
                gx, gy, gr, sd, npt = circle_fit(p)
                good = (k, gx, gy, gr, sd, npt)
            # only frames where the cue ball's image is clear of the object ball
            if good and good[4] < 1.2 and good[2] + good[3] < oby - obr - 4:
                rows_cb.append(good)
    if k >= coll - 20:
        Hc = hsv[:, :, 0].astype(float)
        blue = ((np.abs(Hc - cloth_h) < 12) & (hsv[:, :, 1] > 110)).astype(np.float32) * 255
        Bl = cv2.GaussianBlur(blue, (0, 0), 1.2)
        i = k - int(G[0])
        if 0 <= i < len(TO) and np.isfinite(TO[i, 0]):
            ox, oy = TO[i, 0], TO[i, 1]
        good = None
        for _ in range(4):
            p = radial_mid(Bl, ox, oy, orr, ang_ob, span=24)
            if len(p) < 30:
                break
            ox2, oy2, or2, sd, npt = circle_fit(p)
            if abs(or2 - orr) > 25:
                break
            ox, oy, orr = ox2, oy2, or2
            good = (k, ox, oy, orr, sd, npt)
        if good and good[4] < 1.5 and good[2] + 20 < fr.shape[0]:
            rows_ob.append(good)
A, B = np.array(rows_cb), np.array(rows_ob)
np.savez(f"out/front/size{n}.npz", cb=A, ob=B, c=c, coll=coll)
out = dict(n=n)
if len(A) > 8:
    pa = np.polyfit(A[:, 2], A[:, 3], 1)
    out.update(cb_n=len(A), cb_alpha=float(pa[0]), cb_yh=float(-pa[1] / pa[0]), cb_y=(float(A[0, 2]), float(A[-1, 2])), cb_r=(float(A[0, 3]), float(A[-1, 3])), cb_rms=float(np.std(A[:, 3] - np.polyval(pa, A[:, 2]))))
Bm = B[B[:, 0] > coll + 2] if len(B) else B
Br = B[B[:, 0] < coll - 2] if len(B) else B
if len(Br):
    out.update(ob_rest=(float(np.median(Br[:, 2])), float(np.median(Br[:, 3]))))
if len(Bm) > 8 and np.ptp(Bm[:, 2]) > 40:
    pb = np.polyfit(Bm[:, 2], Bm[:, 3], 1)
    out.update(ob_n=len(Bm), ob_alpha=float(pb[0]), ob_yh=float(-pb[1] / pb[0]), ob_y=(float(Bm[0, 2]), float(Bm[-1, 2])), ob_r=(float(Bm[0, 3]), float(Bm[-1, 3])), ob_rms=float(np.std(Bm[:, 3] - np.polyval(pb, Bm[:, 2]))))
print(json.dumps({k: (round(v, 4) if isinstance(v, float) else ([round(x, 1) for x in v] if isinstance(v, tuple) else v)) for k, v in out.items()}))
