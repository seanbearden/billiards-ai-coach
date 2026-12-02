"""Front view: track the 1 ball after the collision with per-frame circle fits (colour-mix edge rule, linear light).
Rewrites the 'ob' rows of out/front/size{n}.npz. Usage: python front_ob.py <n>"""
import sys
import cv2, numpy as np

n = int(sys.argv[1])
import paths
clip = paths.clip("cut", n)
d = np.load(f"out/front/{n}.npz")
z = np.load(f"out/front/size{n}.npz")
OBR, c, coll = d["OBR"], int(d["c"]), int(d["coll"])
cap = cv2.VideoCapture(clip)
N = int(cap.get(7))


def circle_fit(p):
    A = np.c_[2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))]
    for _ in range(6):
        sol = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)[0]
        r = np.sqrt(sol[2] + sol[0] ** 2 + sol[1] ** 2)
        res = np.hypot(p[:, 0] - sol[0], p[:, 1] - sol[1]) - r
        keep = np.abs(res) < max(1.0, 2.5 * res.std())
        if keep.all() or keep.sum() < 14:
            break
        p, A = p[keep], A[keep]
    return float(sol[0]), float(sol[1]), float(r), float(res.std()), len(p)


def mix_edge(img, cx, cy, rg, angles, span=16, plat=4):
    pts = []
    h, w = img.shape[:2]
    rr = np.arange(rg - span, rg + span + 1e-6, 0.5)
    npl = int(plat / 0.5)
    for a in angles:
        xx, yy = cx + rr * np.cos(a), cy + rr * np.sin(a)
        if xx.min() < 1 or yy.min() < 1 or xx.max() > w - 2 or yy.max() > h - 2:
            continue
        v = cv2.remap(img, xx.astype(np.float32)[None], yy.astype(np.float32)[None], cv2.INTER_LINEAR)[0].astype(float)
        cin, cout = v[:npl].mean(0), v[-npl:].mean(0)
        # inside must look like the 1 ball (yellow-orange: red well above blue), outside like cloth (blue above red)
        if not (cin[2] > cin[0] * 1.6 and cout[0] > cout[2] * 1.6):
            continue
        dv = cin - cout
        nrm = (dv ** 2).sum()
        t = ((v - cout) @ dv) / nrm
        if t[:npl].std() > 0.12 or t[-npl:].std() > 0.12:
            continue
        cr = np.flatnonzero((t[:-1] >= 0.5) & (t[1:] < 0.5))
        if cr.size != 1:
            continue
        k = cr[0]
        re = rr[k] + 0.5 * (t[k] - 0.5) / (t[k] - t[k + 1])
        pts.append((cx + re * np.cos(a), cy + re * np.sin(a)))
    return np.array(pts)


ang = np.radians(np.r_[np.arange(-240, 61, 3)])   # everything except the shadowed bottom sector
rows = []
ox, oy, orr = OBR
vel = np.zeros(2)
cap.set(1, coll - 24)
for k in range(coll - 24, min(N - 1, coll + 80)):
    ok, fr = cap.read()
    if not ok:
        break
    lin = (fr.astype(np.float32) / 255.0) ** 2.2
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    gx, gy = ox + vel[0], oy + vel[1]
    if k > coll:
        mo = ((np.abs(hsv[:, :, 0].astype(np.int16) - 21) < 10) & (hsv[:, :, 1] > 140) & (hsv[:, :, 2] > 110)).astype(np.uint8)
        mo = cv2.morphologyEx(mo, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        nl, lab, st, cen = cv2.connectedComponentsWithStats(mo)
        if nl > 1:
            j = 1 + int(np.argmax(st[1:, 4]))
            if st[j, 4] > 8000:
                gx, gy = cen[j]
    good = None
    fx, fy, frr = gx, gy, orr
    for it in range(5):
        p = mix_edge(lin, fx, fy, frr, ang, span=18 if it == 0 else 12)
        if len(p) < 28:
            break
        fx2, fy2, fr2, sd, npt = circle_fit(p)
        if abs(fr2 - orr) > 20:
            break
        fx, fy, frr = fx2, fy2, fr2
        good = (k, fx, fy, frr, sd, npt)
    if good and good[4] < 1.6:
        if rows and rows[-1][0] == k - 1:
            vel = np.array([good[1] - rows[-1][1], good[2] - rows[-1][2]])
        rows.append(good)
        ox, oy, orr = good[1], good[2], good[3]
    else:
        ox, oy = gx, gy
    if oy - 30 > fr.shape[0] or ox < -60 or ox > fr.shape[1] + 60:
        break
B = np.array(rows)
np.savez(f"out/front/size{n}.npz", cb=z["cb"], ob=B, c=c, coll=coll)
post = B[B[:, 0] > coll + 1]
print(n, "ob frames", len(B), "after collision", len(post), "last k-coll", int(B[-1, 0] - coll) if len(B) else None, "sd med", round(float(np.median(B[:, 4])), 2),
      "x", np.round(post[::6, 1]).astype(int).tolist(), "y", np.round(post[::6, 2]).astype(int).tolist(), "r", np.round(post[::6, 3], 1).tolist())
