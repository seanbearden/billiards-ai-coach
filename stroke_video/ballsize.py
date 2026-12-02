"""Front view: sizes of every ball in the frame with ONE edge rule (half-way point of the colour mix between the ball's
rim colour and the background colour, in linear light), to compare the cue ball with the 1 ball and with the balls on
the two tables behind. Usage: python ballsize.py <n> [debug]"""
import sys, json
import cv2, numpy as np

n = int(sys.argv[1])
import paths
clip = paths.clip("cut", n)
d = np.load(f"out/front/{n}.npz")
c = int(d["c"])
cap = cv2.VideoCapture(clip)
fr = []
for k in range(c - 420, c - 240, 6):
    cap.set(1, k)
    ok, f = cap.read()
    fr.append(f)
med = np.median(np.stack(fr), 0).astype(np.float32)
lin = (med / 255.0) ** 2.2  # approximate linear light


def circle_fit(p):
    A = np.c_[2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))]
    for _ in range(6):
        sol = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)[0]
        r = np.sqrt(sol[2] + sol[0] ** 2 + sol[1] ** 2)
        res = np.hypot(p[:, 0] - sol[0], p[:, 1] - sol[1]) - r
        keep = np.abs(res) < max(0.6, 2.5 * res.std())
        if keep.all() or keep.sum() < 10:
            break
        p, A = p[keep], A[keep]
    return float(sol[0]), float(sol[1]), float(r), float(res.std()), len(p)


def mix_edge(img, cx, cy, rg, angles, span, plat):
    pts = []
    h, w = img.shape[:2]
    rr = np.arange(rg - span, rg + span + 1e-6, 0.25)
    npl = int(plat / 0.25)
    for a in angles:
        xx, yy = cx + rr * np.cos(a), cy + rr * np.sin(a)
        if xx.min() < 1 or yy.min() < 1 or xx.max() > w - 2 or yy.max() > h - 2:
            continue
        v = cv2.remap(img, xx.astype(np.float32)[None], yy.astype(np.float32)[None], cv2.INTER_LINEAR)[0].astype(float)
        cin, cout = v[:npl].mean(0), v[-npl:].mean(0)
        dv = cin - cout
        nrm = (dv ** 2).sum()
        if nrm < 0.004:
            continue
        # plateau quality: both ends flat in the projected coordinate
        t = ((v - cout) @ dv) / nrm
        if t[:npl].std() > 0.08 or t[-npl:].std() > 0.08:
            continue
        cr = np.flatnonzero((t[:-1] >= 0.5) & (t[1:] < 0.5))
        if cr.size != 1:
            continue
        k = cr[0]
        re = rr[k] + 0.25 * (t[k] - 0.5) / (t[k] - t[k + 1])
        pts.append((cx + re * np.cos(a), cy + re * np.sin(a)))
    return np.array(pts)


def fit(name, cx, cy, rg, angles, span, plat, iters=5):
    sd = npt = None
    for _ in range(iters):
        p = mix_edge(lin, cx, cy, rg, angles, span, plat)
        if len(p) < 12:
            return None
        cx, cy, rg, sd, npt = circle_fit(p)
    return dict(name=name, x=cx, y=cy, r=rg, sd=sd, n=npt)


CB, OB = d["CBR"], d["OBR"]
deg = np.radians
res = []
res.append(fit("cue ball", CB[0], CB[1], CB[2], deg(np.r_[np.arange(-50, 51, 2), np.arange(130, 231, 2)]), 14, 4))
res.append(fit("1 ball", OB[0], OB[1], OB[2], deg(np.r_[np.arange(-170, -9, 2), np.arange(-10, 31, 2), np.arange(150, 191, 2)]), 14, 4))
side = deg(np.r_[np.arange(-60, 31, 4), np.arange(150, 241, 4)])
top = deg(np.arange(-170, -9, 4))
allr = deg(np.arange(-200, 21, 4))
far = [("t2 orange", 217, 168, 23.5), ("t2 stripe", 152, 180, 23.3), ("t3 red", 194, 47, 18), ("t3 green", 232, 37, 16), ("t3 orange", 43, 45, 17)]
for name, x, y, r in far:
    res.append(fit(name, x, y, r, allr, 8, 2.5))
res = [r for r in res if r]
for r in res:
    print(f"{r['name']:10s} x {r['x']:7.1f} y {r['y']:7.1f} r {r['r']:6.2f} sd {r['sd']:.2f} n {r['n']}")
json.dump(res, open(f"out/front/ballsize{n}.json", "w"))
if len(sys.argv) > 2:
    dbg = med.astype(np.uint8).copy()
    for r in res:
        cv2.circle(dbg, (int(round(r["x"])), int(round(r["y"]))), int(round(r["r"])), (0, 0, 255), 1)
    cv2.imwrite(f"out/diag/ballsize{n}_far.jpg", cv2.resize(dbg[0:260, 0:330], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(f"out/diag/ballsize{n}_near.jpg", dbg[1000:1780, 330:700], [cv2.IMWRITE_JPEG_QUALITY, 88])
