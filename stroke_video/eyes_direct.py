"""Front view: iris centres measured from the pixels (no face model).

For every cut shot the frames of the set window (0.79 to 0.05 s before the final backswing starts) are averaged in
short blocks to beat the noise. In each block the lower limbus of each eye (the edge between the dark iris and the white
of the eye) is found on rays from a rough centre, and a circle of fixed radius is fitted to those edge points. The upper
part of the iris is under the lid in this view, so only the lower arc is used.

Needs the set-window crops out/tmp/eyewin_<n>.npz and out/tmp/eyeinfo.json (eye_windows.py).

Usage: python eyes_direct.py            -> out/eyes_direct.json and check images in out/eyes/
"""
import json

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

import paths

CLIPS = paths.clips("cut")
PRE0, PRE1 = 190, 12          # set window, frames before the start of the final backswing (same window as front_cal.py)
BLOCK = 15                    # frames per averaged block (62 ms)
R_RANGE = np.arange(10.0, 15.01, 0.5)
ARC = np.radians(np.arange(8, 173, 4.0))          # lower arc; image y points down, so 0..180 deg is below the centre


def gray(img):
    """Red-weighted grey: a blue-grey iris is darkest in red, the white of the eye and the skin are bright."""
    b, g, r = img[..., 0].astype(np.float32), img[..., 1].astype(np.float32), img[..., 2].astype(np.float32)
    return 0.6 * r + 0.3 * g + 0.1 * b


def sample(G, x, y):
    return map_coordinates(G, [np.asarray(y), np.asarray(x)], order=1, mode="nearest")


def coarse(G, cx, cy, half=(30, 24), step=0.5, trim=0.3):
    """Daugman-style search: the centre and radius whose lower arc has the largest mean dark-to-bright step outward."""
    xs = np.arange(cx - half[0], cx + half[0] + 1e-6, step)
    ys = np.arange(cy - half[1], cy + half[1] + 1e-6, step)
    X, Y = np.meshgrid(xs, ys)
    best = (-1e9, None)
    ca, sa = np.cos(ARC), np.sin(ARC)
    keep = int(round(len(ARC) * (1 - trim)))
    S = np.zeros((len(R_RANGE),) + X.shape, np.float32)
    for i, r in enumerate(R_RANGE):
        out_ = sample(G, X[..., None] + (r + 1.5) * ca, Y[..., None] + (r + 1.5) * sa)
        in_ = sample(G, X[..., None] + (r - 1.5) * ca, Y[..., None] + (r - 1.5) * sa)
        d = np.sort(out_ - in_, axis=-1)[..., -keep:]            # drop the weakest angles (lid over the limbus)
        inner = sample(G, X[..., None] + 0.5 * r * ca, Y[..., None] + 0.5 * r * sa).mean(axis=-1)
        S[i] = d.mean(axis=-1) - 0.15 * (inner - G.mean())        # and prefer a dark inside
    i, j, k = np.unravel_index(np.argmax(S), S.shape)
    return float(X[j, k]), float(Y[j, k]), float(R_RANGE[i]), float(S[i, j, k])


def edge_points(G, cx, cy, r0, lo=0.55, hi=1.5):
    """Limbus points on rays through the lower half: the steepest dark-to-bright step along each ray."""
    th = np.radians(np.arange(-6, 187, 3.0))
    rho = np.arange(lo * r0, hi * r0, 0.25)
    P = sample(G, cx + rho[None, :] * np.cos(th)[:, None], cy + rho[None, :] * np.sin(th)[:, None])
    dP = np.gradient(gaussian_filter(P, (0, 3.0)), axis=1) / 0.25
    k = np.argmax(dP, axis=1)
    amp = dP[np.arange(len(th)), k]
    ok = (k > 2) & (k < len(rho) - 3)
    # parabolic refinement of the peak
    kk = np.clip(k, 1, len(rho) - 2)
    a, b, c = dP[np.arange(len(th)), kk - 1], dP[np.arange(len(th)), kk], dP[np.arange(len(th)), kk + 1]
    off = np.where(np.abs(a - 2 * b + c) > 1e-9, 0.5 * (a - c) / (a - 2 * b + c), 0.0)
    rr = rho[kk] + np.clip(off, -1, 1) * 0.25
    pts = np.c_[cx + rr * np.cos(th), cy + rr * np.sin(th)]
    return pts, amp, ok, th


def fit_circle(pts, w, r=None, iters=12):
    """Robust circle through the points. Fixed radius if r is given (two unknowns), else three unknowns."""
    c = pts.mean(axis=0) - np.array([0, (r or 12.0) * 0.6])
    rad = r or 12.0
    wt = w.copy()
    for _ in range(iters):
        d = pts - c
        dist = np.hypot(d[:, 0], d[:, 1])
        res = dist - rad
        J = -d / dist[:, None]
        if r is None:
            J = np.c_[J, -np.ones(len(pts))]
        A = J * wt[:, None]
        step, *_ = np.linalg.lstsq(A, -res * wt, rcond=None)
        c = c + step[:2]
        if r is None:
            rad = rad + step[2]
        s = 1.4826 * np.median(np.abs(res - np.median(res))) + 0.15
        wt = w / (1 + (res / (2.0 * s)) ** 2)                      # Cauchy weights
    d = pts - c
    res = np.hypot(d[:, 0], d[:, 1]) - rad
    return c, rad, res, wt


def measure(G, guess, r_fix=None):
    """One eye in one averaged image. Returns centre, radius, rms of the inlier residuals, number of inlier rays."""
    cx, cy, r0, sc = coarse(G, *guess)
    c, rad = np.array([cx, cy]), r0
    for _ in range(3):
        pts, amp, ok, th = edge_points(G, c[0], c[1], rad if r_fix is None else r_fix)
        thr = 0.35 * np.percentile(amp[ok], 80) if ok.any() else 0
        use = ok & (amp > thr)
        if use.sum() < 8:
            return None
        c, rad, res, wt = fit_circle(pts[use], amp[use] / amp[use].max(), r=r_fix)
    inl = np.abs(res) < 1.0
    return dict(c=c, r=float(rad), rms=float(np.sqrt(np.mean(res[inl] ** 2))) if inl.any() else np.nan, n=int(inl.sum()), pts=pts[use], inl=inl, score=sc,
                arc=(float(np.degrees(th[use][inl].min())) if inl.any() else np.nan, float(np.degrees(th[use][inl].max())) if inl.any() else np.nan))


def blocks(n, info):
    """Averaged grey blocks of the set window, with their mid frame numbers, and the colour average of each block."""
    z = np.load(SP + f"eyewin_{n}.npz")
    A, x0, y0, k0 = z["A"], int(z["x0"]), int(z["y0"]), int(z["k0"])
    out = []
    for s in range(0, len(A) - BLOCK + 1, BLOCK):
        col = A[s:s + BLOCK].astype(np.float32).mean(axis=0)
        out.append((k0 + s + BLOCK // 2, gaussian_filter(gray(col), 0.8), col.astype(np.uint8)))
    return out, x0, y0


SP = paths.SCRATCH          # eyewin_<n>.npz and eyeinfo.json, written by eye_windows.py

if __name__ == "__main__":
    info = {int(k): v for k, v in json.load(open(SP + "eyeinfo.json")).items()}
    out, tiles = [], []
    Z = 6
    for n in range(1, 11):
        B, x0, y0 = blocks(n, info)
        I = info[n]
        # first guess: the face model's irises where it found a face (it sits low, so start above it), else the usual place
        g0 = [(I["ir"][0] - x0, I["ir"][1] - y0 - 8), (I["il"][0] - x0, I["il"][1] - y0 - 4)] if I["ir"] is not None else [(131, 160), (269, 158)]
        # pass 1, free radius: the better exposed eye (the player's left, image right) sets the radius for both
        g, rl = list(g0), []
        for kmid, G, col in B:
            m = [measure(G, gg) for gg in g]
            g = [tuple(mm["c"]) if mm is not None else gg for mm, gg in zip(m, g)]
            if m[1] is not None:
                rl.append(m[1]["r"])
        r_fix = float(np.median(rl))
        # pass 2, both eyes with that radius
        g, rows = list(g0), []
        for kmid, G, col in B:
            m = [measure(G, gg, r_fix) for gg in g]
            g = [tuple(mm["c"]) if mm is not None else gg for mm, gg in zip(m, g)]
            rows.append((kmid, m, col))
        ok = [(k, m) for k, m, _ in rows if m[0] is not None and m[1] is not None]
        R = np.array([[m[0]["c"][0] + x0, m[0]["c"][1] + y0] for _, m in ok])
        L = np.array([[m[1]["c"][0] + x0, m[1]["c"][1] + y0] for _, m in ok])
        tilt = np.degrees(np.arctan2(L[:, 1] - R[:, 1], L[:, 0] - R[:, 0]))
        rec = dict(n=n, r=r_fix, frames=[int(k) for k, _ in ok], R=R.round(2).tolist(), L=L.round(2).tolist(), ir=np.median(R, axis=0).round(2).tolist(), il=np.median(L, axis=0).round(2).tolist(),
                   tilt=float(np.median(tilt)), tilt_sd=float(np.std(tilt)), rms=[float(np.median([m[0]["rms"] for _, m in ok])), float(np.median([m[1]["rms"] for _, m in ok]))],
                   n_pts=[int(np.median([m[0]["n"] for _, m in ok])), int(np.median([m[1]["n"] for _, m in ok]))],
                   arc=[[float(np.median([m[e]["arc"][0] for _, m in ok])), float(np.median([m[e]["arc"][1] for _, m in ok]))] for e in (0, 1)],
                   sd=[np.std(R, axis=0).round(2).tolist(), np.std(L, axis=0).round(2).tolist()], k_start=I["k_start"], mesh_ir=I["ir"], mesh_il=I["il"])
        out.append(rec)
        dm = "" if I["ir"] is None else f" | face model off by R ({I['ir'][0] - rec['ir'][0]:+.1f}, {I['ir'][1] - rec['ir'][1]:+.1f}) L ({I['il'][0] - rec['il'][0]:+.1f}, {I['il'][1] - rec['il'][1]:+.1f}) px"
        print(f"cut {n:2d} r {r_fix:4.1f} blocks {len(ok)} | R ({rec['ir'][0]:6.1f}, {rec['ir'][1]:6.1f}) sd {rec['sd'][0]} rms {rec['rms'][0]:.2f} n {rec['n_pts'][0]} arc {rec['arc'][0][0]:.0f}..{rec['arc'][0][1]:.0f}"
              f" | L ({rec['il'][0]:6.1f}, {rec['il'][1]:6.1f}) sd {rec['sd'][1]} rms {rec['rms'][1]:.2f} n {rec['n_pts'][1]} | ipd {np.hypot(*(np.array(rec['il']) - rec['ir'])):.1f} px tilt {rec['tilt']:+.2f} (sd {rec['tilt_sd']:.2f}) deg{dm}")
        # check tile: the block nearest the frame the report figure shows (60 frames before the backswing starts)
        j = int(np.argmin([abs(k - (I["k_start"] - 60)) for k, _, _ in rows]))
        kmid, m, col = rows[j]
        cs = [mm["c"] for mm in m if mm is not None]
        cxm, cym = np.mean(cs, axis=0)
        bx0, by0 = int(cxm - 110), int(cym - 34)
        crop = cv2.resize(col[by0:by0 + 64, bx0:bx0 + 220], None, fx=Z, fy=Z, interpolation=cv2.INTER_CUBIC)
        both = np.vstack([crop.copy(), crop])
        for mm in m:
            if mm is None:
                continue
            P = lambda p: (int(round((p[0] - bx0) * Z)), int(round((p[1] - by0) * Z)) + crop.shape[0])
            for p, ii in zip(mm["pts"], mm["inl"]):
                cv2.circle(both, P(p), 2, (0, 255, 0) if ii else (0, 0, 255), -1)
            cv2.circle(both, P(mm["c"]), int(round(mm["r"] * Z)), (0, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(both, P(mm["c"]), 4, (0, 255, 255), -1, cv2.LINE_AA)
        if I["ir"] is not None:
            for e in (I["ir"], I["il"]):
                q = (int(round((e[0] - x0 - bx0) * Z)), int(round((e[1] - y0 - by0) * Z)) + crop.shape[0])
                cv2.drawMarker(both, q, (255, 0, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
        cv2.putText(both, f"cut {n}  frame {kmid}  yellow: iris fit   magenta x: face model", (8, 22), 0, 0.6, (0, 255, 255), 2)
        tiles.append(both)
    json.dump(out, open("out/eyes_direct.json", "w"))
    for i in range(0, len(tiles), 2):
        cv2.imwrite(f"out/eyes/check_{i // 2}.png", np.vstack(tiles[i:i + 2]))
    print("wrote out/eyes_direct.json and", (len(tiles) + 1) // 2, "check images")
