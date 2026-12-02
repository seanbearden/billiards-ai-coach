"""Check of the iris fit: on the player's left eye the dark pupil shows under the lid. Its centre, found on its own from
the pupil's edge in a registered average of the whole set window, is compared with the centre of the fitted iris circle.
Needs the set-window crops written by eye_windows.py. Writes out/pupil_check.json.
Usage: python pupil_check.py"""
import json

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

import eyes_direct as E

UP, HALF = 4, (24, 22)
ED = {r["n"]: r for r in json.load(open("out/eyes_direct.json"))}


def stack(n, eye):
    """Average of all fitted blocks of one eye, each shifted so its fitted centre sits at the middle, 4x upsampled."""
    z = np.load(E.SP + f"eyewin_{n}.npz")
    A, x0, y0, k0 = z["A"], int(z["x0"]), int(z["y0"]), int(z["k0"])
    e = ED[n]
    C = np.array(e[eye]) - [x0, y0]
    acc = None
    for j, kmid in enumerate(e["frames"]):
        i0 = kmid - k0 - 7
        blk = A[max(0, i0):i0 + 15].astype(np.float32).mean(axis=0)
        M = np.float32([[UP, 0, UP * (HALF[0] - C[j][0])], [0, UP, UP * (HALF[1] - C[j][1])]])
        w = cv2.warpAffine(blk, M, (2 * HALF[0] * UP, 2 * HALF[1] * UP), flags=cv2.INTER_CUBIC)
        acc = w if acc is None else acc + w
    return acc / len(e["frames"])


def ray(G, th, rho):
    return map_coordinates(G, [(HALF[1] + rho * np.sin(th)) * UP, (HALF[0] + rho * np.cos(th)) * UP], order=1)


def pupil(G):
    """Pupil edge along rays through the lower half (half-way between the dark core and the iris level), then a circle."""
    rho = np.arange(1.0, 12.01, 0.25)
    pts = []
    for deg in range(15, 166, 10):
        th = np.radians(deg)
        p = ray(G, th, rho)
        core, iris = p[rho <= 4].min(), np.median(p[(rho >= 8) & (rho <= 11)])
        if iris - core < 6:
            continue
        lvl = (core + iris) / 2
        j = np.where((p[:-1] < lvl) & (p[1:] >= lvl) & (rho[:-1] >= 3))[0]
        if len(j) == 0:
            continue
        j = j[0]
        r_e = rho[j] + (lvl - p[j]) / (p[j + 1] - p[j]) * 0.25
        pts.append((r_e * np.cos(th), r_e * np.sin(th)))
    pts = np.array(pts)
    if len(pts) < 8:
        return None
    A_ = np.c_[2 * pts, np.ones(len(pts))]
    sol = np.linalg.lstsq(A_, (pts ** 2).sum(axis=1), rcond=None)[0]
    c = sol[:2]
    r = float(np.sqrt(sol[2] + c @ c))
    res = np.hypot(*(pts - c).T) - r
    return dict(dx=float(c[0]), dy=float(c[1]), r=r, n=len(pts), rms=float(res.std()))


if __name__ == "__main__":
    out = []
    for n in range(1, 11):
        row = dict(n=n)
        for eye in ("L", "R"):
            im = stack(n, eye)
            G = 0.6 * im[:, :, 2] + 0.3 * im[:, :, 1] + 0.1 * im[:, :, 0]
            row[eye] = pupil(G)
        out.append(row)
        f = lambda m: "pupil not visible" if m is None else f"pupil centre ({m['dx']:+.2f}, {m['dy']:+.2f}) px from the iris centre, radius {m['r']:.1f} px, {m['n']} rays, rms {m['rms']:.2f}"
        print(f"cut {n:2d} | left eye: {f(row['L'])} | right eye: {f(row['R'])}")
    L = np.array([(r["L"]["dx"], r["L"]["dy"]) for r in out if r["L"]])
    print(f"left eye, {len(L)} shots: mean offset ({L[:, 0].mean():+.2f}, {L[:, 1].mean():+.2f}) px, largest {np.hypot(*L.T).max():.2f} px")
    json.dump(out, open("out/pupil_check.json", "w"), indent=1)
