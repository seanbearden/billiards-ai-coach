"""Camera roll of the front (aiming-line) view, from the head cushion's nose line and the two balls.

The cushion nose is a straight horizontal line square to the table's long axis. Its slope in the image is the camera's
roll plus a perspective term set by the camera's yaw against the long axis; the yaw comes from the two balls, which sit
on the long axis (head spot, centre spot). Writes out/front_roll.json.
Usage: python roll_check.py"""
import json

import cv2
import numpy as np
from scipy.optimize import brentq

import front_cal as FC
import paths

CAL = json.load(open("out/front_cal.json"))
F = CAL["F"]
CLIPS = paths.clips("cut")
X0, Y0 = FC.X0, FC.Y0


def mean_frame(path, k0, k1, step=6):
    cap = cv2.VideoCapture(path)
    acc, n = None, 0
    for k in range(k0, k1, step):
        cap.set(1, k)
        ok, fr = cap.read()
        if not ok:
            continue
        acc = fr.astype(np.float32) if acc is None else acc + fr
        n += 1
    return acc / n


def nose_line(img, y0=784, y1=826):
    """Sub-pixel row of the cushion nose (lit top cloth above, shadowed face below) in every 4th column, then a robust
    straight line. Columns where the cue, the bridge hand or the watch covers the cushion are dropped (both sides of the
    step must be cushion blue). Returns row at x = 540, slope (dy/dx), n points, rms px, x range, the points, curvature."""
    im = cv2.GaussianBlur(img, (0, 0), 1.0)
    g = 0.2 * im[:, :, 2] + 0.5 * im[:, :, 1] + 0.3 * im[:, :, 0]
    xs, ys = [], []
    for x in range(8, 1072, 4):
        col = g[y0:y1, x - 2:x + 3].mean(axis=1)
        d = col[2:] - col[:-2]                   # dark below = negative step
        j = int(np.argmin(d))
        if j < 3 or j > len(d) - 4 or d[j] > -12:
            continue
        a, b, c = d[j - 1], d[j], d[j + 1]
        off = 0.5 * (a - c) / (a - 2 * b + c)
        yy = y0 + j + 1
        top = im[yy - 12:yy - 4, x - 2:x + 3].reshape(-1, 3).mean(axis=0)   # b, g, r
        bot = im[yy + 4:yy + 12, x - 2:x + 3].reshape(-1, 3).mean(axis=0)
        blue = lambda v: v[0] > 1.6 * v[2] and v[0] > 1.1 * v[1]
        if not (blue(top) and blue(bot) and top[0] > bot[0] + 25):
            continue
        xs.append(x)
        ys.append(yy + off)
    xs, ys = np.array(xs, float), np.array(ys)
    k = np.ones(len(xs), bool)
    for _ in range(8):
        p = np.polyfit(xs[k], ys[k], 1)
        rs = ys - np.polyval(p, xs)
        sd = 1.4826 * np.median(np.abs(rs[k] - np.median(rs[k]))) + 0.05
        k = np.abs(rs) < 3 * sd
    p2 = np.polyfit(xs[k] - 540, ys[k], 2)
    return float(np.polyval(p, 540)), float(p[0]), int(k.sum()), float(np.std(rs[k])), (float(xs[k].min()), float(xs[k].max())), xs[k], ys[k], float(p2[0])


def level_slope(up, u_long, x, y, yaw_extra=0.0):
    """Image slope (dy/dx, y down) at pixel (x, y) of a horizontal line square to u_long (turned by yaw_extra about up)."""
    c = np.cross(up, u_long)
    c = c / np.linalg.norm(c)
    if yaw_extra:
        f = np.cross(c, up)
        c = c * np.cos(yaw_extra) + f * np.sin(yaw_extra)
    Q = np.array([(x - X0) / F, (y - Y0) / F, 1.0])
    return (c[1] * Q[2] - Q[1] * c[2]) / (c[0] * Q[2] - Q[0] * c[2])


def up_roll(th, rho):
    return np.array([np.cos(th) * np.sin(rho), -np.cos(th) * np.cos(rho), -np.sin(th)])


if __name__ == "__main__":
    out = []
    for n in range(1, 11):
        dbg = {}
        FC.solve(n, F, dbg=dbg)
        ks = dbg["k_start"]
        img = mean_frame(CLIPS[n - 1], ks - 190, ks - 12)
        row, m, npt, rms, xr, xs, ys, curv = nose_line(img)
        cam = dbg["cam"]
        Pc, Po = dbg["Pc"], dbg["Po"]
        u_long = (Po - Pc) / np.linalg.norm(Po - Pc)
        yaw = np.degrees(np.arctan2(u_long[0], -u_long[2]))          # + = the long axis runs to image right as it comes toward the camera

        def f(rho):
            up = up_roll(cam.th, rho)
            ul = u_long - (u_long @ up) * up
            return level_slope(up, ul / np.linalg.norm(ul), 540.0, row) - m
        rho = brentq(f, np.radians(-5), np.radians(5))
        m0 = level_slope(up_roll(cam.th, 0.0), u_long, 540.0, row)
        out.append(dict(n=n, nose_row=row, nose_slope_deg=float(np.degrees(np.arctan(m))), n_pts=npt, rms=rms, x0=xr[0], x1=xr[1],
                        cam_yaw_deg=float(yaw), slope_from_yaw_deg=float(np.degrees(np.arctan(m0))), roll_deg=float(np.degrees(rho)),
                        cb_x=float(dbg["cb"][0]), ob_x=float(dbg["ob"][0]), bow_px=float(curv * 400 ** 2)))
        print(f"cut {n:2d} nose row {row:6.1f} slope {np.degrees(np.arctan(m)):+.3f} deg ({npt} pts, rms {rms:.2f}, x {xr[0]:.0f}-{xr[1]:.0f}, bow {curv * 400 ** 2:+.2f} px at 400) | "
              f"camera yaw vs long axis {yaw:+.2f} -> slope {np.degrees(np.arctan(m0)):+.3f} | roll {np.degrees(rho):+.3f} deg")
    r = np.array([o["roll_deg"] for o in out])
    print(f"roll mean {r.mean():+.3f} sd {r.std(ddof=1):.3f} se {r.std(ddof=1) / np.sqrt(len(r)):.3f}")
    json.dump(dict(roll_deg=float(r.mean()), roll_sd=float(r.std(ddof=1)), shots=out), open("out/front_roll.json", "w"), indent=1)
