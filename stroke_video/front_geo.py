"""3D geometry of the front (aiming-line) view. Writes out/front_geo.json.

Camera: pinhole, principal point at the image centre, focal length F px, no roll. Both balls have known radius, so their
image radii give their distances; equal heights give the camera pitch. The cue's image line and the camera centre span a
plane; cutting it with the known cue height and elevation gives the cue axis in 3D, hence the cue's vertical plane.
Everything lateral (tip offset from the ball centre, eye positions, cut thickness) is measured from that plane or in the
table plane, so where the camera stood does not leak into the numbers.
"""
import json
import sys

import numpy as np

import paths  # noqa: F401  (importing it moves the working directory to this folder, where out/ is)

R = 28.575
X0, Y0 = 540.0, 960.0
ELEV = np.radians(4.5)      # cue elevation from the side views
EYE_H = 104.0               # eye height above the cue axis from the side views (mm)
CALLS = json.load(open("out/cut.json"))


def unit(v):
    return v / np.linalg.norm(v)


def ray(x, y, F):
    return unit(np.array([x - X0, y - Y0, F]))


def robust_line(LN, sel):
    """Median cue line over the selected frames, dropping frames that disagree with the bulk."""
    p, q = LN[sel, 0], LN[sel, 1]
    g = np.isfinite(p) & np.isfinite(q)
    p, q = p[g], q[g]
    if len(p) < 5:
        return np.nan, np.nan, 0
    for _ in range(3):
        mp, mq = np.median(p), np.median(q)
        sp, sq = 1.4826 * np.median(np.abs(p - mp)) + 1e-4, 1.4826 * np.median(np.abs(q - mq)) + 0.05
        k = (np.abs(p - mp) < 3 * sp) & (np.abs(q - mq) < 3 * sq)
        if k.all():
            break
        p, q = p[k], q[k]
    return float(np.median(p)), float(np.median(q)), len(p)


def solve(n, F=5350.0, eye_h=EYE_H, elev=ELEV, verbose=False):
    d = np.load(f"out/front/{n}.npz")
    cx, cy, r = d["CBR"]
    ox, oy, orr = d["OBR"]
    c, coll = int(d["c"]), int(d["coll"])
    Fr, LN, G, TR, TO = d["F"], d["LN"], d["G"], d["TR"], d["TO"]
    t = (Fr - c) / 240.0
    # balls in camera coordinates (x right, y down, z forward)
    Pc = ray(cx, cy, F) * (F * R / r) / ray(cx, cy, F)[2]
    Po = ray(ox, oy, F) * (F * R / orr) / ray(ox, oy, F)[2]
    dv = Po - Pc
    # world up with no camera roll: up = (0, -cos tau, -sin tau), perpendicular to the line between the ball centres
    tau = np.arctan2(dv[1], -dv[2])  # dv.y * (-cos) + dv.z * (-sin) = 0
    up = np.array([0.0, -np.cos(tau), -np.sin(tau)])
    if abs(up @ dv) > 1e-6:
        tau = np.arctan2(-dv[1], dv[2])
        up = np.array([0.0, -np.cos(tau), -np.sin(tau)])
    cam_h = -(Pc @ up)  # camera height above the ball centres
    # horizontal unit vector from the cue ball toward the camera, and the player's right (camera's left)
    to_cam = -Pc - (-Pc @ up) * up
    dhat = unit(to_cam)
    right = unit(np.cross(up, dhat))   # player's right when facing the camera
    if right[0] > 0:
        right = -right
    out = dict(n=n, call=CALLS[n - 1]["call"], side=CALLS[n - 1]["side"], F=F, pitch=float(np.degrees(tau)), cam_h=float(cam_h),
               cb_dist=float(np.linalg.norm(Pc)), cb_ob=float(np.linalg.norm(dv)), mm_cb=float(R / r))
    # table-plane coordinates: origin at the cue ball centre, u1 = toward the object ball, u2 = player's right
    u1 = unit(dv - (dv @ up) * up)
    u2 = unit(np.cross(u1, up))
    if u2 @ right < 0:
        u2 = -u2

    def cue_plane(p, q):
        A = np.array([q + p * (-200.0) - X0, cy - 200.0 - Y0, F])
        B = np.array([q + p * (0.0) - X0, cy - Y0, F])
        nrm = unit(np.cross(A, B))
        # sigma: plane of constant cue height profile through the ball centre: spanned by `right` and v (away from camera, rising)
        v = -dhat * np.cos(elev) + up * np.sin(elev)
        ns = unit(np.cross(right, v))
        u = unit(np.cross(nrm, ns))
        if u @ dhat > 0:
            u = -u  # points from the tip toward the butt (away from the camera)
        # point on the cue line in the vertical plane through the ball centre perpendicular to dhat
        M3 = np.array([nrm, ns, dhat])
        P = np.linalg.solve(M3, np.array([0.0, ns @ Pc, dhat @ Pc]))
        uh = unit(u - (u @ up) * up)
        m = unit(np.cross(up, uh))       # horizontal normal of the cue's vertical plane
        if m @ right < 0:
            m = -m                       # positive toward the player's right
        return P, u, m

    def lateral(Pt, P, m):
        return float((Pt - P) @ m)

    # address: last quiet window before the final backswing. The tip shows above the ball only on backswings (LN[:,4] < ball top)
    end = LN[:, 4] - (cy - r)
    back = np.isfinite(end) & (end < -9)
    k_final = len(Fr) - 1
    j = len(Fr) - 2
    while j > 0 and not back[j]:
        j -= 1          # last frame of the final backswing with the tip showing
    while j > 0 and (back[j] or back[max(0, j - 12):j].any()):
        j -= 1          # start of the final backswing
    k_start = j
    addr = np.zeros(len(Fr), bool)
    addr[max(0, k_start - 190):max(1, k_start - 12)] = True
    p_a, q_a, n_a = robust_line(LN, addr)
    last = np.zeros(len(Fr), bool)
    last[-7:-1] = True
    p_c, q_c, n_c = robust_line(LN, last)
    out.update(t_backswing=float(t[k_start]), n_addr=n_a, slope_addr=p_a, slope_con=p_c)
    if n_a >= 5:
        P, u, m = cue_plane(p_a, q_a)
        out["tip_right_addr"] = -lateral(Pc, P, m)   # + = cue axis passes to the player's right of the ball centre (right english)
        # cue direction in the table plane relative to the line of centres (deg, + = aimed to the player's right of the object ball)
        aim = -(u - (u @ up) * up)
        out["aim_deg_addr"] = float(np.degrees(np.arctan2(aim @ u2, aim @ u1)))
        Pa, ua, ma = P, u, m
    if n_c >= 3:
        P, u, m = cue_plane(p_c, q_c)
        out["tip_right_con"] = -lateral(Pc, P, m)
        aim = -(u - (u @ up) * up)
        out["aim_deg_con"] = float(np.degrees(np.arctan2(aim @ u2, aim @ u1)))
    # time series of the tip offset through the last 2 s (per frame, same construction)
    ts_t, ts_b = [], []
    for i in range(max(0, len(Fr) - 480), len(Fr)):
        if np.isfinite(LN[i, 0]) and LN[i, 3] < 2.5:
            P, u, m = cue_plane(LN[i, 0], LN[i, 1])
            ts_t.append(round(float(t[i]), 4))
            ts_b.append(round(-lateral(Pc, P, m), 2))
    out.update(ts_t=ts_t, ts_b=ts_b)
    # cue-ball travel after contact. Depth from the apparent width (it grows as the ball comes toward the camera), sideways
    # position from the mid-point of the left and right edges; the height is fixed by the table plane. Frames where the
    # follow-through hides an edge show up as width outliers and are dropped.
    tt = (G - c) / 240.0
    w = TR[:, 3]
    xm = (TR[:, 0] + TR[:, 1]) / 2
    use = np.isfinite(w) & (G > c + 1) & (G < coll - 1) & (w > 0.9 * 2 * r) & (w < 1.5 * 2 * r)
    pts = np.empty((0, 3))
    if use.sum() >= 8:
        iw = 1.0 / w
        keep = use.copy()
        for _ in range(4):
            pf = np.polyfit(tt[keep], iw[keep], 1)
            res = iw - np.polyval(pf, tt)
            sd = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep]))) + 1e-7
            keep = use & (np.abs(res) < 3.5 * sd)
        rows = []
        for i in np.flatnonzero(keep):
            Z = F * 2 * R / w[i]
            X = (xm[i] - X0) * Z / F
            Y = ((Pc @ up) - X * up[0] - Z * up[2]) / up[1]
            Pw = np.array([X, Y, Z]) - Pc
            rows.append((tt[i], Pw @ u1, Pw @ u2))
        pts = np.array(rows)
        # robust straight line in the table plane
        k2 = np.ones(len(pts), bool)
        for _ in range(4):
            a, b = np.polyfit(pts[k2, 1], pts[k2, 2], 1)
            rs = pts[:, 2] - (a * pts[:, 1] + b)
            sd = 1.4826 * np.median(np.abs(rs[k2])) + 0.05
            k2 = np.abs(rs) < 3.5 * sd
        pts = pts[k2]
    out["n_travel"] = len(pts)
    if len(pts) >= 6:
        a, b = np.polyfit(pts[:, 1], pts[:, 2], 1)       # lateral = a * along + b
        L = np.linalg.norm(dv - (dv @ up) * up)
        d_perp = (a * L + b) / np.sqrt(1 + a * a)         # cue-ball path's lateral position where it passes the object ball
        out.update(travel_deg=float(np.degrees(np.arctan(a))), d_cut=float(d_perp), lam=float(d_perp / (2 * R)), start_lat=float(b),
                   travel_rms=float(np.std(pts[:, 2] - (a * pts[:, 1] + b))), v_cb=float(np.polyfit(pts[:, 0], pts[:, 1], 1)[0] / 1000 * np.sqrt(1 + a * a)),
                   path_along=[round(float(v), 1) for v in pts[:, 1]], path_lat=[round(float(v), 2) for v in pts[:, 2]])
        if "aim_deg_con" in out:
            out["squirt_deg"] = out["travel_deg"] - out["aim_deg_con"]
        if "aim_deg_addr" in out:
            out["path_minus_addr_deg"] = out["travel_deg"] - out["aim_deg_addr"]
    # eyes
    try:
        fz = np.load(f"out/face/{n}.npz")
    except FileNotFoundError:
        return out
    ft = (fz["idx"] - c) / 240.0
    Lm = fz["L"]
    t0, t1 = t[max(0, k_start - 190)], t[max(1, k_start - 12)]
    sel = (ft >= t0) & (ft <= t1) & np.isfinite(Lm[:, 0, 0])
    out["n_face_addr"] = int(sel.sum())
    if sel.sum() >= 5 and n_a >= 5:
        ir, il = np.nanmedian(Lm[sel, 468, :2], axis=0), np.nanmedian(Lm[sel, 473, :2], axis=0)   # player's right eye, left eye
        k = unit(np.cross(ma, ua))
        if k @ up < 0:
            k = -k
        def at_height(xy, hgt):
            rr = ray(xy[0], xy[1], F)
            s = (hgt + Pa @ k) / (rr @ k)
            return rr * s
        Er, El = at_height(ir, eye_h), at_height(il, eye_h)
        Mid = (Er + El) / 2
        out.update(eye_r=lateral(Er, Pa, ma), eye_l=lateral(El, Pa, ma), eye_mid=lateral(Mid, Pa, ma), ipd_mm=float(np.linalg.norm(Er - El)),
                   ipd_px=float(np.linalg.norm(ir - il)), eye_tilt=float(np.degrees(np.arctan2(il[1] - ir[1], il[0] - ir[0]))),
                   eye_dist=float(np.linalg.norm(Mid)), eye_behind_cb=float((Mid - Pc) @ (-dhat)))
        # the same, with the eye depth set by an assumed 63 mm between the pupils instead of the eye height
        zi = F * 63.0 / np.linalg.norm(ir - il)
        Er2, El2 = ray(ir[0], ir[1], F) * zi / ray(ir[0], ir[1], F)[2], ray(il[0], il[1], F) * zi / ray(il[0], il[1], F)[2]
        out.update(eye_mid_ipd=lateral((Er2 + El2) / 2, Pa, ma), eye_h_ipd=float(((Er2 + El2) / 2 - Pa) @ k))
        # head rotation from the face transform (camera frame): yaw about the vertical, relative to straight at the camera
        T = fz["T"][sel]
        Tm = np.nanmedian(T, axis=0)
        fwd = Tm[:3, 2]
        out["head_yaw"] = float(np.degrees(np.arctan2(fwd[0], fwd[2])))
        out["head_pitch"] = float(np.degrees(np.arctan2(-fwd[1], fwd[2])))
        # head movement: nose tip landmark, address to contact and after (mm at the eye distance)
        sc = np.linalg.norm(Mid) / F
        nose = Lm[:, 1, :2]
        na = np.nanmedian(nose[sel], axis=0)
        def at(tq, w=0.03):
            g = (np.abs(ft - tq) <= w) & np.isfinite(nose[:, 0])
            return np.nanmedian(nose[g], axis=0) if g.any() else np.array([np.nan, np.nan])
        for nm, tq in (("con", -0.01), ("p25", 0.25), ("p50", 0.5), ("p100", 1.0), ("p200", 2.0)):
            q = at(tq)
            out[f"nose_dx_{nm}"] = float((q[0] - na[0]) * sc)
            out[f"nose_dy_{nm}"] = float(-(q[1] - na[1]) * sc)
        g = (ft > t0) & (ft < 0) & np.isfinite(nose[:, 0])
        out["nose_sd_x"] = float(np.nanstd(nose[g, 0]) * sc)
        out["nose_sd_y"] = float(np.nanstd(nose[g, 1]) * sc)
    return out


if __name__ == "__main__":
    F = float(sys.argv[1]) if len(sys.argv) > 1 else 5350.0
    res = [solve(n, F) for n in range(1, 11)]
    json.dump(res, open("out/front_geo.json", "w"))
    f = lambda v, nd=1: "  nan" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"
    for r in res:
        print(f"{r['n']:2d} {r['call']:6s} {r['side'][4:9]:5s} pitch {r['pitch']:.1f} camh {r['cam_h']:.0f} cb-ob {r['cb_ob']:.0f} | tb {r['t_backswing']:.2f} tip addr {f(r.get('tip_right_addr'))} con {f(r.get('tip_right_con'))} | aim addr {f(r.get('aim_deg_addr'),2)} con {f(r.get('aim_deg_con'),2)} travel {f(r.get('travel_deg'),2)} squirt {f(r.get('squirt_deg'),2)} | "
              f"lam {f(r.get('lam'),3)} d {f(r.get('d_cut'))} rms {f(r.get('travel_rms'),2)} v {f(r.get('v_cb'),2)} | eyes R {f(r.get('eye_r'))} L {f(r.get('eye_l'))} mid {f(r.get('eye_mid'))} (ipd-depth {f(r.get('eye_mid_ipd'))}, h {f(r.get('eye_h_ipd'),0)}) ipd {f(r.get('ipd_mm'))} tilt {f(r.get('eye_tilt'))} yaw {f(r.get('head_yaw'))} | "
              f"nose con {f(r.get('nose_dx_con'))},{f(r.get('nose_dy_con'))} +.25 {f(r.get('nose_dx_p25'))},{f(r.get('nose_dy_p25'))} +1 {f(r.get('nose_dy_p100'))} +2 {f(r.get('nose_dy_p200'))}")
