"""Calibrated 3D geometry of the front (aiming-line) view. Writes out/front_cal.json.

Camera model, all from the footage:
  * horizon row y_h = -235: the row where apparent ball size extrapolates to zero. Two independent fixes agree: the cue
    ball's own size-against-row track in the 10 clips (-238 +/- 9) and the balls on the two tables behind (-229 .. -239).
  * camera height from the 1 ball's image radius (57.15 mm ball).
  * focal length from the known spacing head spot to centre spot (635 mm on a 9 ft table).
  * camera roll from the head cushion's nose line and the two balls (roll_check.py -> out/front_roll.json, -0.9 deg).
Every ball position is then the intersection of its image ray with the plane of ball centres (row-based, about 1.7 mm of
depth per pixel at the cue ball), not its apparent size.
Run order: front_cal.py, roll_check.py, front_cal.py again (the roll enters the 'up' direction).
"""
import json

import numpy as np
from scipy.optimize import brentq

import paths  # noqa: F401  (importing it moves the working directory to this folder, where out/ is)

R = 28.575
X0, Y0 = 540.0, 960.0
YH = -235.0
SPOTS = 635.0
ELEV = np.radians(4.5)
EYE_H = 107.0
OB_R_FIX = -0.45  # the 'blueness' edge reads the 1 ball 0.45 px large against the colour-mix rule used for calibration
CALLS = json.load(open("out/cut.json"))
try:
    EYES = {r["n"]: r for r in json.load(open("out/eyes_direct.json"))}
except FileNotFoundError:
    EYES = {}
try:
    # camera roll about its optical axis, measured by roll_check.py from the head cushion's nose line (degrees; - = the
    # image's level lines rise to the right)
    ROLL = np.radians(json.load(open("out/front_roll.json"))["roll_deg"])
except FileNotFoundError:
    ROLL = 0.0


def unit(v):
    return v / np.linalg.norm(v)


class Cam:
    def __init__(self, F, ob_xy, ob_r):
        self.F = F
        self.th = np.arctan((Y0 - YH) / F)
        self.up = np.array([np.cos(self.th) * np.sin(ROLL), -np.cos(self.th) * np.cos(ROLL), -np.sin(self.th)])
        ro = self.ray(*ob_xy)
        Po = ro * (F * R / ob_r) / ro[2]
        self.h = float(-(Po @ self.up))

    def ray(self, x, y):
        return unit(np.array([x - X0, y - Y0, self.F]))

    def on_plane(self, x, y, lift=0.0):
        """Point where the image ray meets the horizontal plane `lift` mm above the ball centres."""
        r = self.ray(x, y)
        return r * (-(self.h - lift)) / (r @ self.up)


def calibrate(cb_xy, ob_xy, ob_r):
    def err(F):
        cam = Cam(F, ob_xy, ob_r)
        return np.linalg.norm(cam.on_plane(*cb_xy) - cam.on_plane(*ob_xy)) - SPOTS
    return brentq(err, 2500, 12000)


def robust_line(LN, sel):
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


def fit_path(pts):
    """Straight line lateral = a * along + b through table-plane points, robust to a few bad frames."""
    k = np.ones(len(pts), bool)
    for _ in range(4):
        a, b = np.polyfit(pts[k, 1], pts[k, 2], 1)
        rs = pts[:, 2] - (a * pts[:, 1] + b)
        sd = 1.4826 * np.median(np.abs(rs[k] - np.median(rs[k]))) + 0.05
        k = np.abs(rs) < 3.5 * sd
    return a, b, k


def solve(n, F, eye_h=EYE_H, elev=ELEV, dbg=None):
    d = np.load(f"out/front/{n}.npz")
    cx, cy, r = d["CBR"]
    ox, oy, orr = d["OBR"]
    c, coll = int(d["c"]), int(d["coll"])
    Fr, LN = d["F"], d["LN"]
    t = (Fr - c) / 240.0
    cam = Cam(F, (ox, oy), orr + OB_R_FIX)
    up = cam.up
    Pc, Po = cam.on_plane(cx, cy), cam.on_plane(ox, oy)
    dv = Po - Pc
    u1 = unit(dv)                       # along the line of centres, cue ball toward the 1 ball
    u2 = unit(np.cross(u1, up))         # player's right (the camera's left)
    if u2[0] > 0:
        u2 = -u2
    dhat = unit(-Pc - (-Pc @ up) * up)  # horizontal, cue ball toward the camera
    right = unit(np.cross(up, dhat))
    if right[0] > 0:
        right = -right
    out = dict(n=n, call=CALLS[n - 1]["call"], side=CALLS[n - 1]["side"], F=F, pitch=float(np.degrees(cam.th)), cam_h=cam.h,
               cb_depth=float(Pc[2]), ob_depth=float(Po[2]), cb_ob=float(np.linalg.norm(dv)), mm_cb=float(R / r),
               cb_x=float(cx), cb_y=float(cy), cb_r=float(r), ob_x=float(ox), ob_y=float(oy), ob_r=float(orr),
               cb_r_std=float(F * R / Pc[2]), cam_side=float(-(Pc @ u2) - 0.0))

    def cue_axis(p, q):
        A = np.array([q + p * (-200.0) - X0, cy - 200.0 - Y0, F])
        B = np.array([q - X0, cy - Y0, F])
        nrm = unit(np.cross(A, B))
        v = -dhat * np.cos(elev) + up * np.sin(elev)
        ns = unit(np.cross(right, v))
        u = unit(np.cross(nrm, ns))
        if u @ dhat > 0:
            u = -u                      # tip toward butt
        M3 = np.array([nrm, ns, dhat])
        P = np.linalg.solve(M3, np.array([0.0, ns @ Pc, dhat @ Pc]))
        uh = unit(u - (u @ up) * up)
        m = unit(np.cross(up, uh))
        if m @ right < 0:
            m = -m
        return P, u, m

    def aim_deg(u):
        a = -(u - (u @ up) * up)
        return float(np.degrees(np.arctan2(a @ u2, a @ u1)))

    end = LN[:, 4] - (cy - r)
    back = np.isfinite(end) & (end < -9)
    j = len(Fr) - 2
    while j > 0 and not back[j]:
        j -= 1
    k_top = j
    while j > 0 and (back[j] or back[max(0, j - 12):j].any()):
        j -= 1
    k_start = j
    addr = np.zeros(len(Fr), bool)
    addr[max(0, k_start - 190):max(1, k_start - 12)] = True
    p_a, q_a, n_a = robust_line(LN, addr)
    last = np.zeros(len(Fr), bool)
    last[-7:-1] = True
    p_c, q_c, n_c = robust_line(LN, last)
    out.update(t_backswing=float(t[k_start]), t_top=float(t[k_top]), n_addr=n_a)
    Pa = ua = ma = None
    if dbg is not None:
        dbg.update(cam=cam, Pc=Pc, Po=Po, u1=u1, u2=u2, up=up, dhat=dhat, right=right, p_a=p_a, q_a=q_a, p_c=p_c, q_c=q_c,
                   k_start=int(Fr[k_start]), k_top=int(Fr[k_top]), c=c, coll=coll, cue_axis=cue_axis, aim_deg=aim_deg, cb=(cx, cy, r), ob=(ox, oy, orr))
    if n_a >= 5:
        Pa, ua, ma = cue_axis(p_a, q_a)
        if dbg is not None:
            dbg.update(Pa=Pa, ua=ua, ma=ma)
        out["tip_right_addr"] = float(-(Pc - Pa) @ ma)
        out["aim_deg_addr"] = aim_deg(ua)
    if n_c >= 3:
        P, u, m = cue_axis(p_c, q_c)
        out["tip_right_con"] = float(-(Pc - P) @ m)
        out["aim_deg_con"] = aim_deg(u)
    ts_t, ts_b, ts_a, ts_e = [], [], [], []
    for i in range(max(0, len(Fr) - 1680), len(Fr)):
        if np.isfinite(LN[i, 0]) and LN[i, 3] < 2.5:
            P, u, m = cue_axis(LN[i, 0], LN[i, 1])
            ts_t.append(round(float(t[i]), 4))
            ts_b.append(round(float(-(Pc - P) @ m), 2))
            ts_a.append(round(aim_deg(u), 3))
            ts_e.append(None if not np.isfinite(end[i]) else round(float(end[i]), 1))
    out.update(ts_t=ts_t, ts_b=ts_b, ts_a=ts_a, ts_e=ts_e)

    # ---- ball tracks on the table plane (circle fits per frame from front_size.py)
    z = np.load(f"out/front/size{n}.npz")
    A, B = z["cb"], z["ob"]
    aim_pocket = np.degrees(np.arctan2(635.0, 1270.0))
    if len(A):
        A = A[A[:, 0] > c + 1]
    if len(A) >= 8:
        pts = np.array([((k - c) / 240.0, *((cam.on_plane(x, y) - Pc) @ np.array([u1, u2]).T)) for k, x, y, rr, sd, npt in A])
        a, b, k = fit_path(pts)
        pts = pts[k]
        L = float(np.linalg.norm(dv))
        b_imp = (a * L + b) / np.sqrt(1 + a * a)   # perpendicular distance from the 1 ball's centre to the cue ball's path (+ = path passes on the player's right)
        sp = np.polyfit(pts[:, 0], pts[:, 1], 1)
        out.update(n_travel=int(len(pts)), travel_deg=float(np.degrees(np.arctan(a))), b_imp=float(b_imp), start_lat=float(b),
                   travel_rms=float(np.std(pts[:, 2] - (a * pts[:, 1] + b))), v_cb=float(sp[0] / 1000 * np.sqrt(1 + a * a)),
                   t0_ms=float(-sp[1] / sp[0] * 1000), path_t=[round(float(v) * 1000, 1) for v in pts[:, 0]],
                   path_along=[round(float(v), 1) for v in pts[:, 1]], path_lat=[round(float(v), 2) for v in pts[:, 2]])
        # geometric (no throw) object-ball direction from the impact parameter: line of centres at impact
        s = np.clip(-b_imp / (2 * R), -1, 1)       # path on the player's right of the 1 ball sends it to the player's left (negative)
        out["ob_dir_geo"] = float(np.degrees(np.arctan(a)) + np.degrees(np.arcsin(s)))
        out["cut_deg"] = float(abs(np.degrees(np.arcsin(s))))
        out["overlap"] = float(1 - abs(b_imp) / (2 * R))
        if "aim_deg_con" in out:
            out["squirt_deg"] = out["travel_deg"] - out["aim_deg_con"]
        if "aim_deg_addr" in out:
            out["path_minus_addr_deg"] = out["travel_deg"] - out["aim_deg_addr"]
    Bm = B[B[:, 0] > coll + 1] if len(B) else B
    if len(Bm) >= 6:
        pts = np.array([((k - c) / 240.0, *((cam.on_plane(x, y) - Po) @ np.array([u1, u2]).T)) for k, x, y, rr, sd, npt in Bm])
        g = np.hypot(pts[:, 1], pts[:, 2]) > 8
        pts = pts[g]
        if len(pts) >= 6 and np.ptp(pts[:, 1]) > 30:
            a, b, k = fit_path(pts)
            pts = pts[k]
            out.update(n_ob=int(len(pts)), ob_dir=float(np.degrees(np.arctan(a))), ob_rms=float(np.std(pts[:, 2] - (a * pts[:, 1] + b))),
                       ob_len=float(np.ptp(pts[:, 1])), v_ob=float(np.polyfit(pts[:, 0], pts[:, 1], 1)[0] / 1000 * np.sqrt(1 + a * a)),
                       ob_along=[round(float(v), 1) for v in pts[:, 1]], ob_lat=[round(float(v), 2) for v in pts[:, 2]])
    sgn = -1.0 if "left" in out["side"] else 1.0   # which foot corner, from the player's side
    out["pocket_deg"] = float(sgn * aim_pocket)

    # ---- follow-through: the shaft line after contact (front_ft.py), same geometry
    try:
        fz = np.load(f"out/front/ft{n}.npz")
        ft_t, ft_b, ft_a = [], [], []
        for k, (p, q, nr, rms) in zip(fz["F"], fz["LN"]):
            if np.isfinite(p) and rms < 2.5:
                P, u, m = cue_axis(p, q)
                ft_t.append(round(float((k - c) / 240.0 * 1000), 1))
                ft_b.append(round(float(-(Pc - P) @ m), 2))
                ft_a.append(round(aim_deg(u), 3))
        out.update(ft_t=ft_t, ft_b=ft_b, ft_a=ft_a)
        tt, bb, aa = np.array(ft_t), np.array(ft_b), np.array(ft_a)
        pre = (tt < -4)
        if pre.sum() >= 2:
            b0, a0 = float(np.median(bb[pre])), float(np.median(aa[pre]))
            out.update(ft_b0=b0, ft_a0=a0)
            for nm, lo, hi in (("33", 25, 42), ("100", 85, 115), ("250", 220, 255)):
                g = (tt >= lo) & (tt <= hi)
                if g.any():
                    out[f"ft_db_{nm}"] = float(np.median(bb[g]) - b0)
                    out[f"ft_da_{nm}"] = float(np.median(aa[g]) - a0)
    except FileNotFoundError:
        pass

    # ---- eyes: iris centres fitted to the pixels by eyes_direct.py. The face model's iris points sat 1 to 21 px too low
    # in this view (head pitched down, eyes looking up under the brow), so they are no longer used for position.
    ED = EYES.get(n)
    Mid = None
    if ED is not None and Pa is not None:
        ir, il = np.array(ED["ir"], float), np.array(ED["il"], float)   # player's right eye, left eye (image px, median of the set window)
        kv = unit(np.cross(ma, ua))
        if kv @ up < 0:
            kv = -kv

        def at_height(xy, hgt):
            rr = cam.ray(xy[0], xy[1])
            return rr * (hgt + Pa @ kv) / (rr @ kv)

        def eyes(hgt):
            Er, El = at_height(ir, hgt), at_height(il, hgt)
            return Er, El, (Er + El) / 2

        Er, El, Mid = eyes(eye_h)
        if dbg is not None:
            dbg.update(Er=Er, El=El, Mid=Mid, ir=ir, il=il, kv=kv, eyes_direct=ED)
        lat = lambda Pt: float((Pt - Pa) @ ma)
        # Tilt of the line through the pupils against a level line. A level line square to the line of sight through the
        # eyes has this slope in the image (the camera's roll); a face turned by phi about the vertical adds
        # (y_eyes - y_horizon) / F * tan(phi), because the nearer eye then sits lower in a camera that looks down.
        rm = cam.ray(*((ir + il) / 2))
        cl = unit(np.cross(up, rm))
        pj = lambda Pt: np.array([X0 + F * Pt[0] / Pt[2], Y0 + F * Pt[1] / Pt[2]])
        qa, qb = pj(Mid - cl * 34.0), pj(Mid + cl * 34.0)
        if qa[0] > qb[0]:
            qa, qb = qb, qa
        level = float(np.degrees(np.arctan2(qb[1] - qa[1], qb[0] - qa[0])))
        fwd_h = unit(rm - (rm @ up) * up)
        # numeric coupling: turn the 68 mm eye line by 10 degrees about the vertical, face toward the player's right
        # (cl points to the player's right, so the left eye is at -cl and comes toward the camera, -fwd_h)
        ev = (-cl * np.cos(np.radians(10)) - fwd_h * np.sin(np.radians(10))) * 34.0
        e1, e2 = Mid + ev, Mid - ev
        qe, qf = pj(e1), pj(e2)
        if qe[0] > qf[0]:
            qe, qf = qf, qe
        turn10 = float(np.degrees(np.arctan2(qf[1] - qe[1], qf[0] - qe[0]))) - level
        out.update(eye_r=lat(Er), eye_l=lat(El), eye_mid=lat(Mid), ipd_mm=float(np.linalg.norm(Er - El)), ipd_px=float(np.linalg.norm(ir - il)),
                   eye_tilt_img=float(ED["tilt"]), eye_level_img=level, eye_tilt=float(ED["tilt"]) - level, eye_tilt_per10=turn10,
                   cam_roll=float(np.degrees(ROLL)),
                   eye_tilt_sd=float(ED["tilt_sd"]), eye_depth=float(Mid[2]), iris_r_px=float(ED["r"]),
                   eye_behind_cb=float((Mid - Pc) @ (-dhat)), eye_above_table=float(cam.h - (-(Mid @ up)) + R), eye_px=[ir.tolist(), il.tolist()],
                   eye_sd_px=ED["sd"], eye_fit_rms=ED["rms"])
        for hh in (eye_h - 30, eye_h + 30):
            out[f"eye_mid_h{int(hh)}"] = lat(eyes(hh)[2])
            out[f"ipd_h{int(hh)}"] = float(np.linalg.norm(eyes(hh)[0] - eyes(hh)[1]))
            out[f"eye_behind_h{int(hh)}"] = float((eyes(hh)[2] - Pc) @ (-dhat))
        # the same midpoint if the pupils are 64 mm apart (the average for men) and the face is square to the camera: depth from that instead
        z64 = F * 64.0 / float(np.linalg.norm(ir - il))
        m64 = (cam.ray(*ir) * z64 / cam.ray(*ir)[2] + cam.ray(*il) * z64 / cam.ray(*il)[2]) / 2
        s64 = (m64 - Pa) @ ua
        out.update(eye_mid_ipd64=float((m64 - (Pa + ua * s64)) @ ma), eye_behind_ipd64=float((m64 - Pc) @ (-dhat)), eye_h_ipd64=float((m64 - Pa) @ kv))
        # depth from the fitted iris size (11.7 mm across), for the record: it reads too close, see the report's limits
        out["eye_depth_iris"] = float(F * 11.7 / (2 * ED["r"]))
    # face model: kept for the record only (head rotation and nose movement); not used for eye position
    try:
        fz = np.load(f"out/face/{n}.npz")
    except FileNotFoundError:
        return out
    ft = (fz["idx"] - c) / 240.0
    Lm = fz["L"]
    t0, t1 = t[max(0, k_start - 190)], t[max(1, k_start - 12)]
    sel = (ft >= t0) & (ft <= t1) & np.isfinite(Lm[:, 0, 0])
    out["n_face_addr"] = int(sel.sum())
    if dbg is not None and sel.sum() >= 5 and Pa is not None:
        # the face model's iris points, whether or not the fitted irises exist yet: eye_windows.py places its crop on them
        dbg.update(mesh_ir=np.nanmedian(Lm[sel, 468, :2], axis=0), mesh_il=np.nanmedian(Lm[sel, 473, :2], axis=0))
    if sel.sum() >= 5 and Mid is not None:
        mr, ml = np.nanmedian(Lm[sel, 468, :2], axis=0), np.nanmedian(Lm[sel, 473, :2], axis=0)
        out["mesh_eye_px"] = [mr.tolist(), ml.tolist()]
        out["mesh_eye_tilt"] = float(np.degrees(np.arctan2(ml[1] - mr[1], ml[0] - mr[0])))
        if dbg is not None:
            dbg.update(sel_face=sel)
        T = np.nanmedian(fz["T"][sel], axis=0)
        fwd = T[:3, 2]
        out["head_yaw"] = float(np.degrees(np.arctan2(fwd[0], fwd[2])))
        out["head_pitch"] = float(np.degrees(np.arctan2(-fwd[1], fwd[2])))
        sc = Mid[2] / F
        nose = Lm[:, 1, :2]
        na = np.nanmedian(nose[sel], axis=0)

        def at(tq, w=0.03):
            g = (np.abs(ft - tq) <= w) & np.isfinite(nose[:, 0])
            return np.nanmedian(nose[g], axis=0) if g.any() else np.array([np.nan, np.nan])

        for nm, tq in (("con", -0.01), ("p25", 0.25), ("p50", 0.5), ("p100", 1.0), ("p200", 2.0)):
            qv = at(tq)
            out[f"nose_dx_{nm}"] = float(-(qv[0] - na[0]) * sc)   # + = toward the player's right
            out[f"nose_dy_{nm}"] = float(-(qv[1] - na[1]) * sc)   # + = up
        g = (ft > t0) & (ft < 0) & np.isfinite(nose[:, 0])
        out["nose_sd_x"] = float(np.nanstd(nose[g, 0]) * sc)
        out["nose_sd_y"] = float(np.nanstd(nose[g, 1]) * sc)
        gg = np.isfinite(nose[:, 0]) & (ft > -8) & (ft < 3.4)
        out.update(hd_t=[round(float(v), 3) for v in ft[gg]][::3], hd_x=[round(float(-(v - na[0]) * sc), 1) for v in nose[gg, 0]][::3],
                   hd_y=[round(float(-(v - na[1]) * sc), 1) for v in nose[gg, 1]][::3])
    return out


if __name__ == "__main__":
    Fs = []
    for n in range(1, 11):
        d = np.load(f"out/front/{n}.npz")
        Fs.append(calibrate(d["CBR"][:2], d["OBR"][:2], d["OBR"][2] + OB_R_FIX))
    F = float(np.median(Fs))
    print("focal length per clip:", np.round(Fs, 0), "median", round(F, 0))
    res = [solve(n, F) for n in range(1, 11)]
    json.dump(dict(F=F, F_each=[float(x) for x in Fs], yh=YH, shots=res), open("out/front_cal.json", "w"))
    f = lambda v, nd=1: "  nan" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"
    for r in res:
        print(f"{r['n']:2d} {r['call']:6s} {r['side'][4:9]:5s} pitch {r['pitch']:.1f} camh {r['cam_h']:.0f} cbZ {r['cb_depth']:.0f} rstd {r['cb_r_std']:.1f}/{r['cb_r']:.1f} | tip {f(r.get('tip_right_addr'))} > {f(r.get('tip_right_con'))} | aim {f(r.get('aim_deg_addr'),2)} > {f(r.get('aim_deg_con'),2)} travel {f(r.get('travel_deg'),2)} sq {f(r.get('squirt_deg'),2)} | "
              f"b {f(r.get('b_imp'))} cut {f(r.get('cut_deg'))} obgeo {f(r.get('ob_dir_geo'))} ob {f(r.get('ob_dir'))} (n {r.get('n_ob')}, rms {f(r.get('ob_rms'),2)}) pocket {f(r.get('pocket_deg'))} | vcb {f(r.get('v_cb'),2)} rms {f(r.get('travel_rms'),2)} n {r.get('n_travel')} | "
              f"eye mid {f(r.get('eye_mid'))} [{f(r.get('eye_mid_h77'))},{f(r.get('eye_mid_h137'))}] ipd {f(r.get('ipd_mm'))} behind {f(r.get('eye_behind_cb'),0)} irisZ {f(r.get('eye_depth_iris'),0)} vs {f(r.get('eye_depth'),0)} tilt {f(r.get('eye_tilt'))} yaw {f(r.get('head_yaw'))}")
