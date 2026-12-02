"""Posture and timeline from the sparse whole-clip pose (every 12 frames) of each side clip. Writes out/pose_side.json."""
import json
import numpy as np
import routine2 as R2

M = R2.meta()
RJ = {(r["block"], r["n"]): r for r in json.load(open("out/routine.json"))}
NOSE, LSH, RSH, REL, RWR, LHIP, RHIP, RKN, MOUTH_L, MOUTH_R, REAR, REYE = 0, 11, 12, 14, 16, 23, 24, 26, 9, 10, 8, 5


def ang(a, b, c):
    v1, v2 = a - b, c - b
    cs = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1))
    return np.degrees(np.arccos(np.clip(cs, -1, 1)))


out = []
for key, r in RJ.items():
    b, n = key
    try:
        d = np.load(f"out/sp/{b}_{n}.npz")
    except FileNotFoundError:
        continue
    m = M[key]
    c = int(m["c"])
    mm = m["mm"]
    bx, by, rr = m["ball"]
    idx, P = d["idx"], d["P"]
    t = (idx - c) / 240.0
    row = dict(block=b, n=n)
    ok = np.isfinite(P[:, NOSE, 0])
    row["found"] = float(ok.mean())
    if "err" in r:
        ks = c - 150
        k0 = c - 300
    else:
        ks = c + r["k_start"]
        k0 = c + r["k_set0"]
    addr = (idx >= min(k0, ks - 36)) & (idx <= ks) & ok
    if addr.sum() < 2:
        addr = (idx >= ks - 60) & (idx <= ks) & ok
    if addr.sum() < 1:
        out.append(row)
        continue
    A = np.nanmedian(P[addr], axis=0)  # landmarks at address
    ic = int(np.argmin(np.abs(idx - c)))
    C = P[ic]
    # cue line at address from the track (for the head-over-cue distance)
    L = np.load(f"out/stop-{n}.npz" if b == "stop" else f"out/{b}/{n}.npz")["line"]
    a0 = np.nanmedian(L[max(0, ks - 12):ks + 1, 0])
    b0 = np.nanmedian(L[max(0, ks - 12):ks + 1, 1])
    perp = lambda p: (a0 * p[0] + b0 - p[1]) / np.sqrt(1 + a0 * a0) * mm  # mm above the cue line
    mouth = (A[MOUTH_L, :2] + A[MOUTH_R, :2]) / 2
    row.update(nose_above_cue=float(perp(A[NOSE, :2])), mouth_above_cue=float(perp(mouth)), eye_above_cue=float(perp(A[REYE, :2])),
               nose_behind_ball=float((bx - A[NOSE, 0]) * mm))
    # movement from address to contact (mm; x forward, y up)
    for nm, j in (("nose", NOSE), ("rsh", RSH), ("rhip", RHIP), ("rel", REL), ("rkn", RKN)):
        if np.isfinite(C[j, 0]):
            row[f"{nm}_dx"] = float((C[j, 0] - A[j, 0]) * mm)
            row[f"{nm}_dy"] = float(-(C[j, 1] - A[j, 1]) * mm)
    # stillness of the head in the set pause and through the final stroke (sd over samples between the start of the set pause and contact)
    win = (idx >= k0) & (idx <= c) & ok
    if win.sum() >= 4:
        row["nose_sd_x"] = float(np.std(P[win, NOSE, 0]) * mm)
        row["nose_sd_y"] = float(np.std(P[win, NOSE, 1]) * mm)
    # after the hit: (1) how far the head has moved 0.25 s after contact, (2) when he stands up (nose 120 mm above its address height)
    after = np.flatnonzero((idx > c) & ok)
    j25 = [j for j in after if 0.2 <= t[j] <= 0.3]
    if j25:
        q = np.nanmedian(P[j25, NOSE, :2], axis=0)
        row["nose_dx25"] = float((q[0] - A[NOSE, 0]) * mm)
        row["nose_dy25"] = float(-(q[1] - A[NOSE, 1]) * mm)
    stay, cens = np.nan, True
    for j in after:
        if -(P[j, NOSE, 1] - A[NOSE, 1]) * mm > 120:
            stay, cens = float(t[j]), False
            break
    if cens and len(after):
        stay = float(t[after[-1]])
    row.update(stay_down=stay, stay_cens=bool(cens))
    # getting down: last time before contact the nose was more than 60 mm from its address position
    before = np.flatnonzero((idx < ks) & ok)
    far = [j for j in before if np.linalg.norm(P[j, NOSE, :2] - A[NOSE, :2]) * mm > 60]
    row["t_settled"] = float(t[far[-1]]) if far else float(t[before[0]]) if len(before) else np.nan
    row["settled_cens"] = not bool(far)
    # grip arm at address and contact
    row["elbow_addr"] = float(ang(A[RSH, :2], A[REL, :2], A[RWR, :2]))
    if np.isfinite(C[REL, 0]):
        row["elbow_con"] = float(ang(C[RSH, :2], C[REL, :2], C[RWR, :2]))
    # upper arm tilt from horizontal (elbow above shoulder positive), torso lean (shoulder-hip from horizontal)
    ua = A[REL, :2] - A[RSH, :2]
    row["upper_arm_tilt"] = float(np.degrees(np.arctan2(-ua[1], abs(ua[0]))))
    tr = A[RSH, :2] - A[RHIP, :2]
    row["torso_tilt"] = float(np.degrees(np.arctan2(-tr[1], abs(tr[0]))))
    # timeline of head height (mm above its address height) for the routine chart
    row["hd_t"] = [round(float(x), 2) for x in t[ok]]
    row["hd_y"] = [round(float(-(y - A[NOSE, 1]) * mm), 0) for y in P[ok, NOSE, 1]]
    row["hd_x"] = [round(float((x - A[NOSE, 0]) * mm), 0) for x in P[ok, NOSE, 0]]
    out.append(row)
json.dump(out, open("out/pose_side.json", "w"))
f = lambda v, nd=0: "  nan" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"
for b in R2.BLOCKS:
    rr_ = [r for r in out if r["block"] == b and "nose_above_cue" in r]
    g = lambda k: np.array([r.get(k, np.nan) for r in rr_], float)
    print(f"{b:8s} n {len(rr_)} nose above cue {np.nanmedian(g('nose_above_cue')):.0f}±{np.nanstd(g('nose_above_cue')):.0f} mouth {np.nanmedian(g('mouth_above_cue')):.0f} eye {np.nanmedian(g('eye_above_cue')):.0f} | "
          f"nose move dx {np.nanmedian(g('nose_dx')):.1f}±{np.nanstd(g('nose_dx')):.1f} dy {np.nanmedian(g('nose_dy')):.1f}±{np.nanstd(g('nose_dy')):.1f} sd {np.nanmedian(g('nose_sd_x')):.1f},{np.nanmedian(g('nose_sd_y')):.1f} | "
          f"at+0.25s dx {np.nanmedian(g('nose_dx25')):.1f} dy {np.nanmedian(g('nose_dy25')):.1f} | shoulder dx {np.nanmedian(g('rsh_dx')):.1f} dy {np.nanmedian(g('rsh_dy')):.1f} hip dx {np.nanmedian(g('rhip_dx')):.1f} | stay {np.round(np.sort(g('stay_down')),1).tolist()} cens {int(np.sum([r['stay_cens'] for r in rr_]))} | "
          f"settled {np.nanmedian(g('t_settled')):.1f} | elbow {np.nanmedian(g('elbow_addr')):.0f}->{np.nanmedian(g('elbow_con')):.0f} upper arm {np.nanmedian(g('upper_arm_tilt')):.0f} torso {np.nanmedian(g('torso_tilt')):.0f}")
