"""Bridge pivot, bridge length and lever geometry for every side clip, from the cue's own motion.

The cue slides through the bridge V, so every cue line in a stroke passes through that point. With the line written
y = a x + b, a fixed pivot (xp, yp) means b = yp - xp a: a straight line in the (a, b) plane whose slope is -xp.
"""
import json
import cv2
import numpy as np
import paths
import routine2 as R2

M = R2.meta()
RJ = {(r["block"], r["n"]): r for r in json.load(open("out/routine.json"))}
JOBS = {(j[0], j[1]): j for j in paths.side_jobs()}
old = {}
for b in R2.BLOCKS[1:]:
    for r in json.load(open(f"out/{b}.json")):
        old[(b, r["n"])] = r
for s in json.load(open(paths.REPORT + "data.json"))["shots"]:
    old[("stop", s["n"])] = s


def pivot(L, k0, k1):
    a, b = L[k0:k1, 0].astype(float), L[k0:k1, 1].astype(float)
    g = np.isfinite(a) & np.isfinite(b)
    if g.sum() < 30:
        return None
    g &= np.abs(a - np.nanmedian(a[g])) < 0.06
    a, b = a[g], b[g]
    if np.ptp(a) < 0.008:
        return None
    for _ in range(3):
        p = np.polyfit(a, b, 1)
        res = b - np.polyval(p, a)
        keep = np.abs(res) < 2.5 * max(res.std(), 0.05)
        if keep.all():
            break
        a, b = a[keep], b[keep]
    n = len(a)
    se = res.std() / (a.std() * np.sqrt(n))
    return dict(xp=float(-p[0]), yp=float(p[1]), sd=float(res.std()), n=int(n), span=float(np.ptp(a)), se=float(se))


out = []
for key, r in RJ.items():
    if "err" in r:
        continue
    b, n = key
    m = M[key]
    c = int(m["c"])
    mm = m["mm"]
    bx, by, rr = m["ball"]
    d = np.load(f"out/stop-{n}.npz" if b == "stop" else f"out/{b}/{n}.npz")
    L, B = d["line"], d["band"]
    ks, kt, kd = c + r["k_start"], c + r["k_top"], c + r["k_down"]
    pf = pivot(L, max(0, ks - 10), c - 1)
    pw = pivot(L, max(0, kd), max(kd + 40, ks - 10))  # warm-ups only
    gap = r["gap_tip"] if r["gap_tip"] is not None and 0 < r["gap_tip"] < 30 else r["gap_travel"]
    row = dict(block=b, n=n, ok=r.get("ok", False), gap=gap)
    face = bx - rr
    if pf:
        row.update(xp=pf["xp"], yp=pf["yp"], piv_sd=pf["sd"], piv_se_mm=pf["se"] * mm, piv_n=pf["n"],
                   bridge_to_ball=(face - pf["xp"]) * mm, bridge_len=(face - pf["xp"]) * mm - (gap or 0),
                   piv_h=(by + rr - pf["yp"]) * mm)  # height of the cue axis at the V above the cloth
    if pw:
        row.update(xp_warm=pw["xp"], warm_shift=(pw["xp"] - pf["xp"]) * mm if pf else None)
    # cue slope at address, top of backswing, contact
    def med(arr, k0, k1):
        v = arr[max(0, k0):k1]
        return float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan
    a_addr, a_top, a_con = med(L[:, 0], ks - 12, ks + 1), med(L[:, 0], kt - 2, kt + 3), med(L[:, 0], c - 3, c)
    row.update(elev_addr=float(np.degrees(np.arctan(a_addr))), elev_top=float(np.degrees(np.arctan(a_top))), elev_con=float(np.degrees(np.arctan(a_con))))
    # grip end height from the rear band (image y, down positive): rise at the top of the backswing, drop at contact
    by_addr, by_top, by_con = med(B[:, 1], ks - 12, ks + 1), med(B[:, 1], kt - 2, kt + 3), med(B[:, 1], c - 3, c)
    bx_addr, bx_top, bx_con = med(B[:, 0], ks - 12, ks + 1), med(B[:, 0], kt - 2, kt + 3), med(B[:, 0], c - 3, c)
    if np.isfinite([by_addr, by_top, by_con, bx_addr, bx_con]).all():
        # height of the band above the address cue line (mm, up positive), so sliding along the line does not count
        b_addr = med(L[:, 1], ks - 12, ks + 1)
        off = lambda x, y: -(y - (a_addr * x + b_addr)) * mm
        row.update(butt_top=off(bx_top, by_top) - off(bx_addr, by_addr), butt_con=off(bx_con, by_con) - off(bx_addr, by_addr),
                   band_to_piv=(pf["xp"] - bx_con) * mm if pf else None)
    o = old.get(key, {})
    if o.get("addr") is not None and o.get("contact") is not None:
        row.update(addr=o["addr"], contact=o["contact"], rise=o["contact"] - o["addr"])
    # bridge glove in the address frame
    cap = cv2.VideoCapture(JOBS[key][2])
    cap.set(cv2.CAP_PROP_POS_FRAMES, ks)
    okf, f = cap.read()
    cap.release()
    if okf:
        x0, x1, y0, y1 = int(bx - 700), int(bx - 40), int(by - 130), int(by + 70)
        hsv = cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        dark = ((hsv[:, :, 2] < 62)).astype(np.uint8)
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        nlab, lab, st, cen = cv2.connectedComponentsWithStats(dark)
        best = None
        for i in range(1, nlab):
            x, y, w, h, area = st[i]
            cy = y0 + cen[i][1]
            # the glove sits under the cue line
            yl = a_addr * (x0 + cen[i][0]) + med(L[:, 1], ks - 12, ks + 1)
            if area > 1500 and abs(cy - yl) < 60 and (best is None or area > st[best][4]):
                best = i
        if best is not None:
            x, y, w, h, area = st[best]
            row.update(glove_x0=float(x0 + x), glove_x1=float(x0 + x + w), glove_cx=float(x0 + cen[best][0]), glove_area=int(area),
                       glove_front_to_ball=(face - (x0 + x + w)) * mm, glove_c_to_ball=(face - (x0 + cen[best][0])) * mm)
    out.append(row)
json.dump(out, open("out/side_extra.json", "w"))
f = lambda v, n=0: "  nan" if v is None or not np.isfinite(v) else f"{v:.{n}f}"
for r in out:
    print(f"{r['block']:8s}{r['n']:3d} ok{int(r['ok'])} piv {f(r.get('bridge_to_ball'))} mm sd {f(r.get('piv_sd'),2)} se {f(r.get('piv_se_mm'),1)} len {f(r.get('bridge_len'))} warmshift {f(r.get('warm_shift'))} "
          f"glove c {f(r.get('glove_c_to_ball'))} front {f(r.get('glove_front_to_ball'))} | elev {f(r.get('elev_addr'),1)} {f(r.get('elev_top'),1)} {f(r.get('elev_con'),1)} | butt top {f(r.get('butt_top'),1)} con {f(r.get('butt_con'),1)} rise {f(r.get('rise'),1)} bandpiv {f(r.get('band_to_piv'))} pivh {f(r.get('piv_h'))}")
