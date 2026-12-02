"""Side-view figures: stroke filmstrips with the cue line and arm segments. Usage: python fig_side.py strip <block> <n> <prefix>"""
import json
import sys

import numpy as np

import routine2 as R2
from figlib import *

M = R2.meta()
RJ = {(r["block"], r["n"]): r for r in json.load(open("out/routine.json"))}
RSH, REL, RWR, RIX, NOSE, REAR_ = 12, 14, 16, 20, 0, 8


def ang3(a, b, c):
    v1, v2 = np.array(a) - np.array(b), np.array(c) - np.array(b)
    return float(np.degrees(np.arccos(np.clip(v1 @ v2 / np.linalg.norm(v1) / np.linalg.norm(v2), -1, 1))))


def box_for(block, bx, by):
    if block in ("stop", "adraw", "afollow"):
        return max(0, bx - 1580), max(0, by - 500), min(1920, bx + 120), min(1080, by + 150)
    return max(0, bx - 1270), max(0, by - 420), min(1920, bx + 120), min(1080, by + 170)


def panel(fr, block, n, k, c, name, sub, Z=0.65, arm=True, ref_head=None, note=None, plain=False, box=None):
    m = M[(block, n)]
    bx, by, rr = m["ball"]
    L = side_track(block, n)["line"]
    P, mask = pose(fr)
    box = box or box_for(block, bx, by)
    a, b, tipx = cue_line(L, k)
    keep = [(box[0], by - 3.2 * rr, box[2], by + 2.2 * rr)]
    fr2 = soften(fr, mask, keep=keep, y_cut=by - 1.6 * rr)
    im, ov, dr, Pm = canvas(fr2, box, Z)
    out = {}
    # cue line: solid along the stick, dashed on to the ball
    if np.isfinite(a):
        xb = box[0] + 10
        if P is not None:
            xb = max(box[0] + 4, P[RWR, 0] - 190)
        xt = tipx if np.isfinite(tipx) and k < c else (bx - rr - 6 if k < c else min(box[2] - 6, bx + rr + 40))
        dr.line((*Pm(xb, a * xb + b), *Pm(xt, a * xt + b)), fill=CUE, width=3)
        if k < c:
            dashed(dr, Pm(xt, a * xt + b), Pm(bx + rr + 14, a * (bx + rr + 14) + b), fill=CUE, width=3, dash=8, gap=7)
        out["elev"] = float(np.degrees(np.arctan(-a)))
    if k <= c:
        ring(dr, Pm(bx, by), rr * Z, outline=WHT, width=2)
    if P is not None and arm:
        sh, el, wr, ix = P[RSH, :2], P[REL, :2], P[RWR, :2], P[RIX, :2]
        dashed(dr, Pm(el[0], el[1]), Pm(el[0], el[1] + np.linalg.norm(wr - el) * 1.12), fill=(255, 255, 255, 200), width=2, dash=9, gap=8)
        dr.line((*Pm(*sh), *Pm(*el)), fill=BLU, width=5)
        dr.line((*Pm(*el), *Pm(*wr)), fill=WHT, width=5)
        dr.line((*Pm(*wr), *Pm(*ix)), fill=PNK, width=5)
        for p in (sh, el, wr):
            dot(dr, Pm(*p), r=7, fill=(255, 255, 255, 255))
        out["elbow"] = ang3(sh, el, wr)
        out["fore_vert"] = float(np.degrees(np.arctan2(wr[0] - el[0], wr[1] - el[1])))   # + = hand ahead of the elbow (toward the ball)
        out["nose"] = P[NOSE, :2].tolist()
        fv = out["fore_vert"]
        txt = f"elbow {out['elbow']:.0f}°   forearm {abs(fv):.0f}° {'ahead of' if fv > 0 else 'behind'} vertical"
        if not plain:
            label(dr, (14, im.size[1] - 16), txt, FB(23), anchor="ls")
    if ref_head is not None and P is not None:
        y = ref_head[1]
        dashed(dr, Pm(P[NOSE, 0] - 230, y), Pm(P[NOSE, 0] + 170, y), fill=(255, 255, 255, 220), width=2, dash=10, gap=8)
        dy = (y - P[NOSE, 1]) * m["mm"]
        label(dr, (Pm(P[NOSE, 0] - 225, y)[0], Pm(0, y)[1] - 14), f"head {dy:+.0f} mm", FB(22), anchor="ls")
    if not plain:
        label(dr, (14, 14), name, FB(30))
        label(dr, (14, 62), sub, FR(22))
    if note:
        label(dr, (im.size[0] - 14, 14), note, FR(21), anchor="ra")
    return im, ov, out


def strip(block, n, prefix):
    r = RJ[(block, n)]
    m = M[(block, n)]
    c = int(m["c"])
    ks, kt = c + r["k_start"], c + r["k_top"]
    frames = [("Set", ks - 24), ("Top of backswing", kt), ("Forward stroke, halfway", (kt + c) // 2), ("Contact", c - 1), ("40 ms after", c + 10), ("250 ms after", c + 60)]
    clip = JOBS[(block, n)][2]
    F = grab(clip, [k for _, k in frames])
    ref = None
    res = []
    for j, (name, k) in enumerate(frames, 1):
        sub = f"{(k - c) / 240 * 1000:+.0f} ms" if name != "Contact" else "last frame before the tip arrives"
        im, ov, o = panel(F[k], block, n, k, c, name, sub, ref_head=ref)
        if j == 1 and "nose" in o:
            ref = o["nose"]
        sz = save(im, ov, f"{prefix}_{j}.jpg", q=84)
        res.append((name, k - c, {kk: (round(v, 1) if isinstance(v, float) else v) for kk, v in o.items() if kk != "nose"}))
    print(block, n, prefix, sz, res)


def ghost(block, n, name, title):
    """Set position and 250 ms after contact blended into one frame, to show what moved."""
    r, m = RJ[(block, n)], M[(block, n)]
    c = int(m["c"])
    k0, k1 = c + r["k_start"] - 24, c + 60
    F = grab(JOBS[(block, n)][2], [k0, k1])
    P0, m0 = pose(F[k0])
    P1, m1 = pose(F[k1])
    bx, by, rr = m["ball"]
    mask = np.maximum(m0, m1) if m0 is not None and m1 is not None else m0
    A = soften(F[k0], mask, y_cut=by - 1.6 * rr).astype(np.float32)
    B = soften(F[k1], mask, y_cut=by - 1.6 * rr).astype(np.float32)
    bl = (0.5 * A + 0.5 * B).astype(np.uint8)
    nx, ny = P0[NOSE, :2]
    box = (max(0, nx - 560), max(0, ny - 330), min(1920, nx + 330), min(1080, ny + 250))
    im, ov, dr, Pm = canvas(bl, box, 1.0)
    for P, col in ((P0, WHT), (P1, CUE)):
        ring(dr, Pm(*P[NOSE, :2]), 13, outline=col, width=4)
        ring(dr, Pm(*P[RSH, :2]), 13, outline=col, width=4)
        ring(dr, Pm(*P[REL, :2]), 13, outline=col, width=4)
    mm = m["mm"]
    dn = (P1[NOSE, :2] - P0[NOSE, :2]) * mm
    ds = (P1[RSH, :2] - P0[RSH, :2]) * mm
    de = (P1[REL, :2] - P0[REL, :2]) * mm
    f = lambda d: f"{abs(d[1]):.0f} mm {'up' if d[1] < 0 else 'down'}"
    label(dr, (14, 14), title, FB(27))
    label(dr, (14, 58), "white rings: set position    violet rings: 250 ms after contact", FR(20))
    label(dr, (14, im.size[1] - 16), f"head {f(dn)}   shoulder {f(ds)}   elbow {f(de)}", FB(23), anchor="ls")
    print("ghost", block, n, save(im, ov, name, q=85), np.round(dn, 1), np.round(ds, 1), np.round(de, 1))


def bridge(block, n, name, title):
    SE = {(s["block"], s["n"]): s for s in json.load(open("out/side_extra.json"))}
    se, r, m = SE[(block, n)], RJ[(block, n)], M[(block, n)]
    c = int(m["c"])
    bx, by, rr = m["ball"]
    mm = m["mm"]
    L = side_track(block, n)["line"]
    ks, kt = c + r["k_start"], c + r["k_top"]
    fr = grab(JOBS[(block, n)][2], [ks - 24])[ks - 24]
    aA, bA, tipA = cue_line(L, ks - 24, 6)
    aT, bT, tipT = cue_line(L, kt, 2)
    xp, yp = se["xp"], se["yp"]
    box = (max(0, xp - 260), max(0, by - 250), min(1920, bx + 90), min(1080, by + 110))
    Z = 1.5
    P_, mk = pose(fr)
    fr = soften(fr, mk, keep=[(box[0], by - 3.4 * rr, box[2], by + 2.2 * rr)], y_cut=by - 1.6 * rr)
    im, ov, dr, Pm = canvas(fr, box, Z)
    dashed(dr, Pm(box[0], aT * box[0] + bT), Pm(bx + rr, aT * (bx + rr) + bT), fill=(255, 255, 255, 235), width=3, dash=12, gap=9)
    dr.line((*Pm(box[0], aA * box[0] + bA), *Pm(bx + rr, aA * (bx + rr) + bA)), fill=CUE, width=3)
    ring(dr, Pm(bx, by), rr * Z, outline=WHT, width=2)
    px, py = Pm(xp, yp)
    dot(dr, (px, py), r=10)
    ring(dr, (px, py), 20, outline=CUE, width=3)
    # dimension bar from the pivot to the tip, drawn above the cue
    yb = py - 120
    tx = Pm(tipA, 0)[0]
    dr.line((px, yb, tx, yb), fill=WHT, width=3)
    for x in (px, tx):
        dr.line((x, yb - 12, x, yb + 12), fill=WHT, width=3)
        dashed(dr, (x, yb + 12), (x, py - 22 if x == px else Pm(0, aA * tipA + bA)[1] - 8), fill=(255, 255, 255, 170), width=2, dash=6, gap=6)
    bl = se["bridge_len"]
    label(dr, ((px + tx) / 2, yb - 20), f"bridge length {bl:.0f} mm ({bl / 25.4:.1f} in)", FB(26), anchor="ms")
    label(dr, (px, py + 34), "pivot", FB(22), anchor="ma")
    label(dr, (14, 14), title, FB(27))
    label(dr, (14, im.size[1] - 16), "violet: cue at the set position    dashed: cue at the top of the backswing", FR(21), anchor="ls")
    print("bridge", block, n, save(im, ov, name, q=85, maxw=1400), round(bl), round(se["piv_h"]), se.get("piv_se_mm"))


def hero_side(block, n, size):
    r, m = RJ[(block, n)], M[(block, n)]
    c = int(m["c"])
    fr = grab(JOBS[(block, n)][2], [c - 1])[c - 1]
    bx, by, rr = m["ball"]
    box = (max(0, bx - 1580), max(0, by - 500), min(1920, bx + 120), min(1080, by + 250)) if block in ("stop", "adraw", "afollow") else None
    im, ov, o = panel(fr, block, n, c - 1, c, "", "", Z=1.0, plain=True, box=box)
    from PIL import Image
    return Image.alpha_composite(im, ov).convert("RGB")


if __name__ == "__main__":
    if sys.argv[1] == "strip":
        for a in sys.argv[2:]:
            b, n, pre = a.split(":")
            strip(b, int(n), pre)
    elif sys.argv[1] == "ghost":
        ghost("stop", 8, "ghost_stop.jpg", "Long stop, shot 8")
        ghost("adraw", 13, "ghost_draw.jpg", "Long draw, shot 13")
        ghost("ddraw", 5, "ghost_sdraw.jpg", "Side-pocket draw, shot 5")
    elif sys.argv[1] == "bridge":
        bridge("stop", 8, "bridge_long.jpg", "Long stop, shot 8")
        bridge("dstop", 6, "bridge_side.jpg", "Side-pocket stop, shot 6")
