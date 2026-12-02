"""Front-view (aiming line) figures: address with tip offset and eyes, strobe of the cut, follow-through swing, cut sheet.
Usage: python fig_front.py addr|eyes|strobe|ft|sheet"""
import json
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

import front_cal as FC
import paths
from figlib import *

CAL = json.load(open("out/front_cal.json"))
F = CAL["F"]
SH = {s["n"]: s for s in CAL["shots"]}
CLIPS = paths.clips("cut")
REF = float(np.mean([abs(s["ob_dir"]) for s in CAL["shots"] if s["call"] == "made"]))
X0, Y0 = FC.X0, FC.Y0
EYES = {r["n"]: r for r in json.load(open("out/eyes_direct.json"))}   # iris fits per 62 ms block (eyes_direct.py)
IRIS = (120, 200, 255, 255)
try:
    PUPIL = {r["n"]: r for r in json.load(open("out/pupil_check.json"))}
except FileNotFoundError:
    PUPIL = {}


def eye_block(n, k):
    """Index of the fitted block nearest frame k, with its iris centres (player's right, left) and the iris radius."""
    e = EYES[n]
    j = int(np.argmin([abs(f - k) for f in e["frames"]]))
    return j, np.array(e["R"][j]), np.array(e["L"][j]), e["r"]


def proj(X):
    return X0 + F * X[0] / X[2], Y0 + F * X[1] / X[2]


def setup(n):
    dbg = {}
    FC.solve(n, F, dbg=dbg)
    return dbg


def line_xy(p, q, cy, y):
    return q + p * (y - cy), y


def addr_fig(n, name, plain=False):
    g = setup(n)
    s = SH[n]
    cx, cy, r = g["cb"]
    # the frame shown is the middle of the fitted 62 ms block nearest 250 ms before the backswing starts
    j, ir, il, rad = eye_block(n, g["k_start"] - 60)
    k = EYES[n]["frames"][j]
    fr = grab(CLIPS[n - 1], [k])[k]
    top = int(min(ir[1], il[1]) - 260)
    box = (max(0, cx - 400), max(0, top), min(1080, cx + 400), min(1920, cy + r + 70))
    Z = 1.0
    im, ov, dr, Pm = canvas(fr, box, Z)
    p, q = g["p_a"], g["q_a"]
    # cue line: along the shaft, then dashed through the ball
    ya = cy - r - 330
    dr.line((*Pm(*line_xy(p, q, cy, ya)), *Pm(*line_xy(p, q, cy, cy - r - 4))), fill=CUE, width=3)
    dashed(dr, Pm(*line_xy(p, q, cy, cy - r - 4)), Pm(*line_xy(p, q, cy, cy + r + 30)), fill=CUE, width=3, dash=9, gap=7)
    ring(dr, Pm(cx, cy), r * Z, outline=WHT, width=2)
    dashed(dr, Pm(cx, cy - r - 46), Pm(cx, cy + r + 30), fill=(255, 255, 255, 230), width=2, dash=7, gap=6)
    xq = line_xy(p, q, cy, cy)[0]
    dot(dr, Pm(xq, cy), r=7)
    off = s["tip_right_addr"]
    side = "left" if off < 0 else "right"
    if not plain:
        label(dr, (Pm(cx, cy + r + 40)[0], Pm(cx, cy + r + 38)[1]), f"cue line {abs(off):.1f} mm {side} of centre", FB(24), anchor="ma")
    # the cue's vertical plane at the face, and the eyes: a ring on each iris (fitted to its visible rim), a dot at its centre
    Pa, ua, up = g["Pa"], g["ua"], g["up"]
    Mid = g["Mid"]
    sdist = (Mid - Pa) @ ua
    base = Pa + ua * sdist                 # point on the cue axis under the eyes
    a0, a1 = proj(base + up * 20), proj(base + up * 190)
    dr.line((*Pm(*a0), *Pm(*a1)), fill=WHT, width=3)
    u = (il - ir) / np.linalg.norm(il - ir)
    dr.line((*Pm(*(ir + u * rad)), *Pm(*(il - u * rad))), fill=IRIS, width=2)
    for e in (ir, il):
        ring(dr, Pm(*e), rad * Z, outline=IRIS, width=2)
        dot(dr, Pm(*e), r=3, fill=(255, 255, 255, 255), width=1)
    mid = (ir + il) / 2
    dot(dr, Pm(*mid), r=5, fill=(255, 255, 255, 255))
    em = s["eye_mid"]
    if plain:
        return Image.alpha_composite(im, ov).convert("RGB")
    txt = f"midpoint of the eyes {abs(em):.0f} mm {'right' if em > 0 else 'left'} of the cue's plane"
    half = dr.textlength(txt, font=FB(22)) / 2 + 14  # keep the label inside the frame
    lx = min(max(Pm(*mid)[0], half), im.size[0] - half)
    label(dr, (lx, Pm(*mid)[1] - 46), txt, FB(22), anchor="ms")
    label(dr, (Pm(*a1)[0] + 12, Pm(*a1)[1] - 6), "cue's vertical plane", FR(20), anchor="ls")
    label(dr, (14, 14), f"Cut to the {'left' if 'left' in s['side'] else 'right'} corner, shot {n}: set position", FB(26))
    sz = save(im, ov, name, q=86)
    # zoomed copy of the ball
    zb = (cx - 150, cy - 170, cx + 150, cy + 120)
    im2, ov2, dr2, Pm2 = canvas(fr, zb, 2.6)
    dr2.line((*Pm2(*line_xy(p, q, cy, zb[1])), *Pm2(*line_xy(p, q, cy, cy - r - 2))), fill=CUE, width=4)
    dashed(dr2, Pm2(*line_xy(p, q, cy, cy - r - 2)), Pm2(*line_xy(p, q, cy, zb[3])), fill=CUE, width=4, dash=14, gap=10)
    ring(dr2, Pm2(cx, cy), r * 2.6, outline=WHT, width=3)
    dashed(dr2, Pm2(cx, zb[1] + 60), Pm2(cx, zb[3]), fill=(255, 255, 255, 235), width=3, dash=12, gap=9)
    dot(dr2, Pm2(xq, cy), r=11)
    dot(dr2, Pm2(cx, cy), r=6, fill=(255, 255, 255, 255))
    label(dr2, (16, 16), f"Shot {n}, set: {abs(off):.1f} mm {side} of centre", FB(34))
    tc = s.get("tip_right_con")                     # front_cal.py gives none with fewer than 3 cue lines in the last frames before the hit
    con = "At contact: not measured" if tc is None else f"At contact: {abs(tc):.1f} mm {'left' if tc < 0 else 'right'}"
    label(dr2, (16, im2.size[1] - 18), con, FB(30), anchor="ls")
    save(im2, ov2, name.replace(".jpg", "_ball.jpg"), q=86)
    print("addr", n, "frame", k, sz, "tip", round(off, 1), "eye mid", round(em, 1), "iris R", ir.round(1), "L", il.round(1))


def eyes_fig(n, name, Z=5):
    """Close-up of both eyes at the frame the set-position figure shows: the 62 ms average the iris fit used, plain on
    top, with the fitted iris outlines and centres below."""
    g = setup(n)
    j, ir, il, rad = eye_block(n, g["k_start"] - 60)
    k = EYES[n]["frames"][j]
    cap = cv2.VideoCapture(CLIPS[n - 1])
    cap.set(1, k - 7)
    fr = np.mean([cap.read()[1].astype(np.float32) for _ in range(15)], axis=0).astype(np.uint8)
    mid = (ir + il) / 2
    box = (mid[0] - 116, mid[1] - 30, mid[0] + 116, mid[1] + 40)
    x0, y0, x1, y1 = [int(v) for v in box]
    big = cv2.resize(fr[y0:y1, x0:x1], None, fx=Z, fy=Z, interpolation=cv2.INTER_CUBIC)
    h, w = big.shape[:2]
    both = np.vstack([big, big])
    im = Image.fromarray(cv2.cvtColor(both, cv2.COLOR_BGR2RGB)).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    P = lambda x, y: ((x - x0 + 0.5) * Z - 0.5, (y - y0 + 0.5) * Z - 0.5 + h)
    u = (il - ir) / np.linalg.norm(il - ir)
    dr.line((*P(*(ir + u * rad)), *P(*(il - u * rad))), fill=IRIS, width=2)
    pup = PUPIL.get(n, {})
    for e, key in ((ir, "R"), (il, "L")):
        ring(dr, P(*e), rad * Z, outline=IRIS, width=2)
        m = pup.get(key)
        if m:  # the pupil's own outline, where pupil_check.py could find it under the lid
            ring(dr, P(e[0] + m["dx"], e[1] + m["dy"]), m["r"] * Z, outline=(255, 255, 255, 235), width=2)
        dot(dr, P(*e), r=5, fill=(255, 255, 255, 255))
    dot(dr, P(*mid), r=7, fill=(255, 255, 255, 255))
    dr.line((0, h, w, h), fill=(17, 22, 23, 255), width=4)
    label(dr, (12, 12), f"Shot {n}: both eyes, enlarged {Z} times", FB(26))
    label(dr, (12, h + 12), "blue ring: circle fitted to the visible rim of each iris.  dot: its centre", FB(21))
    if any(pup.get(k_) for k_ in ("L", "R")):
        label(dr, (w - 12, 2 * h - 14), "white ring: the pupil's own outline, found separately", FR(20), anchor="rs")
    label(dr, (w - 12, 12), "your right eye is on the left", FR(20), anchor="ra")
    sz = save(im, ov, name, q=88)
    print("eyes", n, "frame", k, sz)


def strobe_fig(n, name, small=False):
    g = setup(n)
    s = SH[n]
    cam = g["cam"]
    Pc, Po, u1, u2 = g["Pc"], g["Po"], g["u1"], g["u2"]
    cx, cy, r = g["cb"]
    ox, oy, orr = g["ob"]
    c, coll = g["c"], g["coll"]
    z = np.load(f"out/front/size{n}.npz")
    A, B = z["cb"], z["ob"]
    A = A[(A[:, 0] > c + 1) & (A[:, 0] < coll - 1)]
    B = B[B[:, 0] > coll + 1]
    ksA = [int(k) for k in A[::max(1, len(A) // 5), 0]][:6]
    ksB = [int(k) for k in B[::max(1, len(B) // 4), 0]][1:5]
    Fm = grab(CLIPS[n - 1], [c - 2] + ksA + ksB)
    base = Fm[c - 2].astype(np.float32)
    rowsA = {int(a[0]): a for a in A}
    rowsB = {int(b[0]): b for b in B}
    for k in ksA + ksB:
        row = rowsA.get(k) if k in rowsA else rowsB.get(k)
        if row is None or Fm[k] is None:
            continue
        m = np.zeros(base.shape[:2], np.float32)
        cv2.circle(m, (int(round(row[1])), int(round(row[2]))), int(round(row[3] * 1.0)), 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), 1.5)[:, :, None] * 0.82
        base = base * (1 - m) + Fm[k].astype(np.float32) * m
    fr = base.astype(np.uint8)
    to_img = lambda al, lat: proj(Pc + al * u1 + lat * u2)
    L = float(np.linalg.norm(Po - Pc))
    a = np.tan(np.radians(s["travel_deg"]))
    b0 = s["start_lat"]
    # cue-ball centre at impact: on the path, 2R from the 1 ball
    al = np.linspace(0, L, 4000)
    dist = np.hypot(L - al, a * al + b0)
    j = int(np.argmin(np.abs(dist - 2 * FC.R) + (al > L) * 1e3))
    gh = (al[j], a * al[j] + b0)
    box = (max(0, ox - 420), max(0, cy - 150), min(1080, ox + 420), min(1920, oy + 290))
    Z = 1.0 if not small else 0.5
    im, ov, dr, Pm = canvas(fr, box, Z)
    w = 3 if not small else 2
    dashed(dr, Pm(*to_img(0, 0)), Pm(*to_img(L, 0)), fill=(255, 255, 255, 220), width=2, dash=10, gap=8)       # line of centres
    dr.line((*Pm(*to_img(0, b0)), *Pm(*to_img(gh[0], gh[1]))), fill=CUE, width=w)                             # cue-ball path
    gx, gy = to_img(*gh)
    rg = F * FC.R / (Pc + gh[0] * u1 + gh[1] * u2)[2] * 0.974
    ring(dr, Pm(gx, gy), rg * Z, outline=CUE, width=w)
    # 1 ball: measured direction and the pocket direction, 420 mm long
    for ang, col, wd in ((np.sign(s["pocket_deg"]) * REF, WHT, 2), (s.get("ob_dir"), GRN, w + 1)):
        if ang is None:
            continue
        t = np.radians(ang)
        p0, p1 = to_img(L, 0), to_img(L + 430 * np.cos(t), 430 * np.sin(t))
        if col is WHT:
            dashed(dr, Pm(*p0), Pm(*p1), fill=col, width=wd, dash=10, gap=8)
        else:
            dr.line((*Pm(*p0), *Pm(*p1)), fill=col, width=wd)
    err = abs(s["ob_dir"]) - REF   # + = thin (more cut than the made shots took)
    if not small:
        label(dr, (14, 14), f"Shot {n}: called {s['call']}", FB(28))
        label(dr, (14, 62), f"centres pass {abs(s['b_imp']):.1f} mm apart", FR(22))
        txt = f"1 ball went {abs(err):.1f}° {'thin' if err > 0 else 'thick'} of the made-shot line"
        label(dr, (14, im.size[1] - 16), txt, FB(23), anchor="ls")
    else:
        tag = f"{n}  {s['call']}"
        colr = dict(thin=(244, 114, 48), made=(0, 184, 148), thick=(37, 125, 224))[s["call"]]
        bb = dr.textbbox((9, 7), tag, font=FB(20))
        dr.rounded_rectangle((bb[0] - 6, bb[1] - 5, bb[2] + 6, bb[3] + 5), 5, fill=(*colr, 235))
        dr.text((9, 7), tag, font=FB(20), fill=(255, 255, 255))
        label(dr, (9, im.size[1] - 11), f"{abs(s['b_imp']):.1f} mm   {abs(err):.1f}° {'thin' if err > 0 else 'thick'}", FB(18), anchor="ls")
    if name:
        sz = save(im, ov, name, q=86)
        print("strobe", n, sz, "err", round(err, 1))
    return Image.alpha_composite(im, ov).convert("RGB")


def cut_sheet():
    tiles = [strobe_fig(n, None, small=True) for n in range(1, 11)]
    w, h = tiles[0].size
    h = min(t.size[1] for t in tiles)
    pad = 6
    sheet = Image.new("RGB", (5 * w + 6 * pad, 2 * h + 3 * pad), (17, 22, 23))
    for i, t in enumerate(tiles):
        sheet.paste(t.crop((0, 0, w, h)), (pad + (i % 5) * (w + pad), pad + (i // 5) * (h + pad)))
    sheet.save(OUT + "sheet_cut.jpg", quality=84, optimize=True)
    print("cut sheet", sheet.size)


def ft_fig(n, prefix):
    g = setup(n)
    s = SH[n]
    cx, cy, r = g["cb"]
    c = g["c"]
    fz = np.load(f"out/front/ft{n}.npz")
    Fr, LN = fz["F"], fz["LN"]
    pre = (Fr < c - 1) & np.isfinite(LN[:, 0])
    p0, q0 = np.median(LN[pre, 0]), np.median(LN[pre, 1])
    tt, bb, aa = np.array(s["ft_t"]), np.array(s["ft_b"]), np.array(s["ft_a"])
    frames = [("Last frame before contact", c - 1), ("33 ms after", c + 8), ("100 ms after", c + 24), ("250 ms after", c + 60)]
    Fm = grab(CLIPS[n - 1], [k for _, k in frames])
    box = (max(0, cx - 330), max(0, cy - r - 400), min(1080, cx + 330), min(1920, cy + r + 40))
    for j, (nm, k) in enumerate(frames, 1):
        im, ov, dr, Pm = canvas(Fm[k], box, 1.0)
        ya, yb = cy - r - 380, cy + r * 0.2
        dashed(dr, Pm(*line_xy(p0, q0, cy, ya)), Pm(*line_xy(p0, q0, cy, yb)), fill=(255, 255, 255, 240), width=3, dash=12, gap=9)
        i = int(np.argmin(np.abs(Fr - k)))
        txt = "white: where the cue pointed before contact"
        if k > c and np.isfinite(LN[i, 0]):
            dr.line((*Pm(*line_xy(LN[i, 0], LN[i, 1], cy, ya)), *Pm(*line_xy(LN[i, 0], LN[i, 1], cy, yb))), fill=CUE, width=4)
            ti = int(np.argmin(np.abs(tt - (k - c) / 240 * 1000)))
            db, da = bb[ti] - s["ft_b0"], aa[ti] - s["ft_a0"]
            txt = f"cue turned {abs(da):.1f}°, line {abs(db):.0f} mm to {'your right' if db > 0 else 'your left'}"
        if k <= c:
            ring(dr, Pm(cx, cy), r, outline=WHT, width=2)
        else:
            ring(dr, Pm(cx, cy), r, outline=(255, 255, 255, 120), width=1)
        label(dr, (14, 14), nm, FB(28))
        label(dr, (14, im.size[1] - 16), txt, FB(21), anchor="ls")
        sz = save(im, ov, f"{prefix}_{j}.jpg", q=85)
    print("ft", n, sz)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "addr":
        addr_fig(4, "front_addr_L.jpg")
        addr_fig(9, "front_addr_R.jpg")
    elif cmd == "eyes":
        eyes_fig(4, "front_eyes_L.jpg")
        eyes_fig(9, "front_eyes_R.jpg")
    elif cmd == "strobe":
        for n, nm in ((1, "strobe_thin"), (5, "strobe_made"), (3, "strobe_thick")):
            strobe_fig(n, nm + ".jpg")
    elif cmd == "sheet":
        cut_sheet()
    elif cmd == "ft":
        ft_fig(4, "ft_L")
        ft_fig(9, "ft_R")
