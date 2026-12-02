"""Rear-view figures: stance with forearm and feet, foot-placement overlay for the ten shots, forearm sheet,
and the room between the hand and the body (one labelled frame and all ten shots at their closest)."""
import json
import sys

import cv2
import numpy as np
from PIL import Image

import armroom
import rear
from figlib import *

R2 = {r["n"]: r for r in json.load(open("out/rear2.json"))}
RD = {r["n"]: r for r in json.load(open(OUT + "data.json"))["rear"]}
import paths
CL = paths.clips("rear")


def addr_real(n):
    """A real frame at the set position whose forearm fit works (the median frame can smear the arm)."""
    c = R2[n]["c"]
    F = grab(CL[n - 1], range(c - 320, c - 240, 8))
    for k in sorted(F):
        o = rear.measure(F[k])
        if o:
            return F[k], o
    return None, None


def soles(A):
    hsv = cv2.cvtColor(A, cv2.COLOR_BGR2HSV)
    msk = ((hsv[:, :, 2] > 158) & (hsv[:, :, 1] < 75)).astype(np.uint8)
    msk[:1150] = 0
    msk[:1260, 480:] = 0
    msk[:, 820:] = 0
    msk = cv2.morphologyEx(msk, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    msk = cv2.morphologyEx(msk, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    nl, lab, st, cen = cv2.connectedComponentsWithStats(msk)
    comps = sorted([(int(st[j, 4]), j) for j in range(1, nl) if st[j, 4] > 3000], reverse=True)[:2]
    comps = sorted(comps, key=lambda z: -cen[z[1]][1])
    out = []
    for area, j in comps:
        cs, _ = cv2.findContours((lab == j).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out.append((cv2.convexHull(max(cs, key=cv2.contourArea))[:, 0, :].astype(float), cen[j]))
    return out


def player_mask(A):
    hsv = cv2.cvtColor(A, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)
    pink = ((H >= 140) & (H <= 172) & (S > 70) & (V > 80))
    skin = ((H <= 22) & (S >= 45) & (S <= 190) & (V >= 105))
    m = (pink | skin).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    nl, lab, st, cen = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    for j in range(1, nl):
        if st[j, 4] > 20000:
            keep[lab == j] = 1
    return keep.astype(np.float32)


def stance(n=4, plain=False):
    A, o = addr_real(n)
    A2 = soften(A, player_mask(A), y_cut=640, sigma=10, feather=70)
    box = (0, 300, 1080, 1900)
    Z = 0.72
    im, ov, dr, Pm = canvas(A2, box, Z)
    ya, yb = o["topy"] + 10, o["wy"]
    xa = o["p0"] * (ya - rear.Y0) + o["p1"] + rear.X0
    xb = o["p0"] * (yb - rear.Y0) + o["p1"] + rear.X0
    dashed(dr, Pm(xa, ya), Pm(xa, yb + 40), fill=(255, 255, 255, 235), width=3, dash=11, gap=8)
    dr.line((*Pm(xa, ya), *Pm(xb, yb)), fill=CUE, width=5)
    dot(dr, Pm(xa, ya), r=8)
    ring(dr, Pm(o["hx"], o["hy"]), 13, outline=WHT, width=3)
    if not plain:
        label(dr, (Pm(xb, yb)[0] + 26, Pm(xb, yb)[1] - 50), f"forearm {abs(o['tilt']):.0f}° off plumb", FB(24), anchor="ls")
        label(dr, (Pm(xb, yb)[0] + 26, Pm(xb, yb)[1] - 14), "hand outside the elbow", FR(21), anchor="ls")
    for (ct, cen), nm in zip(soles(A), ("rear foot", "front foot")):
        pts = [Pm(x, y) for x, y in ct]
        dr.line(pts + [pts[0]], fill=BLU, width=3)
        if not plain:
            label(dr, (Pm(*cen)[0], Pm(0, ct[:, 1].min())[1] - 16), nm, FB(22), anchor="ms")
    if plain:
        return Image.alpha_composite(im, ov).convert("RGB")
    label(dr, (14, 14), f"Fast follow, shot {n}: set position from behind", FB(26))
    print("stance", n, save(im, ov, "rear_stance.jpg", q=85), round(o["tilt"], 1))


def feet():
    ref = cv2.imread("out/rear2/ref_addr.png")
    box = (40, 1290, 900, 1900)
    Z = 1.2
    dim = (ref.astype(np.float32) * 0.62).astype(np.uint8)
    im, ov, dr, Pm = canvas(dim, box, Z)
    cents = {"rear": [], "front": []}
    for n in range(1, 11):
        A = cv2.imread(f"out/rear2/addr{n}.jpg")
        ax, ay = R2[n]["a_leg"][:2]
        for (ct, cen), nm in zip(soles(A), ("rear", "front")):
            pts = [Pm(x - ax, y - ay) for x, y in ct]
            dr.line(pts + [pts[0]], fill=(255, 255, 255, 150), width=2)
            cents[nm].append((n, cen[0] - ax, cen[1] - ay))
    for nm, col in (("rear", CUE), ("front", BLU)):
        for n, x, y in cents[nm]:
            p = Pm(x, y)
            dot(dr, p, r=13, fill=col)
            dr.text(p, str(n), font=FB(15), fill=(20, 24, 28), anchor="mm")
    xs = np.array([c[1] for c in cents["rear"]])
    label(dr, (14, 14), "Sole outlines of all ten shots, lined up on the table leg", FB(25))
    label(dr, (14, im.size[1] - 16), "violet: rear foot centre    blue: front foot centre    numbers are shots", FR(21), anchor="ls")
    print("feet", save(im, ov, "rear_feet.jpg", q=85), "rear cx sd px", round(float(xs.std(ddof=1)), 1), {k: [(n, round(x), round(y)) for n, x, y in v] for k, v in cents.items()})


def sheet(TW=330, TH=400):
    pad = 6
    sh = Image.new("RGB", (5 * TW + 6 * pad, 2 * TH + 3 * pad), (17, 22, 23))
    for i, n in enumerate(range(1, 11)):
        A, o = addr_real(n)
        A2 = soften(A, player_mask(A), y_cut=640, sigma=10, feather=70)
        x0, y0 = int(o["ex"] - 260), int(o["topy"] - 60)
        box = (x0, y0, x0 + 560, y0 + int(560 * TH / TW))
        Z = TW / 560
        im, ov, dr, Pm = canvas(A2, box, Z)
        ya, yb = o["topy"] + 10, o["wy"]
        xa = o["p0"] * (ya - rear.Y0) + o["p1"] + rear.X0
        xb = o["p0"] * (yb - rear.Y0) + o["p1"] + rear.X0
        dashed(dr, Pm(xa, ya), Pm(xa, yb + 30), fill=(255, 255, 255, 235), width=2, dash=8, gap=6)
        dr.line((*Pm(xa, ya), *Pm(xb, yb)), fill=CUE, width=4)
        r = RD[n]
        label(dr, (9, 8), f"{n}  hit {r['hit']}", FB(20))
        label(dr, (9, TH - 11), f"{abs(r['tilt_addr']):.0f}° off plumb", FB(19), anchor="ls")
        sh.paste(Image.alpha_composite(im, ov).convert("RGB").resize((TW, TH)), (pad + (i % 5) * (TW + pad), pad + (i // 5) * (TH + pad)))
    sh.save(OUT + "sheet_rear.jpg", quality=84, optimize=True)
    print("rear sheet", sh.size)


def room_frame(n):
    """Shot n at the frame where its hand came closest to the trousers in the final stroke: frame, readings, row."""
    row = next(r for r in armroom.load("armroom.json") if r["n"] == n)
    c, mm, clip = armroom.shot(n)
    fr = grab(clip, [c + row["final_min_frame"]])[c + row["final_min_frame"]]
    o = armroom.measure(fr[armroom.Y0:armroom.Y1, armroom.X0:armroom.X1], mm)
    return soften(fr, player_mask(fr), y_cut=640, sigma=10, feather=70), o, row


def outlines(dr, Pm, o, width=3):
    """Shirt (white), trousers (blue) and hand (the main colour) outlines, and the line of nearest approach."""
    for name, col in (("shirt", WHT), ("trousers", BLU), ("hand", CUE)):
        cs, _ = cv2.findContours(o["masks"][name].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for ct in cs:
            if cv2.contourArea(ct) < 2000:
                continue
            pts = [Pm(x + armroom.X0, y + armroom.Y0) for x, y in ct[:, 0, :]]
            dr.line(pts + [pts[0]], fill=col, width=width)
    a = Pm(o["near_x"] + armroom.X0, o["near_y"] + armroom.Y0)
    b = Pm(o["far_x"] + armroom.X0, o["far_y"] + armroom.Y0)
    dr.line((*a, *b), fill=(255, 255, 255, 255), width=width)
    return a, b


def room(n=1):
    """One labelled frame: the hand at its closest to the trousers in the final stroke of shot n."""
    A, o, row = room_frame(n)
    hx, hy = o["hand_x"] + armroom.X0, o["hand_y"] + armroom.Y0
    box = (hx - 430, hy - 250, hx + 210, hy + 310)
    Z = 1.4
    im, ov, dr, Pm = canvas(A, box, Z)
    a, b = outlines(dr, Pm, o, width=4)
    label(dr, ((a[0] + b[0]) / 2, min(a[1], b[1]) - 14), f"{row['final_min']:.0f} mm", FB(26), anchor="ms")
    label(dr, (Pm(hx, 0)[0] + 96, Pm(0, hy)[1] - 30), "hand", FB(22), anchor="ls")
    label(dr, (b[0] - 150, b[1] + 120), "trousers: hip and thigh", FB(22), anchor="ms")
    label(dr, (Pm(hx - 250, 0)[0], Pm(0, hy - 120)[1]), "shirt", FB(22), anchor="ms")
    label(dr, (14, 14), f"Fast follow, shot {n}: the hand at its closest to the body", FB(26))
    label(dr, (14, im.size[1] - 16), f"{-row['final_min_ms']} ms before contact, from behind", FR(21), anchor="ls")
    print("room", n, save(im, ov, "rear_room.jpg", q=85), row)


def room_sheet(TW=330, TH=290):
    """All ten shots at the frame where the hand came closest to the trousers in the final stroke."""
    pad = 6
    sh = Image.new("RGB", (5 * TW + 6 * pad, 2 * TH + 3 * pad), (17, 22, 23))
    for i, n in enumerate(range(1, 11)):
        A, o, row = room_frame(n)
        hx, hy = o["hand_x"] + armroom.X0, o["hand_y"] + armroom.Y0
        x0, y0 = int(hx - 330), int(hy - 190)
        box = (x0, y0, x0 + 500, y0 + int(500 * TH / TW))
        im, ov, dr, Pm = canvas(A, box, TW / 500)
        outlines(dr, Pm, o, width=2)
        label(dr, (9, 8), f"{n}   {row['final_min']:.0f} mm", FB(20))
        label(dr, (9, TH - 11), f"{-row['final_min_ms']} ms before contact", FR(17), anchor="ls")
        sh.paste(Image.alpha_composite(im, ov).convert("RGB").resize((TW, TH)), (pad + (i % 5) * (TW + pad), pad + (i // 5) * (TH + pad)))
    sh.save(OUT + "sheet_room.jpg", quality=84, optimize=True)
    print("room sheet", sh.size)


if __name__ == "__main__":
    for cmd in sys.argv[1:]:
        dict(stance=stance, feet=feet, sheet=sheet, room=room, room_sheet=room_sheet)[cmd]()
