"""Every-shot sheets: one tile per shot at the last frame before contact, with the set line and the contact line.
Usage: python fig_sheets.py side   (six side-view blocks)

In a run with the reading of contact_height.py (the default, settings.CONTACT_READING) the tile shows the last frame taken
before the contact time, which on 28 of the 70 shots of 2026-11-28 is one frame earlier than the frame before the ball
has moved, and the contact line is drawn through the height that reading gives. A shot whose line cannot be trusted
gets a dashed line at the height that line gives, and "hit not trusted" in its label."""
import json
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

import contact_height
import paths
import routine2 as R2
import settings
from figlib import *

M = R2.meta()
RJ = {(r["block"], r["n"]): r for r in json.load(open("out/routine.json"))}
D = json.load(open(OUT + "data.json"))
HT = {}
HU = {}     # shots whose line at contact cannot be trusted: the height that line gives (runs with the reading of contact_height.py)
for s in D["shots"]:
    HT[("stop", s["n"])] = (s["addr"], s["contact"])
    HU[("stop", s["n"])] = s.get("contact_untrusted")
for nm, key in (("Side-pocket stop", "dstop"), ("Side-pocket follow", "dfollow"), ("Side-pocket draw", "ddraw"), ("Long draw", "adraw"), ("Slow follow", "afollow")):
    for s in D["types"][nm]:
        HT[(key, s["n"])] = (s["addr"], s["contact"])
        HU[(key, s["n"])] = s.get("contact_untrusted")
BEFORE_HIT = settings.CONTACT_READING == "before_hit"
SAVED = {(q.block, q.n): q for q in contact_height.saved_shots(paths.OUT)} if BEFORE_HIT else {}     # each shot's contact time and heights
COLS = dict(forward=(244, 114, 48), stopped=(0, 184, 148), back=(37, 125, 224))


def hstr(v):
    if v is None or not np.isfinite(v):
        return "not measured"
    if abs(v) < 0.05:
        return "on centre"
    return f"{abs(v):.1f} {'low' if v > 0 else 'high'}"


def side_sheet(block, ncol=5, TW=372, TH=214):
    ns = sorted(n for (b, n) in JOBS if b == block)
    rows = int(np.ceil(len(ns) / ncol))
    pad = 6
    sheet = Image.new("RGB", (ncol * TW + (ncol + 1) * pad, rows * TH + (rows + 1) * pad), (17, 22, 23))
    chk = []
    for i, n in enumerate(ns):
        m = M[(block, n)]
        c = int(m["c"])
        bx, by, rr = m["ball"]
        d = side_track(block, n)
        L = d["line"]
        r = RJ.get((block, n), {})
        ks = c + r["k_start"] if "k_start" in r else c - 200
        k0 = max(ks - 150, c + r["k_set0"]) if "k_set0" in r else ks - 100
        seg = L[max(0, k0):ks + 1]
        aA, bA = np.nanmedian(seg[:, 0]), np.nanmedian(seg[:, 1])
        kk = np.arange(c - 8, c)
        g = np.isfinite(L[kk, 0])
        if g.sum() >= 4:
            aC = np.polyval(np.polyfit(kk[g], L[kk, 0][g], 1), c - 0.5)
            bC = np.polyval(np.polyfit(kk[g], L[kk, 1][g], 1), c - 0.5)
        else:
            aC, bC = np.nanmedian(L[c - 6:c, 0]), np.nanmedian(L[c - 6:c, 1])
        sa, sc = HT.get((block, n), (None, None))
        su = HU.get((block, n))                      # the height of a line that cannot be trusted, else None
        show = c - 1                                 # the frame in the tile
        if BEFORE_HIT:
            q = SAVED[(block, n)]
            show = contact_height.last_frame_before(q.cs)
            below = sc if sc is not None else su     # the height the run saved, or the height of the line that cannot be trusted
            at_contact = None if below is None else contact_height.line_at_contact(L, q.h, c, q.cs, (bx, by), rr / 28.575, below)
            aC, bC = (np.nan, np.nan) if at_contact is None else at_contact
        fr = grab(JOBS[(block, n)][2], [show])[show]
        box = (bx - 5.4 * rr, by - 2.25 * rr, bx + 1.75 * rr, by + 1.85 * rr)
        Z = TW / (box[2] - box[0])
        x0, y0 = int(box[0]), int(box[1])
        x1, y1 = x0 + int(round(TW / Z)), y0 + int(round(TH / Z))
        x0c, y0c, x1c, y1c = max(0, x0), max(0, y0), min(fr.shape[1], x1), min(fr.shape[0], y1)
        cropf = np.full((y1 - y0, x1 - x0, 3), 20, np.uint8)
        cropf[y0c - y0:y1c - y0, x0c - x0:x1c - x0] = fr[y0c:y1c, x0c:x1c]
        im = Image.fromarray(cv2.cvtColor(cv2.resize(cropf, (TW, TH), interpolation=cv2.INTER_LANCZOS4), cv2.COLOR_BGR2RGB)).convert("RGBA")
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        Pm = lambda x, y: ((x - x0) * Z, (y - y0) * Z)
        cx, cy = Pm(bx, by)
        ring(dr, (cx, cy), rr * Z, outline=(255, 255, 255, 220), width=2)
        dr.line((cx - rr * Z - 10, cy, cx + rr * Z + 10, cy), fill=(255, 255, 255, 170), width=1)
        hA = hC = None
        if np.isfinite(aA):
            dashed(dr, Pm(x0, aA * x0 + bA), Pm(bx + rr, aA * (bx + rr) + bA), fill=(255, 255, 255, 235), width=2, dash=9, gap=7)
            hA = ((aA * bx + bA) - by) / np.hypot(aA, 1) / rr * 28.575
        if np.isfinite(aC) and sc is not None:
            dr.line((*Pm(x0, aC * x0 + bC), *Pm(bx + rr, aC * (bx + rr) + bC)), fill=CUE, width=3)
            dot(dr, Pm(bx, aC * bx + bC), r=6)
            hC = ((aC * bx + bC) - by) / np.hypot(aC, 1) / rr * 28.575
        elif np.isfinite(aC) and su is not None:      # a line that cannot be trusted: dashed, and no dot on the ball
            dashed(dr, Pm(x0, aC * x0 + bC), Pm(bx + rr, aC * (bx + rr) + bC), fill=CUE, width=3, dash=5, gap=6)
        chk.append((n, None if hA is None else round(float(hA), 1), sa, None if hC is None else round(float(hC), 1), sc))
        call = m["call"]
        grp = {"forward": "forward", "stun": "stopped", "dead": "stopped", "almost dead": "stopped", "back": "back"}.get(call)
        tag = f"{n}  {call}"
        b = dr.textbbox((10, 8), tag, font=FB(21))
        dr.rounded_rectangle((b[0] - 6, b[1] - 5, b[2] + 6, b[3] + 5), 5, fill=(*(COLS[grp] if grp else (20, 24, 28)), 235))
        dr.text((10, 8), tag, font=FB(21), fill=(255, 255, 255))
        if sc is not None:
            txt = f"set {hstr(sa)}   hit {hstr(sc)}"
        elif su is not None:
            txt = f"set {hstr(sa)}   hit not trusted"
        else:
            txt = "not measured (camera zoomed)"
        label(dr, (10, TH - 12), txt, FB(19), anchor="ls")
        tile = Image.alpha_composite(im, ov).convert("RGB")
        sheet.paste(tile, (pad + (i % ncol) * (TW + pad), pad + (i // ncol) * (TH + pad)))
    sheet.save(OUT + f"sheet_{block}.jpg", quality=84, optimize=True)
    print(block, sheet.size, "(n, line addr, stored addr, line contact, stored contact):", chk)


if __name__ == "__main__":
    if sys.argv[1] == "side":
        for b in (sys.argv[2:] or BLOCKS):
            side_sheet(b)
