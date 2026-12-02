"""Figure: where the cue's line meets the ball at the set position and in the last frame before contact, side-pocket
stop 6. Writes fig_dstop_1.jpg and fig_dstop_2.jpg in the report folder. Reads out/dstop.json and out/dstop/6.npz.

In a run with the reading of contact_height.py (the default, settings.CONTACT_READING) the second picture shows the last
frame taken before the contact time, with the cue's line as that reading gives it at the contact time, and the height
printed is the shot's contact height.

Usage: python fig_dstop.py
"""
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import contact_height
import paths
import settings
from palette import CUE

FB = lambda z: ImageFont.truetype(paths.fonts()[0], z)


def label(dr, xy, txt, font, anchor="la"):
    b = dr.textbbox(xy, txt, font=font, anchor=anchor)
    dr.rounded_rectangle((b[0] - 6, b[1] - 6, b[2] + 6, b[3] + 6), 5, fill=(20, 24, 28, 215))
    dr.text(xy, txt, font=font, fill=(255, 255, 255), anchor=anchor)


N = 6
s = json.load(open("out/dstop.json"))[N - 1]
c = s["c"]
bx, by, r = s["ball"]
L = np.load(f"out/dstop/{N}.npz")["line"]
klast, at_contact = c - 1, None           # the frame of the second picture; with the reading of contact_height.py also the line at the contact time
if settings.CONTACT_READING == "before_hit":
    q = [x for x in contact_height.saved_shots(paths.OUT) if (x.block, x.n) == ("dstop", N)][0]
    if s["contact"] is None:
        raise SystemExit(f"side-pocket stop {N}, the example of this figure, has no trusted contact height: choose another shot")
    klast = contact_height.last_frame_before(q.cs)
    at_contact = contact_height.line_at_contact(L, q.h, c, q.cs, (bx, by), 1 / s["mm"], s["contact"])
cap = cv2.VideoCapture(paths.clip("dstop", N))
cap.set(1, c - 300)
for k in range(c - 300, c):
    ok, fr = cap.read()
    if k == c - 260:
        fa = fr.copy()
    if k == klast:
        fc = fr.copy()
tiles = []
for name, frm, k in (("Address", fa, c - 260), ("Last frame before contact", fc, klast)):
    if name == "Address":
        a, b = float(np.nanmedian(L[k - 5:k + 6, 0])), float(np.nanmedian(L[k - 5:k + 6, 1]))
    elif at_contact:
        a, b = at_contact
    else:
        kk = np.arange(c - 8, c)
        ok = np.isfinite(L[kk, 0])
        a = np.polyval(np.polyfit(kk[ok], L[kk, 0][ok], 1), k)
        b = np.polyval(np.polyfit(kk[ok], L[kk, 1][ok], 1), k)
    Z = 5
    x0, y0 = int(bx - 170), int(by - 60)
    W, H = 260, 120
    im = Image.fromarray(cv2.cvtColor(cv2.resize(frm[y0:y0 + H, x0:x0 + W], None, fx=Z, fy=Z, interpolation=cv2.INTER_LANCZOS4), cv2.COLOR_BGR2RGB)).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    P = lambda x, y: ((x - x0) * Z, (y - y0) * Z)
    cx, cy = P(bx, by)
    rr = r * Z
    dr.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=(255, 255, 255, 230), width=2)
    dr.line((cx - rr - 14, cy, cx + rr + 14, cy), fill=(255, 255, 255, 200), width=1)
    dr.line((cx, cy - rr - 14, cx, cy + rr + 14), fill=(255, 255, 255, 200), width=1)
    xe = bx - r - 2
    dr.line((*P(x0, a * x0 + b), *P(xe, a * xe + b)), fill=CUE, width=3)
    for t in np.arange(xe, bx + r + 8, 5):
        dr.line((*P(t, a * t + b), *P(t + 2.5, a * (t + 2.5) + b)), fill=CUE, width=3)
    yh = a * bx + b
    px, py = P(bx, yh)
    dr.ellipse((px - 7, py - 7, px + 7, py + 7), fill=CUE, outline=(20, 24, 28, 255), width=2)
    hmm = (yh - by) / np.hypot(a, 1) * s["mm"]
    label(dr, (18, 18), name, FB(44))
    label(dr, (18, H * Z - 22), f"Cue line meets the ball {abs(hmm):.1f} mm {'below' if hmm > 0 else 'above'} centre", FB(40), anchor="ls")
    tiles.append(Image.alpha_composite(im, ov).convert("RGB"))
    tiles[-1].save(paths.REPORT + f"fig_dstop_{len(tiles)}.jpg", quality=88)
    print(name, round(float(hmm), 1))
