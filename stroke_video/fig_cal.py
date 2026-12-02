"""Calibration figures for the front camera: every ball in view with its fitted circle, and the cue-ball size check."""
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw

import paths
from figlib import *

B = {b["name"]: b for b in json.load(open("out/front/ballsize2.json"))}


def median_frame(n):
    """Median of 15 frames of cut clip n while the player is down on the shot (1.75 to 1.0 s before contact): the player's
    small movements drop out and every ball in view is sharp."""
    cap = cv2.VideoCapture(paths.clip("cut", n))
    c = int(np.load(f"out/front/{n}.npz")["c"])
    fr = []
    for k in range(c - 420, c - 240, 12):
        cap.set(1, k)
        fr.append(cap.read()[1])
    return np.median(np.stack(fr), 0).astype(np.uint8)


med = median_frame(2)
YH = -235.0
F_CAL = json.load(open("out/front_cal.json"))["F"]
ROLL = json.load(open("out/front_roll.json"))["roll_deg"]
alpha = B["1 ball"]["r"] / (B["1 ball"]["y"] - YH)
USE = ["cue ball", "1 ball", "t2 orange", "t3 red", "t3 orange"]

# ---- (a) full frame + zooms on the far balls
Z = 0.5
im, ov, dr, Pm = canvas(med, (0, 0, 1080, 1920), Z)
for nm in USE:
    b = B[nm]
    ring(dr, Pm(b["x"], b["y"]), max(6, b["r"] * Z + 3), outline=CUE, width=3)
label(dr, (14, 14), "Every ball the front camera can see", FB(22))
label(dr, Pm(B["cue ball"]["x"] + 95, B["cue ball"]["y"]), f"cue ball  r = {B['cue ball']['r']:.1f} px", FB(19), anchor="lm")
label(dr, Pm(B["1 ball"]["x"] + 125, B["1 ball"]["y"]), f"1 ball  r = {B['1 ball']['r']:.1f} px", FB(19), anchor="lm")
label(dr, (150, 62), "balls on the tables behind", FR(18), anchor="lm")
left = Image.alpha_composite(im, ov).convert("RGB")
tiles = []
for box, zz, names, ttl in (((0, 0, 300, 110), 1.8, ("t3 red", "t3 orange"), "Third table"), ((60, 100, 360, 240), 1.8, ("t2 orange",), "Second table")):
    im2, ov2, dr2, Pm2 = canvas(med, box, zz * 2)
    for nm in names:
        b = B[nm]
        ring(dr2, Pm2(b["x"], b["y"]), b["r"] * zz * 2, outline=CUE, width=3)
        pred = alpha * (b["y"] - YH)
        label(dr2, (Pm2(b["x"], b["y"])[0], Pm2(b["x"], b["y"] + b["r"])[1] + 14), f"r = {b['r']:.1f} px  (line: {pred:.1f})", FB(24), anchor="ma")
    label(dr2, (16, 14), ttl, FB(28))
    t = Image.alpha_composite(im2, ov2).convert("RGB")
    tiles.append(t.resize((540, int(t.size[1] * 540 / t.size[0])), Image.LANCZOS))
H = left.size[1]
sheet = Image.new("RGB", (540 + 8 + 540, H), (17, 22, 23))
sheet.paste(left, (0, 0))
y = 0
for t in tiles:
    sheet.paste(t, (548, y))
    y += t.size[1] + 8
# text panel under the zooms
dr = ImageDraw.Draw(sheet)
lines = ["One straight line fits them all:", "radius = 0.0557 x (row + 235)", "", "Row -235 is the horizon: the row where",
         "a ball on any of these tables would", "shrink to a point. It fixes the camera's", "tilt at 11.3 degrees.", "",
         "The spacing of the two spots (635 mm)", f"then fixes the focal length: {F_CAL:.0f} px.", "",
         "The head cushion's edge gives the", f"camera's roll: {abs(ROLL):.1f} degrees."]
yy = y + 26
for ln in lines:
    dr.text((566, yy), ln, font=FB(23) if ln.startswith("radius") else FR(22), fill=(231, 238, 238))
    yy += 34
sheet.save(OUT + "cal_front.jpg", quality=86, optimize=True)
print("cal", sheet.size, "alpha", round(alpha, 5), {nm: (round(B[nm]["r"], 2), round(alpha * (B[nm]["y"] - YH), 2)) for nm in USE})

# ---- (b) cue-ball size check
cb, ob = B["cue ball"], B["1 ball"]
out = []
for b, ttl, zz in ((cb, "Cue ball", 3.0), (ob, "1 ball", 3.0 * cb["r"] / ob["r"])):
    R_ = b["r"]
    box = (b["x"] - R_ * 1.45, b["y"] - R_ * 1.45, b["x"] + R_ * 1.45, b["y"] + R_ * 1.45)
    im2, ov2, dr2, Pm2 = canvas(med, box, zz)
    c = Pm2(b["x"], b["y"])
    ring(dr2, c, R_ * zz, outline=WHT, width=2)
    pred = alpha * (b["y"] - YH)
    if b is cb:
        n = 72
        for i in range(n):
            if i % 2 == 0:
                a0, a1 = 2 * np.pi * i / n, 2 * np.pi * (i + 1) / n
                dr2.line((c[0] + pred * zz * np.cos(a0), c[1] + pred * zz * np.sin(a0), c[0] + pred * zz * np.cos(a1), c[1] + pred * zz * np.sin(a1)), fill=CUE, width=3)
        label(dr2, (14, im2.size[1] - 52), f"white: fitted edge, r = {R_:.1f} px", FB(22), anchor="ls")
        label(dr2, (14, im2.size[1] - 16), f"violet: a 57.15 mm ball here, r = {pred:.1f} px", FB(22), anchor="ls")
    else:
        label(dr2, (14, im2.size[1] - 16), f"fitted edge, r = {R_:.1f} px (sets the scale)", FB(22), anchor="ls")
    label(dr2, (14, 14), ttl, FB(28))
    t = Image.alpha_composite(im2, ov2).convert("RGB")
    out.append(t.resize((640, 640), Image.LANCZOS))
sh = Image.new("RGB", (1288, 640), (17, 22, 23))
sh.paste(out[0], (0, 0))
sh.paste(out[1], (648, 0))
sh.save(OUT + "cb_size.jpg", quality=88, optimize=True)
print("cb size", sh.size, "ratio", round(cb["r"] / (alpha * (cb["y"] - YH)), 4))
