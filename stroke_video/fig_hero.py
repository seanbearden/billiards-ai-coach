"""Hero composite: one frame from each of the four camera positions with its tracked overlay."""
import numpy as np
from PIL import Image, ImageDraw

import fig_front
import fig_rear
import fig_side
from figlib import *


def fit(im, w, h, fx=0.5, fy=0.5):
    """Scale and crop to w x h keeping the focus point (fractions of the source) in view."""
    s = max(w / im.size[0], h / im.size[1])
    im = im.resize((int(round(im.size[0] * s)), int(round(im.size[1] * s))), Image.LANCZOS)
    x0 = int(np.clip(fx * im.size[0] - w / 2, 0, im.size[0] - w))
    y0 = int(np.clip(fy * im.size[1] - h / 2, 0, im.size[1] - h))
    return im.crop((x0, y0, x0 + w, y0 + h))


def tag(im, letter, txt):
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    b = dr.textbbox((16, 14), letter, font=FB(30))
    dr.rounded_rectangle((b[0] - 9, b[1] - 7, b[2] + 9, b[3] + 7), 6, fill=(255, 196, 0, 255))
    dr.text((16, 14), letter, font=FB(30), fill=(20, 24, 28))
    label(dr, (b[2] + 22, 17), txt, FB(24))
    return Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")


G = 8
LW, LH, PW = 1180, 520, 402
PH = 2 * LH + G
a = tag(fit(fig_side.hero_side("stop", 8, None), LW, LH, 0.5, 0.45), "A", "side, long shots: tip height, speed, arm")
d = tag(fit(fig_side.hero_side("ddraw", 5, None), LW, LH, 0.55, 0.5), "D", "side, side-pocket shots: stance, elbow, head")
b = tag(fit(fig_rear.stance(4, plain=True), PW, PH, 0.36, 0.42), "B", "behind: forearm, feet")
c = tag(fit(fig_front.addr_fig(4, None, plain=True), PW, PH, 0.52, 0.5), "C", "in front: aim, eyes")
W = LW + 2 * PW + 2 * G
hero = Image.new("RGB", (W, PH), (17, 22, 23))
hero.paste(a, (0, 0))
hero.paste(d, (0, LH + G))
hero.paste(b, (LW + G, 0))
hero.paste(c, (LW + G + PW + G, 0))
hero.save(OUT + "hero.jpg", quality=86, optimize=True)
print("hero", hero.size)
