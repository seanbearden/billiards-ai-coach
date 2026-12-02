"""Report figures for the grip section (section 08). Everything is drawn in the cue's own frame: each picture is turned
so the cue is level and shifted (and stretched by the fraction of a percent the registration found) so the cue's own
marks sit at the same place in every tile. What moves between tiles is then the hand, not the cue.

  fig_grip_1..4.jpg        long stop: set, top of the backswing, last frame before contact, 60 ms after. Hand line
                           (middle of the fingers on the cue to the middle of the wrist), forearm line, and the same two
                           lines at the set position as dashes, so the angles can be read off the picture.
  fig_grip_strip_<b>.jpg   six thin strips of the cue under the fingers, stacked on one clock, lined up on the cue's marks:
                           the dashed line is where the front of the fingers sat at set, the solid tick where it is now.
  fig_grip_kymo_a.jpg      the on-axis colour of the cue line, one row per frame, as filmed: the whole stroke as one picture
  fig_grip_kymo_b.jpg      the same rows lined up on the cue's marks: the cue's marks run straight down, the fingers wander

Usage: python fig_grip.py            all figures
       python fig_grip.py tiles|strips|kymo
Needs out/grip/<block>_<n>.npz (grip.py), out/routine.json and the clips listed in out/side_jobs.json.
"""
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

import figlib as FL
import grip as GP
import grip_sum as GS

TILE_SHOT = ("stop", 5)                      # the same shot as the arm figure in section 04
STRIP_SHOTS = [("stop", 5), ("ddraw", 5)]    # a typical long stop, and the shot type with the most travel
KYMO_SHOT = ("stop", 5)
FPS = 240.0
SET_DASH = (255, 255, 255, 235)


def load(block, n):
    o = GS.shot(block, n, want_series=False, want_geom=True)
    g = o["geom"]
    g["bend"] = g["dphi"] - g["theta"]
    with np.errstate(all="ignore"):
        g["fx"] = g["x0"] + (g["xf"] - g["x0"] - g["d"]) / (1 + g["e"])       # front finger edge, cue-fixed px
        g["fx_set"] = float(np.nanmedian(g["fx"][g["setw"]]))
        g["gu_set"] = float(np.nanmedian(g["g_u"][g["setw"]]))
        g["wu_set"], g["wh_set"] = float(np.nanmedian(g["wu"][g["setw"]])), float(np.nanmedian(g["wh"][g["setw"]]))
        g["f0_set"], g["f1_set"] = float(np.nanmedian(g["f0"][g["setw"]])), float(np.nanmedian(g["f1"][g["setw"]]))
    # The measured edge is where the colour along the cue is half-way between skin and wrap. The finger's own edge is
    # in shadow, so that point lies a few millimetres inside the outline the eye sees. For the pictures both marks (set
    # position and current frame) are moved out by the same amount: the distance, in the still set frames, from the
    # half-way point to where the colour has fallen to a tenth of the skin's level. Travel is a difference, so it is
    # unchanged; the marks then sit on the visible outline.
    z = np.load(f"{GS.DIR}/{block}_{n}.npz")
    offs = []
    for i in np.flatnonzero(g["setw"])[::4]:
        xf = g["xf"][i]
        if not np.isfinite(xf):
            continue
        P = GS.linear(z["prof"][i])
        rb = P[:, 2] - P[:, 0]
        j = int(round(xf))
        hi, lo = np.median(rb[j - 14:j - 7]), np.median(rb[j + 9:j + 15])
        lvl = lo + 0.1 * (hi - lo)
        for jj in range(j, j + 12):
            if rb[jj] >= lvl > rb[jj + 1]:
                offs.append(jj + (rb[jj] - lvl) / (rb[jj] - rb[jj + 1]) - xf)
                break
    g["edge_off"] = float(np.median(offs)) if offs else 0.0
    g["fx_show"], g["fx_set_show"] = g["fx"] + g["edge_off"], g["fx_set"] + g["edge_off"]
    return o, g


def frames_of(g):
    """The instants shown: index into the shot's frames."""
    k, sub, kt = g["k"], g["sub"], g["k_top"]
    at = lambda kk: int(np.flatnonzero(k == int(kk))[0])
    fwd = (k >= kt) & (k <= sub - 2) & np.isfinite(g["F"])
    i_peak = int(np.flatnonzero(fwd)[np.argmax(g["F"][fwd])])
    last = int(np.floor(sub))
    return dict(set=int(g["i_ref"]), top=at(kt), peak=i_peak, con=at(last), p8=at(last + 2), p60=at(round(sub + 14)), p80=at(round(sub + 19)))


def cue_fixed(cap, c, g, i, box, Z):
    """Frame i warped into cue-fixed coordinates. box = (u0, u1, h0, h1) in strip px (u along the cue, h above the axis).
    Returns the BGR tile and P(u, h) -> tile pixel."""
    u0, u1, h0, h1 = box
    d, e, x0 = float(g["d"][i]), float(g["e"][i]), float(g["x0"])
    cap.set(1, c + int(g["k"][i]))
    ok, fr = cap.read()
    C = GP.strip(fr, float(g["a"][i]), float(g["b"][i]))
    # cue-fixed u -> strip x = x0 + d + (u - x0)(1 + e); tile x = Z (u - u0)
    M = np.float32([[Z / (1 + e), 0, -Z * (u0 - x0) - Z * (x0 + d) / (1 + e)], [0, Z, -Z * (GP.H1 - h1)]])
    t = cv2.warpAffine(C, M, (int(round(Z * (u1 - u0))), int(round(Z * (h1 - h0)))), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return t, (lambda u, h: (Z * (u - u0), Z * (h1 - h)))


def rgba(t):
    im = Image.fromarray(cv2.cvtColor(t, cv2.COLOR_BGR2RGB)).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    return im, ov, ImageDraw.Draw(ov)


def sgn(v, nd=0, unit="°"):
    s = f"{abs(v):.{nd}f}"
    if float(s) == 0:
        return f"0{unit}"
    return ("+" if v > 0 else "−") + s + unit


# ---------------------------------------------------------------- 1. hand and forearm lines on four frames

def tiles():
    block, n = TILE_SHOT
    o, g = load(block, n)
    K = o["K"]
    j = GP.J[(block, n)]
    cap = cv2.VideoCapture(j[2])
    F = frames_of(g)
    x0 = g["x0"]
    box = (x0 - 240 * K, x0 + 140 * K, -30 * K, 255 * K)
    Z = 1000.0 / (box[1] - box[0])
    names = [("set", "Set position"), ("top", "Top of the backswing"), ("con", "Last frame before contact"), ("p60", "60 ms after contact")]
    for q, (key, title) in enumerate(names, 1):
        i = F[key]
        t, P = cue_fixed(cap, j[3], g, i, box, Z)
        im, ov, dr = rgba(t)
        # cue axis
        dr.line((*P(box[0], 0), *P(box[1], 0)), fill=FL.CUE, width=2)
        # the set position of both lines, dashed
        ha_s, hb_s = g["wh_set"] + 22 * K, min(g["wh_set"] + 152 * K, box[3] - 6 * K)
        if key != "set":
            FL.dashed(dr, P(g["gu_set"], 0), P(g["wu_set"], g["wh_set"]), fill=(255, 255, 255, 215), width=3, dash=10, gap=8)
            FL.dashed(dr, P(g["f0_set"] * ha_s + g["f1_set"], ha_s), P(g["f0_set"] * hb_s + g["f1_set"], hb_s), fill=(255, 255, 255, 215), width=3, dash=10, gap=8)
        # where the front of the fingers sat at set, and where it is now
        FL.dashed(dr, P(g["fx_set_show"], -24 * K), P(g["fx_set_show"], 40 * K), fill=SET_DASH, width=3, dash=7, gap=6)
        if np.isfinite(g["fx_show"][i]) and key != "set":
            dr.line((*P(g["fx_show"][i], -24 * K), *P(g["fx_show"][i], 40 * K)), fill=FL.CUE, width=4)
        # hand line and forearm line
        gu, wu, wh = g["g_u"][i], g["wu"][i], g["wh"][i]
        ha, hb = wh + 22 * K, min(wh + 152 * K, box[3] - 6 * K)
        fa, fb = P(g["f0"][i] * ha + g["f1"][i], ha), P(g["f0"][i] * hb + g["f1"][i], hb)
        dr.line((*P(wu, wh), *fa), fill=(255, 255, 255, 150), width=2)
        dr.line((*fa, *fb), fill=FL.WHT, width=6)
        dr.line((*P(gu, 0), *P(wu, wh)), fill=FL.PNK, width=6)
        FL.dot(dr, P(gu, 0), r=8, fill=FL.PNK)
        FL.dot(dr, P(wu, wh), r=8, fill=FL.WHT)
        # in-picture names on the first tile only; the numbers go in a footer so nothing covers the hand or the cue
        if key == "set":
            FL.label(dr, (P(wu, wh)[0] + 18, P(wu, wh)[1] - 14), "wrist", FL.FR(21))
            FL.label(dr, (P(gu, 0)[0] - 18, P(gu, 0)[1] + 34), "middle of the fingers", FL.FR(21), anchor="ra")
            FL.label(dr, (fb[0] + 20, fb[1] + 30), "forearm line", FL.FR(21))
            FL.label(dr, (P(g["fx_set_show"], 0)[0] + 14, P(g["fx_set_show"], 40 * K)[1] - 26), "front of the fingers at set", FL.FR(21))
            lines = [title, "the reference: angles and finger position are counted from here"]
        else:
            lines = [f"{title}  ({g['t'][i]:+.0f} ms)".replace("-", "−"),
                     f"forearm {sgn(g['dphi'][i])}   ·   hand {sgn(g['theta'][i])}   ·   wrist {sgn(g['bend'][i])}   ·   fingers {sgn(g['sf'][i], 0, ' mm')} on the cue"]
        W, H = im.size
        FOOT = 92
        full = Image.new("RGBA", (W, H + FOOT), FL.DARK)
        full.paste(Image.alpha_composite(im, ov), (0, 0))
        d2 = ImageDraw.Draw(full)
        d2.text((18, H + 12), lines[0], font=FL.FB(25), fill=(255, 255, 255))
        d2.text((18, H + 50), lines[1], font=FL.FR(22), fill=(214, 220, 226))
        full.convert("RGB").save(FL.OUT + f"fig_grip_{q}.jpg", quality=86, optimize=True)
        print(f"fig_grip_{q}.jpg", key, "t", round(float(g["t"][i]), 1), "forearm", round(float(g["dphi"][i]), 1), "hand", round(float(g["theta"][i]), 1),
              "wrist", round(float(g["bend"][i]), 1), "fingers", round(float(g["sf"][i]), 1), full.size)


# ---------------------------------------------------------------- 2. the cue under the fingers, six instants

def strips():
    for block, n in STRIP_SHOTS:
        o, g = load(block, n)
        K = o["K"]
        j = GP.J[(block, n)]
        cap = cv2.VideoCapture(j[2])
        F = frames_of(g)
        x0 = g["x0"]
        box = (x0 - 150 * K, x0 + 110 * K, -30 * K, 38 * K)
        Z = 1000.0 / (box[1] - box[0])
        names = [("set", "set position"), ("top", "top of the backswing"), ("peak", "hardest push"), ("con", "last frame before contact"), ("p8", "just after contact"),
                 ("p80", "80 ms after")]
        rows, info = [], []
        for key, title in names:
            i = F[key]
            t, P = cue_fixed(cap, j[3], g, i, box, Z)
            rows.append(t)
            info.append((key, title, i, P))
        hgt, gap = rows[0].shape[0], 8
        canvas = np.full((len(rows) * hgt + (len(rows) - 1) * gap, rows[0].shape[1], 3), 24, np.uint8)
        for r, t in enumerate(rows):
            canvas[r * (hgt + gap):r * (hgt + gap) + hgt] = t
        im, ov, dr = rgba(canvas)
        xs = Z * (g["fx_set_show"] - box[0])
        FL.dashed(dr, (xs, 0), (xs, canvas.shape[0]), fill=SET_DASH, width=3, dash=9, gap=7)
        for r, (key, title, i, P) in enumerate(info):
            y0 = r * (hgt + gap)
            sf = float(g["sf"][i])
            txt = title if key == "set" else f"{title}  ({g['t'][i]:+.0f} ms)".replace("-", "−")
            FL.label(dr, (14, y0 + 12), txt, FL.FB(22))
            if key != "set" and np.isfinite(g["fx_show"][i]):
                xe = Z * (g["fx_show"][i] - box[0])
                dr.line((xe, y0 + 6, xe, y0 + hgt - 6), fill=FL.CUE, width=4)
                FL.label(dr, (canvas.shape[1] - 14, y0 + 12), f"fingers {sgn(sf, 0, ' mm')}", FL.FB(22), fill=FL.CUE_TEXT, anchor="ra")
                if key == "peak":
                    FL.label(dr, (canvas.shape[1] - 14, y0 + 48), f"{g['F'][i]:.0f} N along the cue", FL.FR(20), anchor="ra")
            print(f"fig_grip_strip_{block}.jpg", key, "t", round(float(g["t"][i]), 1), "fingers", round(sf, 1), "F", round(float(g["F"][i]), 1) if np.isfinite(g["F"][i]) else None)
        print(FL.save(im, ov, f"fig_grip_strip_{block}.jpg", q=88))


# ---------------------------------------------------------------- 3. the stroke as one picture

def kymo():
    block, n = KYMO_SHOT
    o, g = load(block, n)
    K, mm = o["K"], o["mm"]
    z = np.load(f"{GS.DIR}/{block}_{n}.npz")
    prof, k, t = z["prof"], g["k"], g["t"]
    sel = np.flatnonzero((k >= g["k_start"] - 45) & (t <= 330))
    ROW = 4                                                    # screen pixels per frame
    x0 = g["x0"]
    xf = g["xf"]

    def stack(rows, width):
        img = cv2.resize(np.array(rows, np.uint8), (width, len(rows) * ROW), interpolation=cv2.INTER_LINEAR)
        return cv2.GaussianBlur(img, (0, 0), 0.6)

    def time_axis(dr, W, H):
        y_of = lambda ms: (np.interp(ms, t[sel], np.arange(len(sel))) + 0.5) * ROW
        for ms in (-600, -400, -200, 200):
            if t[sel][0] < ms < t[sel][-1]:
                dr.line((0, y_of(ms), 16, y_of(ms)), fill=(255, 255, 255, 230), width=2)
                FL.label(dr, (24, y_of(ms)), f"{ms:+d} ms".replace("-", "−"), FL.FR(19), anchor="lm", pad=4)
        yc = y_of(0.0)
        FL.dashed(dr, (0, yc), (W, yc), fill=(255, 255, 255, 220), width=2, dash=10, gap=8)
        FL.label(dr, (24, yc - 18), "contact", FL.FB(21), anchor="lm", pad=4)
        return y_of

    # (a) as filmed: columns are places along the cue line in the picture
    lo = np.nanmin(xf[sel]) - 150 * K
    hi = np.nanmax(xf[sel]) + 130 * K
    lo, hi = max(0, int(lo)), min(prof.shape[1] - 1, int(hi))
    A = stack([prof[i, lo:hi + 1] for i in sel], 1000)
    im, ov, dr = rgba(A)
    y_of = time_axis(dr, *im.size)
    sx = 1000.0 / (hi - lo + 1)
    i_top = int(np.flatnonzero(k == g["k_top"])[0])
    FL.label(dr, (sx * (xf[i_top] - lo) + 26, y_of(t[i_top])), "top of the backswing", FL.FR(19), anchor="lm", pad=4)
    i_s = int(g["i_ref"])
    FL.label(dr, (sx * (xf[i_s] - 48 * K - lo), 16), "your fingers", FL.FB(20), anchor="ma", pad=4)
    FL.label(dr, (sx * (xf[i_s] + 22 * K - lo) + 6, 54), "wrap", FL.FR(19), anchor="la", pad=4)
    W, H = im.size
    FL.label(dr, (W - 16, y_of(-330.0)), "backswing", FL.FR(19), anchor="rm", pad=4)
    FL.label(dr, (W - 16, y_of(-45.0)), "forward stroke", FL.FR(19), anchor="rm", pad=4)
    FL.label(dr, (W - 16, y_of(120.0)), "follow-through", FL.FR(19), anchor="rm", pad=4)
    bar = 100.0 / mm * sx                                      # 100 mm along the cue
    dr.line((W - 30 - bar, H - 26, W - 30, H - 26), fill=(255, 255, 255, 240), width=4)
    FL.label(dr, (W - 30 - bar / 2, H - 40), "100 mm along the cue", FL.FR(18), anchor="ms", pad=4)
    print("fig_grip_kymo_a.jpg", FL.save(im, ov, "fig_grip_kymo_a.jpg", q=88))

    # (b) the same rows lined up on the cue's own marks
    u0, u1 = x0 - 150 * K, x0 + 110 * K
    uu = np.linspace(u0, u1, 1000)
    rows, good = [], []
    xs = np.arange(prof.shape[1], dtype=np.float64)
    d, e = g["d"].copy(), g["e"].copy()
    ok = np.isfinite(d)
    d[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), d[ok])
    e[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), e[ok])
    for i in sel:
        x = x0 + d[i] + (uu - x0) * (1 + e[i])
        rows.append(np.stack([np.interp(x, xs, prof[i, :, ch].astype(np.float64)) for ch in range(3)], axis=1))
        good.append(ok[i])
    B = stack(rows, 1000)
    im, ov, dr = rgba(B)
    y_of = time_axis(dr, *im.size)
    Zb = 1000.0 / (u1 - u0)
    xset = Zb * (g["fx_set_show"] - u0)
    FL.dashed(dr, (xset, 0), (xset, im.size[1]), fill=SET_DASH, width=3, dash=9, gap=7)
    # the measured front edge of the fingers
    pts = [(Zb * (g["fx_show"][i] - u0), (r + 0.5) * ROW) for r, i in enumerate(sel) if np.isfinite(g["fx_show"][i])]
    dr.line(pts, fill=FL.CUE, width=3, joint="curve")
    F = frames_of(g)
    for key, dx in (("con", 16), ("p80", 16)):
        i = F[key]
        FL.label(dr, (Zb * (g["fx_show"][i] - u0) + dx, y_of(t[i]) + (20 if key == "con" else 0)), f"{sgn(float(g['sf'][i]), 0, ' mm')}", FL.FB(20), fill=FL.CUE_TEXT, anchor="lm", pad=4)
    FL.label(dr, (Zb * (g["gu_set"] - u0), 16), "your fingers", FL.FB(20), anchor="ma", pad=4)
    FL.label(dr, (xset + 14, 54), "front of the fingers at set", FL.FR(19), anchor="la", pad=4)
    W, H = im.size
    bar = 20.0 / mm * Zb                                       # 20 mm along the cue
    dr.line((W - 30 - bar, H - 26, W - 30, H - 26), fill=(255, 255, 255, 240), width=4)
    FL.label(dr, (W - 30 - bar / 2, H - 40), "20 mm", FL.FR(18), anchor="ms", pad=4)
    # the blue tape band: the brightest blue column of the set rows
    set_rows = [r for r, i in enumerate(sel) if g["setw"][i]]
    if set_rows:
        ref = B[int(np.median(set_rows)) * ROW].astype(np.int32)
        blue = ref[:, 0] - (ref[:, 1] + ref[:, 2]) // 2          # BGR
        cols = np.flatnonzero(blue > 0.6 * blue.max()) if blue.max() > 25 else []
        if len(cols):
            FL.label(dr, (float(np.mean(cols)), 100), "blue tape on the cue", FL.FR(19), anchor="ma", pad=4)
    print("fig_grip_kymo_b.jpg", FL.save(im, ov, "fig_grip_kymo_b.jpg", q=88), "rows without a registration:", int(len(good) - sum(good)))


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    what = sys.argv[1:] or ["tiles", "strips", "kymo"]
    for w in what:
        dict(tiles=tiles, strips=strips, kymo=kymo)[w]()
