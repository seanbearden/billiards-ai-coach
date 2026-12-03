"""Inside the drills of 30 November: F2, the stop shot drill, and F4, the draw shot drill (camera L, 4K at 120 fps).

Every picture here starts at the far cushion of the table: the room and the people behind it are not in the film."""

from __future__ import annotations

import math
import sys

import cv2
import numpy as np

import core
import d28
import d30
import fx
import kit
import outline
from scenes_b import card

sys.path.insert(0, str(d28.ROOT / "full"))
import facts_full as FF  # noqa: E402

RAIL = 9            # full30 px of rail kept above the cushion's edge (the ball stands about 8 px above that edge)
OUT_COL = {True: fx.GOOD, False: fx.BAD}


def tips(mm: float) -> str:
    t = d28.tip_text(abs(mm))
    return f"{t} " + ("tips" if float(t) > 1.0 else "tip")


def tw(mm: float) -> str:
    t = d28.tip_text(abs(mm))
    return f"{t} tips" if float(t) > 1.0 else f"{t} of a tip"


def run_line(keys) -> tuple[float, float]:
    """The far cushion's edge for a run filmed from one camera position: median of the shots' lines (full30 px)."""
    L = [d30.cushion_line(k) for k in keys]
    a = float(np.median([x[0] for x in L]))
    return a, float(np.median([x[0] * 960 + x[1] for x in L])) - a * 960


class Strip:
    """One shot as a strip of the whole frame at table level: from the far cushion to the near rail."""

    def __init__(self, key: str, line: tuple[float, float], x: int, y: int, w: int, rows: int, top: float, x_src: float = 0.0,
                 w_src: float = 1920.0):
        self.s = d30.shot(key)
        self.clip = fx.Clip(self.s.path("full30"))
        self.line, self.sc = line, w / w_src
        self.h = int(round(rows * self.sc))
        self.view = fx.View(x_src, top, self.sc, x, y, (x, y, w, self.h))

    def draw(self, img: np.ndarray, f: float) -> None:
        v = self.view
        v.draw(img, self.clip.get(f))
        a, b = self.line
        bx, by, bw, bh = v.box
        xl, xr = v.inv(bx, 0)[0], v.inv(bx + bw, 0)[0]
        yl, yr = v.pt(0, a * xl + b - RAIL)[1], v.pt(0, a * xr + b - RAIL)[1]
        fx.poly(img, [(bx, by - 1), (bx + bw, by - 1), (bx + bw, max(by, yr)), (bx, max(by, yl))], fx.BG, 1, 1.0, True, True)


def strip_top(line, rows_above: int = 2) -> float:
    a, b = line
    return min(b, a * 1920 + b) - RAIL - rows_above


# ---------------------------------------------------------------- one full run of the stop shot drill
def sc_f2run(c: core.Ctx):
    keys = d30.keys("F2", 3)
    line = run_line(keys)
    X0, W, ROWS, PITCH, Y0 = 200, 1690, 88, 86, 178
    top = strip_top(line)
    strips = [Strip(k, line, X0, Y0 + i * PITCH, W, ROWS, top) for i, k in enumerate(keys)]
    for k in keys:
        a, b, share = d30.cushion_line(k)
        s = d30.shot(k)
        c.check("cushion", shot=k, dy_px=round((a * s.ball[0] / 2 + b) - (line[0] * s.ball[0] / 2 + line[1]), 1), share=round(share, 2))
    t_slow, t_end = c.cue("slow"), c.cue("end")
    tmap = fx.TMap(120, 240)
    tmap.play(700, 1.0).hold_until(max(t_slow, 4.0))
    tmap.k.append((tmap.end, 336.0))
    tmap.play(700, 0.5 if 364 / 60 <= t_end - tmap.end - 0.2 else 1.0).hold_until(c.dur + 1)
    n_good = sum(st.s.good for st in strips)
    c.check("numbers", run=3, good=n_good, positions=[st.s.position for st in strips], final=strips[-1].s.position + (1 if strips[-1].s.good else -1))

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        f = tmap.src(t)
        shown = t >= t_end - 0.2
        for i, st in enumerate(strips):
            st.draw(img, f)
            bx, by, bw, bh = st.view.box
            s = st.s
            ao = fx.ramp(t, t_end + 0.12 * i, 0.3)
            fx.text(img, f"{s.n}", 30, by + bh / 2 - 14, 30, "Bold", fx.FG, "lm")
            fx.text(img, f"position {s.position}", 72, by + bh / 2 - 14, 21, "Regular", fx.MUTED, "lm")
            fx.text(img, "good" if s.good else "not good", 72, by + bh / 2 + 16, 22, "SemiBold", OUT_COL[s.good], "lm", ao)
            fx.rect(img, bx - 10, by + 12, 5, bh - 16, OUT_COL[s.good], ao)
        core.header(img, 4, "F2, the stop shot drill: one run of ten", 1.0, "Run 3 of 7 · each strip is one shot, lined up on the hit")
        sp = tmap.speed(t)
        core.speed_chip(img, fx.speed_label(sp) if sp > 0 else "paused", fx.ramp(t, 0.4, 0.3))
        a = fx.ramp(t, t_end + 1.4, 0.5)
        fx.chip(img, f"{n_good} good of 10 · the run ends at position {strips[-1].s.position + (1 if strips[-1].s.good else -1)}", 1876, 106, 28,
                "SemiBold", fx.FG, fx.BLACK, 0.7, "rt", a)
        return img

    return frame


# ---------------------------------------------------------------- stop rate by ladder position
def sc_f2rates(c: core.Ctx):
    rates = FF.rates("F2")
    tot = (sum(v[0] for v in rates.values()), sum(v[1] for v in rates.values()))
    c.check("numbers", rates=rates, total=tot)
    t_fall, t_int = c.cue("fall"), c.cue("int")
    bx, by, bw, bh = 300, 250, 1320, 560
    pos = sorted(rates)

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        core.header(img, 4, "F2, the stop shot drill: good stops by position", 1.0, "Seven runs, 70 shots · 30 November")
        for v in (0, 0.25, 0.5, 0.75, 1.0):
            y = by + bh - v * bh
            fx.line(img, (bx, y), (bx + bw, y), fx.WHITE, 1, 0.14)
            fx.text(img, f"{int(v * 100)}%", bx - 14, y, 24, "Regular", fx.MUTED, "rm")
        step = bw / len(pos)
        for i, p in enumerate(pos):
            k, n = rates[p]
            g = fx.ease_out((t - 0.5 - 0.18 * i) / 0.8)
            x0 = bx + i * step + step * 0.2
            wbar = step * 0.6
            h = k / n * bh * g
            hot = p in (3, 4) and t >= t_fall
            fx.rect(img, x0, by + bh - h, wbar, max(h, 2), fx.GOOD if not hot else fx.GOLD, 0.9)
            lo, hi = FF.wilson(k, n)
            ai = fx.ramp(t, t_int + 0.08 * i, 0.4)
            xm = x0 + wbar / 2
            fx.line(img, (xm, by + bh - lo * bh), (xm, by + bh - hi * bh), fx.FG, 3, ai)
            for vv in (lo, hi):
                fx.line(img, (xm - 12, by + bh - vv * bh), (xm + 12, by + bh - vv * bh), fx.FG, 3, ai)
            fx.text(img, f"{k} of {n}", xm, by + bh - h - 16 - (hi - k / n) * bh * ai, 30, "SemiBold", fx.FG, "mb", fx.ramp(t, 0.9 + 0.18 * i, 0.4))
            fx.text(img, f"{p}", xm, by + bh + 22, 34, "SemiBold", fx.FG, "mt")
        fx.text(img, "ladder position: higher is a longer shot", bx + bw / 2, by + bh + 78, 26, "Regular", fx.MUTED, "mt")
        fx.text(img, f"{tot[0]} of {tot[1]}", 1876, 60, 64, "Bold", fx.FG, "rt", fx.ramp(t, 0.6, 0.5))
        fx.text(img, "good stops", 1876, 134, 26, "Regular", fx.MUTED, "rt", fx.ramp(t, 0.6, 0.5))
        fx.text(img, "Whiskers: 90% intervals. With 3 to 23 shots per position they are wide.", bx + bw / 2, 1010, 26, "Regular",
                fx.GOLD, "mm", fx.ramp(t, t_int + 0.5, 0.5))
        return img

    return frame


# ---------------------------------------------------------------- position 3 at native detail: good against not good
class Close:
    """A native-resolution band on the ball of one 30 November shot, with the overlays of its hit frame."""

    def __init__(self, key: str, y: int, h: int = 420, ball_x: int = 1120, scale: float = 3.0, x: int = 0, w: int = fx.W,
                 up: float = 0.46):
        self.s = s = d30.shot(key)
        self.clip = fx.Clip(s.path("crop30"))
        self.bc = s.in_crop(s.ball)
        assert h * up / scale <= d30.SAFE, (key, h * up / scale)      # the picture's top: below every face in the room
        self.view = fx.View(self.bc[0], self.bc[1], scale, ball_x, y + h * up, (x, y, w, h))
        cap = cv2.VideoCapture(str(s.path("crop30")))
        fr = []
        for f in range(d30.F_HIT - 20, d30.F_HIT + 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, im = cap.read()
            fr.append(im)
        self.hit_img = fr[-1]
        rest = np.median(np.stack(fr[:16]), axis=0).astype(np.uint8)
        self.model = outline.fit(rest, self.bc[0], self.bc[1], s.r, skip=(135.0, 235.0))
        a, b, _ = d30.cushion_line(key)
        cx, cy = s.crop_xy
        self.cush = (a, 2 * b - cy + a * cx)             # y = a x + (...) in crop px
        (x0, y0), (x1, y1) = s.line
        self.la = (y1 - y0) / (x1 - x0)
        self.lb = (y0 - cy) - self.la * (x0 - cx)        # the cue's line at the hit frame, crop px
        hx, hy = s.surface_hit()
        self.hit_pub = (hx - cx, hy - cy)                # where the published reading put the hit (on its own circle)
        # the hit drawn in the film: where the cue's line meets the measured outline on the cue's side
        th = np.radians(np.arange(120.0, 240.01, 0.25))
        rr = outline.radius(self.model, th)
        px, py = self.model["cx"] + rr * np.cos(th), self.model["cy"] + rr * np.sin(th)
        d = py - (self.la * px + self.lb)
        j = int(np.flatnonzero(np.sign(d[:-1]) != np.sign(d[1:]))[0])
        u = d[j] / (d[j] - d[j + 1])
        self.hit_pt = (float(px[j] + u * (px[j + 1] - px[j])), float(py[j] + u * (py[j + 1] - py[j])))

    def checks(self, c: core.Ctx) -> None:
        s, m = self.s, self.model
        r = outline.check(self.hit_img, m, skip=(135.0, 235.0))
        c.check("ball outline", shot=s.key, source="crop30", frame=d30.F_HIT, median_px=round(r["median"], 3), p90_px=round(r["p90"], 3), n=r["n"])
        x_tip = self.hit_pt[0]
        q = outline.check_line(self.hit_img, self.la, self.lb, x_tip - 200, x_tip - 40, 6.5)
        assert q["n"] >= 3, (s.key, q)
        c.check("cue line", shot=s.key, source="crop30", frame=d30.F_HIT, median_px=round(q["median"], 3), n=q["n"])
        half = (m["bottom"] - m["top"]) / 2              # the ball's half-height in the picture = 28.575 mm
        c.check("numbers", shot=s.key, hit_mm_published=s.hit_mm, set_mm_published=s.set_mm,
                hit_mm_on_measured_outline=round((self.hit_pt[1] - m["cy"]) * 28.575 / half, 2),
                hit_dot_vs_published_px=(round(self.hit_pt[0] - self.hit_pub[0], 2), round(self.hit_pt[1] - self.hit_pub[1], 2)),
                centre_vs_published_px=(round(m["cx"] - self.bc[0], 2), round(m["cy"] - self.bc[1], 2)),
                half_height_px=round(half, 2), r_published_px=s.r)

    def draw(self, img: np.ndarray, f: float) -> None:
        """The picture: sharp up to the far rail, the room above it blurred away; the ball and the cue stay sharp."""
        v, s = self.view, self.s
        src = self.clip.get(f)
        h, w = src.shape[:2]
        xx = np.arange(w, dtype=np.float32)[None, :]
        yy = np.arange(h, dtype=np.float32)[:, None]
        edge = self.cush[0] * xx + self.cush[1] - 2 * RAIL
        m = np.clip((edge - yy) / 6.0, 0, 1)                                   # 1 = above the rail
        bx, by = self.bc
        m *= np.clip((np.hypot(xx - bx, yy - by) - (s.r + 3)) / 3.0, 0, 1)        # not the ball
        m *= 1 - np.clip((15 - np.abs(yy - (self.la * xx + self.lb))) / 5.0, 0, 1) * (xx < self.hit_pt[0] + 6)   # not the cue
        small = cv2.resize(src, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        bl = cv2.resize(cv2.GaussianBlur(small, (0, 0), 6), (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) * 0.55
        out = (src.astype(np.float32) * (1 - m[..., None]) + bl * m[..., None]).astype(np.uint8)
        v.draw(img, out)

    def overlay(self, img: np.ndarray, alpha: float, set_alpha: float, ball_alpha: float | None = None) -> None:
        """alpha: the hit frame's marks (cue line, hit dot); ball_alpha: outline and centre of the resting ball."""
        v, s, m = self.view, self.s, self.model
        sub, lv = v.roi(img), v.local()
        ab = alpha if ball_alpha is None else ball_alpha
        fx.poly(sub, lv.pts(outline.points(m)), fx.WHITE, 2, 0.9 * ab)
        fx.line(sub, lv.pt(m["cx"] - 9, m["cy"]), lv.pt(m["cx"] + 9, m["cy"]), fx.WHITE, 1, 0.9 * ab)
        fx.line(sub, lv.pt(m["cx"], m["cy"] - 9), lv.pt(m["cx"], m["cy"] + 9), fx.WHITE, 1, 0.9 * ab)
        hx, hy = self.hit_pt
        x0 = hx - 300
        fx.line(sub, lv.pt(x0, self.la * x0 + self.lb), lv.pt(hx, hy), fx.VIOLET, 3, alpha)
        fx.circle(sub, lv.pt(hx, hy), 6, fx.VIOLET, -1, alpha)
        fx.circle(sub, lv.pt(hx, hy), 7, fx.WHITE, 1, alpha)
        if s.set_mm is not None and set_alpha > 0.003:
            ys = self.bc[1] + s.set_mm / s.mm            # the row the published reading measured
            xs = m["cx"] - math.sqrt(max(m["r"] ** 2 - (ys - m["cy"]) ** 2, 0.0))
            fx.dashed(sub, lv.pt(xs - 46, ys), lv.pt(xs + 26, ys), fx.GOLD, 3, 9, 6, set_alpha)


def sc_f2pos3(c: core.Ctx):
    top, bot = Close("F2_r3_s08", 150), Close("F2_r6_s02", 600)
    for cl in (top, bot):
        cl.checks(c)
    t_a, t_b, t_set = c.cue("a"), c.cue("b"), c.cue("set")
    H = d30.F_HIT
    maps = []
    for cl, t0 in ((top, t_a), (bot, t_b)):
        tmp = fx.TMap(120, H - 150)
        t_frz = t0 + 1.9
        t_go = t_frz - (30 / 30 + 6 / 7.5)
        tmp.play(H - 36, max(0.25, 114 / 120 / max(0.8, t_go - 0.2))).hold_until(t_go).play(H - 6, 0.25).play(H, 1 / 16)
        maps.append((tmp, t_frz))
    # once gold is on: both strokes again from the set, four times slower, so the rise against the set level can be seen
    REP0, REP_V = H - 168, 0.25
    rep_len = (H - REP0) / (120 * REP_V)
    reps, t_cur = [], t_set + 1.6
    while t_cur + rep_len + 0.8 <= c.dur:
        reps.append((t_cur, t_cur + rep_len))
        for tmp, _ in maps:
            tmp.hold_until(t_cur)
            tmp.k.append((tmp.end, float(REP0)))
            tmp.play(H, REP_V)
        t_cur += rep_len + 1.3
    for tmp, _ in maps:
        tmp.hold_until(c.dur + 1)

    def hit_alpha(t: float, t_frz: float) -> float:
        """The hit frame's own marks (cue line, hit dot) show only while the picture is the hit frame."""
        a = fx.ramp(t, t_frz, 0.35)
        for r0, r1 in reps:
            if t >= r0 - 0.3:
                a = min(a, 1 - fx.ramp(t, r0 - 0.3, 0.3)) if t < r1 else fx.ramp(t, r1, 0.3)
        return a

    def panel(img, cl: Close, y: int, t: float, t_frz: float) -> None:
        s = cl.s
        a = fx.ramp(t, t_frz, 0.4)
        col = OUT_COL[s.good]
        fx.panel(img, 1450, y + 30, 440, 360, fx.BLACK, 0.78, 18)
        fx.rect(img, 1450, y + 48, 6, 324, col, 1.0)
        fx.text(img, ("GOOD" if s.good else "NOT GOOD") + f" · POSITION {s.position}", 1480, y + 52, 22, "SemiBold", col, "lt")
        fx.text(img, f"run {s.run}, shot {s.n} · {s.speed:.1f} m/s", 1480, y + 84, 22, "Regular", fx.MUTED, "lt")
        fx.text(img, "HIT", 1480, y + 130, 20, "SemiBold", fx.MUTED, "lt", a)
        wv = fx.text(img, d28.tip_text(s.hit_mm), 1480, y + 152, 80, "Bold", fx.FG, "lt", a)
        fx.text(img, "tip low", 1480 + wv + 12, y + 196, 28, "SemiBold", fx.FG, "lt", a)
        fx.text(img, f"{s.hit_mm:.1f} mm", 1480 + wv + 12, y + 162, 22, "Regular", fx.MUTED, "lt", a)
        asx = fx.ramp(t, t_set, 0.4)
        fx.text(img, f"set {tips(s.set_mm)} low ({s.set_mm:.1f} mm): rose {tips(s.set_mm - s.hit_mm)}", 1480, y + 256, 22, "SemiBold", fx.GOLD, "lt", asx)
        res = (f"stopped {abs(s.stop_mm):.0f} mm past the hit" if s.good else f"rolled {abs(s.stop_mm):.0f} mm forward")
        fx.text(img, res, 1480, y + 306, 26, "SemiBold", col, "lt", fx.ramp(t, t_frz + 1.2, 0.4))

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        for cl, (tmp, t_frz), y in zip((top, bot), maps, (150, 600)):
            f = tmp.src(t)
            cl.draw(img, f)
            cl.overlay(img, hit_alpha(t, t_frz), fx.ramp(t, t_set, 0.4), fx.ramp(t, t_frz, 0.35))
            panel(img, cl, y, t, t_frz)
        core.header(img, 4, "F2, the stop shot drill: position 3 at the ball", 1.0)
        sp = maps[1][0].speed(t) if t >= t_b - 2 else maps[0][0].speed(t)
        core.speed_chip(img, "frame by frame" if 0 < sp < 0.1 else (fx.speed_label(sp) if sp > 0 else "paused"), fx.ramp(t, 0.4, 0.3))
        if any(r0 <= t < r1 for r0, r1 in reps):
            fx.chip(img, "again, from the set", 1876, 84, 24, "SemiBold", fx.GOLD, fx.BLACK, 0.6, "rt", 1.0)
        kit.legend(img, 930, 44, fx.VIOLET, "the cue's line at the hit", 24, fx.ramp(t, t_a + 1.9, 0.4))
        kit.legend(img, 1290, 44, fx.GOLD, "where the tip was set", 24, fx.ramp(t, t_set, 0.4), dash=True)
        return img

    return frame


# ---------------------------------------------------------------- position 3: every shot, set against hit
def sc_f2faces(c: core.Ctx):
    shots = [d30.shot(k) for k in d30.keys("F2") if d30.shot(k).position == 3]
    good = sorted((s for s in shots if s.good), key=lambda s: s.hit_mm)
    bad = sorted((s for s in shots if not s.good), key=lambda s: s.hit_mm)
    fwd = [s for s in shots if "forward" in s.direction]
    low = [s for s in shots if s.hit_mm < 3.0]
    low_fwd = [s for s in low if "forward" in s.direction]
    c.check("numbers", n=len(shots), n_good=len(good), good_mean=round(float(np.mean([s.hit_mm for s in good])), 2), n_low=len(low),
            n_low_fwd=len(low_fwd), n_other_fwd=len(fwd) - len(low_fwd),
            low_fwd_set=round(float(np.mean([s.set_mm for s in low_fwd])), 2), good_set=round(float(np.mean([s.set_mm for s in good])), 2),
            low_fwd_rise=round(float(np.mean([s.set_mm - s.hit_mm for s in low_fwd])), 2),
            good_rise=round(float(np.mean([s.set_mm - s.hit_mm for s in good])), 2))
    cx, cy, Rr = 360, 610, 280
    tr = kit.Trace((980, 300, 880, 520), (-1, len(shots) + 1.5), (-0.05, 1.05), flip=True)      # y: tip widths below centre
    t_good, t_low, t_rise = c.cue("good"), c.cue("low"), c.cue("rise")
    order = [(s, i) for i, s in enumerate(good)] + [(s, len(good) + 1.5 + i) for i, s in enumerate(bad)]

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        core.header(img, 4, "F2, the stop shot drill: all 23 shots from position 3", 1.0, "Where the tip met the ball, and where it had been set")
        a0 = fx.ramp(t, 0.4, 0.5)
        kit.face(img, cx, cy, Rr, a0, ticks=True, label=None)
        fx.text(img, "the cue ball, seen from behind the cue", cx, cy - Rr - 30, 24, "Regular", fx.MUTED, "mm", a0)
        tr.frame(img, a0, yticks=((0, "centre"), (0.25, "¼ tip"), (0.5, "½ tip"), (0.75, "¾ tip"), (1.0, "1 tip low")), size=22)
        y_q = tr.pt(0, 0.25)[1]
        al = fx.ramp(t, t_low, 0.4)
        fx.dashed(img, (tr.box[0], y_q), (tr.box[0] + tr.box[2], y_q), fx.FG, 2, 10, 8, 0.7 * al)
        xg, xb = tr.pt((len(good) - 1) / 2, 0)[0], tr.pt(len(good) + 1.5 + (len(bad) - 1) / 2, 0)[0]
        fx.text(img, f"good ({len(good)})", xg, 262, 28, "SemiBold", fx.GOOD, "mm", a0)
        fx.text(img, f"not good ({len(bad)})", xb, 262, 28, "SemiBold", fx.BAD, "mm", a0)
        ar = fx.ramp(t, t_rise, 0.5)
        for j, (s, x) in enumerate(order):
            col = OUT_COL[s.good]
            aj = fx.ramp(t, (t_good if s.good else t_good + 1.6) + 0.07 * j, 0.3)
            kit.face_tip(img, cx, cy, Rr, s.hit_mm, col, aj, fill=0.05, ring=2)
            ph, ps = tr.pt(x, s.hit_mm / kit.TIP), tr.pt(x, s.set_mm / kit.TIP)
            fx.line(img, ps, ph, fx.GOLD, 3, 0.85 * ar * aj)
            fx.line(img, (ps[0] - 9, ps[1]), (ps[0] + 9, ps[1]), fx.GOLD, 4, ar * aj)
            fx.circle(img, ph, 10, col, -1, aj)
            if "forward" in s.direction:
                fx.circle(img, ph, 16, fx.FG, 2, aj * al)
        kit.legend(img, 900, 880, fx.GOLD, "where the tip was set (line: its rise to the hit)", 23, ar)
        fx.circle(img, (1560, 903), 10, fx.BAD, -1, al)
        fx.circle(img, (1560, 903), 16, fx.FG, 2, al)
        fx.text(img, "rolled forward", 1588, 903, 23, "SemiBold", fx.FG, "lm", al)
        fx.text(img, f"Under a quarter tip low: {len(low_fwd)} of {len(low)} rolled forward. Of the other {len(shots) - len(low)}, "
                f"{len(fwd) - len(low_fwd)} did.", 900, 968, 27, "SemiBold", fx.FG, "lt", fx.ramp(t, t_low + 0.6, 0.5))
        fx.text(img, "Heights read to about 2 mm; the quarter-tip line was drawn after looking.", 900, 1010, 23, "Regular", fx.GOLD, "lt",
                fx.ramp(t, t_low + 1.4, 0.5))
        return img

    return frame


# ---------------------------------------------------------------- position 4: the hit follows the set
def sc_f2pos4(c: core.Ctx):
    p4 = FF.pos4()
    pts = p4["pts"]
    c.check("numbers", n=p4["n"], r=round(p4["r"], 3), inside=(p4["in_good"], p4["in_n"]), outside=(p4["out_good"], p4["out_n"]),
            good_set=(p4["good_set_min"], p4["good_set_max"]))
    LO, HI = 2.4, 15.6
    tr = kit.Trace((300, 240, 720, 690), (LO, HI), (LO, HI))
    t_r, t_band, t_in, t_test = c.cue("r"), c.cue("band"), c.cue("inside"), c.cue("test")
    T = kit.TIP

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        core.header(img, 4, "F2, the stop shot drill: position 4", 1.0, "22 shots · where the tip was set against where it hit")
        ab = fx.ramp(t, t_band, 0.5)
        p0, p1 = tr.pt(7.0, HI), tr.pt(9.5, LO)
        fx.rect(img, p0[0], p0[1], p1[0] - p0[0], p1[1] - p0[1], fx.GOLD, 0.16 * ab)
        tks = [(k * T, f"{k:g}") for k in (0.25, 0.5, 0.75, 1.0, 1.25)]
        tr.frame(img, 1.0, yticks=tks, xticks=tks, size=24)
        fx.text(img, "hit (tips low)", tr.box[0], tr.box[1] - 34, 24, "Regular", fx.MUTED, "lt")
        fx.text(img, "set (tips low)", tr.box[0] + tr.box[2], tr.box[1] + tr.box[3] + 44, 24, "Regular", fx.MUTED, "rt")
        fx.dashed(img, tr.pt(LO, LO), tr.pt(HI, HI), fx.WHITE, 2, 10, 8, 0.45 * fx.ramp(t, t_r, 0.5))
        for i, (sx, hy, ok) in enumerate(sorted(pts)):
            a = fx.ramp(t, 0.5 + 0.06 * i, 0.3)
            p = tr.pt(sx, hy)
            fx.circle(img, p, 12, OUT_COL[ok], -1, 0.92 * a)
            fx.circle(img, p, 13, fx.WHITE, 1, 0.7 * a)
        x = 1200
        fx.text(img, f"r = {p4['r']:.2f}", x, 270, 84, "Bold", fx.FG, "lt", fx.ramp(t, t_r, 0.5))
        fx.text(img, "The tip barely moves in the stroke here,", x, 372, 28, "Regular", fx.MUTED, "lt", fx.ramp(t, t_r, 0.5))
        fx.text(img, "so the hit follows the set.", x, 408, 28, "Regular", fx.MUTED, "lt", fx.ramp(t, t_r, 0.5))
        fx.text(img, f"Every good stop was set {d28.tip_text(p4['good_set_min'])} to {d28.tip_text(p4['good_set_max'])} tip low",
                x, 492, 30, "SemiBold", fx.GOLD, "lt", ab)
        ai = fx.ramp(t, t_in, 0.5)
        for j, (lab, k, n, col) in enumerate((("set inside the band", p4["in_good"], p4["in_n"], fx.GOOD),
                                              ("set outside it", p4["out_good"], p4["out_n"], fx.BAD))):
            y = 570 + 110 * j
            fx.text(img, f"{k} of {n}", x, y, 64, "Bold", col, "lt", ai)
            fx.text(img, "good · " + lab, x + fx.text_w(f"{k} of {n}", 64, "Bold") + 18, y + 28, 28, "Regular", fx.FG, "lt", ai)
        fx.text(img, "The band was drawn after looking:", x, 820, 27, "Regular", fx.GOLD, "lt", fx.ramp(t, t_test, 0.5))
        fx.text(img, "the next run is the real test.", x, 856, 27, "Regular", fx.GOLD, "lt", fx.ramp(t, t_test, 0.5))
        kit.legend(img, 1200, 950, fx.GOOD, "good stop", 24, 1.0)
        kit.legend(img, 1430, 950, fx.BAD, "not good", 24, 1.0)
        return img

    return frame


# ---------------------------------------------------------------- F4, the draw shot drill
def sc_f4(c: core.Ctx):
    ka, kb = "F4_r1_s07", "F4_r1_s08"
    sa, sb = d30.shot(ka), d30.shot(kb)
    line = run_line([ka, kb])
    top = strip_top(line)
    W, X0 = 1800, 60
    strips = [Strip(ka, line, X0, 180, W, 104, top, 640, 1280), Strip(kb, line, X0, 346, W, 104, top, 640, 1280)]
    f4 = FF.f4()
    pts = [(p, d, ok) for p, d, ok in f4["pts"] if d is not None]
    rates = f4["rates"]
    back3 = sorted(d for p, d, ok in pts if p == 3)
    c.check("numbers", rates=rates, back3=back3, a=(sa.position, sa.outcome, sa.stop_mm), b=(sb.position, sb.outcome, sb.stop_mm))
    tr = kit.Trace((330, 600, 900, 370), (0.4, 4.6), (0, 1150))
    t_rate, t_p3, t_small = c.cue("rate"), c.cue("p3"), c.cue("small")
    # until the chart comes: the same two shots at the ball at native resolution, stopped on the hit frame
    CY, CH, CW = 556, 440, 880
    closes = [Close(k, CY, CH, x0 + 590, 2.0, x0, CW, 0.32) for k, x0 in ((ka, 60), (kb, 980))]
    for cl in closes:
        cl.checks(c)
    t_hit = (d30.F_HIT - 300) / (120 * 0.5)          # the strips reach the hit frame
    t_out = t_rate - 0.85
    tmap = fx.TMap(120, 300).play(719, 0.5)
    while tmap.end < c.dur:
        tmap.hold(0.8)
        tmap.k.append((tmap.end, 320.0))
        tmap.play(719, 0.5)
    rng = np.random.default_rng(4)
    jit = rng.uniform(-0.16, 0.16, len(pts))

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        f = tmap.src(t)
        for st, lab in zip(strips, ("position 2 · good", "position 3 · not good")):
            st.draw(img, f)
            bx, by, bw, bh = st.view.box
            s = st.s
            fx.chip(img, lab + f" · came back {abs(s.stop_mm):.0f} mm", bx + 12, by + bh - 8, 24, "SemiBold", OUT_COL[s.good], fx.BLACK, 0.74, "lb",
                    1.0, 12, 5)
        a_cl = 1 - fx.ramp(t, t_out, 0.4)
        if a_cl > 0.003:
            a_hit = fx.ramp(t, t_hit, 0.35)
            for cl in closes:
                cl.draw(img, min(f, float(d30.F_HIT)))
                cl.overlay(img, a_hit, 0.0)
                bx, by, bw, bh = cl.view.box
                s = cl.s
                col = OUT_COL[s.good]
                fx.rect(img, bx, by, 6, bh, col, 1.0)
                fx.chip(img, f"position {s.position} · " + ("good" if s.good else "not good"), bx + 22, by + 14, 24, "SemiBold", col, fx.BLACK,
                        0.74, "lt", 1.0, 12, 5)
                fx.panel(img, bx + 22, by + bh - 162, 400, 146, fx.BLACK, 0.76 * a_hit, 16)
                fx.text(img, "MET THE BALL", bx + 42, by + bh - 148, 19, "SemiBold", fx.MUTED, "lt", a_hit)
                wv = fx.text(img, d28.tip_text(s.hit_mm), bx + 42, by + bh - 126, 64, "Bold", fx.FG, "lt", a_hit)
                fx.text(img, tips(s.hit_mm)[len(d28.tip_text(s.hit_mm)) + 1:] + " low", bx + 42 + wv + 12, by + bh - 92, 28, "SemiBold", fx.FG,
                        "lt", a_hit)
                fx.text(img, f"{s.hit_mm:.1f} mm  ·  cue ball {s.speed:.1f} m/s", bx + 42, by + bh - 50, 22, "Regular", fx.MUTED, "lt", a_hit)
            fx.text(img, "The same two shots at the ball, stopped on the hit", X0, CY - 30, 24, "Regular", fx.MUTED, "lm",
                    fx.ramp(t, 0.3, 0.4))
            kit.legend(img, X0 + W, CY - 30, fx.VIOLET, "the cue's line at the hit", 22, a_hit, anchor="rm")
            if a_cl < 0.997:
                fx.rect(img, 0, CY - 56, fx.W, fx.H - (CY - 56) - 12, fx.BG, 1 - a_cl)
        core.header(img, 4, "F4, the draw shot drill", 1.0, "Two runs, 20 shots · 30 November")
        sp = tmap.speed(t)
        core.speed_chip(img, fx.speed_label(sp) if sp > 0 else "paused", fx.ramp(t, 0.4, 0.3))
        a = fx.ramp(t, t_rate - 0.3, 0.5)
        tr.frame(img, a, yticks=[(v, f"{v} mm") for v in (0, 250, 500, 750, 1000)], xticks=[(p, f"position {p}") for p in (1, 2, 3, 4)], size=22)
        fx.text(img, "how far the cue ball came back", tr.box[0], tr.box[1] - 34, 24, "Regular", fx.MUTED, "lt", a)
        for i, (p, d, ok) in enumerate(pts):
            aj = fx.ramp(t, t_rate + 0.05 * i, 0.3)
            q = tr.pt(p + jit[i], d)
            fx.circle(img, q, 11, OUT_COL[ok], -1, 0.92 * aj)
            fx.circle(img, q, 12, fx.WHITE, 1, 0.7 * aj)
        x = 1340
        k12, n12 = rates[1][0] + rates[2][0], rates[1][1] + rates[2][1]
        fx.text(img, f"{k12} of {n12}", x, 610, 64, "Bold", fx.GOOD, "lt", a)
        fx.text(img, "good from positions 1 and 2", x, 686, 27, "Regular", fx.FG, "lt", a)
        a3 = fx.ramp(t, t_p3, 0.5)
        fx.text(img, f"{rates[3][0]} of {rates[3][1]}", x, 756, 64, "Bold", fx.BAD, "lt", a3)
        fx.text(img, "from position 3", x, 832, 27, "Regular", fx.FG, "lt", a3)
        fx.text(img, f"four came back only {back3[0]:.0f} to {back3[3]:.0f} mm", x, 870, 25, "Regular", fx.MUTED, "lt", a3)
        fx.text(img, "Seven shots is a small sample.", x, 940, 27, "Regular", fx.GOLD, "lt", fx.ramp(t, t_small, 0.5))
        return img

    return frame


_f2 = FF.rates("F2")
_p4 = FF.pos4()
_f4 = FF.f4()
_b3 = sorted(d for p, d, ok in _f4["pts"] if p == 3 and d is not None)
_p3 = [d30.shot(k) for k in d30.keys("F2") if d30.shot(k).position == 3]
_g3 = [s for s in _p3 if s.good]
_low = [s for s in _p3 if s.hit_mm < 3.0]
_lowf = [s for s in _low if "forward" in s.direction]
_A, _B = d30.shot("F2_r3_s08"), d30.shot("F2_r6_s02")
SCENES = [
    dict(id="card_drills", part=4, pad=0.5, min=4.6,
         fn=card(4, ["F2, the stop shot drill: seven runs, 70 shots", "F4, the draw shot drill: two runs, 20 shots",
                     "Filmed in 4K at 120 frames a second"]),
         say="Two days later, the camera went inside the drills. Ninety shots, scored as you played them."),
    dict(id="f2run", part=4, fn=sc_f2run, pad=1.6,
         say=("This is one full run of F2, the stop shot drill. Ten shots, one strip each, lined up on the hit. {slow} A good stop "
              "moves the cue ball one position farther from the object ball. A miss moves it one closer. {end} Five good of ten "
              "here, and the run ends at position 4.")),
    dict(id="f2rates", part=4, fn=sc_f2rates, pad=1.0,
         say=(f"Over seven runs, {sum(v[0] for v in _f2.values())} good stops of {sum(v[1] for v in _f2.values())}. {{fall}} The rate "
              f"falls with distance: {_f2[3][0]} of {_f2[3][1]} from position 3, then {_f2[4][0]} of {_f2[4][1]} from position 4, "
              "where most runs stalled. {int} With this few shots per position, the intervals are wide.")),
    dict(id="f2pos3", part=4, fn=sc_f2pos3, pad=1.6,
         say=(f"Position 3, at the ball. {{a}} This one is good. The tip met the ball {tw(_A.hit_mm)} low, and the cue ball stopped "
              f"{_A.stop_mm:.0f} millimetres past the hit. {{b/0.8}} Same position, same speed. This time the tip met the ball only "
              f"{tw(_B.hit_mm)} low, and the cue ball rolled {_B.stop_mm:.0f} millimetres forward. {{set/0.5}} Gold is where each tip "
              f"was set: {tw(_A.set_mm)} low on the first, {d28.tip_text(_B.set_mm)} on the second. Both rose in the stroke, by "
              f"{d28.tip_text(_A.set_mm - _A.hit_mm)} and {tw(_B.set_mm - _B.hit_mm)}.")),
    dict(id="f2faces", part=4, fn=sc_f2faces, pad=1.4,
         say=(f"All {len(_p3)} shots from position 3. {{good}} Your {len(_g3)} good ones met the ball "
              f"{tw(float(np.mean([s.hit_mm for s in _g3])))} low on average. {{low}} Of the {len(_low)} that met it less than a quarter "
              f"tip low, {len(_lowf)} rolled forward. {{rise}} Those {len(_lowf)} were set {tw(float(np.mean([s.set_mm for s in _lowf])))} "
              f"low, close to the good shots' {d28.tip_text(float(np.mean([s.set_mm for s in _g3])))}. The tip rose "
              f"{tw(float(np.mean([s.set_mm - s.hit_mm for s in _lowf])))} in the stroke, against "
              f"{d28.tip_text(float(np.mean([s.set_mm - s.hit_mm for s in _g3])))} on the good ones. The same leak as the long stop, on a "
              "smaller scale.")),
    dict(id="f2pos4", part=4, fn=sc_f2pos4, pad=1.2,
         say=(f"From position 4, the stop is decided before the stroke. {{r}} The tip barely moves in the stroke there, so the hit "
              f"follows the set: r of {_p4['r']:.2f} over {_p4['n']} shots. {{band}} Every good stop was set between "
              f"{d28.tip_text(_p4['good_set_min'])} and {d28.tip_text(_p4['good_set_max'])} of a tip low. {{inside}} Set inside that "
              f"band, {_p4['in_good']} of {_p4['in_n']} were good. Outside it, {_p4['out_good']} of {_p4['out_n']}. {{test}} The band was "
              "drawn after looking, so the next run is the real test.")),
    dict(id="f4", part=4, fn=sc_f4, pad=1.4,
         say=(f"F4, the draw shot drill. Two shots in a row: a good draw from position 2, then a short one from position 3. {{rate}} "
              f"From positions 1 and 2, {_f4['rates'][1][0] + _f4['rates'][2][0]} of {_f4['rates'][1][1] + _f4['rates'][2][1]} were "
              f"good. {{p3}} From position 3, {_f4['rates'][3][0]} of {_f4['rates'][3][1]}: four came back only {_b3[0]:.0f} to "
              f"{_b3[3]:.0f} millimetres, with about the spin of the good draws from position 2 and a diamond more cloth to cross. "
              "{small} Seven shots is a small sample.")),
]
