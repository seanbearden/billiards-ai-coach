"""Opening and 'what you do correctly': title mosaic, the four cameras, what is measured, pivot, arm, speed, grip."""

from __future__ import annotations

import json
import math
import sys

import cv2
import numpy as np

import core
import d28
import fx
import kit
from scenes_a import WIDE, snap_speed
from side_ov import SideOverlay

sys.path.insert(0, str(d28.ROOT / "full"))
from facts_full import r as R  # noqa: E402  (values copied from the published report, checked by test_full.py)

META30 = {p.stem: json.loads(p.read_text()) for p in sorted((d28.SRC / "meta30").glob("*.json"))}


# ---------------------------------------------------------------- title: every shot at once
def sc_title(c: core.Ctx):
    tiles = []
    for b in ("stop", "adraw", "afollow", "dstop", "dfollow", "ddraw", "rear", "cut"):
        for name in sorted(k for k in d28.CUTS if d28.CUTS[k]["block"] == b):
            crop = None if b not in ("rear", "cut") else (0, 366 if b == "cut" else 300, 540, 304)
            tiles.append(dict(path=d28.SRC / "wall28" / f"{name}.mp4", c=720.0, fps=240, crop=crop))
    for key in sorted(META30):
        tiles.append(dict(path=d28.SRC / "wall30" / f"{key}.mp4", c=360.5, fps=120, crop=None))
    assert len(tiles) == 180
    for tl in tiles:
        tl["clip"] = fx.Clip(tl["path"])
    TW, TH, Y0 = 128, 72, 108
    t0, t1 = 1.2, c.dur - 1.6
    t_a, t_b = c.cue("a"), c.cue("b")

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        rel = fx.lerp(-1.15, 0.75, fx.clamp((t - t0) / (t1 - t0)))
        for i, tl in enumerate(tiles):
            a = fx.ramp(t, 0.15 + 0.006 * i, 0.5)
            if a <= 0:
                continue
            fs = tl["c"] + rel * tl["fps"]
            k = int(math.floor(fs))
            w = 0.5 if tl["fps"] == 240 else fs - k
            f0, f1 = tl["clip"]._raw(k), tl["clip"]._raw(k + 1)
            if tl["crop"]:
                x, y, cw, ch = tl["crop"]
                f0, f1 = f0[y:y + ch, x:x + cw], f1[y:y + ch, x:x + cw]
            sm = cv2.addWeighted(cv2.resize(f0, (TW, TH), interpolation=cv2.INTER_AREA), 1 - w,
                                 cv2.resize(f1, (TW, TH), interpolation=cv2.INTER_AREA), w, 0)
            fx.paste(img, sm, (i % 15) * TW, Y0 + (i // 15) * TH, a * 0.92)
        fx.rect(img, 0, Y0 + 6 * TH - 1, fx.W, 2, fx.BG)
        fx.text(img, "STROKE ANALYSIS", 40, 54, 58, "Bold", fx.FG, "lm", fx.ramp(t, 0.3, 0.5))
        fx.text(img, "180 shots on camera", fx.W - 40, 54, 36, "SemiBold", fx.MUTED, "rm", fx.ramp(t, 0.9, 0.5))
        fx.chip(img, "28 November · stroke procedure · 90 shots · 240 frames a second · four cameras", 24, Y0 + 14, 27,
                "SemiBold", fx.FG, fx.BLACK, 0.74, "lt", fx.ramp(t, t_a, 0.5))
        fx.chip(img, "30 November · stop and draw drills · 90 shots · 4K at 120 frames a second", 24, Y0 + 6 * TH + 14, 27,
                "SemiBold", fx.FG, fx.BLACK, 0.74, "lt", fx.ramp(t, t_b, 0.5))
        fx.text(img, "every shot, slowed eight times and lined up on the moment of contact", fx.W / 2, 1026, 28, "Regular",
                fx.MUTED, "mm", fx.ramp(t, 1.6, 0.6))
        return img

    return frame


# ---------------------------------------------------------------- the four cameras
REAR_TOP = 606      # rear camera: rows above the far rail hold other people; they are kept out of the picture


def sc_cameras(c: core.Ctx):
    s8, d6 = d28.Side("stop", 8), d28.Side("dstop", 6)
    cells = [
        dict(clip=fx.Clip(s8.hero, deflicker=True), view=fx.fit_view(1920, 1080, (0, 0, 958, 538)), soft=kit.Soften(642),
             label="Side on · long shots", sub="tip height, cue speed, the arm"),
        dict(clip=fx.Clip(d6.hero, deflicker=True), view=fx.fit_view(1920, 1080, (0, 542, 958, 538)), soft=kit.Soften(560),
             label="Side on · side-pocket shots", sub="the same, closer in"),
        dict(clip=fx.Clip(d28.SRC / "hero28/cut_04.mp4", deflicker=True), view=fx.View(520, 960, 0.5625, 962 + 239, 540, (962, 0, 477, 1080)),
             soft=kit.Soften(250), label="From in front", sub="the cue's line, the eyes"),
        dict(clip=fx.Clip(d28.SRC / "hero28/rear_01.mp4", deflicker=True), view=fx.View(520, 1264, 0.83, 1443 + 238, 540, (1443, 0, 477, 1080)),
             soft=None, label="From behind", sub="the arm's path"),
    ]
    cues = [c.cue("side"), c.cue("side"), c.cue("front"), c.cue("rear")]
    tm = (fx.TMap(240, 720 - 400).play(720 + 130, 1.0).hold(0.25))
    tm.k.append((tm.end, 720 - 150.0))
    tm.play(720 + 110, 0.25).hold(0.3)
    tm.k.append((tm.end, 720 - 400.0))
    tm.play(720 + 130, 1.0).hold_until(c.dur + 1)

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        f = int(round(tm.src(t)))
        for i, ce in enumerate(cells):
            raw = ce["clip"].get(f)
            ce["view"].draw(img, ce["soft"](raw, f) if ce["soft"] else raw)
            if ce["soft"] is None:
                kit.blur_above(img, ce["view"], REAR_TOP)
            bx, by, bw, bh = ce["view"].box
            a = fx.ramp(t, cues[i] - 0.2, 0.5)
            if a < 1:
                fx.rect(img, bx, by, bw, bh, fx.BG, 0.45 * (1 - a))
            fx.chip(img, ce["label"], bx + 18, by + 18, 28, "SemiBold", fx.FG, fx.BLACK, 0.66, "lt", 0.55 + 0.45 * a)
            fx.chip(img, ce["sub"], bx + 18, by + 74, 24, "Regular", fx.MUTED, fx.BLACK, 0.6, "lt", a)
        core.speed_chip(img, fx.speed_label(tm.speed(t)) if tm.speed(t) > 0 else "paused", fx.ramp(t, 0.4, 0.3), x=940, y=1080 - 60)
        return img

    return frame


# ---------------------------------------------------------------- what is measured
def sc_measure(c: core.Ctx):
    s = d28.Side("stop", 8)
    ov = SideOverlay(s, "hero")
    clip = fx.Clip(s.hero, deflicker=True)
    soft = kit.Soften(642)
    fa = s.phases()["f_addr"]
    close = kit.close_view(s.bx, s.by, 5.2, 1000, 560)
    t_line, t_ball, t_tips = c.cue("line"), c.cue("ball"), c.cue("tips")
    tm = fx.TMap(240, max(0, fa - (t_ball - 0.2) * 240 * 0.5)).play(fa, 0.5).hold_until(c.dur + 1)
    kit.check_side(c, s, "hero", (fa,))
    low = s.low_mm(fa)

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        f = tm.src(t)
        u = fx.ease((t - (t_ball - 0.2)) / 1.2)
        view = WIDE.mix(close, u)
        view.draw(img, soft(clip.get(f), int(round(f))) if u < 1 else clip.get(f))
        if u >= 1:
            kit.blur_above(img, view, 640)
        a_line = fx.ramp(t, t_line, 0.5)
        ov.draw_cue(img, view, f, a_line, x_from=s.bx - 1500, mark=u > 0.5)
        ov.draw_ball(img, view, fx.ramp(t, t_ball + 0.8, 0.5), thick=3)
        core.header(img, 1, "What is measured in every frame")
        kit.legend(img, 60, 300, fx.VIOLET, "the cue's line", 32, a_line * (1 - u))
        a_b = fx.ramp(t, t_ball + 0.9, 0.5)
        p = view.pt(s.bx, s.by - s.r * 1.25)
        fx.chip(img, "the cue ball's outline and centre", p[0], p[1] - 16, 28, "SemiBold", fx.FG, fx.BLACK, 0.7, "mb", a_b)
        a_t = fx.ramp(t, t_tips, 0.5)
        if a_t > 0:
            # a scale in tip widths beside the ball, and a tip-sized ring where the line arrives
            x = s.bx + s.r * 1.45
            p0, p1 = view.pt(x, s.by - 0.5 * kit.TIP / s.mm), view.pt(x, s.by + 1.5 * kit.TIP / s.mm)
            fx.line(img, p0, p1, fx.GOLD, 2, a_t)
            for k, name in ((-0.5, ""), (0.0, "centre"), (0.5, ""), (1.0, "1 tip low = 11.75 mm"), (1.5, "")):
                q = view.pt(x, s.by + k * kit.TIP / s.mm)
                fx.line(img, (q[0] - 10, q[1]), (q[0] + (16 if name else 8), q[1]), fx.GOLD, 2, a_t)
                if name:
                    fx.text(img, name, q[0] + 26, q[1], 28, "SemiBold", fx.GOLD, "lm", a_t, stroke=2)
            q = view.pt(s.bx, s.by + low / s.mm)
            fx.circle(img, q, kit.TIP / 2 / s.mm * view.s, fx.VIOLET, 3, a_t)
            fx.chip(img, f"here the cue points {d28.tips_mm(low)}", 60, 900, 32, "SemiBold", fx.FG, fx.BLACK, 0.72, "lt",
                    fx.ramp(t, t_tips + 1.0, 0.5))
        return img

    return frame


# ---------------------------------------------------------------- part cards
def card(part: int, items: list[str]):
    no = core.PART_NO[part]

    def fn(c: core.Ctx):
        def frame(t: float) -> np.ndarray:
            img = fx.canvas()
            col = core.ACCENT[part]
            fx.text(img, f"{no}", fx.W - 150, 540, 760, "Bold", col, "rm", 0.10 * fx.ramp(t, 0.05, 0.6))
            h = 250 + 62 * len(items)
            y0 = (fx.H - h) / 2
            fx.rect(img, 150, y0, 10, h, col, fx.ramp(t, 0.1, 0.4))
            fx.text(img, f"PART {no}", 196, y0 - 4, 34, "SemiBold", col, "lt", fx.ramp(t, 0.15, 0.4))
            fx.text(img, core.PARTS[part], 192, y0 + 48, 124, "Bold", fx.FG, "lt", fx.ramp(t, 0.2, 0.5))
            for i, it in enumerate(items):
                fx.text(img, f"{i + 1}", 198, y0 + 236 + 62 * i, 40, "SemiBold", col, "lt", fx.ramp(t, 0.7 + 0.2 * i, 0.4))
                fx.text(img, it, 252, y0 + 236 + 62 * i, 40, "Regular", fx.FG, "lt", 0.92 * fx.ramp(t, 0.7 + 0.2 * i, 0.4))
            return img
        return frame
    return fn


# ---------------------------------------------------------------- the bridge is a fixed pivot
def pivot_point(s: d28.Side, frames) -> tuple[np.ndarray, float, int]:
    """Least-squares point nearest to the cue lines of the given cut frames; (point px, sd of distances mm, n)."""
    A, b = [], []
    for f in frames:
        L = s.line[s.k0 + f]
        if np.isfinite(L[0]):
            n = math.hypot(L[0], 1)
            A.append((L[0] / n, -1 / n))
            b.append(-L[1] / n)
    A, b = np.array(A), np.array(b)
    P = np.linalg.lstsq(A, b, rcond=None)[0]
    return P, float(np.std(A @ P - b) * s.mm), len(b)


def sc_pivot(c: core.Ctx):
    s = d28.Side("stop", 8)
    clip = fx.Clip(s.hero, deflicker=True)
    soft = kit.Soften(642, far=(1000, 702))      # the next table, right of the player's head, is softened too
    ph = s.phases()
    fa, fb, last = ph["f_addr"], ph["f_back"], s.last
    frames = [f for f in range(fa, last + 1) if np.isfinite(s.line[s.k0 + f, 0])]
    P, sd, n = pivot_point(s, frames)
    dist_mm = (s.bx - P[0]) * s.mm
    c.check("pivot", shot=s.name, sd_mm=round(sd, 3), n=n, ball_to_pivot_mm=round(dist_mm, 0), report_sd=d28.REP2["piv_demo"]["sd"])
    t_fan, t_pt = c.cue("fan"), c.cue("point")
    mid = kit.close_view((P[0] + s.bx) / 2 - 80, P[1] + 30, 1.7, 960, 560)
    th = np.array([math.atan(s.line[s.k0 + f, 0]) for f in frames])
    th0 = float(np.median(th))
    close = fx.View(P[0], P[1], 5.0, 960, 560)
    v_play = snap_speed(last - fa, max(1.0, t_pt - t_fan - 0.6), (0.25, 0.125))
    tm = fx.TMap(240, fa - 60).hold_until(max(0.0, t_fan - 0.25)).play(fa, 1.0).play(last, v_play).hold_until(c.dur + 1)
    x0, x1 = P[0] - 420, s.bx + 10

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        f = tm.src(t)
        u1, u2 = fx.ease((t - 0.3) / 1.2), fx.ease((t - t_pt) / 1.4)
        view = WIDE.mix(mid, u1).mix(close, u2)
        view.draw(img, soft(clip.get(f), int(round(f))))
        a = fx.ramp(t, t_fan - 0.2, 0.4)
        shown = [g for g in frames if g <= f][::2]
        for g in shown:
            L = s.line[s.k0 + g]
            fx.line(img, view.pt(x0, L[0] * x0 + L[1]), view.pt(x1, L[0] * x1 + L[1]), fx.VIOLET, 1, 0.33 * a)
        L = s.line_at(min(f, last))
        if L and f <= last + 0.5:
            fx.line(img, view.pt(x0, L[0] * x0 + L[1]), view.pt(x1, L[0] * x1 + L[1]), fx.VIOLET, 3, a)
        ap = fx.ramp(t, t_pt + 0.3, 0.5)
        fx.circle(img, view.pt(*P), 16 + 10 * (1 - ap), fx.GOLD, 3, ap)
        core.header(img, 2, "1 · The bridge is a fixed pivot", 1.0, "Long stop, shot 8 of 15")
        core.speed_chip(img, fx.speed_label(tm.speed(t)) if tm.speed(t) > 0 else "paused", fx.ramp(t, 0.5, 0.3))
        kit.legend(img, 60, 900, fx.VIOLET, f"{len(shown)} cue lines, backswing and forward stroke", 30, a * (1 - ap))
        # the same lines with their tilt exaggerated ten times about the pivot
        ai = fx.ramp(t, t_fan + 0.4, 0.5)
        if ai > 0:
            X, Y, Wd, Hd = 1300, 700, 560, 300
            fx.panel(img, X, Y, Wd, Hd, fx.BLACK, 0.74 * ai, 16)
            fx.text(img, "the same lines, tilt exaggerated 10×", X + 20, Y + 16, 23, "Regular", fx.MUTED, "lt", ai)
            pc = (X + Wd * 0.42, Y + Hd * 0.58)
            for g, tg in zip(frames, th):
                if g <= f and (g - frames[0]) % 2 == 0:
                    ang = (tg - th0) * 10
                    dx, dy = math.cos(ang), math.sin(ang)
                    fx.line(img, (pc[0] - 220 * dx, pc[1] - 220 * dy), (pc[0] + 300 * dx, pc[1] + 300 * dy), fx.VIOLET, 1, 0.5 * ai)
            fx.circle(img, pc, 9, fx.GOLD, 2, ai)
            fx.text(img, "bridge", pc[0], pc[1] + 20, 21, "SemiBold", fx.GOLD, "mt", ai)
            fx.text(img, "ball →", X + Wd - 18, Y + Hd - 14, 21, "Regular", fx.MUTED, "rb", ai)
        fx.chip(img, f"every line passes within {R('pivot')} mm of one point", 60, 900, 34, "SemiBold", fx.GOLD, fx.BLACK, 0.74, "lt", ap)
        fx.chip(img, f"{d28.REP2['pivot']['stop']['med']:.0f} mm behind the ball on the long stop (median)", 60, 966, 26, "Regular",
                fx.FG, fx.BLACK, 0.66, "lt", fx.ramp(t, t_pt + 1.4, 0.5))
        return img

    return frame


# ---------------------------------------------------------------- forearm square to the cue at contact
def sc_arm(c: core.Ctx):
    s = d28.Side("stop", 8)
    clip = fx.Clip(s.hero, deflicker=True)
    soft = kit.Soften(642, far=(1000, 702))      # the next table, right of the player's head, is softened too
    P = np.load(d28.SV / f"posei-{s.n}.npy")[:, :, :2]         # index i = cut frame 420 + i
    ph = s.phases()
    fb, last = ph["f_back"], s.last
    arm_t, fore = s.rec["arm_t"], s.rec["arm"]["fore_cue"]
    t_frz, t_others = c.cue("freeze"), c.cue("others")
    view = fx.View(640, 520, 1.42, 880, 560)
    f_s = max(422, ph["f_addr"] - 30)
    t_slow = t_frz - (last - 4 - (fb - 30)) / 30
    v1 = snap_speed(fb - 30 - f_s, max(0.6, t_slow - 0.6), (1.0, 0.5, 0.25))
    tm = fx.TMap(240, f_s).hold(0.5).play(fb - 30, v1).hold_until(t_slow).play(last - 4, 1 / 8).play(last, 1 / 16).hold_until(t_others + 0.2) \
        .play(last + 56, 1 / 8).hold_until(c.dur + 1)
    at_c = kit.interp(arm_t, fore, 0.0)
    c.check("numbers", shot=s.name, fore_cue_at_contact=at_c, block_median=R("arm_stop"))

    def joints(f: float):
        i = int(fx.clamp(round(f) - 420, 0, len(P) - 1))
        return P[i, 12], P[i, 14], P[i, 16]

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        f = tm.src(t)
        view.draw(img, soft(clip.get(f), int(round(f))))
        sh, el, wr = joints(f)
        a = fx.ramp(t, 0.5, 0.5)
        L = s.line_at(min(f, last))
        if L:
            fx.line(img, view.pt(120, L[0] * 120 + L[1]), view.pt(s.bx, L[0] * s.bx + L[1]), fx.VIOLET, 3, a)
        fx.line(img, view.pt(*sh), view.pt(*el), fx.WHITE, 4, 0.9 * a)
        fx.line(img, view.pt(*el), view.pt(*wr), fx.GOLD, 5, a)
        for p in (sh, el, wr):
            fx.circle(img, view.pt(*p), 8, fx.WHITE, -1, a)
            fx.circle(img, view.pt(*p), 9, fx.BLACK, 1, a)
        val = kit.interp(arm_t, fore, s.t_ms(f))
        frozen = t >= t_frz and f <= last + 0.5
        core.header(img, 2, "2 · Forearm square to the cue at contact", 1.0, "Long stop, shot 8 of 15")
        sp = tm.speed(t)
        core.speed_chip(img, fx.speed_label(sp) if sp > 0 else "paused", fx.ramp(t, 0.5, 0.3))
        fx.panel(img, 1390, 170, 470, 250, fx.BLACK, 0.72 * a, 18)
        fx.text(img, "FOREARM TO CUE", 1424, 198, 21, "SemiBold", fx.MUTED, "lt", a)
        if val is not None:
            fx.text(img, f"{val:.0f}°", 1424, 232, 104, "Bold", fx.GOLD if frozen else fx.FG, "lt", a)
        fx.text(img, "at contact" if frozen else ("after contact" if f > last + 0.5 else "before contact"), 1424, 362, 28,
                "Regular", fx.MUTED, "lt", a)
        rows = [(f"Long stop {R('arm_stop')}°", "median at contact"), ("Long draw 88°", ""), ("Slow follow 92°", ""),
                ("Side-pocket shots", "3 to 8° short of square")]
        y = 446
        for i, (big, small) in enumerate(rows):
            ai = fx.ramp(t, (t_frz + 0.3) if i == 0 else t_others + 0.9 * (i - 1), 0.4)
            hh = 112 if small else 76
            fx.panel(img, 1390, y, 470, hh, fx.BLACK, 0.72 * ai, 16)
            fx.text(img, big, 1424, y + 38, 32, "SemiBold", fx.FG, "lm", ai)
            if small:
                fx.text(img, small, 1424, y + 82, 24, "Regular", fx.MUTED, "lm", ai)
            y += hh + 12
        return img

    return frame


# ---------------------------------------------------------------- speed repeats: all fifteen long stops
def sc_speed(c: core.Ctx):
    shots = d28.sides("stop")
    clips = [fx.Clip(s.wall) for s in shots]
    TW, TH, X0, Y0, GAP = 376, 212, 14, 150, 4
    # other people stand in the room behind him: on every tile all but the player is softened above the table
    softs = [kit.Soften(642 * TH / 1080, sigma=3.6, grow=1, feather=1.6, ema=0.0) for _ in shots]
    t_slow, t_stat = c.cue("slow"), c.cue("stat")
    tm = fx.TMap(240, 720 - 330).play(720 + 100, 1.0).hold(0.2)
    while tm.end < t_slow - 1.9:
        tm.k.append((tm.end, 720 - 330.0))
        tm.play(720 + 100, 1.0).hold(0.2)
    tm.hold_until(t_slow)
    tm.k.append((tm.end, 720 - 96.0))
    tm.play(720 + 96, 0.125).hold_until(c.dur + 1)
    vs = [s.rec["v"] for s in shots]
    c.check("numbers", v_mean=round(float(np.mean(vs)), 3), v_cv_pct=round(float(np.std(vs, ddof=1) / np.mean(vs) * 100), 2),
            report_cv=R("speed_pct"), report_v=R("speed_ms"))

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        f = tm.src(t)
        k = int(math.floor(f))
        for i, (s, clip) in enumerate(zip(shots, clips)):
            fr = cv2.addWeighted(clip._raw(k), 0.5, clip._raw(k + 1), 0.5, 0)      # two neighbours: no flicker
            x, y = X0 + (i % 5) * (TW + GAP), Y0 + (i // 5) * (TH + GAP)
            fx.paste(img, softs[i](cv2.resize(fr, (TW, TH), interpolation=cv2.INTER_AREA), mkey=k // 4, ramp=6.0), x, y)
            fx.text(img, str(s.n), x + 10, y + 8, 24, "SemiBold", fx.FG, "lt", 1.0, stroke=2)
            if f > 720 + 12:
                fx.text(img, f"{s.rec['v']:.2f} m/s", x + TW - 10, y + TH - 10, 26, "SemiBold", fx.GOLD, "rb",
                        fx.clamp((f - 732) / 16), stroke=2)
        core.header(img, 2, "3 · Speed and tempo repeat", 1.0)
        sp = tm.speed(t)
        core.speed_chip(img, fx.speed_label(sp) if sp > 0 else "paused", fx.ramp(t, 0.4, 0.3))
        fx.text(img, "All fifteen long stops, lined up on contact", 30, 836, 30, "Regular", fx.MUTED, "lt", fx.ramp(t, 0.6, 0.5))
        a = fx.ramp(t, t_stat, 0.5)
        fx.text(img, f"{R('speed_ms'):.1f} m/s", 30, 890, 96, "Bold", fx.FG, "lt", a)
        fx.text(img, f"cue-ball speed on the long stop, spread {R('speed_pct')}%", 420, 950, 34, "Regular", fx.MUTED, "lt", a)
        return img

    return frame


def sc_tempo(c: core.Ctx):
    shots = [s for s in d28.REP["shots"] if s.get("cue_t")]
    tr = kit.Trace((170, 250, 1100, 560), (-1500, 110), (-2.0, 3.6))
    t_acc, t_pause = c.cue("acc"), c.cue("pause")
    still = R("still")

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        core.header(img, 2, "3 · Speed and tempo repeat", 1.0)
        tr.frame(img, 1.0, yticks=((-1, "−1"), (0, "0"), (1, "1"), (2, "2"), (3, "3 m/s")),
                 xticks=((-1500, "1.5 s before"), (-1000, "1.0 s"), (-500, "0.5 s"), (0, "contact")), size=24)
        fx.text(img, f"Cue speed along its line, {len(shots)} long stops", 170, 196, 30, "Regular", fx.MUTED, "lt")
        sweep = fx.lerp(-1500, 0, fx.clamp((t - 0.6) / max(1.0, t_acc - 0.9)))
        for s in shots:
            tr.curve(img, s["cue_t"], s["cue_v"], fx.VIOLET, 2, 0.75, upto=sweep)
        p0, p1 = tr.pt(0, -2.0), tr.pt(0, 3.6)
        fx.dashed(img, p0, p1, fx.GOLD, 2, 10, 8, 0.9)
        a1 = fx.ramp(t, 1.2, 0.5) * (1 - fx.ramp(t, t_acc - 0.4, 0.4))
        q = tr.pt(-560, -0.75)
        fx.text(img, "backswing", q[0], q[1], 26, "SemiBold", fx.MUTED, "mm", a1)
        a2 = fx.ramp(t, t_acc, 0.5)
        q = tr.pt(-40, 3.0)
        fx.arrow(img, (q[0] - 150, q[1] - 50), (q[0] - 12, q[1] - 6), fx.GOLD, 3, 14, a2)
        fx.text(img, "still speeding up", q[0] - 160, q[1] - 66, 28, "SemiBold", fx.GOLD, "rm", a2)
        cards = [(f"{R('accel_n')} of {R('accel_n')}", "long stops and draws still", "accelerating at contact", t_acc),
                 (f"{still[0]} of {still[1]}", "shots with the cue still for 0.25 s", "or longer before the final stroke", t_pause)]
        for i, (big, l1, l2, tc) in enumerate(cards):
            a = fx.ramp(t, tc, 0.5)
            fx.panel(img, 1340, 270 + 270 * i, 520, 230, fx.PANEL, a, 18)
            fx.text(img, big, 1376, 296 + 270 * i, 84, "Bold", fx.GOOD, "lt", a)
            fx.text(img, l1, 1376, 406 + 270 * i, 27, "Regular", fx.FG, "lt", a)
            fx.text(img, l2, 1376, 442 + 270 * i, 27, "Regular", fx.FG, "lt", a)
        return img

    return frame


# ---------------------------------------------------------------- the grip hand lets the cue move
def sc_grip(c: core.Ctx):
    s = d28.Side("stop", 5)
    clip = fx.Clip(s.hero, deflicker=True)
    P = np.load(d28.SV / f"posei-{s.n}.npy")[:, :, :2]
    ph = s.phases()
    fb, last = ph["f_back"], s.last
    wr = np.nanmedian(P[:, 16], axis=0)
    soft = kit.Soften(None)
    view = fx.View(wr[0] + 40, wr[1] + 40, 2.6, 800, 560)
    tm = fx.TMap(240, max(422, ph["f_addr"] - 40)).hold(0.4)
    while tm.end < c.dur:
        tm.play(last + 70, 0.125).hold(0.5)
        tm.k.append((tm.end, float(max(422, ph["f_addr"] - 40))))
    t1, t2, t3 = c.cue("turn"), c.cue("give"), c.cue("lock")
    rows = [(f"{R('turn_ratio')}", "of the forearm's swing is taken up", "by the cue turning in your hand", t1),
            (f"{R('give')} mm", "of give in the fingers for each", "newton of push on the cue", t2),
            ("no lock", "at impact: the grip stays", "as loose as it was", t3)]

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        f = tm.src(t)
        L = s.line_at(min(f, last)) or s.line_at(last)
        view.draw(img, soft(clip.get(f), int(round(f)), (L[0], L[1], 0, 1200)))
        if f <= last + 0.5:
            fx.line(img, view.pt(40, L[0] * 40 + L[1]), view.pt(900, L[0] * 900 + L[1]), fx.VIOLET, 2, 0.8)
        core.header(img, 2, "4 · The grip hand lets the cue move", 1.0, "Long stop, shot 5 of 15")
        sp = tm.speed(t)
        core.speed_chip(img, fx.speed_label(sp) if sp > 0 else "paused", fx.ramp(t, 0.4, 0.3), x=1340)
        for i, (big, l1, l2, tc) in enumerate(rows):
            a = fx.ramp(t, tc, 0.5)
            fx.panel(img, 1370, 190 + 250 * i, 506, 222, fx.BLACK, 0.74 * a, 18)
            fx.text(img, big, 1404, 214 + 250 * i, 70, "Bold", fx.GOOD, "lt", a)
            fx.text(img, l1, 1404, 314 + 250 * i, 26, "Regular", fx.FG, "lt", a)
            fx.text(img, l2, 1404, 348 + 250 * i, 26, "Regular", fx.FG, "lt", a)
        return img

    return frame


SCENES = [
    dict(id="card_correct", part=2, pad=0.6, min=4.2,
         fn=card(2, ["The bridge", "The forearm at contact", "Speed and tempo", "The grip hand", "Head and arm path", "Cut-shot aim"]),
         say="First, what you do correctly. Six things."),
    dict(id="pivot", part=2, fn=sc_pivot, pad=1.2,
         say=(f"One. Your bridge is a fixed pivot. {{fan}} Here is every cue line of one stroke, through the backswing and "
              f"into the forward stroke. {{point}} They all pass within {R('pivot')} millimetres of one point.")),
    dict(id="arm", part=2, fn=sc_arm, pad=1.2,
         say=(f"Two. On the long shots your forearm is square to the cue at contact. {{freeze}} {R('arm_stop')} degrees on the "
              f"long stop, {{others}} 88 on the long draw, 92 on the slow follow. On the side-pocket shots it stays 3 to 8 "
              "degrees short of square.")),
    dict(id="speed", part=2, fn=sc_speed, pad=1.0,
         say=(f"Three. Your speed repeats. {{slow}} These are all fifteen long stops, lined up on contact. {{stat}} The cue ball "
              f"leaves at about {R('speed_ms'):.1f} metres a second, and that speed varies by only {R('speed_pct')} percent.")),
    dict(id="tempo", part=2, fn=sc_tempo, pad=1.0,
         say=(f"The cue's speed traces lie on top of each other. {{acc}} All {R('accel_n')} measured long stops and draws were "
              f"still accelerating at contact. {{pause}} And the cue paused for at least a quarter of a second before the "
              f"final stroke on {R('still')[0]} of {R('still')[1]} shots.")),
    dict(id="grip", part=2, fn=sc_grip, pad=1.0,
         say=(f"Four. Your grip hand lets the cue move. {{turn}} The cue turns in your hand by {R('turn_ratio')} of what the "
              f"forearm swings. {{give}} Your fingers give {R('give')} millimetres for each newton of push. {{lock}} And "
              "nothing locks at impact.")),
]
