"""Scenes on single side-view shots of 28 November: the tip's rise on the long stop, the cold open."""

from __future__ import annotations

import math

import numpy as np

import core
import d28
import fx
import kit
from side_ov import SideOverlay

WIDE = fx.View(960, 540, 1.0, 960, 540)


def snap_speed(frames: float, seconds: float, options=(1.0, 0.5, 0.25, 0.125)) -> float:
    """The slowest listed speed that still plays `frames` (at 240 fps) within `seconds`."""
    for v in sorted(options):
        if frames / (240 * v) <= seconds:
            return v
    return max(options)


def readout(img, x, y, low_mm: float, label: str, alpha: float = 1.0, color=fx.FG) -> None:
    """Big tip-width number with the millimetres under it."""
    if alpha <= 0.003:
        return
    t = d28.tip_text(abs(low_mm))
    fx.text(img, label.upper(), x, y, 21, "SemiBold", fx.MUTED, "lt", alpha)
    w = fx.text(img, t, x, y + 34, 92, "Bold", color, "lt", alpha)
    side = "low" if low_mm >= 0 else "high"
    fx.text(img, ("tips " if float(t) > 1 else "tip ") + side, x + w + 16, y + 34 + 46, 34, "SemiBold", color, "lt", alpha)
    fx.text(img, f"{abs(low_mm):.1f} mm {'below' if low_mm >= 0 else 'above'} centre", x, y + 142, 26, "Regular", fx.MUTED, "lt", alpha)


def sc_rise(c: core.Ctx):
    s = d28.Side("stop", 3)
    ov = SideOverlay(s, "hero")
    clip = fx.Clip(s.hero, deflicker=True)
    ph = s.phases()
    fa, fb, last = ph["f_addr"], ph["f_back"], s.last
    soft = kit.Soften(642, head_guard=True)      # a man stands right behind the player's head in this shot
    close = fx.View(s.bx - 62, s.by - 4, 4.5, 800, 560)
    t_set, t_back, t_fwd, t_frz, t_aft = (c.cue(k) for k in ("set", "back", "fwd", "freeze", "after"))
    # wide, real time, ending just before the narration reaches the set
    d0 = t_set - 0.7
    f_end0 = last + 96
    f_start0 = max(0.0, f_end0 - d0 * 240)
    intro = fx.TMap(240, f_start0).hold(d0 - (f_end0 - f_start0) / 240).play(f_end0, 1.0)
    # close replay
    fwd_slow = last - 9
    t_play_fwd = t_frz - ((fwd_slow - fb) / 30 + (last - fwd_slow) / 7.5)
    v_back = snap_speed(fb - fa, max(0.5, t_play_fwd - t_back - 0.15), (0.5, 0.25, 0.125))
    rep = (fx.TMap(240, fa, t_set - 0.7).hold_until(t_back).play(fb, v_back).hold_until(t_play_fwd)
           .play(fwd_slow, 1 / 8).play(last, 1 / 32).hold_until(t_aft).play(last + 64, 1 / 8))
    lows = {f: s.low_mm(f) for f in range(fa - 4, last + 1)}
    trace = kit.Trace((1452, 778, 392, 150), (s.t_ms(fa) - 40, 0), (-0.12, 1.25), flip=True)
    tr_t = [s.t_ms(f) for f in sorted(lows)]
    tr_y = [None if lows[f] is None else lows[f] / kit.TIP for f in sorted(lows)]
    rise = s.addr - s.contact
    kit.check_side(c, s, "hero", (fa, fb, last - 4, last))
    c.check("numbers", shot=s.name, set_mm=s.addr, contact_mm=s.contact, rise_mm=round(rise, 2), last_frame_mm=round(lows[last], 2))

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        if t < t_set - 0.7:
            f = intro.src(t)
            WIDE.draw(img, soft(clip.get(f), int(round(f))))
            core.header(img, 3, "1 · The tip rises on the long stop", fx.ramp(t, 0.2, 0.4))
            core.speed_chip(img, "real time", fx.ramp(t, 0.3, 0.3))
            return img
        f = rep.src(t)
        u = fx.ease((t - (t_set - 0.7)) / 0.9)
        view = WIDE.mix(close, u)
        view.draw(img, soft(clip.get(f), int(round(f))) if u < 1 else clip.get(f))
        if u >= 1:
            kit.blur_above(img, view, 640)
        before = f <= last + 0.01
        a0 = fx.ramp(t, t_set - 0.1, 0.4)
        ov.draw_ball(img, view, a0 * (1.0 if before else max(0.0, 1 - (f - last) / 6)))
        low = lows.get(int(round(f))) if before else None
        if before:
            ov.draw_cue(img, view, f, fx.ramp(t, t_set + 0.25, 0.4))
        ov.draw_level(img, view, s.addr, fx.GOLD, fx.ramp(t, t_set + 0.9, 0.4), label=None)
        core.header(img, 3, "1 · The tip rises on the long stop", 1.0, "Long stop, shot 3 of 15")
        sp = rep.speed(t)
        core.speed_chip(img, "frame by frame" if 0 < sp < 0.05 else fx.speed_label(sp), a0, x=1340)
        # panel
        pa = fx.ramp(t, t_set + 0.5, 0.5)
        fx.panel(img, 1370, 130, 516, 838, fx.BLACK, 0.72 * pa, 18)
        cx, cy, R = 1592, 356, 138
        kit.face(img, cx, cy, R, pa)
        kit.face_level(img, cx, cy, R, s.addr, fx.GOLD, fx.ramp(t, t_set + 0.9, 0.4), "set")
        at_contact = t >= t_frz
        shown = s.contact if (at_contact or not before) else (low if low is not None else s.addr)
        kit.face_tip(img, cx, cy, R, shown, fx.VIOLET, pa)
        readout(img, 1404, 528, shown, "at contact" if at_contact or not before else "the cue points", pa,
                fx.FG)
        ra = fx.ramp(t, t_frz + 0.5, 0.5)
        if ra > 0:
            k = R / kit.BALL_R
            fx.arrow(img, (cx - R * 0.55, cy + s.addr * k), (cx - R * 0.55, cy + s.contact * k + 4), fx.GOLD, 3, 12, ra)
            fx.chip(img, f"rose {d28.tip_text(rise)} tip  ({rise:.1f} mm)", 1404, 704, 26, "SemiBold", fx.GOLD, fx.BLACK, 0.0, "lt", ra, 0, 4)
        trace.frame(img, pa, yticks=((0, "centre"), (0.5, "½"), (1.0, "1")), xticks=((-900, "0.9 s before"), (0, "contact")), size=19)
        ps = trace.pt(trace.xr[0], s.addr / kit.TIP), trace.pt(trace.xr[1], s.addr / kit.TIP)
        fx.dashed(img, ps[0], ps[1], fx.GOLD, 2, 8, 6, 0.9 * pa)
        t_now = s.t_ms(min(f, last))
        trace.curve(img, tr_t, tr_y, fx.VIOLET, 3, pa, upto=t_now)
        if low is not None and before:
            trace.dot(img, t_now, low / kit.TIP, fx.VIOLET, 5, pa)
        if not before:
            fx.chip(img, "result: the cue ball rolled forward", 60, 950, 30, "SemiBold", fx.BAD, fx.BLACK, 0.66, "lt",
                    fx.ramp(t, t_aft + 0.5, 0.4))
        return img

    frame.finish = lambda: c.check("head edge", **soft.guard_summary())
    return frame


def sc_cold(c: core.Ctx):
    """Two long stops side by side at the ball, frame by frame into contact."""
    shots = [d28.Side("stop", 12), d28.Side("stop", 3)]
    ovs = [SideOverlay(s, "hero") for s in shots]
    clips = [fx.Clip(s.hero, deflicker=True) for s in shots]
    phs = [s.phases() for s in shots]
    views = [fx.View(s.bx - 86, s.by - 6, 3.6, 480 + i * 960, 600, (i * 960, 0, 960, 1080)) for i, s in enumerate(shots)]
    t_line, t_frz, t_res = c.cue("line"), c.cue("freeze"), c.cue("result")
    t_go = t_frz - (22 / 30 + 9 / 7.5)
    maps = []
    for s, ph in zip(shots, phs):
        maps.append(fx.TMap(240, s.last - 150).play(ph["f_addr"] if ph["f_addr"] > s.last - 150 else s.last - 150, 1.0)
                    .hold_until(0.01).play(s.last - 31, snap_speed(119, max(0.6, t_go - 0.3), (1.0, 0.5, 0.25))).hold_until(t_go)
                    .play(s.last - 9, 1 / 8).play(s.last, 1 / 32).hold_until(c.dur - 1.6).play(s.last + 40, 1 / 8))
    names = [("stopped dead", fx.GOOD), ("rolled forward", fx.BAD)]
    for s in shots:
        kit.check_side(c, s, "hero", (s.last - 31, s.last))
        c.check("numbers", shot=s.name, set_mm=s.addr, contact_mm=s.contact)

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        for i, (s, ov, clip, view, tm) in enumerate(zip(shots, ovs, clips, views, maps)):
            f = tm.src(t)
            view.draw(img, clip.get(f))
            kit.blur_above(img, view, 640)
            before = f <= s.last + 0.01
            a = fx.ramp(t, t_line - 0.3, 0.5)
            sub, lv = view.roi(img), view.local()
            ov.draw_ball(sub, lv, a * (1.0 if before else max(0.0, 1 - (f - s.last) / 6)))
            if before:
                ov.draw_cue(sub, lv, f, a)
            x0 = i * 960
            ov.draw_level(sub, lv, s.addr, fx.GOLD, fx.ramp(t, t_line + 0.6, 0.5), label="set", side="r")
            fa = fx.ramp(t, t_frz + 0.2 + 1.2 * i, 0.5)
            fx.chip(img, f"met the ball {d28.tip_text(s.contact)} tip low", x0 + 480, 842, 36, "SemiBold", fx.FG, fx.BLACK, 0.7, "mt", fa)
            ra = fx.ramp(t, t_res + 2.2 * i, 0.5)
            fx.chip(img, names[i][0], x0 + 480, 916, 36, "SemiBold", names[i][1], fx.BLACK, 0.7, "mt", ra)
        fx.rect(img, 958, 0, 4, 1080, fx.BG)
        sp = maps[1].speed(t)
        core.speed_chip(img, "frame by frame" if 0 < sp < 0.05 else fx.speed_label(sp), fx.ramp(t, 0.3, 0.3))
        fx.chip(img, "Long stop · 28 November · 240 frames a second", 40, 40, 26, "SemiBold", fx.FG, fx.BLACK, 0.6, "lt", fx.ramp(t, 0.3, 0.4))
        return img

    return frame


SCENES = [
    dict(id="rise", part=3, fn=sc_rise, pad=1.6,
         say=(f"One. On the long stop, the tip rises. {{set}} This is shot three. At the set, the cue points "
              f"{d28.tip_text(d28.Side('stop', 3).addr)} of a tip below centre. {{back}} Through the backswing it stays low. "
              f"{{fwd}} On the way forward it climbs, {{freeze}} and it meets the ball only "
              f"{d28.tip_text(d28.Side('stop', 3).contact)} of a tip low: almost centre ball. {{after}} "
              "With that little backspin, the cue ball rolled forward.")),
]
