"""The opening and the close: title over one stroke in slow motion, what was filmed, what was found, the film's parts,
and the end card."""

from __future__ import annotations

import json
import math
import sys

import cv2
import numpy as np

import core
import d28
import d30
import fx
import kit
from scenes_a import WIDE
from scenes_d import Close
from side_ov import SideOverlay

sys.path.insert(0, str(d28.ROOT / "full"))
import facts_full as FF  # noqa: E402
from facts_full import r as R  # noqa: E402

T = kit.TIP
WORDS = {4: "four", 5: "five", 6: "six", 10: "ten", 12: "twelve", 13: "thirteen", 15: "fifteen", 19: "nineteen", 90: "ninety",
         180: "a hundred and eighty"}
# Dr. Dave's fundamentals checklist as tallied on the published report page (46 items)
TALLY = [("doing", 19, fx.GOOD, "you do"), ("partly", 13, fx.GOLD, "partly"), ("work", 4, fx.BAD, "to work on"),
         ("nomeasure", 6, fx.OTHER, "not measurable from video"), ("nofilm", 4, fx.DIM, "not filmed: mechanical bridge")]
CORRECT = ["The bridge", "The forearm at contact", "Speed and tempo", "The grip hand", "Head and arm path", "Cut-shot aim"]
IMPROVE = ["The tip rises on the long stop", "The cue turns clockwise", "The long draw is hit high", "The lead-up varies",
           "Head and shoulder come up on draw"]
N28, N30 = len(d28.CUTS), len(d30.keys("F2")) + len(d30.keys("F4"))
assert (N28, N30) == (90, 90)


# ---------------------------------------------------------------- small drawing helpers
def dim(img: np.ndarray, k: float) -> None:
    """Multiply the picture's brightness by k."""
    if k < 0.997:
        cv2.convertScaleAbs(img, dst=img, alpha=float(k), beta=0)


def shade(img: np.ndarray, y0: float, y1: float, a0: float, a1: float) -> None:
    """Darken rows y0..y1 by a share of black that runs from a0 (top) to a1 (bottom)."""
    y0, y1 = int(max(0, y0)), int(min(img.shape[0], y1))
    if y1 <= y0 or max(a0, a1) <= 0.003:
        return
    a = (1.0 - np.linspace(a0, a1, y1 - y0, dtype=np.float32))[:, None, None]
    img[y0:y1] = (img[y0:y1] * a).astype(np.uint8)


def kicker(img, label: str, x: float, y: float, color, alpha: float = 1.0, size: int = 28) -> None:
    fx.rect(img, x, y + 2, 6, size - 2, color, alpha)
    fx.text(img, label.upper(), x + 20, y, size, "SemiBold", color, "lt", alpha)


def readout(img, x: float, y: float, label: str, value: str, alpha: float, color=fx.FG, size: int = 92) -> None:
    fx.text(img, label.upper(), x, y, 24, "SemiBold", fx.MUTED, "lt", alpha, stroke=2)
    fx.text(img, value, x, y + 36, size, "Bold", color, "lt", alpha, stroke=3)


def balanced(s: str, width: float, size: int, weight: str = "Regular") -> list[str]:
    """Wrap to `width`; when that takes more than one line, narrow the block until the lines are about even."""
    lines = fx.wrap(s, width, size, weight)
    if len(lines) < 2:
        return lines
    for w in np.arange(0.5, 1.001, 0.02) * width:
        trial = fx.wrap(s, float(w), size, weight)
        if len(trial) == len(lines):
            return trial
    return lines


def clock(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 60}:{s % 60:02d}"


def part_starts(c: core.Ctx) -> list[float]:
    """Film time (s) at which each part after the opening starts."""
    return [b * c.total for b in c.bounds]


# ---------------------------------------------------------------- title: one stroke, slowed, with its numbers
T_HIT = 3.6          # scene time of contact (s)
FAR8 = (1000, 702)   # long stop 8, wide: the next table lies right of the player's head, above his own table's rail


class Stroke:
    """Long stop 8 from the side, with the cue's line and the arm as the film's other scenes draw them."""

    def __init__(self):
        s = self.s = d28.Side("stop", 8)
        self.clip = fx.Clip(s.hero, deflicker=True)
        self.soft = kit.Soften(642, far=FAR8)
        self.P = np.load(d28.SV / f"posei-{s.n}.npy")[:, :, :2]        # index i = cut frame 420 + i
        ph = s.phases()
        self.fa, self.fb, self.last = ph["f_addr"], ph["f_back"], s.last
        self.rec = s.rec

    def joints(self, f: float):
        i = int(fx.clamp(round(f) - 420, 0, len(self.P) - 1))
        return self.P[i, 12], self.P[i, 14], self.P[i, 16]

    def picture(self, img, view: fx.View, f: float) -> None:
        view.draw(img, self.soft(self.clip.get(f), int(round(f))))

    def lines(self, img, view: fx.View, f: float, a: float) -> None:
        s = self.s
        sh, el, wr = self.joints(f)
        L = s.line_at(min(f, self.last))
        if L:
            x0 = min(wr[0], el[0]) - 150
            fx.line(img, view.pt(x0, L[0] * x0 + L[1]), view.pt(s.bx, L[0] * s.bx + L[1]), fx.VIOLET, 3, a)
        fx.line(img, view.pt(*sh), view.pt(*el), fx.WHITE, 4, 0.9 * a)
        fx.line(img, view.pt(*el), view.pt(*wr), fx.GOLD, 5, a)
        for p in (sh, el, wr):
            fx.circle(img, view.pt(*p), 8, fx.WHITE, -1, a)
            fx.circle(img, view.pt(*p), 9, fx.BLACK, 1, a)

    def values(self, f: float) -> tuple[float, float | None, float | None]:
        """(ms to contact, cue speed m/s, forearm-to-cue angle) at cut frame f. The speed trace is smoothed across the
        hit, which pulls its last few samples down; in the forward stroke the readout therefore never falls, and it
        ends on the speed at impact that the report gives for this shot."""
        t = self.s.t_ms(f)
        ct, cv_ = self.rec["cue_t"], self.rec["cue_v"]
        v = kit.interp(ct, cv_, t)
        if v is not None and f > self.fb:
            t_b = self.s.t_ms(self.fb)
            v = min(self.rec["v_cue"], max([v] + [b for a, b in zip(ct, cv_) if b is not None and t_b <= a <= t]))
            if f >= self.last:
                v = self.rec["v_cue"]
        return t, v, kit.interp(self.rec["arm_t"], self.rec["arm"]["fore_cue"], t)


def title_block(img, a: float, sub: str, y: float = 470, rise: float = 0.0) -> None:
    if a <= 0.003:
        return
    fx.text(img, "STROKE ANALYSIS", fx.W / 2, y + rise, 172, "Bold", fx.FG, "mm", a)
    fx.rect(img, fx.W / 2 - 110, y + 112 + rise, 220, 6, fx.VIOLET, a)
    fx.text(img, sub, fx.W / 2, y + 178 + rise, 42, "Regular", fx.FG, "mm", 0.9 * a)


def sc_title(c: core.Ctx):
    st = Stroke()
    s, fb, last = st.s, st.fb, st.last
    f_s = 424
    t3 = T_HIT - 4 / 15.0
    t2 = t3 - (last - 4 - fb) / 30.0
    hold0 = t2 - (fb - f_s) / 120.0
    assert hold0 >= 0.2, hold0
    tm = (fx.TMap(240, f_s).hold(hold0).play(fb, 0.5).play(last - 4, 1 / 8).play(last, 1 / 16).play(last + 170, 1 / 8)
          .hold_until(c.dur + 1))
    v1 = fx.View(1040, 560, 1.08, 960, 540)
    kit.check_side(c, s, "hero", (st.fa, fb, last))
    at = st.values(last)
    c.check("numbers", shot=s.name, cue_speed_last_frame=round(at[1], 3), fore_cue_last_frame=round(at[2], 1), report_v_cue=st.rec["v_cue"])

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        f = tm.src(t)
        view = WIDE.mix(v1, fx.clamp(t / c.dur))
        st.picture(img, view, f)
        before = f <= last + 0.01
        hud = fx.ramp(t, 0.7, 0.5) * (1 - fx.ramp(t, T_HIT + 0.5, 0.4))
        if hud > 0:
            st.lines(img, view, min(f, last), hud * (1.0 if before else max(0.0, 1 - (f - last) / 10)))
            shade(img, 760, fx.H, 0.0, 0.62 * hud)
            tms, v, ang = st.values(min(f, last))
            readout(img, 96, 842, "to contact" if before else "contact", f"{max(0.0, -tms) / 1000:.2f} s", hud)
            if v is not None:
                readout(img, 500, 842, "cue speed", f"{abs(v):.1f} m/s", hud)
            if ang is not None:
                readout(img, 960, 842, "forearm to cue", f"{ang:.0f}°", hud, fx.GOLD)
            sp = tm.speed(t)
            core.speed_chip(img, fx.speed_label(sp) if sp > 0 else "paused", hud)
            fx.chip(img, "Long stop · 28 November · 240 frames a second", 44, 40, 26, "SemiBold", fx.FG, fx.BLACK, 0.6, "lt", hud)
        fl = fx.window(t, T_HIT - 0.02, T_HIT + 0.05, 0.05)
        if fl > 0:
            cv2.addWeighted(img, 1 - 0.28 * fl, np.full_like(img, 255), 0.28 * fl, 0, dst=img)
        ta = fx.ramp(t, T_HIT + 0.75, 0.7)
        dim(img, 1 - 0.66 * ta)
        title_block(img, ta, f"{N28 + N30} shots in slow motion · 28 and 30 November 2026", rise=14 * (1 - fx.ease(ta)))
        return img

    return frame


# ---------------------------------------------------------------- what was filmed
REAR_TOP = 606      # rear camera: rows above the far rail hold other people; they are kept out of the picture


def wall_tiles() -> list[dict]:
    tiles = []
    for b in ("stop", "adraw", "afollow", "dstop", "dfollow", "ddraw", "rear", "cut"):
        for name in sorted(k for k in d28.CUTS if d28.CUTS[k]["block"] == b):
            crop = None if b not in ("rear", "cut") else (0, 366 if b == "cut" else 300, 540, 304)
            tiles.append(dict(path=d28.SRC / "wall28" / f"{name}.mp4", c=720.0, fps=240, crop=crop, gain=1.0))
    for key in sorted(d30.keys("F2") + d30.keys("F4")):
        tiles.append(dict(path=d28.SRC / "wall30" / f"{key}.mp4", c=360.5, fps=120, crop=None, gain=1.75))
    assert len(tiles) == N28 + N30
    return tiles


class Wall:
    """Every shot at once: 15 x 12 tiles, each slowed eight times and lined up on its moment of contact."""

    TW, TH = 128, 72

    def __init__(self, y0: int = 108):
        self.tiles, self.y0 = wall_tiles(), y0
        for tl in self.tiles:
            tl["clip"] = fx.Clip(tl["path"])

    def draw(self, img, rel: float, t_in: float, alpha: float = 1.0) -> None:
        """rel: seconds of real time from contact; t_in: seconds since the wall began to appear."""
        TW, TH = self.TW, self.TH
        for i, tl in enumerate(self.tiles):
            a = fx.ramp(t_in, 0.1 + 0.004 * i, 0.4) * alpha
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
            if tl["gain"] != 1.0:
                sm = cv2.convertScaleAbs(sm, alpha=tl["gain"], beta=0)
            fx.paste(img, sm, (i % 15) * TW, self.y0 + (i // 15) * TH, a)


class Cameras:
    """The four camera positions of 28 November, side by side."""

    def __init__(self):
        s8, d6 = d28.Side("stop", 8), d28.Side("dstop", 6)
        self.cells = [
            dict(clip=fx.Clip(s8.hero, deflicker=True), view=fx.fit_view(1920, 1080, (0, 0, 958, 538)), soft=kit.Soften(642, far=FAR8),
                 label="From the side · long shots"),
            dict(clip=fx.Clip(d6.hero, deflicker=True), view=fx.fit_view(1920, 1080, (0, 542, 958, 538)), soft=kit.Soften(560),
                 label="From the side · side-pocket shots"),
            dict(clip=fx.Clip(d28.SRC / "hero28/cut_04.mp4", deflicker=True),
                 view=fx.View(520, 960, 0.5625, 962 + 239, 540, (962, 0, 477, 1080)), soft=kit.Soften(250), label="From in front"),
            dict(clip=fx.Clip(d28.SRC / "hero28/rear_01.mp4", deflicker=True),
                 view=fx.View(520, 1264, 0.83, 1443 + 238, 540, (1443, 0, 477, 1080)), soft=None, label="From behind"),
        ]

    def draw(self, img, f: int, a_label: float) -> None:
        for ce in self.cells:
            raw = ce["clip"].get(f)
            ce["view"].draw(img, ce["soft"](raw, f) if ce["soft"] else raw)
            if ce["soft"] is None:
                kit.blur_above(img, ce["view"], REAR_TOP)
            bx, by, bw, bh = ce["view"].box
            fx.chip(img, ce["label"], bx + 24, by + 40, 28, "SemiBold", fx.FG, fx.BLACK, 0.66, "lt", a_label)


def caption(img, day: str, head: str, sub: str, a: float, color=fx.GOLD) -> None:
    """A lower-third: day, what was filmed, and the numbers."""
    if a <= 0.003:
        return
    shade(img, 700, fx.H, 0.0, 0.86 * a)
    kicker(img, day, 80, 840, color, a, 30)
    fx.text(img, head, 80, 884, 66, "Bold", fx.FG, "lt", a)
    fx.text(img, sub, 80, 972, 36, "Regular", fx.FG, "lt", 0.92 * a)


def sc_filmed(c: core.Ctx):
    wall = Wall()
    cams = Cameras()
    close30 = Close("F2_r3_s08", 150, h=560, ball_x=1180)      # one stop shot of the drill at native 4K detail
    t_a, t_b = c.cue("a"), c.cue("b")
    # the wall runs from 1.1 s before contact to 0.5 s after it, eight times slower
    w0, w1 = 0.0, t_a + 0.4
    # cameras: the stroke once in real time, then the hit again four times slower
    tm = fx.TMap(240, 720 - 330, t_a - 0.3).play(720 + 110, 1.0).hold(0.2)
    tm.k.append((tm.end, 720 - 130.0))
    tm.play(720 + 150, 0.25).hold_until(c.dur + 1)
    # the drill shot: into the hit in real time, then the hit again eight times slower
    H = d30.F_HIT
    ts = fx.TMap(120, H - 200, t_b - 0.3).play(H + 60, 1.0).hold(0.15)
    ts.k.append((ts.end, H - 40.0))
    ts.play(H + 60, 0.125).hold_until(c.dur + 1)

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        if t < w1:
            rel = fx.lerp(-0.95, 0.55, fx.clamp((t - 0.5) / (w1 - 0.9)))
            wall.draw(img, rel, t, 1 - fx.ramp(t, t_a - 0.3, 0.5))
            a = fx.ramp(t, 0.5, 0.5) * (1 - fx.ramp(t, t_a - 0.5, 0.4))
            if a > 0:
                fx.panel(img, 480, 386, 960, 308, fx.BLACK, 0.74 * a, 26)
                fx.text(img, f"{N28 + N30} shots", fx.W / 2, 500, 150, "Bold", fx.FG, "mm", a)
                fx.text(img, "two sessions · every shot lined up on the moment of contact", fx.W / 2, 622, 30, "Regular", fx.MUTED, "mm", a)
        if t_a - 0.3 <= t < t_b + 0.3:
            a = fx.ramp(t, t_a - 0.3, 0.5) * (1 - fx.ramp(t, t_b - 0.2, 0.5))
            layer = fx.canvas()
            cams.draw(layer, int(round(tm.src(t))), fx.ramp(t, t_a + 0.2, 0.4))
            caption(layer, "28 November", "Dr. Dave's stroke procedure", f"{N28} shots · 240 frames a second · four camera positions",
                    fx.ramp(t, t_a, 0.5))
            sp = tm.speed(t)
            core.speed_chip(layer, fx.speed_label(sp) if sp > 0 else "paused", fx.ramp(t, t_a + 0.2, 0.3))
            if a >= 0.997:
                img[:] = layer
            elif a > 0:
                cv2.addWeighted(layer, a, img, 1 - a, 0, dst=img)
        if t >= t_b - 0.3:
            a = fx.ramp(t, t_b - 0.3, 0.5)
            layer = fx.canvas()
            close30.draw(layer, ts.src(t))
            caption(layer, "30 November", "The stop and draw drills", f"{N30} more shots · 4K at 120 frames a second · scored as you played them",
                    fx.ramp(t, t_b, 0.5), fx.SKY)
            sp = ts.speed(t)
            core.speed_chip(layer, fx.speed_label(sp) if sp > 0 else "paused", fx.ramp(t, t_b + 0.2, 0.3))
            if a >= 0.997:
                img[:] = layer
            elif a > 0:
                cv2.addWeighted(layer, a, img, 1 - a, 0, dst=img)
        return img

    return frame


# ---------------------------------------------------------------- what was found
def tally_bar(img, x0: float, y0: float, cell: int, gap: int, h: int, t: float, t0: float, alpha: float) -> None:
    total = sum(n for _, n, _, _ in TALLY)
    starts = np.cumsum([0] + [n for _, n, _, _ in TALLY])
    for i in range(total):
        fx.rect(img, x0 + i * (cell + gap), y0, cell, h, fx.WHITE, 0.10 * alpha)
    for j, (_, n, col, _) in enumerate(TALLY):
        for i in range(n):
            a = fx.ramp(t, t0 + 0.022 * (starts[j] + i), 0.22) * alpha
            fx.rect(img, x0 + (starts[j] + i) * (cell + gap), y0, cell, h, col, a)


def sc_found(c: core.Ctx):
    assert [n for _, n, _, _ in TALLY] == [19, 13, 4, 6, 4] and sum(n for _, n, _, _ in TALLY) == 46
    p4 = FF.pos4()
    s = d28.Side("stop", 3)
    ov = SideOverlay(s, "hero")
    clip = fx.Clip(s.hero, deflicker=True)
    ph = s.phases()
    fa, fb, last = ph["f_addr"], ph["f_back"], s.last
    close = fx.View(s.bx, s.by, 3.9, 1250, 610)
    assert close.pt(1920, 0)[0] >= fx.W          # the picture fills the frame to its right edge
    lows = {f: s.low_mm(f) for f in range(fa - 4, last + 1)}
    kit.check_side(c, s, "hero", (fa, fb, last - 4, last))
    rises = [x.addr - x.contact for x in d28.sides("stop") if x.addr is not None and x.contact is not None]
    fwd = sum(x.rec["group"] == "forward" for x in d28.sides("stop"))
    assert fwd == R("fwd_of_15") and len(rises) == R("rise_n") and abs(float(np.mean(rises)) - R("rise_mm")) < 0.06
    c.check("numbers", tally={k: n for k, n, _, _ in TALLY}, rise_mean=round(float(np.mean(rises)), 2), n_rise=len(rises), forward=fwd,
            band=(p4["good_set_min"], p4["good_set_max"]), inside=(p4["in_good"], p4["in_n"]), outside=(p4["out_good"], p4["out_n"]),
            shot=s.name, set_mm=s.addr, contact_mm=s.contact)
    t_tally, t_good = c.cue("tally"), c.cue("good")
    tg = [c.cue(k) for k in ("g1", "g2", "g3", "g4")]
    t_cost, t_rise, t_roll, t_drill = (c.cue(k) for k in ("cost", "rise", "roll", "drill"))
    t_none = t_drill + 2.2
    # the rise, close on the ball: set, backswing, then forward into contact just before "rolled forward"
    t_c = t_roll - 0.25
    fwd_slow = last - 9
    t_fwd = t_c - ((fwd_slow - fb) / 30 + (last - fwd_slow) / 7.5)
    v_back = 0.5 if (fb - fa) / 120 <= max(0.4, t_fwd - t_cost - 0.5) else 1.0
    tm = (fx.TMap(240, fa, t_cost - 0.4).hold_until(t_fwd - (fb - fa) / (240 * v_back)).play(fb, v_back).hold_until(t_fwd)
          .play(fwd_slow, 1 / 8).play(last, 1 / 32).hold(0.9).play(last + 70, 1 / 8).hold_until(c.dur + 1))
    stats = [
        (R("pivot").replace(" to ", "–") + " mm", "THE BRIDGE", "Every cue line of one stroke passes within this of one point."),
        (f"{R('arm_stop')}°", "THE FOREARM", "To the cue at contact on the long stop. Square is 90°."),
        (f"{R('speed_pct')}%", "THE SPEED", f"Spread of the cue ball's speed on the long stop, round {R('speed_ms'):.1f} m/s."),
        (f"{R('aim')}°", "THE AIM", "Average cue-ball direction from the made-shot line on the cut shots."),
    ]
    TW, TH = 860, 340                                    # the four tiles, two by two
    tiles = [(90 + (i % 2) * (TW + 30), 290 + (i // 2) * (TH + 30)) for i in range(4)]
    stat_lines = [balanced(d, TW - 80, 31) for _, _, d in stats]
    assert all(len(x) <= 2 for x in stat_lines), stat_lines
    BAND = (7.0, 9.5)        # mm below centre: the band the shots are counted in (facts_full.pos4)
    assert sum(BAND[0] <= p[0] <= BAND[1] for p in p4["pts"]) == p4["in_n"] and BAND[0] <= p4["good_set_min"] and p4["good_set_max"] <= BAND[1]
    lo, hi = d28.tip_text(BAND[0]), d28.tip_text(BAND[1])
    assert (lo, hi) == (d28.tip_text(p4["good_set_min"]), d28.tip_text(p4["good_set_max"]))
    rise_txt = d28.tip_text(R("rise_mm"))

    def head(img, label: str, title: str, color, a: float) -> None:
        kicker(img, label, 90, 84, color, a, 30)
        fx.text(img, title, 90, 132, 76, "Bold", fx.FG, "lt", a)

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        # 1 the checklist
        a1 = fx.ramp(t, 0.15, 0.4) * (1 - fx.ramp(t, t_good - 0.45, 0.4))
        if a1 > 0:
            head(img, "What the camera found", "Scored against Dr. Dave's checklist", fx.GOOD, a1)
            cell, gap = 30, 9
            x0 = (fx.W - (46 * (cell + gap) - gap)) / 2
            tally_bar(img, x0, 350, cell, gap, 170, t, t_tally, a1)
            fx.text(img, "46 stroke fundamentals, one bar each", fx.W / 2, 308, 30, "Regular", fx.MUTED, "mm", a1 * fx.ramp(t, t_tally - 0.2, 0.4))
            starts = np.cumsum([0] + [n for _, n, _, _ in TALLY])
            colw = (46 * (cell + gap) - gap) / len(TALLY)
            for j, (_, n, col, label) in enumerate(TALLY):
                aj = a1 * fx.ramp(t, t_tally + 0.022 * starts[j] + 0.25, 0.4)
                xm = x0 + colw * (j + 0.5)
                big = j < 3
                fx.rect(img, xm - 90, 574, 180, 8, col, aj)
                fx.text(img, f"{n}", xm, 606, 210 if big else 120, "Bold", col if big else fx.MUTED, "mt", aj)
                lines = [label] if big else (label.split(": ") if ": " in label else ["not measurable", "from video"])
                for k, ln in enumerate(lines):
                    fx.text(img, ln, xm, (850 if big else 760) + 40 * k, 46 if big else 30, "SemiBold" if big else "Regular",
                            fx.FG if big else fx.MUTED, "mt", aj)
        # 2 what repeats
        a2 = fx.ramp(t, t_good - 0.1, 0.4) * (1 - fx.ramp(t, t_cost - 0.45, 0.4))
        if a2 > 0:
            head(img, "What you do correctly", "What you do well, you do every time", fx.GOOD, a2)
            for i, (big, lab, _) in enumerate(stats):
                on = fx.ramp(t, tg[i] - 0.1, 0.4)
                x, y = tiles[i]
                fx.panel(img, x, y, TW, TH, fx.PANEL, a2 * (0.5 + 0.5 * on), 24)
                fx.rect(img, x, y, TW, 8, fx.GOOD, a2 * (0.35 + 0.65 * on))
                fx.text(img, lab, x + 40, y + 42, 30, "SemiBold", fx.GOOD, "lt", a2 * (0.45 + 0.55 * on))
                sz = min(150, int(150 * (TW - 100) / fx.text_w(big, 150, "Bold")))
                fx.text(img, big, x + 36, y + 218, sz, "Bold", fx.FG, "ls", a2 * on)
                for k, ln in enumerate(stat_lines[i]):
                    fx.text(img, ln, x + 40, y + 248 + 40 * k, 31, "Regular", fx.MUTED, "lt", a2 * on)
        # 3 what costs the most: the rise, on one long stop
        a3 = fx.ramp(t, t_cost - 0.1, 0.4) * (1 - fx.ramp(t, t_drill - 0.45, 0.4))
        if a3 > 0:
            layer = fx.canvas()
            f = tm.src(t)
            close.draw(layer, clip.get(f))
            kit.blur_above(layer, close, 640)
            before = f <= last + 0.01
            if before:
                ov.draw_cue(layer, close, f, fx.ramp(t, t_cost + 0.3, 0.4))
            ov.draw_level(layer, close, s.addr, fx.GOLD, fx.ramp(t, t_cost + 0.5, 0.4), label="where the tip was set", side="r", size=30)
            shade(layer, 0, 300, 0.7, 0.0)
            PX = 90
            ar = fx.ramp(t, t_rise - 0.1, 0.4)
            fx.panel(layer, PX - 30, 262, 640, 640, fx.BLACK, 0.74 * ar, 26)
            fx.text(layer, "ON THE LONG STOP, THE TIP ARRIVES", PX + 12, 304, 25, "SemiBold", fx.BAD, "lt", ar)
            w = fx.text(layer, rise_txt, PX + 12, 342, 190, "Bold", fx.FG, "lt", ar)
            fx.text(layer, "tip", PX + 12 + w + 18, 442, 64, "Bold", fx.FG, "lt", ar)
            fx.text(layer, "higher than you set it", PX + 12, 560, 40, "SemiBold", fx.FG, "lt", ar)
            fx.text(layer, f"{R('rise_mm')} ± 1.4 mm · all {R('rise_n')} shots with both readings", PX + 12, 618, 26, "Regular", fx.MUTED, "lt", ar)
            ao = fx.ramp(t, t_roll - 0.05, 0.4)
            fx.text(layer, f"{fwd} of 15", PX + 12, 688, 104, "Bold", fx.BAD, "lt", ao)
            fx.text(layer, "rolled forward", PX + 12, 812, 40, "SemiBold", fx.FG, "lt", ao)
            sp = tm.speed(t)
            core.speed_chip(layer, "frame by frame" if 0 < sp < 0.05 else (fx.speed_label(sp) if sp > 0 else "paused"), 1.0)
            head(layer, "What to improve", "What costs the most: the height of the tip", fx.BAD, 1.0)
            kit.legend(layer, 60, 960, fx.VIOLET, "the cue's line", 28, fx.ramp(t, t_cost + 0.3, 0.4))
            fx.chip(layer, "1 tip = the width of your shaft, 11.75 mm", 330, 960, 28, "Regular", fx.FG, fx.BLACK, 0.66, "lt", ar)
            if a3 >= 0.997:
                img[:] = layer
            else:
                cv2.addWeighted(layer, a3, img, 1 - a3, 0, dst=img)
        # 4 inside the drills
        a4 = fx.ramp(t, t_drill - 0.1, 0.4)
        if a4 > 0:
            head(img, "Inside the drills", "Where the tip is set separates the shots", fx.GOLD, a4)
            X0, X1, Y0, Y1, MM0, MM1 = 250, 830, 350, 930, 3.4, 13.6
            yy = lambda mm: Y0 + (mm - MM0) / (MM1 - MM0) * (Y1 - Y0)
            fx.panel(img, X0 - 160, Y0 - 70, X1 - X0 + 200, Y1 - Y0 + 100, fx.PANEL, a4, 22)
            fx.rect(img, X0, yy(BAND[0]), X1 - X0, yy(BAND[1]) - yy(BAND[0]), fx.GOLD, 0.26 * a4)
            for h in BAND:
                fx.dashed(img, (X0, yy(h)), (X1, yy(h)), fx.GOLD, 2, 10, 7, a4)
            for tv in (0.4, 0.6, 0.8, 1.0):
                fx.line(img, (X0, yy(tv * T)), (X1, yy(tv * T)), fx.WHITE, 1, 0.14 * a4)
                fx.text(img, f"{tv:.1f} tip low", X0 - 14, yy(tv * T), 24, "Regular", fx.MUTED, "rm", a4)
            ad = a4 * fx.ramp(t, t_drill + 0.5, 0.5)
            for good, xm in ((True, X0 + 0.27 * (X1 - X0)), (False, X0 + 0.71 * (X1 - X0))):
                placed = []
                pts = sorted(p[0] for p in p4["pts"] if p[2] == good)
                for lowmm in pts:
                    for dx in (0, 30, -30, 60, -60, 90, -90):
                        if all(math.hypot(xm + dx - qx, yy(lowmm) - qy) >= 27 for qx, qy in placed):
                            break
                    placed.append((xm + dx, yy(lowmm)))
                for qx, qy in placed:
                    fx.circle(img, (qx, qy), 12, fx.GOOD if good else fx.BAD, -1, ad)
                    fx.circle(img, (qx, qy), 13, fx.BLACK, 1, ad)
                fx.text(img, f"good · {len(pts)}" if good else f"not good · {len(pts)}", xm, Y0 - 34, 28, "SemiBold", fx.GOOD if good else fx.BAD,
                        "mm", ad)
            fx.text(img, "F2, THE STOP SHOT DRILL · POSITION 4", 960, 356, 28, "SemiBold", fx.GOLD, "lt", a4)
            ab = a4 * fx.ramp(t, t_drill + 0.9, 0.4)
            w = fx.text(img, f"{p4['in_good']} of {p4['in_n']}", 960, 402, 170, "Bold", fx.GOOD, "lt", ab)
            fx.text(img, "good", 960 + w + 24, 492, 66, "Bold", fx.GOOD, "lt", ab)
            fx.text(img, f"with the tip set {lo} to {hi} of a tip low", 960, 590, 40, "SemiBold", fx.FG, "lt", ab)
            an = a4 * fx.ramp(t, t_none - 0.05, 0.4)
            w = fx.text(img, f"{p4['out_good']} of {p4['out_n']}", 960, 680, 170, "Bold", fx.BAD, "lt", an)
            fx.text(img, "good", 960 + w + 24, 770, 66, "Bold", fx.BAD, "lt", an)
            fx.text(img, "with the tip set outside that band", 960, 868, 40, "SemiBold", fx.FG, "lt", an)
            fx.text(img, "Each dot is one shot from position 4, at the height its tip was set.", 90, 986, 26, "Regular", fx.MUTED, "lt", ad)
        return img

    return frame


# ---------------------------------------------------------------- the film's parts
def sc_map(c: core.Ctx):
    starts = part_starts(c)
    assert len(starts) == 4, starts
    ends = starts[1:] + [c.total]
    parts = [(1, core.PARTS[2], f"{WORDS[len(CORRECT)].capitalize()} things, each shown on your own footage", fx.GOOD),
             (2, core.PARTS[3], f"{WORDS[len(IMPROVE)].capitalize()} things, in order of what they cost", fx.BAD),
             (3, core.PARTS[4], f"{N30} shots of the stop and draw drills, as you played them", fx.GOLD),
             (4, core.PARTS[5], "One cue for each spot on the ladder, each one a test", fx.FG)]
    cues = [c.cue(k) for k in ("p1", "p2", "p3", "p4")]
    c.check("numbers", part_starts=[round(x, 1) for x in starts], total=round(c.total, 1))
    t_bar = cues[3] + 1.7

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        kicker(img, "The film", 90, 84, fx.MUTED, fx.ramp(t, 0.15, 0.4), 30)
        fx.text(img, "Four parts", 90, 132, 76, "Bold", fx.FG, "lt", fx.ramp(t, 0.15, 0.4))
        for i, (no, name, sub, col) in enumerate(parts):
            a = fx.ramp(t, cues[i] - 0.15, 0.4)
            if a <= 0.003:
                continue
            x = 90 + i * 445
            fx.panel(img, x, 280, 415, 530, fx.PANEL, a, 24)
            fx.rect(img, x, 280, 415, 8, col, a)
            fx.text(img, f"{no}", x + 36, 312, 150, "Bold", col, "lt", a)
            fx.para(img, fx.wrap(name, 350, 46, "Bold"), x + 36, 488, 46, "Bold", fx.FG, "lt", a, 1.18)
            fx.para(img, fx.wrap(sub, 350, 27, "Regular"), x + 36, 608, 27, "Regular", fx.MUTED, "lt", a, 1.34)
            fx.text(img, f"from {clock(starts[i])}", x + 36, 744, 30, "SemiBold", col, "lt", a)
        # the film's own progress bar, shown large and then set down where it stays for the rest of the film
        u = fx.ease((t - t_bar) / 0.9)
        y, h = fx.lerp(858.0, fx.H - 7.0, u), fx.lerp(22.0, 4.0, u)
        ab = fx.ramp(t, 0.4, 0.5)
        frac = (c.film0 + t) / c.total
        edges = [0.0] + list(c.bounds) + [1.0]
        cols = [fx.MUTED] + [p[3] for p in parts]
        for j, (e0, e1) in enumerate(zip(edges[:-1], edges[1:])):
            x0, x1 = 24 + e0 * (fx.W - 48) + 3, 24 + e1 * (fx.W - 48) - 3
            lit = fx.ramp(t, cues[j - 1] - 0.15, 0.4) if j else 1.0
            col = tuple(int(fx.lerp(cc, 255, u)) for cc in cols[j])
            fx.rect(img, x0, y, x1 - x0, h, col, ab * fx.lerp(0.25 + 0.6 * lit, 0.2, u))
            fdone = fx.clamp((frac - e0) / max(e1 - e0, 1e-9))
            if fdone > 0:
                fx.rect(img, x0, y, (x1 - x0) * fdone, h, fx.WHITE, ab * 0.85)
            if j and u < 1:
                fx.text(img, clock(starts[j - 1]), x0, y + 34, 24, "SemiBold", cols[j], "lt", ab * lit * (1 - u))
        fx.text(img, "This bar stays at the foot of the picture and shows where you are.", fx.W / 2, 948, 30, "Regular", fx.MUTED, "mt",
                ab * fx.ramp(t, cues[3] + 0.3, 0.4) * (1 - u))
        return img

    return frame


# ---------------------------------------------------------------- the end card
def sc_end(c: core.Ctx):
    st = Stroke()
    last = st.last
    tm = fx.TMap(240, last - 120).play(last + 200, 1 / 8).hold_until(c.dur + 1)
    v0, v1 = fx.View(1040, 560, 1.08, 960, 540), WIDE

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        st.picture(img, v0.mix(v1, fx.clamp(t / c.dur)), tm.src(t))
        dim(img, 0.34)
        a = fx.ramp(t, 0.5, 0.8)
        title_block(img, a, f"{N28 + N30} shots · 28 and 30 November 2026", y=440)
        a2 = fx.ramp(t, 1.5, 0.8)
        parts = [(f"{n} {lab}", col) for _, n, col, lab in TALLY[:3]]
        gap = 56
        wid = [fx.text_w(x, 44, "SemiBold") for x, _ in parts]
        x = fx.W / 2 - (sum(wid) + gap * (len(parts) - 1)) / 2
        for (txt, col), w in zip(parts, wid):
            fx.text(img, txt, x, 742, 44, "SemiBold", col, "lm", a2)
            x += w + gap
        fx.text(img, "Next: the height of the tip, tested inside the drills.", fx.W / 2, 824, 34, "Regular", fx.MUTED, "mm",
                fx.ramp(t, 2.4, 0.8))
        return img

    return frame


_p4 = FF.pos4()
SCENES = [
    dict(id="title", part=0, fn=sc_title, pad=1.2, no_progress=True, fade_in=0.9, fade_out=0.35,
         sfx=lambda c: [("rise", T_HIT - 1.5), ("hit", T_HIT)],
         say="{go/4.7} This is your stroke, measured."),
    dict(id="filmed", part=0, fn=sc_filmed, pad=1.2, no_progress=True,
         say=(f"{WORDS[N28 + N30].capitalize()} shots, over two sessions. {{a}} November 28th: Dr. Dave's stroke procedure. "
              f"{N28} shots at 240 frames a second, from four camera positions. {{b}} November 30th: the stop and draw drills. "
              f"{N30} more, in 4K at 120.")),
    dict(id="found", part=0, fn=sc_found, pad=1.4, no_progress=True,
         sfx=lambda c: [("hit", c.cue("roll") - 0.25, 0.6)],
         say=(f"Here is what the camera found. {{tally}} Of Dr. Dave's 46 stroke fundamentals, you do {WORDS[TALLY[0][1]]}, "
              f"{WORDS[TALLY[1][1]]} partly, and {WORDS[TALLY[2][1]]} need work. {{good/0.3}} What you do well, you do every time. {{g1}} A "
              f"bridge that does not move. {{g2}} A forearm square to the cue. {{g3}} A speed that varies by {R('speed_pct')} percent. "
              f"{{g4}} And an aim centred to a tenth of a degree. {{cost/0.4}} What costs the most is the height of the tip. {{rise}} On "
              f"the long stop it arrives {d28.tip_text(R('rise_mm'))} of a tip higher than you set it, {{roll}} and "
              f"{WORDS[R('fwd_of_15')]} of {WORDS[15]} rolled forward. {{drill/0.4}} Two days later, inside the stop shot drill, tip "
              "height again separates the good shots from the rest.")),
    dict(id="map", part=0, fn=sc_map, pad=1.6, no_progress=True,
         say=(f"The film has four parts. {{p1}} What you do correctly: {WORDS[len(CORRECT)]} things. {{p2}} What to improve: "
              f"{WORDS[len(IMPROVE)]}, in order of what they cost. {{p3}} Inside the drills: {WORDS[N30]} shots, scored as you played them. "
              "{p4} And what to test next.")),
    dict(id="end", part=5, fn=sc_end, min=7.5, fade_in=0.8, fade_out=1.6, say=""),
]
assert R("aim") == 0.1 and _p4["out_good"] == 0
