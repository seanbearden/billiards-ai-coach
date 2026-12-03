"""What to do next: one cue for each spot on the ladder, with the reading it comes from."""

from __future__ import annotations

import sys

import cv2
import numpy as np

import core
import d28
import d30
import fx
import kit

sys.path.insert(0, str(d28.ROOT / "full"))
import facts_full as FF  # noqa: E402

T = kit.TIP


def _facts() -> dict:
    p3 = [d30.shot(k) for k in d30.keys("F2") if d30.shot(k).position == 3]
    g3 = [s for s in p3 if s.good]
    low = [s for s in p3 if s.hit_mm < 3.0]
    lowf = [s for s in low if "forward" in s.direction]
    p4 = FF.pos4()
    f4 = [d30.shot(k) for k in d30.keys("F4")]
    g2 = [s for s in f4 if s.position == 2 and s.good]
    q3 = [s for s in f4 if s.position == 3]
    back3 = sorted(abs(s.stop_mm) for s in q3 if s.stop_mm is not None)
    return dict(
        set3=float(np.mean([s.set_mm for s in g3])), n_low=len(low), n_lowf=len(lowf),
        rise_lowf=float(np.mean([s.set_mm - s.hit_mm for s in lowf])),
        p4=p4, band_mid=(p4["good_set_min"] + p4["good_set_max"]) / 2,
        hit2=float(np.mean([s.hit_mm for s in g2])), v2=float(np.mean([s.speed for s in g2])),
        hit3=float(np.mean([s.hit_mm for s in q3])), v3=float(np.mean([s.speed for s in q3])), n3=len(q3), back3=back3)


F = _facts()


def sc_next(c: core.Ctx):
    c.check("numbers", **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in F.items() if k != "p4"},
            band=(F["p4"]["good_set_min"], F["p4"]["good_set_max"]), inside=(F["p4"]["in_good"], F["p4"]["in_n"]),
            outside=(F["p4"]["out_good"], F["p4"]["out_n"]))
    p4 = F["p4"]
    cards = [
        dict(drill="F2, THE STOP SHOT DRILL", pos="Position 3", cue="Finish the stroke at the height you set.",
             why=f"{F['n_lowf']} of the {F['n_low']} shots that met the ball under a quarter tip low rolled forward; on those the tip rose "
                 f"{d28.tip_text(F['rise_lowf'])} of a tip in the stroke.", t=c.cue("a"), kind=0),
        dict(drill="F2, THE STOP SHOT DRILL", pos="Position 4",
             cue=f"Park the tip at the same spot, {d28.tip_text(F['band_mid'])} of a tip low, every time.",
             why=f"Set {d28.tip_text(p4['good_set_min'])} to {d28.tip_text(p4['good_set_max'])} of a tip low: {p4['in_good']} of {p4['in_n']} "
                 f"good. Set outside that: {p4['out_good']} of {p4['out_n']}.", t=c.cue("b"), kind=1),
        dict(drill="F4, THE DRAW SHOT DRILL", pos="Position 3", cue="Position 2's low tip, at position 3's speed.",
             why=f"Position 3: {d28.tip_text(F['hit3'])} tip low at {F['v3']:.1f} m/s, 0 of {F['n3']} good. Position 2's good draws: "
                 f"{d28.tip_text(F['hit2'])} tip low at {F['v2']:.1f} m/s.", t=c.cue("c"), kind=2),
    ]
    t_lim, t_end = c.cue("limits"), c.cue("end")
    CW, CH, Y0 = 580, 600, 190
    LINE = "One cue for each spot on the ladder"
    NO, COL = core.PART_NO[5], core.ACCENT[5]
    PH = 312
    PY = (fx.H - PH) / 2
    t_x = max(1.2, cards[0]["t"] - 0.75)      # the part's card gives way to the three cards as its sentence ends

    def face(img, cx, cy, R, kind: int, a_ball: float, a: float) -> None:
        kit.face(img, cx, cy, R, a_ball, ticks=False, label=None)
        if a <= 0.003:
            return
        k = R / kit.BALL_R
        if kind == 0:
            kit.face_level(img, cx, cy, R, F["set3"], fx.GOLD, a)
            kit.face_tip(img, cx, cy, R, F["set3"], fx.VIOLET, a, fill=0.2, ring=3)
        elif kind == 1:
            for h in (7.0, 9.5):
                kit.face_level(img, cx, cy, R, h, fx.GOLD, a)
            kit.face_tip(img, cx, cy, R, F["band_mid"], fx.VIOLET, a, fill=0.2, ring=3)
        else:
            kit.face_tip(img, cx, cy, R, F["hit3"], fx.OTHER, 0.7 * a, fill=0.0, ring=2)
            kit.face_tip(img, cx, cy, R, F["hit2"], fx.VIOLET, a, fill=0.2, ring=3)
            fx.arrow(img, (cx + T / 2 * k + 16, cy + F["hit3"] * k), (cx + T / 2 * k + 16, cy + F["hit2"] * k + 2), fx.FG, 3, 10, a)

    def opening(t: float) -> np.ndarray:
        """The part's card, laid out like the cards that open parts 1 to 3."""
        img = fx.canvas()
        fx.text(img, f"{NO}", fx.W - 150, 540, 760, "Bold", COL, "rm", 0.10 * fx.ramp(t, 0.05, 0.6))
        fx.rect(img, 150, PY, 10, PH, COL, fx.ramp(t, 0.1, 0.4))
        fx.text(img, f"PART {NO}", 196, PY - 4, 34, "SemiBold", COL, "lt", fx.ramp(t, 0.15, 0.4))
        fx.text(img, core.PARTS[5], 192, PY + 48, 124, "Bold", fx.FG, "lt", fx.ramp(t, 0.2, 0.5))
        fx.text(img, LINE, 198, PY + 236, 46, "Regular", fx.FG, "lt", 0.92 * fx.ramp(t, 0.6, 0.4))
        return img

    def layout(t: float) -> np.ndarray:
        """The three spots, each dim until its cue is spoken."""
        img = fx.canvas()
        core.header(img, 5, LINE, 1.0)
        dim = 1 - 0.55 * fx.ramp(t, t_end - 0.2, 0.6)
        for i, cd in enumerate(cards):
            on = fx.ramp(t, cd["t"] - 0.25, 0.5)
            a = on * dim
            x = 60 + i * 610
            fx.panel(img, x, Y0, CW, CH, fx.PANEL, (0.5 + 0.5 * on) * dim, 22)
            fx.rect(img, x + 26, Y0 + 30, 6, 76, fx.GOLD, (0.4 + 0.6 * on) * dim)
            fx.text(img, cd["drill"], x + 48, Y0 + 30, 22, "SemiBold", fx.MUTED, "lt", (0.55 + 0.45 * on) * dim)
            fx.text(img, cd["pos"], x + 48, Y0 + 62, 40, "Bold", fx.FG, "lt", (0.5 + 0.5 * on) * dim)
            face(img, x + CW / 2, Y0 + 240, 105, cd["kind"], (0.2 + 0.8 * on) * dim, a)
            fx.para(img, fx.wrap(cd["cue"], CW - 80, 34, "SemiBold"), x + 40, Y0 + 372, 34, "SemiBold", fx.FG, "lt", a, 1.25)
            fx.para(img, fx.wrap(cd["why"], CW - 80, 22, "Regular"), x + 40, Y0 + 486, 22, "Regular", fx.MUTED, "lt", a, 1.36)
        fx.text(img, "One session per drill and small samples: each cue is a test, not a rule.", 960, 850, 30, "SemiBold", fx.GOLD, "mm",
                fx.ramp(t, t_lim, 0.5) * dim)
        ae = fx.ramp(t, t_end, 0.6)
        fx.text(img, "The camera stays in the drills to test each one.", 960, 940, 40, "SemiBold", fx.FG, "mm", ae)
        return img

    def frame(t: float) -> np.ndarray:
        u = fx.ramp(t, t_x, 0.5)
        if u <= 0.0:
            return opening(t)
        if u >= 1.0:
            return layout(t)
        return cv2.addWeighted(opening(t), 1 - u, layout(t), u, 0)

    return frame


SCENES = [
    dict(id="next", part=5, fn=sc_next, pad=2.2, fade_out=1.0,
         sfx=lambda c: [("hit", 0.05, 0.3 / 0.7)],         # the soft hit that opens every part
         say=("One cue for each spot on the ladder. {a} F2, the stop shot drill, from position 3: finish the stroke at the height you "
              f"set. {{b}} From position 4: park the tip at the same spot, {d28.tip_text(F['band_mid'])} of a tip low, every time. {{c}} "
              "F4, the draw shot drill, from position 3: position 2's low tip, at position 3's speed. {limits} Each of these comes from "
              "one session and a small sample, so each is a test, not a rule. {end} The camera stays in the drills to test each one.")),
]
