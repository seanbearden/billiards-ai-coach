"""Two overview scenes built from the report's own tables: the checklist tally, and the tip's rise on all six shot types."""

from __future__ import annotations

import numpy as np

import core
import d28
import fx
import kit

T = kit.TIP

# Dr. Dave's fundamentals checklist as tallied on the published report page (46 items)
TALLY = [("doing", 19, fx.GOOD, "you do"), ("partly", 13, fx.GOLD, "partly"), ("work", 4, fx.BAD, "to work on"),
         ("nomeasure", 6, fx.OTHER, "not measurable from video"), ("nofilm", 4, fx.DIM, "not filmed: mechanical bridge")]


def sc_tally(c: core.Ctx):
    total = sum(n for _, n, _, _ in TALLY)
    assert total == 46
    c.check("numbers", tally={k: n for k, n, _, _ in TALLY}, total=total)
    cues = [c.cue("do"), c.cue("part"), c.cue("work"), c.cue("rest"), c.cue("rest") + 1.6]
    CELL, GAP = 28, 6
    x0, y0, CH = (fx.W - (total * (CELL + GAP) - GAP)) / 2, 390, 124
    starts = np.cumsum([0] + [n for _, n, _, _ in TALLY])
    colw = (total * (CELL + GAP) - GAP) / len(TALLY)

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        core.header(img, 1, "Scored against Dr. Dave's checklist", 1.0, "46 stroke fundamentals")
        a0 = fx.ramp(t, 0.3, 0.5)
        for i in range(total):
            fx.rect(img, x0 + i * (CELL + GAP), y0, CELL, CH, fx.WHITE, 0.10 * a0)
        for j, (key, n, col, label) in enumerate(TALLY):
            for i in range(n):
                a = fx.ramp(t, cues[j] + 0.035 * i, 0.25)
                fx.rect(img, x0 + (starts[j] + i) * (CELL + GAP), y0, CELL, CH, col, a)
            aj = fx.ramp(t, cues[j] + 0.1, 0.4)
            xm = x0 + colw * (j + 0.5)
            big = j < 3
            fx.rect(img, xm - 70, 610, 140, 6, col, aj)
            fx.text(img, f"{n}", xm, 636, 110 if big else 72, "Bold", col if big else fx.MUTED, "mt", aj)
            lines = [label] if big else (label.split(": ") if ": " in label else [label[:14], label[15:]])
            for k, ln in enumerate(lines):
                fx.text(img, ln, xm, (768 if big else 726) + 36 * k, 34 if big else 26, "SemiBold" if big else "Regular",
                        fx.FG if big else fx.MUTED, "mt", aj)
        fx.text(img, "Each bar is one item of the checklist.", fx.W / 2, y0 - 46, 26, "Regular", fx.MUTED, "mm", a0)
        return img

    return frame


# ---------------------------------------------------------------- the rise, shot by shot, on all six shot types
BLOCKS = ["stop", "afollow", "dfollow", "dstop", "adraw", "ddraw"]


def rise_table() -> dict[str, dict]:
    out = {}
    for b in BLOCKS:
        sh = [s for s in d28.REP2["shots"] if s["block"] == b and s["addr"] is not None and s["contact"] is not None]
        sh.sort(key=lambda s: s["addr"])
        rise = np.array([s["addr"] - s["contact"] for s in sh])
        out[b] = dict(name=d28.REP2["names"][b], pairs=[(s["addr"], s["contact"]) for s in sh], n=len(sh), rise=float(rise.mean()),
                      sd=float(rise.std(ddof=1)), up=int((rise > 0).sum()))
    return out


def sc_risetypes(c: core.Ctx):
    tab = rise_table()
    c.check("numbers", **{b: dict(n=v["n"], rise_mm=round(v["rise"], 2), sd_mm=round(v["sd"], 2), rose=v["up"]) for b, v in tab.items()})
    # the published values (mm): long stop 6.6 +/- 1.4 (11), slow follow 6.7 +/- 0.5 (7), side-pocket follow 5.4 +/- 1.6 (9),
    # side-pocket stop 3.9 +/- 2.5 (10)
    for b, (m, sd, n) in dict(stop=(6.6, 1.4, 11), afollow=(6.7, 0.5, 7), dfollow=(5.4, 1.6, 9), dstop=(3.9, 2.5, 10)).items():
        assert (round(tab[b]["rise"], 1), round(tab[b]["sd"], 1), tab[b]["n"]) == (m, sd, n), (b, tab[b]["rise"], tab[b]["sd"], tab[b]["n"])
    tr = kit.Trace((300, 236, 1540, 640), (0, 6), (-1.85, 1.55), flip=True)          # y: tip widths below centre
    t_col = dict(stop=c.cue("all"), afollow=c.cue("follow"), dfollow=c.cue("follow") + 0.5, dstop=c.cue("mid"), adraw=c.cue("mid") + 0.5,
                 ddraw=c.cue("sdraw"))
    n_all = sum(v["n"] for v in tab.values())

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        core.header(img, 3, "1 · The tip rises: all six shot types", 1.0, f"{n_all} shots where both the set and the contact could be read")
        tr.frame(img, 1.0, yticks=((-1, "1 tip high"), (-0.5, "½"), (0, "centre"), (0.5, "½"), (1, "1 tip low")), size=24)
        p0, p1 = tr.pt(0, 0), tr.pt(6, 0)
        fx.line(img, p0, p1, fx.WHITE, 2, 0.5)
        for j, b in enumerate(BLOCKS):
            v = tab[b]
            t0 = t_col[b]
            a = fx.ramp(t, t0 - 0.3, 0.4)
            xm = tr.pt(j + 0.5, 0)[0]
            fx.text(img, v["name"], xm, tr.box[1] + tr.box[3] + 22, 25, "SemiBold", fx.FG, "mt", a)
            fx.text(img, f"{v['n']} shots", xm, tr.box[1] + tr.box[3] + 60, 23, "Regular", fx.MUTED, "mt", a)
            if j:
                xs = tr.pt(j, 0)[0]
                fx.line(img, (xs, tr.box[1]), (xs, tr.box[1] + tr.box[3]), fx.WHITE, 1, 0.12)
            step = min(0.07, 0.72 / v["n"])
            for i, (s_mm, c_mm) in enumerate(v["pairs"]):
                x = tr.pt(j + 0.5 + (i - (v["n"] - 1) / 2) * step, 0)[0]
                u = fx.ease((t - t0 - 0.05 * i) / 0.9)
                ai = fx.ramp(t, t0 - 0.2 + 0.05 * i, 0.3)
                ys, yc = tr.pt(0, s_mm / T)[1], tr.pt(0, (s_mm + (c_mm - s_mm) * u) / T)[1]
                fx.line(img, (x, ys), (x, yc), fx.VIOLET, 3, 0.9 * ai)
                fx.line(img, (x - 8, ys), (x + 8, ys), fx.GOLD, 4, ai)
                fx.circle(img, (x, yc), 6, fx.VIOLET, -1, ai)
                fx.circle(img, (x, yc), 7, fx.WHITE, 1, ai)
            ar = fx.ramp(t, t0 + 0.9, 0.4)
            flat = abs(v["rise"]) < 0.3
            txt = "arrives where it is set" if flat else f"rose {d28.tip_text(v['rise'])} tip"
            fx.chip(img, txt, xm, tr.box[1] + 14, 26, "SemiBold", fx.GOOD if flat else fx.GOLD, fx.BLACK, 0.72, "mt", ar, 12, 5)
            fx.text(img, f"{v['rise']:+.1f} mm" if flat else f"{v['rise']:.1f} ± {v['sd']:.1f} mm", xm, tr.box[1] + 62, 21, "Regular", fx.MUTED, "mt", ar)
        kit.legend(img, 1876, 44, fx.GOLD, "where the cue pointed at the set", 24, 1.0, anchor="rt")
        kit.legend(img, 1876, 98, fx.VIOLET, "where it met the ball", 24, 1.0, anchor="rt", dot=6, ring=True)
        return img

    return frame


_T = rise_table()
SCENES = [
    dict(id="risetypes", part=3, fn=sc_risetypes, pad=1.6,
         say=("And it is not only the long stop. {all} Each line is one shot: from where the cue pointed at the set, in gold, to where it met "
              f"the ball. {{follow}} On both follow shots the tip arrives higher than it was set, by {d28.tip_text(_T['afollow']['rise'])} and "
              f"{d28.tip_text(_T['dfollow']['rise'])} of a tip. {{mid}} On the side-pocket stop and the long draw, by "
              f"{d28.tip_text(_T['dstop']['rise'])}. {{sdraw}} Only the side-pocket draw arrives where it was set.")),
]
assert d28.tip_text(_T["dstop"]["rise"]) == d28.tip_text(_T["adraw"]["rise"])
