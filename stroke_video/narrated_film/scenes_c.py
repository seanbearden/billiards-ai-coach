"""Head and arm path, cut-shot aim, and 'what to improve': the wall of long stops, the faces, the cue's turn seen from
in front, the long draw, the lead-up and the head on draw."""

from __future__ import annotations

import functools
import json
import math
import sys

import cv2
import numpy as np

import core
import d28
import fx
import kit
import outline
import side_ov
from scenes_a import WIDE, readout, snap_speed
from side_ov import SideOverlay

sys.path.insert(0, str(d28.ROOT / "full"))
import facts_full as FF  # noqa: E402

R = FF.r
FRONT_CAL = json.loads((d28.SV / "front_cal.json").read_text())["shots"]
LIMB = json.loads((d28.FILM / "limb_fits.json").read_text())
REFIT = json.loads((d28.FILM / "refit_numbers.json").read_text())["keys"]
FRONT_SKIP = (243.0, 297.0)     # the shaft covers the top of the ball in the front view
GROUP_COL = {"forward": fx.BAD, "stopped": fx.GOOD, "back": fx.OTHER}
GROUP_TXT = {"forward": "rolled forward", "stopped": "stopped", "back": "came back"}


# ---------------------------------------------------------------- front view
class Front:
    """One cut shot seen from in front. Cut frame f = original frame k0 + f; contact frame = cut frame 720."""

    def __init__(self, n: int):
        self.n, self.name = n, f"cut_{n:02d}"
        z = np.load(d28.SV / f"front/{n}.npz")
        self.LN, self.c, self.cy_old = z["LN"], int(z["c"]), float(z["CBR"][1])
        self.TR, self.TO, self.G, self.coll = z["TR"], z["TO"], z["G"], int(z["coll"])
        self.k0 = d28.CUTS[self.name]["k0"]
        self.i0 = self.k0 - int(z["F"][0])
        self.cal = FRONT_CAL[n - 1]
        self.limb = LIMB[str(n)]["cb"]
        self.hero = d28.SRC / "hero28" / f"{self.name}.mp4"
        self.wall = d28.SRC / "wall28" / f"{self.name}.mp4"
        self.mm = self.cal["mm_cb"]
        # the ball centre moved by the outline correction: published sideways offsets shift by a constant
        self.shift = REFIT["tip_right_addr"]["cb"][n - 1] - REFIT["tip_right_addr"]["old"][n - 1]
        self.tip_addr, self.tip_con = REFIT["tip_right_addr"]["cb"][n - 1], REFIT["tip_right_con"]["cb"][n - 1]
        self.aim_addr, self.aim_con = REFIT["aim_deg_addr"]["cb"][n - 1], REFIT["aim_deg_con"]["cb"][n - 1]

    @functools.cached_property
    def model(self) -> dict:
        p = side_ov.CACHE / f"outline_front_{self.name}.json"
        if p.exists():
            return json.loads(p.read_text())
        med = side_ov.rest_median(self.hero, range(300, 661, 30))
        m = outline.fit(med, self.limb["xc"], self.limb["yc"], self.limb["r"], skip=FRONT_SKIP)
        p.write_text(json.dumps(m))
        return m

    def line(self, f: float, half: int = 3):
        """(p, q, end): x = q + p (y - cy_old); end = row of the ferrule's front end."""
        i = self.i0 + int(round(f))
        rows = self.LN[max(0, i - half):i + half + 1]
        if not np.isfinite(rows[:, 0]).any():
            return None
        return float(np.nanmedian(rows[:, 0])), float(np.nanmedian(rows[:, 1])), float(np.nanmedian(rows[:, 4]))

    def x_at(self, ln, y: float) -> float:
        return ln[1] + ln[0] * (y - self.cy_old)

    def series(self, f: float, key: str):
        t = (self.k0 + f - self.c) / 240.0
        v = kit.interp(self.cal["ts_t"], self.cal[key], t)
        return None if v is None else float(v)

    def side_mm(self, f: float):
        """Tip's sideways offset, mm to the player's right of the ball's centre (corrected centre)."""
        v = self.series(f, "ts_b")
        return None if v is None else v + self.shift

    def draw(self, img, view: fx.View, f: float, alpha: float = 1.0, ball: bool = True, cue: bool = True) -> None:
        m = self.model
        if ball:
            fx.poly(img, view.pts(outline.points(m)), fx.WHITE, 2, 0.9 * alpha)
            fx.line(img, view.pt(m["cx"], m["cy"] - m["r"] * 1.3), view.pt(m["cx"], m["cy"] + m["r"] * 1.3), fx.WHITE, 1, 0.8 * alpha)
            fx.line(img, view.pt(m["cx"] - m["r"] * 0.12, m["cy"]), view.pt(m["cx"] + m["r"] * 0.12, m["cy"]), fx.WHITE, 1, 0.8 * alpha)
        ln = self.line(f)
        if cue and ln is not None:
            y0, y1 = ln[2] - 520, ln[2]
            fx.line(img, view.pt(self.x_at(ln, y0), y0), view.pt(self.x_at(ln, y1), y1), fx.VIOLET, 3, alpha)
            fx.dashed(img, view.pt(self.x_at(ln, y1), y1), view.pt(self.x_at(ln, m["cy"]), m["cy"]), fx.VIOLET, 2, 9, 6, alpha)
            p = view.pt(self.x_at(ln, m["cy"]), m["cy"])
            fx.circle(img, p, 5, fx.VIOLET, -1, alpha)
            fx.circle(img, p, 6, fx.WHITE, 1, alpha)


def check_front(c: core.Ctx, fr: Front, frames) -> None:
    cap = cv2.VideoCapture(str(fr.hero))
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, im = cap.read()
        if ok:
            r = outline.check(im, fr.model, skip=FRONT_SKIP)
            c.check("ball outline", shot=fr.name, source="hero", frame=int(f), median_px=round(r["median"], 3),
                    p90_px=round(r["p90"], 3), n=r["n"])
    c.check("front numbers", shot=fr.name, tip_addr_mm=round(fr.tip_addr, 2), tip_con_mm=round(fr.tip_con, 2),
            published_addr=round(fr.cal["tip_right_addr"], 2), published_con=round(fr.cal["tip_right_con"], 2),
            turn_deg=round(fr.aim_con - fr.aim_addr, 3))


# ---------------------------------------------------------------- head over the cue, arm swings clear
def sc_head(c: core.Ctx):
    from scenes_b import REAR_TOP
    fr = Front(4)
    clipf = fx.Clip(fr.hero, deflicker=True)
    clipr = fx.Clip(d28.SRC / "hero28/rear_01.mp4", deflicker=True)
    softf = kit.Soften(250)
    vf = fx.View(520, 760, 1.05, 480, 540, (0, 0, 958, 1080))
    vr = fx.View(520, 1036, 1.3, 1441, 540, (962, 0, 958, 1080))     # below the far rail: only the player is in it
    t_eyes, t_rear = c.cue("eyes"), c.cue("rear")
    room = json.loads((d28.SV / "armroom.json").read_text())[0]
    f_near = 720 + room["final_min_frame"]
    tm = fx.TMap(240, 420)
    while tm.end < c.dur:
        if tm.end > 0:
            tm.k.append((tm.end, 420.0))
        tm.play(f_near, 0.25).hold(0.9).play(720 + 100, 0.25).hold(0.4)
    eyes = fr.cal["eye_px"]

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        f = int(round(tm.src(t)))
        vf.draw(img, softf(clipf.get(f), f))
        sub, lv = vf.roi(img), vf.local()
        ln = fr.line(min(f, 716))
        a = fx.ramp(t, t_eyes - 0.4, 0.5)
        if ln is not None and f < 720:
            y0 = eyes[0][1] - 70
            fx.line(sub, lv.pt(fr.x_at(ln, y0), y0), lv.pt(fr.x_at(ln, ln[2]), ln[2]), fx.VIOLET, 3, a)
            for ex, ey in eyes:
                fx.circle(sub, lv.pt(ex, ey), 20, fx.GOLD, 3, a)
            mx = (eyes[0][0] + eyes[1][0]) / 2
            fx.line(sub, lv.pt(mx, eyes[0][1] - 26), lv.pt(mx, eyes[0][1] + 26), fx.GOLD, 3, a)
        vr.draw(img, clipr.get(f))
        kit.blur_above(img, vr, REAR_TOP)
        fx.rect(img, 958, 0, 4, 1080, fx.BG)
        core.header(img, 2, "5 · Head over the cue, arm swings clear", 1.0)
        core.speed_chip(img, fx.speed_label(tm.speed(t)) if tm.speed(t) > 0 else "paused", fx.ramp(t, 0.4, 0.3))
        fx.chip(img, "From in front", 40, 190, 26, "SemiBold", fx.FG, fx.BLACK, 0.62, "lt", fx.ramp(t, 0.5, 0.4))
        fx.chip(img, "From behind", 1000, 40, 26, "SemiBold", fx.FG, fx.BLACK, 0.62, "lt", fx.ramp(t, 0.5, 0.4))
        kit.legend(img, 40, 860, fx.GOLD, "eyes within a centimetre of the cue's plane", 28, a)
        fx.chip(img, f"nose {R('nose')} mm above the cue line on the long shots", 40, 926, 26, "Regular", fx.FG, fx.BLACK, 0.7, "lt",
                fx.ramp(t, t_eyes + 1.2, 0.5))
        ar = fx.ramp(t, t_rear, 0.5)
        fx.chip(img, f"{R('room')} mm between hand and body at the closest", 1000, 860, 30, "SemiBold", fx.FG, fx.BLACK, 0.72, "lt", ar)
        fx.chip(img, f"reached {abs(room['final_min_ms'])} ms before contact; the hand never touches", 1000, 926, 26, "Regular",
                fx.FG, fx.BLACK, 0.7, "lt", fx.ramp(t, t_rear + 1.0, 0.5))
        return img

    return frame


# ---------------------------------------------------------------- cut-shot aim is centred
def ball_path(fr: Front) -> dict:
    """The cue ball's straight path between contact and the object ball, in full-frame px: x = x0 + k (y - yc).

    The tracker follows the white part of the ball, whose middle sits above the ball's centre; the offset is taken
    from the frames at rest (where the outline gives the centre) and scaled with the ball's width. The line is a
    Theil-Sen fit, so single bad frames (the tip crossing the ball) do not move it."""
    G, TR = fr.G, fr.TR
    rest = TR[G < fr.c]
    xm0, y0, w0 = np.nanmedian((rest[:, 0] + rest[:, 1]) / 2), np.nanmedian(rest[:, 2]), np.nanmedian(rest[:, 3])
    xc, yc = fr.limb["xc"], fr.limb["yc"]
    dx, dy = (xc - xm0) / w0, (yc - y0) / w0
    xs = (TR[:, 0] + TR[:, 1]) / 2 + dx * TR[:, 3]
    ys = TR[:, 2] + dy * TR[:, 3]
    sel = (G >= fr.c + 2) & (G <= fr.coll - 2) & np.isfinite(xs) & np.isfinite(ys)
    X, Y = xs[sel], ys[sel]
    ii, jj = np.triu_indices(len(X), 1)
    ok = np.abs(Y[jj] - Y[ii]) > 25
    k = float(np.median((X[jj] - X[ii])[ok] / (Y[jj] - Y[ii])[ok]))
    x0 = float(np.median(X - k * (Y - yc)))
    res = X - (x0 + k * (Y - yc))
    prog = np.full(len(G), np.nan)
    prog[sel] = Y
    prog = np.fmax.accumulate(np.where(np.isfinite(prog), prog, -np.inf))        # the furthest the ball has got
    prog = np.where(np.isfinite(prog), prog, yc)
    return dict(x0=x0, k=k, yc=yc, y_at={int(g): float(v) for g, v in zip(G, prog)}, y_end=float(np.nanmax(Y)),
                res_med=float(np.median(np.abs(res))), res_p90=float(np.percentile(np.abs(res), 90)), n=int(sel.sum()),
                start_dx=float(x0 - xc))


def sc_aim(c: core.Ctx):
    picks = [(3, "hit thick"), (5, "made"), (1, "hit thin")]
    fronts = [Front(n) for n, _ in picks]
    paths = [ball_path(fr) for fr in fronts]
    for fr, pa in zip(fronts, paths):
        c.check("cue-ball path", shot=fr.name, median_px=round(pa["res_med"], 2), p90_px=round(pa["res_p90"], 2), n=pa["n"],
                start_off_px=round(pa["start_dx"], 2))
    clips = [fx.Clip(fr.wall) for fr in fronts]
    PH = 940
    views = [fx.View(270, 418, 1.125, 320 + i * 640, PH / 2, (i * 640 + 2, 0, 636, PH)) for i in range(3)]
    softs = [kit.Soften(125) for _ in picks]
    tm = fx.TMap(240, 720 - 200).play(720 - 24, 1.0).play(720 + 150, 0.125).hold(1.2)
    while tm.end < c.dur:
        tm.k.append((tm.end, 720.0 - 60))
        tm.play(720 + 150, 0.125).hold(1.2)
    t_stat = c.cue("stat")

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        f = tm.src(t)
        k = int(math.floor(f))
        for i, (fr, pa, clip, view, soft) in enumerate(zip(fronts, paths, clips, views, softs)):
            raw = cv2.addWeighted(clip._raw(k), 0.5, clip._raw(k + 1), 0.5, 0)
            view.draw(img, soft(raw, k))
            sub, lv = view.roi(img), view.local()
            g = int(round(fr.k0 + f))
            if g > fr.c + 2:
                y_now = pa["y_at"].get(min(g, int(fr.G[-1])), pa["y_end"])
                y_now = min(y_now, pa["y_end"])
                p0 = lv.pt(pa["x0"] / 2, pa["yc"] / 2)
                p1 = lv.pt((pa["x0"] + pa["k"] * (y_now - pa["yc"])) / 2, y_now / 2)
                fx.line(sub, p0, p1, fx.GOLD, 3, 0.95)
                fx.circle(sub, p0, 5, fx.GOLD, -1, 0.95)
            col = fx.GOOD if picks[i][1] == "made" else fx.BAD
            fx.chip(img, f"cut {fr.n} · {picks[i][1]}", 320 + i * 640, PH + 14, 30, "SemiBold", col, fx.PANEL, 1.0, "mt", 1.0)
        core.header(img, 2, "6 · Cut-shot aim is centred", 1.0)
        sp = tm.speed(t)
        core.speed_chip(img, fx.speed_label(sp) if sp > 0 else "paused", fx.ramp(t, 0.4, 0.3))
        kit.legend(img, 40, 150, fx.GOLD, "the cue ball's path", 26, fx.ramp(t, 1.0, 0.4))
        a = fx.ramp(t, t_stat, 0.5)
        fx.text(img, f"Average cue-ball direction: within {R('aim')}° of the made-shot line, on both sides", 960, PH + 100, 30,
                "SemiBold", fx.FG, "mm", a)
        return img

    return frame


# ---------------------------------------------------------------- all fifteen long stops at the ball
def sc_risewall(c: core.Ctx):
    shots = d28.sides("stop")
    ovs = [SideOverlay(s, "crop") for s in shots]
    clips = [fx.Clip(s.crop) for s in shots]
    TW, TH, X0, Y0, GAP = 376, 212, 14, 182, 4          # the grid starts under the header (which ends at y = 172)
    views = [fx.View(480 - 62, 200 - 4, 0.8, X0 + (i % 5) * (TW + GAP) + TW / 2, Y0 + (i // 5) * (TH + GAP) + TH / 2,
                     (X0 + (i % 5) * (TW + GAP), Y0 + (i // 5) * (TH + GAP), TW, TH)) for i in range(15)]
    t_frz, t_stat = c.cue("freeze"), c.cue("stat")
    tm = fx.TMap(240, -70.0).play(-10, 0.125).play(0, 1 / 32).hold(1.0)        # frames relative to each shot's last
    while tm.end < t_frz - 3.3:
        tm.k.append((tm.end, -70.0))
        tm.play(-10, 0.125).play(0, 1 / 32).hold(1.0)
    tm.hold_until(t_frz - 3.3)
    tm.k.append((tm.end, -70.0))
    tm.play(-10, 0.125).play(0, 1 / 32).hold_until(c.dur + 1)
    for s in shots:
        kit.check_side(c, s, "crop", (s.last - 40, s.last))
    rises = [s.addr - s.contact for s in shots if s.addr is not None and s.contact is not None]
    c.check("numbers", n_rise=len(rises), rise_mean=round(float(np.mean(rises)), 2), rise_sd=round(float(np.std(rises, ddof=1)), 2),
            report=(R("rise_n"), R("rise_mm")), forward=sum(s.rec["group"] == "forward" for s in shots))

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        rel = tm.src(t)
        frozen = t >= t_frz - 0.2
        for s, ov, clip, view in zip(shots, ovs, clips, views):
            f = s.last + rel
            k = int(math.floor(f))
            raw = clip._raw(k) if rel >= 0 else cv2.addWeighted(clip._raw(k), 0.5, clip._raw(k + 1), 0.5, 0)
            view.draw(img, raw)
            sub, lv = view.roi(img), view.local()
            ov.draw_ball(sub, lv, 1.0, centre=True, thick=1)
            ov.draw_cue(sub, lv, f, 1.0, thick=2, mark=True)
            if s.addr is not None:
                ov.draw_level(sub, lv, s.addr, fx.GOLD, 1.0, half=1.35)
            bx, by, bw, bh = view.box
            col = GROUP_COL[s.rec["group"]]
            fx.rect(img, bx, by, bw, bh, col, 1.0, 3)
            fx.text(img, str(s.n), bx + 10, by + 8, 24, "SemiBold", fx.FG, "lt", 1.0, stroke=2)
            fx.text(img, GROUP_TXT[s.rec["group"]], bx + bw - 10, by + 8, 21, "SemiBold", col, "rt", 1.0, stroke=2)
            if frozen:
                a = fx.ramp(t, t_frz, 0.4)
                side = "low" if (s.contact is None or s.contact >= 0) else "high"       # one shot met the ball above centre
                if s.addr is not None and s.contact is not None:
                    lab = (f"set {d28.tip_text(s.addr)}  →  hit {d28.tip_text(s.contact)} tip low" if side == "low" else
                           f"set {d28.tip_text(s.addr)} low  →  hit {d28.tip_text(-s.contact)} tip high")
                elif s.contact is not None:
                    lab = f"hit {d28.tip_text(abs(s.contact))} tip {side} · set not readable"
                else:
                    lab = f"set {d28.tip_text(s.addr)} tip low · hit not readable"
                fx.text(img, lab, bx + 10, by + bh - 10, 21, "SemiBold", fx.FG, "lb", a, stroke=2)
        core.header(img, 3, "1 · The tip rises on the long stop", 1.0, "All fifteen long stops, close on the ball")
        sp = tm.speed(t)
        core.speed_chip(img, "frame by frame" if 0 < sp < 0.05 else (fx.speed_label(sp) if sp > 0 else "paused"), fx.ramp(t, 0.4, 0.3))
        kit.legend(img, 30, 848, fx.GOLD, "where the tip was set", 26, fx.ramp(t, 0.8, 0.4), dash=True)
        kit.legend(img, 400, 848, fx.VIOLET, "where the cue points", 26, fx.ramp(t, 0.8, 0.4))
        a = fx.ramp(t, t_stat, 0.5)
        fx.text(img, f"{R('rise_n')} of {R('rise_n')}", 30, 914, 92, "Bold", fx.BAD, "lt", a)
        fx.text(img, "shots with both readings: the tip rose", 440, 928, 32, "Regular", fx.FG, "lt", a)
        fx.text(img, f"by {d28.tip_text(R('rise_mm'))} tip on average ({R('rise_mm')} ± 1.4 mm)   ·   {R('fwd_of_15')} of 15 rolled forward",
                440, 974, 30, "Regular", fx.MUTED, "lt", a)
        return img

    return frame


# ---------------------------------------------------------------- where the cue met the ball: faces
def sc_faces28(c: core.Ctx):
    fwd, rest = FF.long_stop_contacts()
    groups = [("Rolled forward", sorted(fwd), fx.BAD, c.cue("fwd")), ("Stopped or came back", sorted(rest), fx.GOOD, c.cue("rest"))]
    t_p, t_small = c.cue("p"), c.cue("small")
    stats = d28.REP["stats"]
    c.check("numbers", n_fwd=len(fwd), n_rest=len(rest), mean_fwd=round(float(np.mean(fwd)), 3), mean_rest=round(float(np.mean(rest)), 3),
            report=(stats["mean_f"], stats["mean_nf"], stats["perm_p"]))
    cx, cy, Rr = 560, 590, 330
    tr = kit.Trace((1170, 330, 690, 470), (-0.55, 1.55), (-0.12, 0.5), flip=True)     # y in tip widths below centre
    STEP = 0.26

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        core.header(img, 3, "1 · The tip rises on the long stop", 1.0, "Where the tip met the ball: the 13 long stops with a contact reading")
        a0 = fx.ramp(t, 0.5, 0.5)
        kit.face(img, cx, cy, Rr, a0, ticks=True, label=None)
        fx.text(img, "the cue ball, seen from behind the cue", cx, cy - Rr - 30, 24, "Regular", fx.MUTED, "mm", a0)
        tr.frame(img, a0, yticks=((0, "centre"), (0.25, "¼ tip low"), (0.5, "½ tip low")), size=22)
        for gi, (name, hs, col, t0) in enumerate(groups):
            a = fx.ramp(t, t0 - 0.4, 0.4)
            xg = float(gi)
            fx.text(img, name, tr.pt(xg, 0)[0], 262, 26, "SemiBold", fx.FG, "mm", a)
            fx.text(img, f"{len(hs)} shots", tr.pt(xg, 0)[0], 298, 22, "Regular", fx.MUTED, "mm", a)
            # dots side by side where two shots met the ball at nearly the same height
            used: list[tuple[float, float]] = []
            for j, h in enumerate(hs):
                aj = fx.ramp(t, t0 + STEP * j, 0.3)
                kit.face_tip(img, cx, cy, Rr, h, col, aj, fill=0.07, ring=2)
                k = 0
                offs = [0.0, 0.13, -0.13, 0.26, -0.26, 0.39, -0.39]
                while k < len(offs) - 1 and any(abs(offs[k] - ux) < 0.1 and abs(h - uh) < 0.42 for ux, uh in used):
                    k += 1
                used.append((offs[k], h))
                pd = tr.pt(xg + offs[k], h / kit.TIP)
                fx.circle(img, pd, 11, col, -1, aj)
                fx.circle(img, pd, 12, fx.WHITE, 1, 0.8 * aj)
            am = fx.ramp(t, t0 + STEP * len(hs) + 0.2, 0.4)
            mean = float(np.mean(hs))
            y = cy + mean * Rr / kit.BALL_R
            fx.line(img, (cx + (-160 if gi == 0 else 72), y), (cx + (-72 if gi == 0 else 160), y), col, 5, am)
            p0, p1 = tr.pt(xg - 0.42, mean / kit.TIP), tr.pt(xg + 0.42, mean / kit.TIP)
            fx.line(img, p0, p1, col, 4, am)
            fx.text(img, f"mean {d28.tip_text(mean)} tip low", tr.pt(xg, 0)[0], 836, 28, "SemiBold", fx.FG, "mm", am)
            fx.text(img, f"{mean:.1f} mm", tr.pt(xg, 0)[0], 874, 24, "Regular", fx.MUTED, "mm", am)
        a = fx.ramp(t, t_p, 0.5)
        fx.panel(img, 1120, 916, 720, 122, fx.PANEL, a, 18)
        fx.text(img, f"one-sided exact test: p = {stats['perm_p']:.2f}", 1480, 952, 34, "SemiBold", fx.FG, "mm", a)
        fx.text(img, "13 shots, one session: a small sample", 1480, 1002, 27, "Regular", fx.GOLD, "mm", fx.ramp(t, t_small, 0.5))
        return img

    return frame


# ---------------------------------------------------------------- the cue turns clockwise (front view)
def sc_turn(c: core.Ctx):
    fr = Front(4)
    clip = fx.Clip(fr.hero, deflicker=True)
    soft = kit.Soften(250)
    m = fr.model
    close = fx.View(m["cx"], m["cy"], 2.9, 830, 836, (0, 0, 1308, 1080))
    whole = fx.View(540, 960, 0.5625, 1312 + 304, 540, (1312, 0, 608, 1080))
    f_set = 720 + int(round(fr.cal["t_backswing"] * 240)) - 10
    f_top = 720 + int(round(fr.cal["t_top"] * 240))
    t_set, t_go, t_frz, t_tally = c.cue("set"), c.cue("go"), c.cue("freeze"), c.cue("tally")
    t_fwd = t_frz - (719 - f_top) / 7.5
    v_b = snap_speed(f_top - f_set, max(0.5, t_fwd - t_go - 0.1), (0.25, 0.125))
    tm = fx.TMap(240, f_set - 240).play(f_set, 0.5).hold_until(t_go).play(f_top, v_b).hold_until(t_fwd).play(719, 1 / 32).hold_until(c.dur + 1)
    check_front(c, fr, (f_set, 700, 719))
    turn = fr.aim_con - fr.aim_addr
    lr = R("left_right")
    ln_set = fr.line(f_set)
    PX, PW = 40, 548

    def ghost(sub, lv, alpha):
        """The cue's line as it was at the set, kept on screen while the stroke runs."""
        if ln_set is None or alpha <= 0.003:
            return
        y0, y1 = ln_set[2] - 520, m["cy"]
        fx.dashed(sub, lv.pt(fr.x_at(ln_set, y0), y0), lv.pt(fr.x_at(ln_set, y1), y1), fx.GOLD, 2, 12, 8, alpha)
        fx.circle(sub, lv.pt(fr.x_at(ln_set, y1), y1), 6, fx.GOLD, 2, alpha)

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        f = tm.src(t)
        src = soft(clip.get(f), int(round(f)))
        close.draw(img, src)
        whole.draw(img, src)
        a = fx.ramp(t, t_set - 0.3, 0.5)
        ag = fx.ramp(t, t_go - 0.2, 0.4)
        sub, lv = close.roi(img), close.local()
        ghost(sub, lv, ag)
        fr.draw(sub, lv, f, a)
        subw, lvw = whole.roi(img), whole.local()
        fr.draw(subw, lvw, f, a * 0.9, ball=False)
        fx.rect(img, 1308, 0, 4, 1080, fx.BG)
        core.header(img, 3, "2 · The cue turns clockwise before contact", 1.0, "Cut shot 4, from in front")
        sp = tm.speed(t)
        core.speed_chip(img, "frame by frame" if 0 < sp < 0.05 else (fx.speed_label(sp) if sp > 0 else "paused"), fx.ramp(t, 0.4, 0.3))
        # readouts
        side = fr.side_mm(min(f, 719))
        frozen = t >= t_frz
        if frozen:
            side = fr.tip_con
        elif t < t_go:
            side = fr.tip_addr
        fx.panel(img, PX, 196, PW, 396, fx.BLACK, 0.74 * a, 18)
        fx.text(img, "TIP, SIDEWAYS FROM CENTRE", PX + 30, 220, 21, "SemiBold", fx.MUTED, "lt", a)
        if side is not None:
            w = fx.text(img, d28.tip_text(abs(side)), PX + 30, 250, 92, "Bold", fx.FG, "lt", a)
            fx.text(img, "tip to your " + ("left" if side < 0 else "right"), PX + 30 + w + 14, 300, 30, "SemiBold", fx.FG, "lt", a)
            fx.text(img, f"{abs(side):.1f} mm  ·  " + ("at contact" if frozen else ("at the set" if t < t_go else "now")), PX + 30, 360, 26,
                    "Regular", fx.MUTED, "lt", a)
        fx.text(img, "The camera faces you, so your left is", PX + 30, 402, 21, "Regular", fx.MUTED, "lt", a)
        fx.text(img, "on the right of the picture.", PX + 30, 430, 21, "Regular", fx.MUTED, "lt", a)
        aim = fr.series(min(f, 719), "ts_a")
        d_aim = turn if frozen else (0.0 if (aim is None or t < t_go) else aim - fr.aim_addr)
        fx.text(img, "CUE'S TURN SINCE THE SET, SEEN FROM ABOVE", PX + 30, 478, 19, "SemiBold", fx.MUTED, "lt", a)
        fx.text(img, f"{abs(d_aim):.1f}°" + (" clockwise" if d_aim >= 0.05 else " anticlockwise" if d_aim <= -0.05 else ""), PX + 30, 508,
                46, "Bold", fx.GOLD if frozen else fx.FG, "lt", a)
        kit.legend(img, PX, 610, fx.GOLD, "the cue's line at the set", 24, ag, dash=True)
        kit.legend(img, PX, 668, fx.VIOLET, "the cue's line now", 24, ag)
        # tally on the straight-in shots
        at = fx.ramp(t, t_tally, 0.5)
        fx.panel(img, PX, 740, PW, 286, fx.BLACK, 0.78 * at, 18)
        fx.text(img, "STRAIGHT-IN SHOTS: THE OBJECT BALL WENT", PX + 30, 762, 19, "SemiBold", fx.MUTED, "lt", at)
        for i, (name, n, col) in enumerate((("left", lr[0], fx.BAD), ("right", lr[1], fx.OTHER))):
            y = 800 + 74 * i
            w = 300 * n / max(lr) * fx.ease((t - t_tally - 0.3 * i) / 0.8)
            fx.text(img, name, PX + 30, y + 27, 28, "SemiBold", fx.FG, "lm", at)
            fx.rect(img, PX + 120, y, max(2, w), 54, col, at)
            fx.text(img, f"{n}", PX + 120 + max(2, w) + 14, y + 27, 44, "Bold", fx.FG, "lm", at)
        fx.text(img, "A clockwise turn sends the object ball left.", PX + 30, 1004, 22, "Regular", fx.MUTED, "lb", at)
        return img

    return frame


# ---------------------------------------------------------------- long draw against side-pocket draw
def sc_draw(c: core.Ctx):
    shots = [d28.Side("adraw", 5), d28.Side("ddraw", 5)]
    names = ["Long draw, shot 5", "Side-pocket draw, shot 5"]
    ovs = [SideOverlay(s, "hero") for s in shots]
    clips = [fx.Clip(s.hero, deflicker=True) for s in shots]
    phs = [s.phases() for s in shots]
    views = [kit.close_view(s.bx, s.by, 3.5 * s.mm, 600 + i * 960, 520, 1920, (i * 960, 0, 960, 1080)) for i, s in enumerate(shots)]
    t_set, t_go, t_dip, t_frz = c.cue("set"), c.cue("go"), c.cue("dip"), c.cue("freeze")
    maps = []
    for s, ph in zip(shots, phs):
        fa, fb = ph["f_addr"], ph["f_back"]
        t_f = t_frz - ((s.last - 9 - fb) / 30 + 9 / 7.5)
        v = snap_speed(fb - fa, max(0.6, t_dip - t_go), (0.5, 0.25, 0.125))
        maps.append(fx.TMap(240, fa).hold_until(t_go).play(fb, v).hold_until(t_f).play(s.last - 9, 1 / 8).play(s.last, 1 / 32)
                    .hold_until(c.dur + 1))
    lows = [{f: s.low_mm(f) for f in range(ph["f_addr"] - 3, s.last + 1)} for s, ph in zip(shots, phs)]
    for s, ph in zip(shots, phs):
        kit.check_side(c, s, "hero", (ph["f_addr"], ph["f_back"], s.last))
        c.check("numbers", shot=s.name, set_mm=round(s.addr, 2), top_mm=round(s.low_mm(ph["f_back"]), 2), contact_mm=round(s.contact, 2))

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        a = fx.ramp(t, t_set - 0.3, 0.5)
        for i, (s, ov, clip, view, tm, ph) in enumerate(zip(shots, ovs, clips, views, maps, phs)):
            f = tm.src(t)
            view.draw(img, clip.get(f))
            kit.blur_above(img, view, 640 if s.block == "adraw" else 560)
            sub, lv = view.roi(img), view.local()
            ov.draw_ball(sub, lv, a)
            ov.draw_cue(sub, lv, f, a)
            ov.draw_level(sub, lv, s.addr, fx.GOLD, fx.ramp(t, t_set + 0.5, 0.4), label="set")
            x0 = i * 960
            frozen = t >= t_frz
            val = s.contact if frozen else lows[i].get(int(round(f)), s.addr)
            fx.panel(img, x0 + 40, 772, 500, 250, fx.BLACK, 0.74 * a, 18)
            fx.text(img, names[i].upper(), x0 + 68, 794, 21, "SemiBold", fx.MUTED, "lt", a)
            if val is not None:
                tt = d28.tip_text(abs(val))
                w = fx.text(img, tt, x0 + 68, 824, 88, "Bold", fx.GOLD if frozen else fx.FG, "lt", a)
                fx.text(img, ("tips" if float(tt) > 1 else "tip") + " low", x0 + 68 + w + 14, 872, 32, "SemiBold", fx.FG, "lt", a)
                fx.text(img, f"{val:.1f} mm  ·  " + ("at contact" if frozen else "the cue points"), x0 + 68, 934, 26, "Regular", fx.MUTED, "lt", a)
            fx.text(img, f"set {d28.tip_text(s.addr)} " + ("tips" if s.addr > d28.TIP_MM else "tip") + " low", x0 + 68, 974, 24, "SemiBold", fx.GOLD, "lt", a)
        fx.rect(img, 958, 0, 4, 1080, fx.BG)
        core.header(img, 3, "3 · The long draw is hit high", 1.0)
        sp = maps[0].speed(t)
        core.speed_chip(img, "frame by frame" if 0 < sp < 0.05 else (fx.speed_label(sp) if sp > 0 else "paused"), fx.ramp(t, 0.4, 0.3))
        ab = fx.ramp(t, t_frz + 1.0, 0.5)
        txt = f"all long draws {d28.tip_text(R('ldraw'))} tip low  ·  all side-pocket draws {d28.tip_text(R('sdraw'))} tips low"
        pw = fx.text_w(txt, 30, "SemiBold") + 64
        fx.panel(img, 960 - pw / 2, 150, pw, 92, fx.BLACK, 0.78 * ab, 18)
        fx.text(img, txt, 960, 196, 30, "SemiBold", fx.FG, "mm", ab)
        return img

    return frame


# ---------------------------------------------------------------- the lead-up varies
def sc_routine(c: core.Ctx):
    rows = [r for r in json.loads((d28.SV / "routine.json").read_text()) if r.get("n_warm") is not None and r.get("t_over_ball") is not None]
    xs, ys = [r["t_over_ball"] for r in rows], [r["n_warm"] for r in rows]
    c.check("numbers", n=len(rows), warm=(min(ys), max(ys)), t_over=(min(xs), max(xs)), report=R("warmup"))
    tr = kit.Trace((250, 250, 1420, 560), (0, 11.5), (-0.6, 8.8))
    long_b = ("stop", "adraw", "afollow")
    rng = np.random.default_rng(3)
    jit = rng.uniform(-0.18, 0.18, len(rows))
    t_w, t_s = c.cue("warm"), c.cue("secs")

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        core.header(img, 3, "4 · The lead-up changes from shot to shot", 1.0, f"{len(rows)} shots from the side cameras")
        tr.frame(img, 1.0, yticks=[(k, str(k)) for k in range(0, 9, 2)], xticks=[(k, f"{k} s") for k in range(0, 12, 2)], size=24)
        fx.text(img, "warm-up strokes", 250, 206, 26, "Regular", fx.MUTED, "lt")
        fx.text(img, "time over the ball before the final stroke", 250 + 1420, 866, 26, "Regular", fx.MUTED, "rt")
        for i, r in enumerate(rows):
            a = fx.ramp(t, 0.6 + 0.035 * i, 0.3)
            col = fx.SKY if r["block"] in long_b else fx.GOLD
            p = tr.pt(r["t_over_ball"], r["n_warm"] + jit[i])
            fx.circle(img, p, 9, col, -1, 0.8 * a)
        wl = kit.legend_w("side-pocket shots", 24)                       # above the chart: no point is hidden
        kit.legend(img, 250 + 1420, 190, fx.GOLD, "side-pocket shots", 24, 1.0, anchor="rt", dot=9)
        kit.legend(img, 250 + 1420 - wl - 14, 190, fx.SKY, "long shots", 24, 1.0, anchor="rt", dot=9)
        a1, a2 = fx.ramp(t, t_w, 0.5), fx.ramp(t, t_s, 0.5)
        fx.text(img, f"{min(ys)} to {max(ys)}", 250, 916, 70, "Bold", fx.FG, "lt", a1)
        fx.text(img, "warm-up strokes", 250 + fx.text_w(f"{min(ys)} to {max(ys)}", 70, "Bold") + 20, 950, 30, "Regular", fx.MUTED, "lt", a1)
        fx.text(img, f"{min(xs):.1f} to {max(xs):.1f} s", 960, 916, 70, "Bold", fx.FG, "lt", a2)
        fx.text(img, "over the ball", 960 + fx.text_w(f"{min(xs):.1f} to {max(xs):.1f} s", 70, "Bold") + 20, 950, 30, "Regular", fx.MUTED, "lt", a2)
        return img

    return frame


# ---------------------------------------------------------------- head and shoulder come up on the long draw
def sc_headup(c: core.Ctx):
    s = d28.Side("adraw", 13)
    clip = fx.Clip(s.hero, deflicker=True)
    soft = kit.Soften(642)
    # the report's own measure: the pose every 12 frames over the whole clip, against the set pause before the stroke
    z = np.load(d28.SV / "sp/adraw_13.npz")
    idx, P = z["idx"].astype(float), z["P"][:, :, :2].astype(float)
    rj = [r for r in json.loads((d28.SV / "routine.json").read_text()) if r["block"] == "adraw" and r["n"] == 13][0]
    ks, k0 = s.c + rj["k_start"], s.c + rj["k_set0"]
    ok = np.isfinite(P[:, 0, 0])
    addr = (idx >= min(k0, ks - 36)) & (idx <= ks) & ok
    A = np.nanmedian(P[addr], axis=0)
    NOSE, RSH = 0, 12

    def at(j: int, f: float) -> tuple[float, float]:
        g = s.k0 + f
        return float(np.interp(g, idx[ok], P[ok, j, 0])), float(np.interp(g, idx[ok], P[ok, j, 1]))

    rise = lambda j, f: -(at(j, f)[1] - A[j, 1]) * s.mm
    f_c, f25 = s.c - s.k0, s.c - s.k0 + 60
    d2 = [x for x in d28.REP2["shots"] if x["block"] == "adraw" and x["n"] == 13][0]
    c.check("numbers", shot=s.name, head_c_film=round(rise(NOSE, f_c), 1), head_25_film=round(rise(NOSE, f25), 1),
            shoulder_c_film=round(rise(RSH, f_c), 1), head_c_report=d2["head_c"], head_25_report=d2["head_25"], shoulder_c_report=d2["sh_c"],
            block_head_c=R("head_draw"))
    t_frz = c.cue("freeze")
    view = fx.View(820, 520, 1.5, 860, 560)
    # real time up to just after contact, timed to end as the narration reaches the freeze
    f_end, d_lead = f_c + 72.0, max(0.5, t_frz - 0.3)
    f_start = max(0.0, f_end - d_lead * 240)
    tm = fx.TMap(240, f_start).hold(d_lead - (f_end - f_start) / 240).play(f_end, 1.0)
    while tm.end < c.dur:
        tm.k.append((tm.end, f_c - 48.0))
        tm.play(f_c + 66, 0.125).hold(1.3)
    names = {NOSE: "head", RSH: "shoulder"}

    def frame(t: float) -> np.ndarray:
        img = fx.canvas()
        f = tm.src(t)
        view.draw(img, soft(clip.get(f), int(round(f))))
        a = fx.ramp(t, 0.6, 0.5)
        for j, col in ((NOSE, fx.GOLD), (RSH, fx.SKY)):
            x_now, y_now = at(j, f)
            p0, p1 = view.pt(A[j, 0] - 150, A[j, 1]), view.pt(A[j, 0] + 150, A[j, 1])
            fx.dashed(img, p0, p1, col, 2, 10, 7, a)
            fx.circle(img, view.pt(x_now, y_now), 9, col, -1, a)
            fx.circle(img, view.pt(x_now, y_now), 10, fx.BLACK, 1, a)
            fx.chip(img, f"{names[j]} {rise(j, f):+.0f} mm", p1[0] + 12, p1[1], 28, "SemiBold", fx.FG, fx.BLACK, 0.7, "lm", a)
        core.header(img, 3, "5 · Head and shoulder come up on the long draw", 1.0, "Long draw, shot 13")
        sp = tm.speed(t)
        core.speed_chip(img, fx.speed_label(sp) if sp > 0 else "paused", fx.ramp(t, 0.4, 0.3))
        tms = (f - f_c) / 240 * 1000
        kit.legend(img, 60, 836, fx.FG, "dashed: its height in the set, before the stroke", 24, a, dash=True)
        fx.chip(img, "before contact" if tms < 0 else f"{tms:.0f} ms after contact", 60, 900, 30, "SemiBold", fx.FG, fx.BLACK, 0.72, "lt", a)
        af = fx.ramp(t, t_frz + 0.3, 0.5)
        fx.chip(img, f"all long draws: head {R('head_draw')} mm up at contact, 44 mm a quarter second later", 60, 966, 28, "Regular", fx.FG,
                fx.BLACK, 0.72, "lt", af)
        return img

    return frame


def tw(mm: float) -> str:
    t = d28.tip_text(mm)
    return f"{t} tips" if float(t) > 1.0 else f"{t} of a tip"


_fwd, _rest = FF.long_stop_contacts()
SCENES = [
    dict(id="head", part=2, fn=sc_head, pad=1.0,
         say=(f"Five. Head low, eyes over the cue. {{eyes}} From in front, your eyes sit within a centimetre of the cue's "
              f"plane. {{rear}} From behind, your stroking hand never touches your body: {R('room')} millimetres of room at "
              "its closest.")),
    dict(id="aim", part=2, fn=sc_aim, pad=1.0,
         say=("Six. Your cut-shot aim is centred. Three cuts: one hit thick, one made, one hit thin. {stat} The average "
              "cue-ball direction is within a tenth of a degree of the made-shot line on both sides. The misses are "
              "scatter, not bias.")),
    dict(id="card_improve", part=3, pad=0.6, min=4.4,
         fn=None,
         say="Now what to improve, in order of what it cost. Five things."),
    dict(id="risewall", part=3, fn=sc_risewall, pad=1.4,
         say=(f"Here are all fifteen long stops, close on the ball. Orange frames rolled forward. {{freeze}} On average you set "
              f"the tip {tw(R('set_mm'))} low, and it met the ball only {tw(R('hit_mm'))} low. {{stat}} It rose on all "
              f"{R('rise_n')} shots where both could be read, by {tw(R('rise_mm'))} on average, and {R('fwd_of_15')} of 15 "
              "rolled forward.")),
    dict(id="faces28", part=3, fn=sc_faces28, pad=1.2,
         say=(f"Where the cue met the ball, seen from behind the cue. {{fwd}} The {len(_fwd)} long stops that rolled forward "
              f"met it {tw(float(np.mean(_fwd)))} low on average. {{rest}} The {len(_rest)} that did not, "
              f"{tw(float(np.mean(_rest)))}. {{p}} A one-sided exact test gives p of 0.03. {{small}} Thirteen shots from one "
              "session is a small sample.")),
    dict(id="turn", part=3, fn=sc_turn, pad=1.4,
         say=(f"Two. From in front, the cue turns clockwise between the set and contact. {{set}} At the set on this cut, the "
              f"tip sits {tw(abs(Front(4).tip_addr))} to your left of centre. {{go}} Watch the line through the stroke. "
              f"{{freeze}} By contact the cue has turned {abs(Front(4).aim_con - Front(4).aim_addr):.1f} degrees clockwise. "
              f"Over all ten cuts it is about half a degree. {{tally}} That direction sends the object ball left, and on "
              f"the straight-in shots it hit the 2 ball left {R('left_right')[0]} times and right {R('left_right')[1]}.")),
    dict(id="draw", part=3, fn=sc_draw, pad=1.4,
         say=(f"Three. The long draw is struck higher than the side-pocket draw. {{set}} Both are set about a tip low. {{go}} "
              f"On the long draw the tip dips in the backswing, {{dip}} then is still climbing at contact. {{freeze}} The "
              f"long draws met the ball {tw(R('ldraw'))} low, the side-pocket draws {tw(R('sdraw'))}. That costs about a "
              "third of the backspin.")),
    dict(id="routine", part=3, fn=sc_routine, pad=1.0,
         say=("Four. The lead-up changes from shot to shot: {warm} zero to eight warm-up strokes, {secs} and 1.3 to 10.6 "
              "seconds over the ball.")),
    dict(id="headup", part=3, fn=sc_headup, pad=1.2,
         say=(f"Five. Head and shoulder come up on the draw. {{freeze}} On the long draws the head is {R('head_draw')} "
              "millimetres up at contact, and 44 a quarter of a second later. Neither this nor the lead-up was tied to a "
              "worse result in these shots.")),
]
from scenes_b import card  # noqa: E402

SCENES[2]["fn"] = card(3, ["The tip rises on the long stop", "The cue turns clockwise", "The long draw is hit high",
                           "The lead-up varies", "Head and shoulder come up on draw"])
