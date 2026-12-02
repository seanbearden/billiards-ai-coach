"""Per-shot stroke metrics from track.py output.

Usage: python analyze.py out/stop-13.npz [--plot]
"""
from __future__ import annotations

import json
import sys

import numpy as np

MM_PER_PX_REF = 0.989  # from the tape bands (464.3 mm inside-edge gap) on stop-13
R_MASK_REF = 31.0  # ball mask radius (px) at that scale
BALL_R_MM = 57.15 / 2
MU_SLIDE = 0.2  # ball-cloth sliding friction, typical value
G = 9.81
BLIP_PX = 2.5  # contact_frame's third search: how far a frame of the resting ball may read from the spell's median


def contact_frame(lead: np.ndarray, fps: float, rest: str = "local") -> tuple[int, float, float]:
    """Contact frame from the ball's leading edge. Returns (first moving frame, sub-frame contact index, ball speed px/s).

    rest says where the ball's resting position comes from. "local" (the default) takes the median of the 37 frames
    before each candidate frame, because on the side-pocket camera the ball can come to rest in view again after the
    shot. "global" takes the median of the whole clip. The long stops were measured with "global", before the local
    rule existed, and their chain (runall.py, stop_table.py, export.py, audio.py) keeps it: the two rules differ by up
    to 0.1 frame in the sub-frame time on three of the fifteen long stops, and on long stop 2 the local rule skips the
    stroke and finds a later movement of the ball.

    Three searches, each used only where the one before finds nothing: the main one (a run of five rising frames above
    the resting position), the first jump after a spell in which no frame moves, and the first jump after a spell in
    which every frame reads within BLIP_PX of the spell's median (a resting ball whose reading flickers). The third
    was added on 2026-11-30 and cannot change a clip the first two decide. Raises RuntimeError when all three find
    nothing.
    """
    x0g = np.nanmedian(lead)
    x0 = x0g
    n = len(lead)
    for c in range(50, n - 6):
        w = lead[c : c + 5]
        if not np.all(np.isfinite(w)):
            continue
        x0 = np.nanmedian(lead[c - 40 : c - 3]) if rest == "local" else x0g
        if w[0] - x0 > 4 and np.all(np.diff(w) > 3) and np.nanmedian(np.abs(lead[c - 40 : c - 3] - x0)) < 1.5:
            k = np.arange(c, min(n, c + 9))
            k = k[np.isfinite(lead[k]) & (lead[k] < np.nanmax(lead) - 3)]
            p = np.polyfit(k, lead[k], 1)
            sub = (x0 - p[1]) / p[0]
            return c, float(sub), float(p[0] * fps)
    # fallback for a ball close to the frame edge: first jump of the leading edge after a still spell
    for c in range(50, n - 3):
        w = lead[c : c + 4]
        if not np.all(np.isfinite(w[:3])):
            continue
        d1, d2 = w[1] - w[0], w[2] - w[1]
        if d1 > 2 and d2 > 8 and np.nanmax(np.abs(lead[c - 40 : c] - lead[c])) < 1.5:
            dd = np.diff(lead[c + 1 : c + 8])
            dd = dd[np.isfinite(dd) & (lead[c + 2 : c + 8] < np.nanmax(lead) - 1)]
            vpx = float(np.median(dd)) if dd.size else float(d2)
            return c + 1, float(c + 1 - d1 / vpx), vpx * fps
    # third search: the same jump after a spell that is still to within flicker. The tracker's reading of the resting
    # ball can step by 1 or 2 px from frame to frame (long stop 11 under the final tracker rules: 1771 px with frames
    # at 1769, 1772 and 1773). One frame 1.5 px or more from the frame before the jump fails the search above, and
    # which frames flicker differs from machine to machine: over the resting part of that clip the test above fails on
    # 421 of 860 possible last frames. Here the spell is the 40 frames before the jump and the frame the jump starts
    # from: at least 30 of them read, and each of those within BLIP_PX of their median. The jump and the contact time
    # are measured from that median, since the frame before the jump can be one that flickers.
    for c in range(50, n - 3):
        w = lead[c : c + 4]
        if not np.all(np.isfinite(w[:3])):
            continue
        spell = lead[c - 40 : c + 1]
        if np.count_nonzero(np.isfinite(spell)) < 30:
            continue
        x0 = float(np.nanmedian(spell))
        off = np.abs(spell - x0)
        d1, d2 = w[1] - x0, w[2] - w[1]
        if d1 > 2 and d2 > 8 and np.nanmax(off) < BLIP_PX:
            dd = np.diff(lead[c + 1 : c + 8])
            dd = dd[np.isfinite(dd) & (lead[c + 2 : c + 8] < np.nanmax(lead) - 1)]
            vpx = float(np.median(dd)) if dd.size else float(d2)
            return c + 1, float(c + 1 - d1 / vpx), vpx * fps
    raise RuntimeError("no contact found")


def fit_ball(ball_s: np.ndarray, r_guess: float) -> tuple[float, float, float]:
    """Sub-pixel circle fit to the resting ball from the mean saturation image.

    Edge = radial crossing of S = 100 on the top and right arcs (the left side has the
    tip in it, the underside is in shadow). Returns (dx, dy, r) relative to the ROI centre.
    """
    h, w = ball_s.shape
    cx, cy = w / 2, h / 2
    for _ in range(3):
        pts = []
        for ang in np.radians(np.arange(-150, 50, 4)):  # image coords: -90 = straight up
            rr = np.arange(r_guess - 8, r_guess + 9, 0.25)
            xx = cx + rr * np.cos(ang)
            yy = cy + rr * np.sin(ang)
            xi, yi = np.clip(xx.astype(int), 0, w - 2), np.clip(yy.astype(int), 0, h - 2)
            fx, fy = xx - xi, yy - yi
            v = (ball_s[yi, xi] * (1 - fx) * (1 - fy) + ball_s[yi, xi + 1] * fx * (1 - fy)
                 + ball_s[yi + 1, xi] * (1 - fx) * fy + ball_s[yi + 1, xi + 1] * fx * fy)
            k = np.flatnonzero((v[:-1] < 100) & (v[1:] >= 100))
            if k.size:
                k = k[0]
                re = rr[k] + 0.25 * (100 - v[k]) / max(v[k + 1] - v[k], 1e-6)
                pts.append((cx + re * np.cos(ang), cy + re * np.sin(ang)))
        p = np.array(pts)
        A = np.c_[2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))]
        sol = np.linalg.lstsq(A, (p**2).sum(1), rcond=None)[0]
        res = np.hypot(p[:, 0] - sol[0], p[:, 1] - sol[1]) - np.sqrt(sol[2] + sol[0] ** 2 + sol[1] ** 2)
        keep = np.abs(res) < 1.0
        A, bvec = A[keep], (p[keep] ** 2).sum(1)
        sol = np.linalg.lstsq(A, bvec, rcond=None)[0]
        cx, cy = sol[0], sol[1]
        r_guess = float(np.sqrt(sol[2] + cx**2 + cy**2))
    return cx - w / 2, cy - h / 2, r_guess


def analyze(path: str, plot: bool = False, ball_fit: tuple[float, float, float] | None = None,
            scale_r: tuple[float, float] | None = None, rest: str = "local",
            contact: tuple[int, float, float] | None = None) -> dict:
    """Stroke metrics of one clip. contact = (frame, sub-frame index, ball speed px/s) overrides the search for the
    contact frame (block.py passes the frames that were set by hand); rest is handed to contact_frame otherwise."""
    d = np.load(path)
    ball, line, band, fps = d["ball"], d["line"], d["band"], float(d["fps"])
    bx, by, r_mask = d["ball0"]
    dx, dy, r_fit = fit_ball(d["ball_s"], float(r_mask))
    bx, by = int(bx) + dx, int(by) + dy
    if ball_fit is not None:  # centre/radius re-fitted on the frames just before contact
        bx, by, r_fit = ball_fit
    c, c_sub, v_cb_px = contact if contact is not None else contact_frame(d["lead"], fps, rest)
    # the S-threshold fit over-reads the radius by ~1.3 px (30.2 fitted vs 28.9 true on stop-13);
    # use it only to carry the tape-band scale to clips with different framing
    k_zoom = r_fit / 30.2 if abs((by - 540) / (bx - 960) - 0.287) > 0.015 else (bx - 960) / 794.3
    scale = MM_PER_PX_REF / k_zoom
    r_px = 28.9 * k_zoom
    if scale_r is not None:  # (mm per px, true ball radius in px) supplied by the caller for other camera positions
        scale, r_px = scale_r

    # cue axis from the shaft line in the last 40 frames before contact
    a = np.nanmedian(line[c - 40 : c, 0])
    ux, uy = 1 / np.hypot(1, a), a / np.hypot(1, a)
    s = (band[:, 0] * ux + band[:, 1] * uy) * scale  # mm along the cue, + toward the ball
    t = (np.arange(len(s)) - c) / fps

    # fill short gaps
    idx = np.arange(len(s))
    fin = np.isfinite(s)
    s_i = np.interp(idx, idx[fin], s[fin])
    s_i[: idx[fin][0]] = np.nan
    # smooth lightly (5-frame) for velocity
    k = np.ones(5) / 5
    s_s = np.convolve(s_i, k, mode="same")
    v = np.gradient(s_s) * fps  # mm/s

    # impact speed: slope over the 6 frames before contact (raw positions)
    w = slice(c - 7, c)
    p1 = np.polyfit(t[w], s_i[w], 1)
    v_imp = p1[0]
    # acceleration: quadratic over 16 frames (67 ms) before contact
    w2 = slice(c - 17, c)
    p2 = np.polyfit(t[w2], s_i[w2], 2)
    acc = 2 * p2[0]

    # final backswing: last minimum of s before contact
    lo = max(0, c - int(1.5 * fps))
    k_back = lo + int(np.nanargmin(s_s[lo:c]))
    s_back = s_s[k_back]
    # address position before the final backswing = last local max before k_back
    lo2 = max(0, k_back - int(1.5 * fps))
    k_addr = lo2 + int(np.nanargmax(s_s[lo2:k_back]))
    backswing = s_s[k_addr] - s_back
    stroke_len = s_i[c] - s_back
    t_forward = (c - k_back) / fps
    t_back = (k_back - k_addr) / fps
    # pause at the back: time |v| < 30 mm/s around k_back
    slow = np.abs(v) < 30
    i0 = k_back
    while i0 > 0 and slow[i0 - 1]:
        i0 -= 1
    i1 = k_back
    while i1 < c and slow[i1 + 1]:
        i1 += 1
    pause = (i1 - i0) / fps
    # peak speed and where it happened
    k_peak = k_back + int(np.nanargmax(v[k_back : c + 1]))
    v_peak = v[k_peak]

    # follow-through: max s after contact
    hi = min(len(s_s), c + int(0.6 * fps))
    follow = np.nanmax(s_s[c:hi]) - s_i[c]

    # tip offset: perpendicular distance from ball centre to shaft centreline, + = above centre
    a_c = np.nanmedian(line[c - 6 : c, 0])
    b_c = np.nanmedian(line[c - 6 : c, 1])
    off_px = ((a_c * bx + b_c) - by) / np.hypot(a_c, 1)  # + means line passes below centre (image y down)
    tip_off = -off_px / r_px  # in ball radii, + above centre
    elev = np.degrees(np.arctan(a_c))  # + = butt raised (line descends toward the ball)

    # tip offset during the last address (cue still, tip near ball): frames around k_addr
    a_ad = np.nanmedian(line[k_addr - 10 : k_addr + 10, 0])
    b_ad = np.nanmedian(line[k_addr - 10 : k_addr + 10, 1])
    tip_off_addr = -(((a_ad * bx + b_ad) - by) / np.hypot(a_ad, 1)) / r_px

    v_cb = v_cb_px * scale

    # warm-up strokes: count local minima of s deeper than 40 mm in the 8 s before the final backswing
    seg = s_s[max(0, k_addr - int(8 * fps)) : k_addr]
    n_warm = 0
    if np.isfinite(seg).sum() > 50:
        base = np.nanmax(seg)
        below = seg < base - 40
        n_warm = int(np.sum(np.diff(below.astype(int)) == 1))

    # stun-distance prediction: distance the ball slides before backspin is gone
    b_r = -tip_off  # below-centre offset as a fraction of r
    vm = v_cb / 1000
    d_stun = (vm**2 / (MU_SLIDE * G)) * b_r * (1 - b_r / 2) if b_r > 0 else 0.0

    out = dict(
        r_fit_px=round(r_fit, 2), contact_frame=int(c), contact_sub=round(c_sub, 2), mm_per_px=round(scale, 4),
        v_cue_impact=round(v_imp / 1000, 3), v_cue_peak=round(v_peak / 1000, 3),
        peak_before_contact_ms=round((c - k_peak) / fps * 1000, 1),
        accel_at_impact=round(acc / 1000, 2),
        backswing_mm=round(backswing, 1), stroke_len_mm=round(stroke_len, 1),
        t_back_s=round(t_back, 3), pause_s=round(pause, 3), t_forward_s=round(t_forward, 3),
        follow_mm=round(follow, 1), tip_offset_r=round(tip_off, 3), tip_offset_mm=round(tip_off * BALL_R_MM, 1),
        tip_offset_addr_r=round(tip_off_addr, 3), cue_elev_deg=round(elev, 2),
        v_cb=round(v_cb / 1000, 3), cb_over_cue=round(v_cb / v_imp, 3), warmups=n_warm,
        d_stun_m=round(d_stun, 3),
    )
    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        m = (t > -6) & (t < 0.5)
        ax[0].plot(t[m], s_i[m] - s_i[c]); ax[0].axvline(0, c="r"); ax[0].set_ylabel("cue position (mm)")
        ax[1].plot(t[m], v[m] / 1000); ax[1].axvline(0, c="r"); ax[1].set_ylabel("cue speed (m/s)"); ax[1].set_xlabel("time to contact (s)")
        fig.savefig(path.replace(".npz", ".png"), dpi=90)
    return out


if __name__ == "__main__":
    print(json.dumps(analyze(sys.argv[1], "--plot" in sys.argv), indent=1))
