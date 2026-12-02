"""Grip summary. Takes the per-frame records of grip.py and works out, for every side-view shot, in the cue's own frame:

  d       where the cue is along its own axis (px against a reference frame in the set pause), read from the blue
          tape band on the wrap just in front of the grip hand (its two edges, to a fraction of a pixel). e is the
          stretch of the cue's picture that goes with it, read from the distance between that band and the second band
          464 mm further up the cue: the picture of the cue grows and shrinks by up to 3 % as the cue moves along a
          line that is not square to the camera. A second, independent reading of d and e (dm, em) comes from lining
          up the sharp edges of all the cue's markings (sleeve, wrap ends, rings) with the hand masked out; it is kept
          as a cross-check and is the fallback for a clip in which the near band cannot be seen. See tape_bands().
  s       where the fingers sit on the cue (mm against the set position; + = toward the tip): s_f from the front edge
          of the fingers (the number the report uses), s_h from lining up the whole finger band, s_r from the rear edge
  theta   how far the hand has turned against the cue since the set position (deg). The hand's direction is the line
          from the middle of the fingers on the cue's axis to the middle of the wrist (the outline's middle at a fixed
          distance from the fingers); thetaL is the same from the little-finger edge of the hand (a second opinion)
  phi     forearm against the cue's normal (deg), a line through the middle of the forearm's outline above the wrist
  bend    change of the wrist's bend in the picture plane since set = (phi - phi_set) - theta
  v, a    speed and acceleration of the cue along its axis (m/s, m/s2) from d, and the force along the cue's axis that
          this needs, F = M_CUE * a (N). The hand is the only thing that can supply it.

Signs: every angle is + when the upper end of the line leans toward the butt, which is the same as the hand being ahead
of the elbow (as after contact); in the backswing they go negative. s is + toward the tip.

What this does NOT measure: grip pressure. That is a force square to the cue and leaves no direct trace in a side view.
The numbers here are motion: how far the cue moves under the fingers and how the hand turns on it.

Writes out/grip.json (per-shot numbers and time series).

Usage: python grip_sum.py                         all shots with an out/grip/<block>_<n>.npz
       python grip_sum.py <block> [<block> ...]   only those blocks, to out/grip_<blocks>.json
       python grip_sum.py check <block> <n>       prints the series for one shot
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

import routine2 as R2

RJ = {(r["block"], r["n"]): r for r in json.load(open("out/routine.json"))}
META = R2.meta()
BLOCKS = ["stop", "adraw", "afollow", "dstop", "dfollow", "ddraw"]
DIR = os.environ.get("GRIP_DIR", "out/grip")
M_CUE = 0.54                 # kg (19 oz), the value used for the free-cue comparison elsewhere in the report
# Distance from the middle of the fingers on the cue to the wrist point, mm. The outline's narrowest place (the wrist)
# is found 75 to 136 mm up depending on the clip (sleeve, lighting), median 100 mm, so one value is used on every shot:
# the hand line then means the same thing in all 70 clips. GRIP_RW=85 or 115 shows how much the split between hand
# turn and wrist depends on it.
R_WRIST_MM = float(os.environ.get("GRIP_RW", 100.0))
FPS = 240.0


# ---------------------------------------------------------------- the cue's position along its axis

SIG = float(os.environ.get("GRIP_SIG", 2.5))     # smoothing (px) of the profile before its edges are taken
GAMMA = float(os.environ.get("GRIP_GAMMA", 2.2))  # the video's pixel values are gamma-encoded; motion blur is not


def linear(prof):
    """Pixel values back to light. A moving edge is smeared in light, not in pixel values: on the encoded picture the
    half-way point of a smeared bright-to-dark edge sits toward the dark side (by up to a quarter of the smear), which
    would read as the fingers creeping forward on the cue exactly when the cue is fast. In light the smear is even."""
    return 255.0 * (prof.astype(np.float32) / 255.0) ** GAMMA


def _half_cross(p, i0, rising, span=10, min_contrast=6.0):
    """Sub-pixel position near i0 where profile p crosses half-way between its two plateaus (10th and 90th centile
    of the stretch from i0 - span to i0 + span)."""
    a_, b_ = max(0, i0 - span), min(len(p) - 1, i0 + span)
    seg = p[a_:b_ + 1]
    lo, hi = np.percentile(seg, 10), np.percentile(seg, 90)
    if hi - lo < min_contrast:
        return np.nan
    lvl = (lo + hi) / 2
    idx = np.where((seg[:-1] < lvl) & (seg[1:] >= lvl))[0] if rising else np.where((seg[:-1] >= lvl) & (seg[1:] < lvl))[0]
    if len(idx) == 0:
        return np.nan
    i = idx[np.argmin(np.abs(idx + a_ - i0))]
    return a_ + i + (lvl - seg[i]) / (seg[i + 1] - seg[i])


def finger_edges(P, xf, xr):
    """Front and rear edge of the fingers on the axis, found again on the linear profile (red minus blue), starting
    from the edges grip.py stored. Red minus blue is strongly positive on skin, near zero on the black wrap and
    negative on the blue tape; it is cut off at -3 so that the tape band, which on some shots is within 10 mm of the
    fingers, counts as wrap and cannot pull the half-way level down as the fingers come up to it."""
    N = len(xf)
    f2, r2 = np.full(N, np.nan), np.full(N, np.nan)
    for i in range(N):
        Q = np.maximum(np.convolve(P[i, :, 2] - P[i, :, 0], np.ones(3) / 3, mode="same"), -3.0)
        for src_, dst, rising in ((xf, f2, False), (xr, r2, True)):
            x = src_[i]
            for _ in range(2):
                if np.isfinite(x):
                    x = _half_cross(Q, int(round(x)), rising)
            dst[i] = x
    return f2, r2


def gprof(prof, sig=None):
    """Derivative along the axis of the smoothed colour profile: sharp edges of the markings, not broad lighting."""
    sig = SIG if sig is None else sig
    P = prof.astype(np.float32)
    kw = int(6 * sig) | 1
    P = np.stack([cv2.GaussianBlur(P[:, :, c], (kw, 1), sig) for c in range(3)], axis=2)
    D = np.zeros_like(P)
    D[:, 1:-1] = (P[:, 2:] - P[:, :-2]) / 2
    return D


def _vertex(y0, y1, y2):
    dd = y0 - 2 * y1 + y2
    return 0.5 * (y0 - y2) / dd if dd < 0 else 0.0


E_STEP = 0.0025
E_GRID = np.round(np.arange(-0.04, 0.0201, E_STEP), 4)


def register(prof, xf, K, i_ref, k, sub):
    """Where the cue is along its own axis in every frame, against frame i_ref.

    The cue's rings and wrap ends are lined up with a shift d (px, at the front finger edge of the reference frame)
    and a stretch e: the cue's picture changes length by up to 2 % as the butt swings toward or away from the camera,
    and a shift alone then cannot fit the marks behind and in front of the hand at once. The fingers are masked out
    in both frames. The search is held within the 16 px the fingers could conceivably have moved on the cue.
    Returns d, e, cc (correlation at the answer), d_hand (shift of the finger band itself) and x0."""
    D = gprof(prof)
    N, W, _ = D.shape
    nan = lambda: np.full(N, np.nan)
    d, e, cc, d_hand = nan(), nan(), nan(), nan()
    x0 = float(xf[i_ref])
    q = np.arange(int(-235 * K), int(500 * K) + 1)                 # offsets from x0 (px of the current frame)
    refs, hmask = {}, {}
    xr_ = np.arange(W, dtype=np.float64)
    for ee in E_GRID:
        o = q / (1 + ee)                                           # the same points in the reference frame
        refs[ee] = np.stack([np.interp(x0 + o, xr_, D[i_ref, :, c]) for c in range(3)], axis=1).astype(np.float32)
        hmask[ee] = ~((o > -122 * K) & (o < 12 * K)) & (x0 + o > 6) & (x0 + o < W - 7)

    def score(i, ee, S):
        XI = (x0 + q)[None, :] + S[:, None]
        XIi = np.rint(XI).astype(int)
        inb = (XIi >= 6) & (XIi < W - 6)
        cur = D[i][np.clip(XIi, 0, W - 1)]
        ok = inb & hmask[ee][None, :] & ~((XI > xf[i] - 122 * K) & (XI < xf[i] + 12 * K))
        r = refs[ee]
        num = np.einsum("slc,lc,sl->s", cur, r, ok)
        den = np.sqrt(np.einsum("slc,slc,sl->s", cur, cur, ok) * np.einsum("lc,lc,sl->s", r, r, ok))
        return np.where((ok.sum(axis=1) > 0.55 * hmask[ee].sum()) & (den > 0), num / np.maximum(den, 1e-9), -2.0)

    def one(i, e_prev, centre=None, half=3):
        if centre is None:
            c0 = int(round(xf[i] - x0))
            S = np.arange(c0 - 17, c0 + 14)
        else:
            S = np.arange(int(round(centre)) - half - 1, int(round(centre)) + half + 2)
        cand = [ee for ee in E_GRID if e_prev is None or abs(ee - e_prev) <= 2 * E_STEP + 1e-9]
        got = {}
        while True:
            for ee in cand:
                if ee not in got:
                    v = score(i, ee, S)
                    j = int(np.argmax(v))
                    sub_ = _vertex(v[j - 1], v[j], v[j + 1]) if 0 < j < len(S) - 1 and v[j - 1] > -2 and v[j + 1] > -2 else 0.0
                    got[ee] = (float(v[j]), float(S[j] + sub_))
            best = max(got, key=lambda ee: got[ee][0])
            lo_, hi_ = round(best - E_STEP, 4), round(best + E_STEP, 4)
            new = [ee for ee in (lo_, hi_) if ee in refs and ee not in got]
            if not new:
                break
            cand = new
        v1, d1 = got[best]
        lo_, hi_ = round(best - E_STEP, 4), round(best + E_STEP, 4)
        if lo_ in got and hi_ in got:
            f = _vertex(got[lo_][0], v1, got[hi_][0])
            nb = got[hi_] if f > 0 else got[lo_]
            return d1 + abs(f) * (nb[1] - d1), best + f * E_STEP, v1
        return d1, best, v1

    good = np.flatnonzero(np.isfinite(xf))
    for seq in (good[good >= i_ref], good[good < i_ref][::-1]):
        e_prev = 0.0
        for i in seq:
            d[i], e[i], cc[i] = one(i, e_prev)
            if cc[i] < 0.55:                                       # lost: look over every stretch
                d[i], e[i], cc[i] = one(i, None)
            if cc[i] >= 0.55:
                e_prev = float(E_GRID[np.argmin(np.abs(E_GRID - e[i]))])
    bad = ~(cc >= 0.5)
    d[bad], e[bad] = np.nan, np.nan
    # second pass: the cue moves smoothly, so every frame is held against a quadratic through its neighbours on the
    # same side of contact (the cue's speed steps at contact). A frame that is off, or was dropped, is searched again
    # within 3 px of that prediction and kept only if its marks line up there.
    side = k > sub
    for _ in range(2):
        for i in good:
            nb = np.array([j for j in range(i - 5, i + 6) if j != i and 0 <= j < N and np.isfinite(d[j]) and side[j] == side[i]])
            if len(nb) < 4:
                continue
            inside = nb.min() < i < nb.max()
            deg = 2 if (len(nb) >= 6 and inside) else 1
            pred = float(np.polyval(np.polyfit(k[nb] - k[i], d[nb], deg), 0.0))
            if np.isfinite(d[i]) and abs(d[i] - pred) <= (2.5 if inside else 4.0):
                continue
            en = float(np.median(e[nb]))
            d1, e1, c1 = one(i, float(E_GRID[np.argmin(np.abs(E_GRID - en))]), centre=pred, half=3)
            if c1 >= 0.35 and abs(d1 - pred) <= 3.0:
                d[i], e[i], cc[i] = d1, e1, c1
            else:
                d[i], e[i] = np.nan, np.nan
    # the finger band itself, against its own picture in the reference frame
    hx = np.arange(int(x0 - 112 * K), int(x0 + 14 * K))
    href = D[i_ref, hx]
    hden = float((href * href).sum())
    for i in good:
        c0 = int(round(xf[i] - x0))
        Sh = np.arange(c0 - 14, c0 + 15)
        XH = hx[None, :] + Sh[:, None]
        if XH.min() < 6 or XH.max() >= W - 6:
            continue
        curh = D[i][XH]
        num = np.einsum("slc,lc->s", curh, href)
        den = np.sqrt(np.einsum("slc,slc->s", curh, curh) * hden)
        v = np.where(den > 0, num / np.maximum(den, 1e-9), -2.0)
        j = int(np.argmax(v))
        if v[j] > 0.3 and 0 < j < len(Sh) - 1:
            d_hand[i] = Sh[j] + _vertex(v[j - 1], v[j], v[j + 1])
    return d, e, cc, d_hand, x0


# ---------------------------------------------------------------- the cue's position from its two tape bands

def _band_edges(b, s0, s1, both_sides):
    """Sub-pixel rear and front edge of a band that stands out in profile b between columns s0 and s1: where b crosses
    half-way between the band's own level (median of its middle half) and its surround's (the stretch of the same
    length just in front of it; both sides when both_sides). In linear light a smeared edge crosses half-way at the
    place the edge had in the middle of the exposure, so motion blur does not move these."""
    W = len(b)
    w = s1 - s0 + 1
    if w < 4:
        return None
    top = float(np.median(b[s0 + w // 4:s1 - w // 4 + 1]))
    sur = list(b[min(W, s1 + 3):min(W, s1 + 3 + w)])
    if both_sides:
        sur += list(b[max(0, s0 - 2 - w):max(0, s0 - 2)])
    if len(sur) < 3:
        return None
    base = float(np.median(sur))
    if top - base < 6:
        return None
    lvl = (top + base) / 2
    j = s0 + w // 4
    while j > 0 and b[j - 1] >= lvl:
        j -= 1
    if j == 0:
        return None
    if b[j] <= b[j - 1]:
        return None
    rear = j - 1 + (lvl - b[j - 1]) / (b[j] - b[j - 1])
    j = s1 - w // 4
    while j < W - 1 and b[j + 1] >= lvl:
        j += 1
    if j == W - 1:
        return None
    if b[j] <= b[j + 1]:
        return None
    front = j + (b[j] - lvl) / (b[j] - b[j + 1])
    if not (np.isfinite(rear) and np.isfinite(front) and front - rear >= 2):
        return None
    return float(rear), float(front)


def tape_bands(P, xf, K, i_ref):
    """The two blue tape bands on the cue, in every frame: the near one on the wrap 10 to 65 mm in front of the grip
    hand, the far one 464 mm (inside edge to inside edge) further up the cue. They are found in the axis profile as
    runs where blue exceeds red (linear light; skin, wood and the black wrap all have red >= blue), starting in the
    reference frame and followed outward frame by frame; each band's two edges are then placed to a fraction of a
    pixel (_band_edges).

    Returns dict(nr, nf, fr, ff): rear and front edge of the near and of the far band (px along the strip; NaN in a
    frame where the band is not found), or None when the reference frame shows no near band."""
    N, W, _ = P.shape
    B = P[:, :, 0] - P[:, :, 2]
    B = np.stack([np.convolve(B[i], np.ones(3) / 3, mode="same") for i in range(N)])
    T = {key: np.full(N, np.nan) for key in ("nr", "nf", "fr", "ff")}

    def find(i, lo, hi, w_lo, w_hi, x_pred, far):
        lo, hi = int(max(3, lo)), int(min(W - 4, hi))
        if hi - lo < 8:
            return None
        seg = B[i, lo:hi] if far else np.maximum(B[i, lo:hi], -5.0)     # near band: skin beside it must not set the level
        top, base = np.percentile(seg, 97), np.percentile(seg, 30)
        if top - base < 8:
            return None
        m = seg > (top + base) / 2
        dm = np.diff(np.r_[0, m.astype(int), 0])
        runs = [(lo + a_, lo + b_ - 1) for a_, b_ in zip(np.flatnonzero(dm == 1), np.flatnonzero(dm == -1)) if w_lo <= b_ - a_ <= w_hi]
        if not runs:
            return None
        s0, s1 = min(runs, key=lambda r: abs((r[0] + r[1]) / 2 - x_pred)) if x_pred is not None else (min(runs, key=lambda r: r[0]) if not far else max(runs, key=lambda r: r[1] - r[0]))
        return _band_edges(B[i], s0, s1, both_sides=far)

    near0 = find(i_ref, xf[i_ref] + 2, xf[i_ref] + 135 * K, 5 * K, 22 * K, None, False)
    if near0 is None:
        return None
    nc0 = (near0[0] + near0[1]) / 2
    far0 = find(i_ref, nc0 + 400 * K, nc0 + 580 * K, 14 * K, 42 * K, None, True)
    good = np.flatnonzero(np.isfinite(xf))
    for seq in (good[good >= i_ref], good[good < i_ref][::-1]):
        pn = nc0 - xf[i_ref]                              # near band's centre against the front finger edge
        wn = near0[1] - near0[0]
        L = wf = None
        if far0 is not None:
            L, wf = (far0[0] + far0[1]) / 2 - nc0, far0[1] - far0[0]
        for i in seq:
            xp = xf[i] + pn
            qn = find(i, xp - 24 * K, xp + 24 * K, 0.45 * wn, 1.9 * wn, xp, False)
            if qn is None:
                continue
            T["nr"][i], T["nf"][i] = qn
            c_ = (qn[0] + qn[1]) / 2
            pn = c_ - xf[i]
            if L is not None:
                qf = find(i, c_ + L - 26 * K, c_ + L + 26 * K, 0.5 * wf, 1.6 * wf, c_ + L, True)
                if qf is not None:
                    T["fr"][i], T["ff"][i] = qf
                    L = 0.8 * L + 0.2 * ((qf[0] + qf[1]) / 2 - c_)
    return T


def tape_position(T, k, sub, x0, i_ref, d_m, e_m):
    """The cue's position d and the stretch e of its picture from the tape bands, on the same footing as register():
    a point o px in front of x0 in the reference frame is at x0 + d + (1 + e) * o now.

    e = (distance between the two bands) / (that distance in the reference frame) - 1, a running median over 7 frames
    (the stretch changes smoothly); where the far band is missing it is filled in from the frames either side.
    d puts the near band's centre where it is seen. The near band is within 70 mm of the fingers, so an error of 1 %
    in the stretch moves d by at most 0.7 px.

    Two safeguards: a frame is dropped when its d is more than 10 px from the reading off the cue's other markings
    (d_m; the wrong blue blob was followed), or more than 2.5 px off a quadratic through its neighbours on the same
    side of contact. Returns d, e and the raw stretch per frame."""
    N = len(k)
    nc, fc = (T["nr"] + T["nf"]) / 2, (T["fr"] + T["ff"]) / 2
    ref = np.arange(max(0, i_ref - 6), min(N, i_ref + 7))
    if np.isfinite(nc[ref]).sum() < 3:
        return None
    on = float(np.nanmedian(nc[ref])) - x0
    L = fc - nc
    with np.errstate(all="ignore"):
        e_raw = L / np.nanmedian(L[ref]) - 1 if np.isfinite(L[ref]).sum() >= 3 else np.full(N, np.nan)
        e_s = np.array([np.nanmedian(e_raw[max(0, i - 3):i + 4]) if np.isfinite(e_raw[max(0, i - 3):i + 4]).sum() >= 3 else np.nan for i in range(N)])
    ok = np.isfinite(e_s)
    if ok.sum() >= 20:
        e = np.interp(np.arange(N), np.flatnonzero(ok), e_s[ok])
    else:                                                 # no far band in this clip: the stretch from the other markings
        okm = np.isfinite(e_m)
        e = np.interp(np.arange(N), np.flatnonzero(okm), e_m[okm]) if okm.sum() >= 20 else np.zeros(N)
    d = nc - x0 - (1 + e) * on
    d[np.isfinite(d) & np.isfinite(d_m) & (np.abs(d - d_m) > 10.0)] = np.nan
    side = k > sub
    for _ in range(2):
        f = np.isfinite(d)
        bad = []
        for i in np.flatnonzero(f):
            nb = np.array([j for j in range(i - 5, i + 6) if j != i and 0 <= j < N and f[j] and side[j] == side[i]])
            if len(nb) < 6 or not (nb.min() < i < nb.max()):
                continue
            if abs(d[i] - np.polyval(np.polyfit(k[nb] - k[i], d[nb], 2), 0.0)) > 2.5:
                bad.append(i)
        d[bad] = np.nan
    e_out = np.where(np.isfinite(d), e, np.nan)
    return d, e_out, e_raw


# ---------------------------------------------------------------- hand and forearm from the outline

def robust_line(x, y, min_n):
    """y = p0 * x + p1 by least squares with points further than 3 robust sd dropped (three rounds)."""
    keep = np.ones(len(x), bool)
    p = None
    for _ in range(3):
        if keep.sum() < min_n:
            return None
        p = np.polyfit(x[keep], y[keep], 1)
        r = y - np.polyval(p, x)
        s = max(1.4826 * float(np.median(np.abs(r[keep] - np.median(r[keep])))), 0.5)
        keep = np.abs(r) < 3 * s
    return p


def geometry(mid_c, L_c, hs, K, g_u, Rw):
    """One frame, cue-fixed coordinates. g_u = middle of the fingers on the cue's axis. Returns
    psi   direction of the hand: from the middle of the fingers on the cue to the middle of the wrist (the outline's
          middle at the fixed distance Rw from the fingers), against the cue's normal
    psiL  direction of the little-finger edge of the hand (a second opinion on psi)
    phi   direction of the forearm: line through the middle of its outline from 22 to 152 mm above the wrist
    and the wrist point and forearm line for drawing. Angles in degrees, + = upper end toward the butt."""
    out = dict(psi=np.nan, psiL=np.nan, phi=np.nan, wu=np.nan, wh=np.nan, f0=np.nan, f1=np.nan, l0=np.nan, l1=np.nan)
    ok = np.isfinite(mid_c)
    if ok.sum() < 40 * K:
        return out
    dist = np.hypot(mid_c - g_u, hs)
    m = ok & (np.abs(dist - Rw) <= 5 * K) & (hs > 0.5 * Rw)
    if m.sum() < 4:
        return out
    wu, wh = float(np.median(mid_c[m])), float(np.median(hs[m]))
    out.update(wu=wu, wh=wh, psi=float(-np.degrees(np.arctan2(wu - g_u, wh))))
    mf = ok & (hs >= wh + 22 * K) & (hs <= wh + 152 * K)
    if mf.sum() >= 60 * K:
        p = robust_line(hs[mf], mid_c[mf], 40 * K)
        if p is not None:
            out.update(phi=float(-np.degrees(np.arctan(p[0]))), f0=float(p[0]), f1=float(p[1]))
    ml = np.isfinite(L_c) & (hs >= 28 * K) & (hs <= wh - 10 * K)
    if ml.sum() >= 24 * K:
        p = robust_line(hs[ml], L_c[ml], 16 * K)
        if p is not None:
            out.update(psiL=float(-np.degrees(np.arctan(p[0]))), l0=float(p[0]), l1=float(p[1]))
    return out


def kinematics(k, d, sub, mm, half=4):
    """Speed (m/s) and acceleration (m/s2) of the cue along its axis: local cubic through +-half frames, never across
    contact, where the cue's speed steps."""
    N = len(k)
    v, a = np.full(N, np.nan), np.full(N, np.nan)
    side = k > sub
    for i in range(N):
        if not np.isfinite(d[i]):
            continue
        nb = np.array([j for j in range(i - half, i + half + 1) if 0 <= j < N and np.isfinite(d[j]) and side[j] == side[i]])
        if len(nb) < 6:
            continue
        x = (k[nb] - k[i]) / FPS
        p = np.polyfit(x, d[nb] * mm / 1000.0, 3 if len(nb) >= 8 else 2)
        v[i], a[i] = p[-2], 2 * p[-3]
    return v, a


def phases(k, x, sub, K):
    """The final stroke, from the cue's position along its axis x(k) (px, any origin; NaN allowed).
    Returns k_top (cue furthest back before contact), k_start (first frame of the final backswing) and a mask of the
    still frames before it (the set position), or None when the clip has no still frames before the stroke."""
    ok = np.isfinite(x)
    if ok.sum() < 60:
        return None
    xi = np.interp(k, k[ok], x[ok])
    xs = np.array([np.median(xi[max(0, i - 2):i + 3]) for i in range(len(xi))])
    win = np.flatnonzero((k >= sub - 170) & (k <= sub - 6))
    if len(win) < 20:
        return None
    i_top = int(win[np.argmin(xs[win])])
    i = i_top
    level = None
    while i - 9 >= 0:
        seg = xs[i - 9:i + 1]
        if np.ptp(seg) < 1.5 * K and np.median(seg) > xs[i_top] + 15 * K:
            level = float(np.median(seg))
            break
        i -= 1
    if level is None:
        return None
    j = i
    while j < i_top and xs[j] > level - 1.0 * K:
        j += 1
    setw = (k >= k[j] - 124) & (k <= k[j] - 4) & (np.abs(xs - level) < 2.5 * K) & ok
    return int(k[i_top]), int(k[j]), setw


def contact_speeds(k, d, sub, mm):
    """Cue speed along its axis just before and just after contact (m/s): slope at the contact instant of a quadratic
    through the six frames on each side. Also the mean speed over the first 13 ms after contact."""
    out = dict(v_pre=np.nan, v_post=np.nan, v_post13=np.nan)
    m0 = np.isfinite(d) & (k >= sub - 6) & (k <= sub)
    m1 = np.isfinite(d) & (k > sub) & (k <= sub + 6)
    if m0.sum() >= 5:
        p0 = np.polyfit(k[m0] - sub, d[m0], 2)
        out["v_pre"] = float(p0[1] * mm / 1000 * FPS)
        if m1.sum() >= 5:
            p1 = np.polyfit(k[m1] - sub, d[m1], 2)
            out["v_post"] = float(p1[1] * mm / 1000 * FPS)
            h = 0.013 * FPS
            out["v_post13"] = float((np.polyval(p1, h) - np.polyval(p1, 0.0)) / h * mm / 1000 * FPS)
    return out


# ---------------------------------------------------------------- one shot

def shot(block, n, want_series=True, want_geom=False):
    z = np.load(f"{DIR}/{block}_{n}.npz")
    r = RJ.get((block, n), {})
    K, c = float(z["K"]), int(z["c"])
    mm = META[(block, n)]["mm"]
    k = z["k"]
    hs = z["hs"].astype(np.float64)
    N = len(k)
    sub = (r.get("sub") or c) - c                      # contact, in frames from frame c
    t = (k - sub) / FPS * 1000.0                       # ms from contact
    P = linear(z["prof"])
    xf, xr = finger_edges(P, z["xf"].astype(np.float64), z["xr"].astype(np.float64))
    # the stroke's phases, first from the fingers' own position (they ride with the cue), then from the cue itself
    ph = phases(k, xf, sub, K)
    if ph is None:
        return None
    cand = np.flatnonzero(ph[2] & (np.isfinite(z["mid"]).sum(axis=1) > 200 * K))
    if len(cand) < 12:
        return None
    i_ref = int(cand[len(cand) // 2])
    d_m, e_m, cc, d_hand, x0 = register(P, xf, K, i_ref, k, sub)
    # the cue's position: from its tape bands where the near band is seen, else from its other markings
    T = tape_bands(P, xf, K, i_ref)
    tp = tape_position(T, k, sub, x0, i_ref, d_m, e_m) if T is not None else None
    win = (k >= ph[1] - 124) & (t <= 100)                  # the stretch of the clip the report reads
    if tp is not None and np.isfinite(tp[0][win]).mean() >= 0.6:
        src, (d, e, e_raw) = "tape", tp
    else:
        src, d, e, e_raw = "marks", d_m, e_m, np.full(N, np.nan)
    ph_f = ph
    near = (k >= ph_f[0] - 12) & (k <= ph_f[0] + 12)
    ph = phases(k, d, sub, K) if np.isfinite(d[near]).mean() >= 0.8 else None
    if ph is None or abs(ph[0] - ph_f[0]) > 12:
        ph = ph_f                                   # the cue's own track has gaps near the top: keep the fingers' phases
    kt, ks, setw = ph
    setw = setw & np.isfinite(d)
    if setw.sum() < 12:
        return None
    med = lambda v, m: float(np.nanmedian(v[m])) if np.isfinite(v[m]).any() else np.nan
    # outline in cue-fixed coordinates
    fix = lambda x: x0 + (x - x0 - d[:, None]) / (1 + e[:, None])
    mid_c = fix(z["mid"].astype(np.float64))
    L_c = fix(z["mid"].astype(np.float64) - z["wid"] / 2.0)
    wid = z["wid"].astype(np.float64)
    g_u = x0 + (xf - x0 - d) / (1 + e) - 48 * K          # middle of the fingers on the cue
    # the wrist: narrowest width of the median set outline; its distance from the fingers is then held fixed
    ms = np.flatnonzero(setw)
    fin = np.isfinite(mid_c[ms]).mean(axis=0) >= 0.5
    with np.errstate(all="ignore"):
        w_ref = np.where(fin, np.nanmedian(wid[ms], axis=0), np.nan)
        m_ref = np.where(fin, np.nanmedian(mid_c[ms], axis=0), np.nan)
    ws = np.array([np.nanmedian(w_ref[max(0, i - 4):i + 5]) if np.isfinite(w_ref[max(0, i - 4):i + 5]).any() else np.nan for i in range(len(w_ref))])
    a_, b_ = np.searchsorted(hs, 45 * K), np.searchsorted(hs, 140 * K)
    if not np.isfinite(ws[a_:b_]).any():
        return None
    iw = a_ + int(np.nanargmin(ws[a_:b_]))
    Rw_auto = float(np.hypot(m_ref[iw] - med(g_u, setw), hs[iw]))     # where the outline is narrowest (kept as a check)
    Rw = R_WRIST_MM / mm                                               # the same hand length on every shot
    G = [geometry(mid_c[i], L_c[i], hs, K, g_u[i], Rw) if np.isfinite(d[i]) else None for i in range(N)]
    get = lambda key: np.array([g[key] if g else np.nan for g in G])
    psi, psiL, phi = get("psi"), get("psiL"), get("phi")
    psi_set, psiL_set, phi_set = med(psi, setw), med(psiL, setw), med(phi, setw)
    theta, thetaL, dphi = psi - psi_set, psiL - psiL_set, phi - phi_set
    bend = dphi - theta                                  # change of the angle between forearm and hand
    s_f = (xf - x0 - d) / (1 + e) * mm
    s_r = (xr - x0 - d) / (1 + e) * mm
    s_h = (d_hand - d) / (1 + e) * mm
    s_f, s_r, s_h = s_f - med(s_f, setw), s_r - med(s_r, setw), s_h - med(s_h, setw)
    v, a = kinematics(k, d, sub, mm)
    F = M_CUE * a
    # cross-check: the same finger travel and push with the cue's position read off its other markings
    s_m = (xf - x0 - d_m) / (1 + np.where(np.isfinite(e_m), e_m, 0.0)) * mm
    s_m = s_m - med(s_m, setw & np.isfinite(d_m))
    a_m = kinematics(k, d_m, sub, mm)[1]
    # the gap the travel is read from: front finger edge to the rear edge of the near tape band, at set (mm)
    gap_set = med((T["nr"] - xf), setw) * mm if T is not None else np.nan

    def at(arr, kk, half=1):
        return med(arr, (k >= kk - half) & (k <= kk + half))

    def before(arr, kk, lo=6, deg=2):
        """Value at contact, extrapolated from the frames just before it."""
        m = np.isfinite(arr) & (k >= kk - lo) & (k <= kk)
        if m.sum() < 4:
            return np.nan
        return float(np.polyval(np.polyfit(k[m], arr[m], deg), kk))

    pre = (k >= sub - 6) & (k <= sub)
    post = (k > sub) & (k <= sub + 3)
    fwd = (k >= kt) & (k <= sub)
    back = (k >= ks) & (k <= kt)
    late = (t >= 60) & (t <= 100)

    def slope(xv, yv, m):
        m = m & np.isfinite(xv) & np.isfinite(yv)
        if m.sum() < 8 or np.ptp(xv[m]) < 4:
            return np.nan
        return float(np.polyfit(xv[m], yv[m], 1)[0])

    sd = lambda arr: float(np.nanstd(arr[setw])) if np.isfinite(arr[setw]).sum() > 5 else np.nan

    def rate(arr):
        """Slope over the last six frames before contact, per millisecond."""
        m = np.isfinite(arr) & (k >= sub - 6) & (k <= sub)
        return float(np.polyfit(t[m], arr[m], 1)[0]) if m.sum() >= 5 else np.nan

    rest = (t >= 250) & (t <= 345)                       # the cue has stopped and the hand is no longer pushing or braking
    with np.errstate(all="ignore"):                       # 3-frame running median: one wild frame must not set the peak
        a3 = np.array([np.nanmedian(a[max(0, i - 1):i + 2]) if np.isfinite(a[max(0, i - 1):i + 2]).any() else np.nan for i in range(N)])
    fwd_a = (k >= kt) & (k <= sub - 2)                   # the last frames before contact have too few neighbours for an acceleration
    fwd_cov = float(np.isfinite(a[fwd_a]).mean()) if fwd_a.any() else 0.0
    with np.errstate(all="ignore"):
        am3 = np.array([np.nanmedian(a_m[max(0, i - 1):i + 2]) if np.isfinite(a_m[max(0, i - 1):i + 2]).any() else np.nan for i in range(N)])
    fm_cov = float(np.isfinite(a_m[fwd_a]).mean()) if fwd_a.any() else 0.0
    both = win & np.isfinite(d) & np.isfinite(d_m)
    near_top = (k >= kt - 8) & (k <= kt + 8)
    # the backswing numbers count only when the cue was followed through the top of the backswing
    top_ok = np.isfinite(d[near_top]).mean() >= 0.8 and np.isfinite(theta[near_top]).sum() >= 5 and np.isfinite(dphi[near_top]).sum() >= 5
    out = dict(block=block, n=n, K=K, mm=mm, sub=float(sub), k_start=int(ks), k_top=int(kt), wrist_mm=Rw * mm, wrist_auto_mm=Rw_auto * mm,
               src=src, tape_near=float(np.isfinite(T["nr"][win]).mean()) if T is not None else 0.0, tape_far=float(np.isfinite(T["fr"][win]).mean()) if T is not None else 0.0,
               gap_set=gap_set, sm_top=at(s_m, kt, 2), sm_pre=med(s_m, pre), sm_post=med(s_m, post), sm_late=med(s_m, late),
               sm_rest=med(s_m, rest) if np.isfinite(s_m[rest]).sum() >= 8 else np.nan,
               Fm_max=float(M_CUE * np.nanmax(am3[fwd])) if fm_cov >= 0.85 and np.isfinite(am3[fwd]).any() else np.nan,
               dm_rms=float(np.sqrt(np.mean(((d - d_m)[both] - np.median((d - d_m)[both & setw] if (both & setw).any() else (d - d_m)[both])) ** 2)) * mm) if both.sum() >= 20 else np.nan,
               em_top=at(e_m, kt, 2) * 100, em_con=med(e_m, pre) * 100, em_late=med(e_m, late) * 100,
               rj_start=r.get("k_start"), rj_top=r.get("k_top"), rj_vc=r.get("v_c"), n_set=int(setw.sum()),
               frames=int(np.isfinite(d).sum()), frac_ok=float(np.isfinite(d[(k >= ks) & (t <= 60)]).mean()), cc_med=med(cc, np.isfinite(cc)),
               phi_set=phi_set, psi_set=psi_set, bend_set=phi_set - psi_set,
               dphi_top=at(dphi, kt, 2), dphi_con=before(dphi, sub), theta_top=at(theta, kt, 2), theta_con=before(theta, sub),
               thetaL_top=at(thetaL, kt, 2), thetaL_con=before(thetaL, sub), bend_top=at(bend, kt, 2), bend_con=before(bend, sub),
               share_back=slope(dphi, theta, back), share_fwd=slope(dphi, theta, fwd), shareL_back=slope(dphi, thetaL, back),
               sf_top=at(s_f, kt, 2), sh_top=at(s_h, kt, 2), sf_pre=med(s_f, pre), sh_pre=med(s_h, pre), sr_pre=med(s_r, pre),
               sf_post=med(s_f, post), sh_post=med(s_h, post), sf_late=med(s_f, late), sh_late=med(s_h, late),
               sf_sd_set=sd(s_f), sh_sd_set=sd(s_h), theta_sd_set=sd(theta), phi_sd_set=sd(phi),
               sf_rest=med(s_f, rest) if np.isfinite(s_f[rest]).sum() >= 8 else np.nan,
               theta_rate_pre=rate(theta), dphi_rate_pre=rate(dphi), bend_rate_pre=rate(bend),
               e_top=at(e, kt, 2) * 100, e_con=med(e, pre) * 100, e_late=med(e, late) * 100,
               **contact_speeds(k, d, sub, mm),
               a_max=float(np.nanmax(a3[fwd])) if fwd_cov >= 0.85 else np.nan,
               F_max=float(M_CUE * np.nanmax(a3[fwd])) if fwd_cov >= 0.85 else np.nan,
               fwd_cov=fwd_cov, top_ok=bool(top_ok),
               a_min_post=float(np.nanmin(a[(t > 8) & (t <= 100)])) if np.isfinite(a[(t > 8) & (t <= 100)]).any() else np.nan,
               back_mm=float(-np.nanmin(d[back | fwd]) * mm) if np.isfinite(d[back | fwd]).any() else np.nan)
    if want_series:
        f = lambda arr, nd=2: [None if not np.isfinite(x) else round(float(x), nd) for x in arr]
        out["series"] = dict(t=f(t, 1), d=f(d * mm), e=f(e * 100, 3), sf=f(s_f), sh=f(s_h), sr=f(s_r), theta=f(theta), thetaL=f(thetaL), dphi=f(dphi),
                             bend=f(bend), v=f(v, 3), a=f(a, 1), cc=f(cc, 3), sm=f(s_m), dm=f(d_m * mm), em=f(e_m * 100, 3))
    if want_geom:
        out["geom"] = dict(k=k, d=d, e=e, x0=x0, g_u=g_u, wu=get("wu"), wh=get("wh"), f0=get("f0"), f1=get("f1"), l0=get("l0"), l1=get("l1"), psi=psi, psiL=psiL, phi=phi, Rw=Rw, i_ref=i_ref,
                           a=z["a"], b=z["b"], xf=xf, xr=xr, psi_set=psi_set, phi_set=phi_set, sf=s_f, theta=theta, thetaL=thetaL, dphi=dphi, t=t, F=F, v=v,
                           setw=setw, k_start=ks, k_top=kt, sub=sub, mm=mm, K=K, hs=hs, src=src, tape=T, d_m=d_m, e_m=e_m, e_raw=e_raw, s_m=s_m)
    return out


KEYS = ("dphi_top", "dphi_con", "theta_top", "theta_con", "thetaL_top", "share_back", "share_fwd", "sf_top", "sm_top", "sf_pre", "sm_pre", "sf_late", "sm_late", "v_pre", "v_post",
        "F_max", "Fm_max", "frac_ok", "tape_near", "tape_far", "gap_set", "e_top", "e_late", "dm_rms")

def run_block(b):
    res = []
    for f in sorted(glob.glob(f"{DIR}/{b}_*.npz"), key=lambda p: int(os.path.basename(p).split("_")[1].split(".")[0])):
        n = int(os.path.basename(f).split("_")[1].split(".")[0])
        try:
            with np.errstate(all="ignore"):
                o = shot(b, n)
        except Exception as e:
            print(b, n, "failed", repr(e), flush=True)
            continue
        if o is None:
            print(b, n, "left out: no still set position found before the final stroke", flush=True)
            continue
        res.append(o)
        print(b, n, o["src"], {kk: round(o[kk], 1) for kk in KEYS if isinstance(o.get(kk), float)}, flush=True)
    return res


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        o = shot(sys.argv[2], int(sys.argv[3]))
        S = o.pop("series")
        print({kk: (round(v, 2) if isinstance(v, float) else v) for kk, v in o.items()})
        t = np.array(S["t"])
        for i in range(len(t)):
            if (t[i] > -1300 and int(round(t[i] / 4.1667)) % 12 == 0) or -62 < t[i] < 70:
                print(f"{t[i]:8.1f}  d {S['d'][i]}  e {S['e'][i]}  sf {S['sf'][i]}  sh {S['sh'][i]}  th {S['theta'][i]}  thL {S['thetaL'][i]}  dphi {S['dphi'][i]}  v {S['v'][i]}  a {S['a'][i]}  cc {S['cc'][i]}")
    else:
        from multiprocessing import Pool
        only = sys.argv[1:] or BLOCKS
        with Pool(min(6, len(only))) as pool:
            parts = pool.map(run_block, [b for b in BLOCKS if b in only])
        res = [o for part in parts for o in part]
        if not sys.argv[1:]:
            name = "out/grip.json"
        elif "GRIP_RW" in os.environ:          # a run with another hand length: out/grip_rw85.json, out/grip_rw115.json
            name = f"out/grip_rw{R_WRIST_MM:.0f}.json"
        else:
            name = f"out/grip_{'_'.join(only)}.json"
        json.dump(res, open(name, "w"))
        print(len(res), "shots written to", name)
