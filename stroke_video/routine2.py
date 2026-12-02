"""Whole-clip cue timeline for every side-view clip (replaces routine.py).

One clean source per clip (rear tape band, else tip x), never a merge across the stroke. Events: arrival over the ball,
warm-up strokes, set pause, final backswing, forward stroke, speed and acceleration at contact, follow-through, freeze.
Reads the tracks written by track.py. Writes out/routine.json and diagnostic sheets in out/diag/.
"""
from __future__ import annotations

import json

import numpy as np
from scipy.signal import find_peaks, savgol_filter

import paths
from analyze import contact_frame

FPS = 240.0
BLOCKS = ("stop", "adraw", "afollow", "dstop", "dfollow", "ddraw")


def meta() -> dict:
    S = json.load(open(paths.REPORT + "data.json"))["shots"]
    M = {}
    for s in S:
        M[("stop", s["n"])] = dict(c=s["c"], mm=s["mm"], ball=s["ball"], call=s["call"], hit=s["hit"], v=s.get("v"))
    for b in BLOCKS[1:]:
        for r in json.load(open(f"out/{b}.json")):
            M[(b, r["n"])] = dict(c=r["c"], mm=r["mm"], ball=r["ball"], call=r["call"], hit=r["hit"], v=r.get("v"))
    return M


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def despike(x: np.ndarray, tol: float = 6.0, half: int = 8, lo: int = 0, hi: int | None = None) -> np.ndarray:
    """NaN any sample further than tol px from a quadratic fitted to its neighbours (two passes). Keeps fast, smooth motion."""
    y = x.copy()
    n = len(x)
    hi = n if hi is None else min(n, hi)
    y[:lo] = np.nan
    y[hi:] = np.nan
    for _ in range(2):
        f = np.isfinite(y)
        bad = []
        for i in np.flatnonzero(f):
            a, e = max(0, i - half), min(n, i + half + 1)
            j = np.arange(a, e)
            j = j[f[a:e] & (j != i)]
            if len(j) < 3:
                if len(j) < 2 or np.min(np.abs(j - i)) > 4:
                    bad.append(i)
                continue
            deg = 2 if len(j) >= 6 and j.min() < i < j.max() else 1
            p = np.polyfit(j - i, y[j], deg)
            if abs(y[i] - p[-1]) > tol * (1.0 if deg == 2 else 1.8):
                bad.append(i)
        if not bad:
            break
        y[bad] = np.nan
    return y


def sources(d, c: int, bx: float, r: float):
    line, band = d["line"], d["band"]
    n = len(line)
    k = np.arange(n)
    lo, hi = max(0, c - 4200), min(n, c + 900)
    tip = line[:, 2].astype(float).copy()
    slope = line[:, 0].astype(float)
    a0 = np.nanmedian(slope[max(0, c - 240) : c - 12])
    ok = np.isfinite(tip) & (slope > a0 - 0.03) & (slope < a0 + 0.07) & (tip < bx - r + 6) & (tip > bx - r - 520) & (k < c)
    tip[~ok] = np.nan
    tip = despike(tip, lo=lo, hi=c)
    bnd = despike(band[:, 0].astype(float).copy(), lo=lo, hi=hi)
    return tip, bnd, a0


def merge(pri: np.ndarray, sec: np.ndarray, c: int) -> np.ndarray:
    """Primary track with its gaps filled from the secondary, offset so the join is continuous on both sides."""
    out = pri.copy()
    both = np.isfinite(pri) & np.isfinite(sec)
    ib = np.flatnonzero(both)
    if len(ib) < 20:
        return out
    off = (pri - sec)[ib]
    need = np.flatnonzero(~np.isfinite(pri) & np.isfinite(sec) & (np.arange(len(pri)) < c))
    if len(need) == 0:
        return out
    j = np.searchsorted(ib, need)
    left = np.clip(j - 1, 0, len(ib) - 1)
    right = np.clip(j, 0, len(ib) - 1)
    dl, dr = need - ib[left], ib[right] - need
    w = np.where((dl + dr) > 0, dr / np.maximum(dl + dr, 1), 0.5)
    w = np.where(j == 0, 0.0, np.where(j >= len(ib), 1.0, w))
    near = np.minimum(np.abs(dl), np.abs(dr)) <= 90
    k_off = w * off[left] + (1 - w) * off[right]
    out[need[near]] = sec[need[near]] + k_off[near]
    return out


def coverage(x: np.ndarray, c: int, w: int = 720) -> float:
    seg = x[max(0, c - w) : c - 1]
    return float(np.isfinite(seg).mean()) if len(seg) else 0.0


def sg(y: np.ndarray, win: int, order: int, deriv: int = 0) -> np.ndarray:
    out = np.full(len(y), np.nan)
    for a, e in runs(np.isfinite(y)):
        if e - a > win + 2:
            out[a:e] = savgol_filter(y[a:e], win, order, deriv=deriv, delta=1 / FPS)
    return out


def analyse(key, M, want_diag: bool = False) -> dict:
    b, n = key
    m = M[key]
    c = int(m["c"])
    mm = float(m["mm"])
    bx, by, r = m["ball"]
    d = np.load(f"out/stop-{n}.npz" if b == "stop" else f"out/{b}/{n}.npz")
    N = len(d["line"])
    tip, bnd, a0 = sources(d, c, bx, r)
    cov_t, cov_b = coverage(tip, c), coverage(bnd, c)
    # sub-frame contact time from the ball's leading edge
    sub = float(c)
    try:
        c2, s2, _ = contact_frame(d["lead"], FPS)
        if abs(c2 - c) <= 1 and abs(s2 - c) < 1.5:
            sub = float(s2)
    except Exception:
        pass
    win = slice(max(0, c - 720), c - 1)
    src = "band" if cov_b >= 0.7 else "tip"
    if max(cov_t, cov_b) < 0.5:
        return dict(block=b, n=n, err=f"cue track too sparse (band {cov_b:.2f}, tip {cov_t:.2f})")
    pri, sec = (bnd, tip) if src == "band" else (tip, bnd)
    raw = merge(pri, sec, c)
    filled = float((np.isfinite(raw[win]) & ~np.isfinite(pri[win])).mean())
    idx = np.arange(N)
    pre = raw.copy()
    pre[c:] = np.nan  # the frame of first ball motion and later are handled separately
    fin = np.isfinite(pre)
    s = np.full(N, np.nan)
    s[: c] = np.interp(idx[:c], idx[fin], pre[fin])
    for a, e in runs(~fin[:c]):
        parked = a > 0 and e < c and abs(pre[a - 1] - pre[e]) < 8
        if a == 0 or (e - a > 36 and not (parked and e - a <= 150)):
            s[a:e] = np.nan
    pos = sg(s, 9, 2) * mm
    vel = sg(s, 9, 2, 1) * mm
    acc = sg(s, 21, 3, 2) * mm
    # continuous tracked run that ends at contact (gaps over 0.15 s already removed)
    k_arr = c - 1
    while k_arr > 0 and np.isfinite(pos[k_arr - 1]):
        k_arr -= 1
    if c - k_arr < 200:
        return dict(block=b, n=n, err="tracked run before contact shorter than 0.8 s")
    seg = pos[k_arr:c]
    # backswing tops = local minima with at least 10 mm prominence
    pk, prop = find_peaks(-seg, prominence=10, distance=30)
    lastwin = pk[pk > len(seg) - 360] if len(pk) else pk
    if len(lastwin) == 0:
        k_top = k_arr + int(np.nanargmin(seg[-288:])) + len(seg) - 288
        prom_final = np.nan
    else:
        k_top = k_arr + int(lastwin[-1])
        prom_final = float(prop["prominences"][list(pk).index(lastwin[-1])])
    prev = [k_arr + int(p) for p in pk if k_arr + int(p) < k_top - 20]
    lo = prev[-1] if prev else k_arr
    # start of the final backswing: walk back from the top while the cue is moving back (allow 6 slow frames)
    k_start = k_top
    slow = 0
    while k_start > lo + 1:
        if vel[k_start - 1] < -15:
            slow = 0
        else:
            slow += 1
            if slow > 6:
                break
        k_start -= 1
    k_start += slow
    p_set = float(np.nanmedian(pos[max(lo, k_start - 12) : k_start + 1]))
    k = k_start
    while k > k_arr and abs(pos[k - 1] - p_set) < 2.0:
        k -= 1
    set_pause = (k_start - k) / FPS
    k_set0 = k
    rel = pos - p_set
    near = np.flatnonzero(rel[k_arr:c] > -30)
    k_down = k_arr + int(near[0]) if len(near) else k_arr
    # warm-up strokes: every backward excursion of 40 mm or more since the cue was first tracked (gaps bridged for the search only)
    k_first = int(np.flatnonzero(np.isfinite(pos[max(0, c - 3400) : c]))[0]) + max(0, c - 3400)
    seg2 = pos[k_first:c].copy()
    gapmask = ~np.isfinite(seg2)
    ii = np.arange(len(seg2))
    seg2[gapmask] = np.interp(ii[gapmask], ii[~gapmask], seg2[~gapmask])
    pk2, prop2 = find_peaks(-seg2, prominence=10, distance=30, width=1)
    warm = []
    for p, pr, wd in zip(pk2, prop2["prominences"], prop2["widths"]):
        kk = k_first + int(p)
        if kk >= k_top - 20 or gapmask[max(0, p - 6) : p + 7].any() or wd < 0.10 * FPS or pr > 260:
            continue
        warm.append(dict(t=round((kk - sub) / FPS, 3), depth=round(float(pr), 1), below_set=round(float(-rel[kk]), 1), big=bool(pr >= 40)))
    n_big = sum(w["big"] for w in warm)
    big_t = [w["t"] for w in warm if w["big"]]
    k_top_t = (k_top - sub) / FPS
    period = float(np.median(np.diff(big_t + [k_top_t]))) if n_big >= 1 else np.nan
    back_len = float(p_set - pos[k_top])
    t_back = (k_top - k_start) / FPS
    t_fwd = (sub - k_top) / FPS
    i0 = k_top
    while i0 > k_start and pos[i0 - 1] - pos[k_top] < 2.0:
        i0 -= 1
    i1 = k_top
    while i1 < c - 2 and pos[i1 + 1] - pos[k_top] < 2.0:
        i1 += 1
    dwell_top = (i1 - i0) / FPS
    # speed and acceleration at contact from raw samples only (no smoothing across the impact)
    # Speed at contact from raw samples only (no smoothing across the impact). The cue is still accelerating, so a straight
    # line over the last frames gives the mean speed a few ms before contact (biased low). v_c is the end-point slope of a
    # quadratic through the last 8 frames (33 ms); v_lin is the straight-line value over the last 6, kept for comparison.
    v_c = a_c = p_c = v_lin = np.nan
    k1 = np.arange(c - 6, c)
    g1 = np.isfinite(pre[k1])
    if g1.sum() >= 3 and (k1[g1].max() - k1[g1].min()) >= 3:
        p1 = np.polyfit((k1[g1] - sub) / FPS, pre[k1][g1] * mm, 1)
        v_lin, p_c = float(p1[0]) / 1000, float(p1[1])
    kk = np.arange(c - 8, c)
    g = np.isfinite(pre[kk])
    if g.sum() >= 6 and g[-3:].sum() >= 2:
        p2 = np.polyfit((kk[g] - sub) / FPS, pre[kk][g] * mm, 2)
        v_c, a_c, p_c = float(p2[1]) / 1000, float(2 * p2[0]) / 1000, float(p2[2])
    elif np.isfinite(v_lin):
        v_c = v_lin
    vseg = vel[k_top:c]
    k_peak = k_top + int(np.nanargmax(vseg)) if np.isfinite(vseg).any() else c
    v_back_peak = float(-np.nanmin(vel[k_start : k_top + 1])) / 1000 if k_top > k_start + 3 else np.nan
    # tip travel from the set position to the ball = gap between tip and ball at address (dynamic estimate)
    gap_travel = float(p_c - p_set) if np.isfinite(p_c) else np.nan
    # static estimate from the tip track in the set pause (only where the tip itself is visible)
    tp = tip[max(k_arr, k_start - 36) : k_start + 1]
    gap_tip = float(np.nanmedian((bx - r) - tp) * mm) if np.isfinite(tp).sum() > 10 else np.nan
    # after contact: band only
    K = np.nan
    post = np.full(N, np.nan)
    both = np.isfinite(bnd) & np.isfinite(raw)
    both[: c - 90] = False
    both[c:] = False
    if src == "band":
        K = 0.0
    elif both.sum() >= 10:
        K = float(np.nanmedian((raw - bnd)[both]))
    follow = t_follow = freeze = v_post = np.nan
    freeze_cens = None
    if np.isfinite(K) and np.isfinite(p_c):
        post[c:] = (bnd[c:] + K) * mm
        w = post[c : min(N, c + 120)]
        if np.isfinite(w[:48]).sum() > 24:
            kmax = int(np.nanargmax(w))
            follow = float(w[kmax] - p_c)
            t_follow = kmax / FPS
            fin_pos = np.nanmedian(post[c + kmax + 12 : c + kmax + 48])
            k = c + kmax + 12
            miss = 0
            out_n = 0
            cens = True
            while k < N - 1 and miss < 36:
                if np.isfinite(post[k + 1]):
                    miss = 0
                    out_n = out_n + 1 if abs(post[k + 1] - fin_pos) > 30 else 0
                    if out_n >= 3:
                        cens = False
                        break
                else:
                    miss += 1
                k += 1
            freeze = (k - miss - c) / FPS if np.isfinite(fin_pos) else np.nan
            freeze_cens = bool(cens)
            g = np.isfinite(post[c + 1 : c + 4])
            if g.all():
                v_post = float(np.polyfit(np.arange(3) / FPS, post[c + 1 : c + 4], 1)[0]) / 1000
    tw = np.arange(c - 384, min(N, c + 120), 2)
    full = pos.copy()
    full[c:] = post[c:]
    rout = np.arange(k_arr, min(N, c + 480), 12)
    f = lambda v, nd=1: None if not np.isfinite(v) else round(float(v), nd)
    out = dict(
        block=b, n=n, call=m["call"], hit=m["hit"], c=c, sub=round(sub, 3), mm=mm, src=src, filled=round(filled, 2), cov_band=round(cov_b, 2), cov_tip=round(cov_t, 2),
        t_tracked=round((c - k_arr) / FPS, 2), t_over_ball=round((sub - k_down) / FPS, 2), n_warm=n_big, n_adjust=len(warm) - n_big, warm=warm, period=f(period, 2), t_first=round((k_first - sub) / FPS, 2),
        set_pause=round(set_pause, 3), back_len=f(back_len), t_back=round(t_back, 3), t_fwd=round(t_fwd, 4), dwell_top=round(dwell_top, 3),
        v_c=f(v_c, 3), v_lin=f(v_lin, 3), a_c=f(a_c, 1), v_peak=f(np.nanmax(vseg) / 1000 if np.isfinite(vseg).any() else np.nan, 3), peak_ms=round((sub - k_peak) / FPS * 1000, 1),
        v_back_peak=f(v_back_peak, 3), follow=f(follow), t_follow=f(t_follow, 3), freeze_cue=f(freeze, 2), freeze_cens=freeze_cens, v_post=f(v_post, 3),
        gap_travel=f(gap_travel), gap_tip=f(gap_tip), k_start=int(k_start - c), k_top=int(k_top - c), k_set0=int(k_set0 - c), k_down=int(k_down - c),
        tr_t=[round((k - sub) / FPS * 1000, 1) for k in tw], tr_s=[f(full[k] - p_set) for k in tw],
        tr_v=[f(vel[k] / 1000, 3) if k < c else None for k in tw], tr_a=[f(acc[k] / 1000, 1) if k < c else None for k in tw],
        ro_t=[round((k - sub) / FPS, 2) for k in rout], ro_s=[f(full[k] - p_set, 0) for k in rout],
    )
    ok = (out["v_c"] is not None and out["v_c"] > 0.5 and 30 <= back_len <= 240 and 0.12 <= t_back <= 1.5 and 0.04 <= t_fwd <= 0.3
          and (m.get("v") is None or not np.isfinite(m["v"]) or 0.8 < m["v"] / out["v_c"] < 1.75))
    out["ok"] = bool(ok)
    if want_diag:
        out["_diag"] = dict(t=(idx - sub) / FPS, rel=full - p_set, k_arr=k_arr, k_down=k_down, k_start=k_start, k_top=k_top, k_set0=k_set0, c=c,
                            warm=[w["t"] for w in warm if w["big"]])
    return out


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    M = meta()
    out = []
    diag = {}
    for key in M:
        try:
            r = analyse(key, M, want_diag=True)
        except Exception as e:  # keep going, report at the end
            r = dict(block=key[0], n=key[1], err=repr(e)[:120])
        if "_diag" in r:
            diag[key] = r.pop("_diag")
        out.append(r)
        if "err" in r:
            print(key, "ERR", r["err"])
            continue
        print(f"{r['block']:8s}{r['n']:3d} {r['src']:4s} b{r['cov_band']:.2f} t{r['cov_tip']:.2f} over {r['t_over_ball']:5.1f}s warm {r['n_warm']} "
              f"{[w['depth'] for w in r['warm'] if w['big']]} ok {int(r['ok'])} per {r['period']} set {r['set_pause']:.2f}s back {r['back_len']:5.0f}mm {r['t_back']:.2f}s dwell {r['dwell_top']:.3f} "
              f"fwd {r['t_fwd']:.3f}s vc {r['v_c']} ac {r['a_c']} peak {r['peak_ms']:4.0f}ms follow {r['follow']} tf {r['t_follow']} freeze {r['freeze_cue']} "
              f"gapT {r['gap_travel']} gapS {r['gap_tip']} vpost {r['v_post']}")
    json.dump(out, open("out/routine.json", "w"))
    for b in BLOCKS:
        ks = [k for k in diag if k[0] == b]
        if not ks:
            continue
        fig, ax = plt.subplots(len(ks), 1, figsize=(15, 1.9 * len(ks)), squeeze=False)
        for a, k in zip(ax[:, 0], ks):
            g = diag[k]
            a.plot(g["t"], g["rel"], lw=0.8, color="k")
            c = g["c"]
            for nm, col in (("k_down", "tab:blue"), ("k_set0", "tab:green"), ("k_start", "tab:orange"), ("k_top", "tab:red")):
                a.axvline(g["t"][g[nm]], color=col, lw=0.8)
            for w in g["warm"]:
                a.axvline(w, color="tab:purple", lw=0.6, ls=":")
            a.axvline(0, color="r", lw=0.4)
            a.set_xlim(-14, 3)
            a.set_ylim(-260, 220)
            a.text(0.005, 0.8, f"{k[0]} {k[1]}", transform=a.transAxes, fontsize=8)
        plt.tight_layout()
        plt.savefig(f"out/diag/routine_{b}.png", dpi=55)
        plt.close()


if __name__ == "__main__":
    main()
