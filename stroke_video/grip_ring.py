"""Third-mark check of the stretch that grip_sum.py reads from the two tape bands.

The cue's picture changes size as the cue moves along a line that is not square to the camera. grip_sum.py reads that
change (the stretch e) from the distance between the two blue tape bands. If it is a true change of size, a third mark
between the bands must change its distance from the near band by the same percentage. The third mark used here is the
bright ring at the front end of the wrap, about 40 % of the way from the near band to the far band.

For every shot, at the two places where the stretch is largest (the top of the backswing, and 60 to 100 ms after
contact), this stores three readings of the stretch against the set position:
  tape    from the distance between the two tape bands (the one grip_sum.py uses)
  ring    from the distance between the near band and the ring (independent of the far band)
  marks   from lining up all the cue's markings with the hand masked out (grip_sum.register, the cross-check reading)

It also stores how far the finger travel would move if the stretch were taken from the ring, or from the markings,
instead of from the two bands. The travel is read against the near band, so a different stretch e' changes it by
(distance from the fingers to the near band) x (e' - e): the columns "travel if ring" and "travel if marks", in mm.
That is the size of the systematic error the stretch can put into the finger travel.

Writes out/grip_ring.json and prints the summary by camera position.

Usage: python grip_ring.py
"""
import glob
import json
import os
import warnings
from multiprocessing import Pool

import numpy as np

import grip_sum as G


def one(key):
    b, n = key
    with np.errstate(all="ignore"):
        o = G.shot(b, n, want_series=False, want_geom=True)
    if o is None or o["src"] != "tape":
        return None
    g = o["geom"]
    T = g["tape"]
    z = np.load(f"{G.DIR}/{b}_{n}.npz")
    P = G.linear(z["prof"])
    k, t, K, setw = g["k"], g["t"], g["K"], g["setw"]
    N = len(k)
    nc, fc = (T["nr"] + T["nf"]) / 2, (T["fr"] + T["ff"]) / 2
    Y = P.mean(axis=2)
    Y = np.stack([np.convolve(Y[i], np.ones(3) / 3, mode="same") for i in range(N)])
    i0 = g["i_ref"]
    if not (np.isfinite(nc[i0]) and np.isfinite(fc[i0])):
        return None
    a_, b_ = int(nc[i0] + 40 * K), int(fc[i0] - 40 * K)
    j0 = a_ + int(np.argmax(np.diff(Y[i0, a_:b_])))            # strongest dark-to-bright edge between the bands
    rho0 = (j0 - nc[i0]) / (fc[i0] - nc[i0])
    ring = np.full(N, np.nan)
    for i in range(N):
        if np.isfinite(nc[i]) and np.isfinite(fc[i]):
            ring[i] = G._half_cross(Y[i], int(round(nc[i] + rho0 * (fc[i] - nc[i]))), True, span=int(9 * K))
    med = lambda v, m: float(np.nanmedian(v[m])) if np.isfinite(v[m]).any() else np.nan
    dn, L = ring - nc, fc - nc
    e_ring, e_tape, e_marks = dn / med(dn, setw) - 1, L / med(L, setw) - 1, g["e_m"]
    kt, sub = g["k_top"], g["sub"]
    top, pre, late = (k >= kt - 2) & (k <= kt + 2), (k >= sub - 6) & (k <= sub), (t >= 60) & (t <= 100)
    lever = (nc - g["xf"]) * g["mm"]                          # fingers to the middle of the near band, mm
    when = lambda m: dict(tape=med(e_tape, m) * 100, ring=med(e_ring, m) * 100, marks=med(e_marks, m) * 100,
                          sf_if_ring=med(lever * (e_ring - e_tape), m), sf_if_marks=med(lever * (e_marks - e_tape), m))
    return dict(block=b, n=n, ring_frac=float(rho0), ring_mm=med(dn, setw) * g["mm"], lever_mm=med(lever, setw),
                found=float(np.isfinite(ring[(k >= g["k_start"] - 124) & (t <= 100)]).mean()), top=when(top), pre=when(pre), late=when(late))


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    keys = []
    for b in G.BLOCKS:
        for f in sorted(glob.glob(f"{G.DIR}/{b}_*.npz"), key=lambda p: int(os.path.basename(p).split("_")[1].split(".")[0])):
            keys.append((b, int(os.path.basename(f).split("_")[1].split(".")[0])))
    with Pool(6) as pool:
        R = [r for r in pool.map(one, keys, chunksize=2) if r is not None]
    q = lambda v: dict(n=int(np.isfinite(v).sum()), med=float(np.nanmedian(v)), q1=float(np.nanpercentile(v, 25)), q3=float(np.nanpercentile(v, 75)))
    out = dict(shots=R, by={})
    for name, bl in (("long", G.BLOCKS[:3]), ("side", G.BLOCKS[3:]), ("all", G.BLOCKS)):
        S = [r for r in R if r["block"] in bl]
        row = dict(n=len(S))
        for when in ("top", "pre", "late"):
            tape, ring, marks, s_ring, s_marks = (np.array([r[when][key] for r in S], float) for key in ("tape", "ring", "marks", "sf_if_ring", "sf_if_marks"))
            ok = np.isfinite(tape) & np.isfinite(ring) & np.isfinite(marks)
            hi = lambda v: float(np.nanmax(np.abs(v))) if np.isfinite(v).any() else np.nan
            row[when] = dict(tape=q(tape), ring=q(ring), marks=q(marks), ring_minus_tape=q(ring - tape), ring_minus_marks=q(ring - marks),
                             abs_tape=float(np.nanmedian(np.abs(ring - tape))), abs_marks=float(np.nanmedian(np.abs(ring - marks))),
                             r_tape=float(np.corrcoef(ring[ok], tape[ok])[0, 1]), r_marks=float(np.corrcoef(ring[ok], marks[ok])[0, 1]),
                             closer_to_tape=int((np.abs(ring - tape) < np.abs(ring - marks))[ok].sum()), n=int(ok.sum()),
                             sf_if_ring=q(s_ring) | dict(max_abs=hi(s_ring)), sf_if_marks=q(s_marks) | dict(max_abs=hi(s_marks)))
            w = row[when]
            print(f"{name:5s} {when:5s} n {w['n']:2d}: stretch % tape {w['tape']['med']:+.2f}  ring {w['ring']['med']:+.2f}  marks {w['marks']['med']:+.2f} | ring minus tape {w['ring_minus_tape']['med']:+.2f} "
                  f"[{w['ring_minus_tape']['q1']:+.2f}, {w['ring_minus_tape']['q3']:+.2f}], ring minus marks {w['ring_minus_marks']['med']:+.2f} [{w['ring_minus_marks']['q1']:+.2f}, {w['ring_minus_marks']['q3']:+.2f}] | "
                  f"ring nearer the tape reading in {w['closer_to_tape']} of {w['n']} | travel if ring {w['sf_if_ring']['med']:+.2f} [{w['sf_if_ring']['q1']:+.2f}, {w['sf_if_ring']['q3']:+.2f}] max {w['sf_if_ring']['max_abs']:.2f} mm, "
                  f"if marks {w['sf_if_marks']['med']:+.2f} [{w['sf_if_marks']['q1']:+.2f}, {w['sf_if_marks']['q3']:+.2f}] max {w['sf_if_marks']['max_abs']:.2f} mm")
        out["by"][name] = row
    out["ring_mm"], out["lever_mm"], out["found_lo"] = q(np.array([r["ring_mm"] for r in R])), q(np.array([r["lever_mm"] for r in R])), float(np.min([r["found"] for r in R]))
    print("ring found in", round(out["found_lo"], 2), "to 1.00 of frames;", len(R), "shots; ring", round(out["ring_mm"]["med"]), "mm in front of the near band; fingers to the middle of the near band",
          round(out["lever_mm"]["med"], 1), "mm")
    json.dump(out, open("out/grip_ring.json", "w"))
