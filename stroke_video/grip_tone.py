"""How far the grip numbers move with the tone curve that is assumed for the video.

grip_sum.py turns the video's pixel values back into light with a power law (GRIP_GAMMA, 2.2 by default) before it
places any edge at its half level, because motion blur is an average of light, not of pixel values. The phone's true
curve is not known. This runs every shot twice, with the exponent at 1.8 and at 2.6, and stores the difference
(2.6 minus 1.8) of the finger travel at each moment, the hardest push and the angles at the top of the backswing.

Writes out/grip_tone.json and prints the summary by camera position.

Usage: python grip_tone.py
"""
import glob
import json
import os
import warnings
from multiprocessing import Pool

import numpy as np

import grip_sum as G

KEYS = ("sf_top", "sf_pre", "sf_post", "sf_late", "sf_rest", "F_max", "theta_top", "dphi_top", "theta_con", "dphi_con")
LO, HI = 1.8, 2.6


def one(key):
    b, n = key
    row = dict(block=b, n=n)
    for gam in (LO, HI):
        G.GAMMA = gam
        try:
            with np.errstate(all="ignore"):
                o = G.shot(b, n, want_series=False)
        except Exception as e:                                   # a shot that cannot be read with this curve is reported, not hidden
            return dict(block=b, n=n, failed=repr(e))
        if o is None:
            return dict(block=b, n=n, failed="no set position")
        row[str(gam)] = dict(src=o["src"], **{k: (float(o[k]) if np.isfinite(o[k]) else None) for k in KEYS})
    return row


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    keys = []
    for b in G.BLOCKS:
        for f in sorted(glob.glob(f"{G.DIR}/{b}_*.npz"), key=lambda p: int(os.path.basename(p).split("_")[1].split(".")[0])):
            keys.append((b, int(os.path.basename(f).split("_")[1].split(".")[0])))
    with Pool(6) as pool:
        R = pool.map(one, keys, chunksize=2)
    bad = [r for r in R if "failed" in r]
    R = [r for r in R if "failed" not in r and r[str(LO)]["src"] == "tape" and r[str(HI)]["src"] == "tape"]
    out = dict(lo=LO, hi=HI, shots=R, failed=bad, by={})
    num = lambda v: np.nan if v is None else v
    for name, bl in (("long", G.BLOCKS[:3]), ("side", G.BLOCKS[3:]), ("all", G.BLOCKS)):
        S = [r for r in R if r["block"] in bl]
        row = dict(n=len(S))
        for k in KEYS:
            d = np.array([num(r[str(HI)][k]) - num(r[str(LO)][k]) for r in S], float)
            m = np.isfinite(d)
            i = int(np.nanargmax(np.abs(d))) if m.any() else None
            row[k] = dict(n=int(m.sum()), med=float(np.nanmedian(d)), q1=float(np.nanpercentile(d, 25)), q3=float(np.nanpercentile(d, 75)), max_abs=float(np.nanmax(np.abs(d))),
                          worst=[S[i]["block"], S[i]["n"]] if i is not None else None)
        out["by"][name] = row
        print(f"{name:5s} n {row['n']:2d}  exponent {HI} minus {LO}: " + "  ".join(f"{k} {row[k]['med']:+.2f} (max {row[k]['max_abs']:.2f}, {row[k]['worst'][0]} {row[k]['worst'][1]})" for k in KEYS))
    print("shots compared", len(R), "; not compared", [(r["block"], r["n"], r["failed"]) for r in bad])
    json.dump(out, open("out/grip_tone.json", "w"))
