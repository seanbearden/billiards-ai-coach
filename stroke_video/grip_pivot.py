"""Where on the cue the hand turns. Checklist item: "Cue pivots on the index or middle finger".

In the cue's own frame the hand rotates as the forearm swings. The little-finger edge of the hand (from just above the
cue to just below the wrist) is close to a straight, rigid line. A rigid line turning about a fixed point P keeps the
same perpendicular distance rho from P, so for every frame i with line u = l0_i * h + l1_i

        (U - l0_i * H - l1_i) / sqrt(1 + l0_i^2) = rho

which is linear in (U, H, rho). H (height of the pivot against the cue's axis) is weakly determined because the edge
is close to square to the cue, so the fit is done twice: H free, and H fixed at the cue's axis. Only the backswing is
used (the force along the cue is under 3 N there, so the cue is not being pushed through the fingers), and only the
long-shot camera position, where the hand is seen square on.

Output: out/grip_pivot.json, the pivot's place along the cue measured back from the front edge of the fingers (mm).

Usage: python grip_pivot.py
"""
import json
from multiprocessing import Pool

import numpy as np

import grip_sum as GS

BLOCKS = ["stop", "adraw", "afollow"]


def one(job):
    block, n = job
    try:
        o = GS.shot(block, n, want_series=False, want_geom=True)
    except Exception as ex:                                           # a clip that cannot be summarised is reported, not hidden
        return dict(block=block, n=n, err=str(ex))
    if o is None:
        return dict(block=block, n=n, err="no still set position")
    g = o["geom"]
    k, l0, l1, th = g["k"], g["l0"], g["l1"], g["thetaL"]
    m = (k >= g["k_start"]) & (k <= g["k_top"]) & np.isfinite(l0) & np.isfinite(l1)
    if m.sum() < 25 or np.ptp(np.degrees(np.arctan(l0[m]))) < 8:
        return dict(block=block, n=n, err="too little turn in the backswing")
    w = 1.0 / np.sqrt(1 + l0[m] ** 2)
    # front edge of the fingers at set, cue-fixed px
    xf_c = g["x0"] + (g["xf"] - g["x0"] - g["d"]) / (1 + g["e"])
    front = float(np.nanmedian(xf_c[g["setw"]]))
    A3 = np.c_[w, -l0[m] * w, -np.ones(m.sum())]
    sol3, *_ = np.linalg.lstsq(A3, l1[m] * w, rcond=None)
    res3 = A3 @ sol3 - l1[m] * w
    A2 = np.c_[w, -np.ones(m.sum())]
    sol2, *_ = np.linalg.lstsq(A2, l1[m] * w, rcond=None)
    res2 = A2 @ sol2 - l1[m] * w
    mm = g["mm"]
    return dict(block=block, n=n, frames=int(m.sum()), turn=float(np.ptp(np.degrees(np.arctan(l0[m])))),
                behind_free=float((front - sol3[0]) * mm), height_free=float(sol3[1] * mm), rms_free=float(np.sqrt(np.mean(res3 ** 2)) * mm),
                behind_axis=float((front - sol2[0]) * mm), rms_axis=float(np.sqrt(np.mean(res2 ** 2)) * mm),
                rho=float(sol2[1] * mm))


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    G = json.load(open("out/grip.json"))
    jobs = [(o["block"], o["n"]) for o in G if o["block"] in BLOCKS]
    with Pool(6) as pool:
        res = pool.map(one, jobs)
    ok = [r for r in res if "err" not in r]
    for r in res:
        if "err" in r:
            print(r["block"], r["n"], r["err"])
    q = lambda v: [round(float(x), 1) for x in np.percentile(v, [25, 50, 75])]
    for b in BLOCKS + ["all"]:
        rr = [r for r in ok if b == "all" or r["block"] == b]
        if not rr:
            continue
        print(f"{b:8s} n {len(rr):2d}  pivot behind the front finger edge (mm): axis-height fit {q([r['behind_axis'] for r in rr])}  rms {np.median([r['rms_axis'] for r in rr]):.2f} | "
              f"free fit {q([r['behind_free'] for r in rr])} height {q([r['height_free'] for r in rr])} rms {np.median([r['rms_free'] for r in rr]):.2f} | turn {np.median([r['turn'] for r in rr]):.1f}")
    json.dump(res, open("out/grip_pivot.json", "w"))
