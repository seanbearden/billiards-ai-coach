"""Two independent measurements of the forearm and the wrist on the long stop shots, side by side:

  pose      angles.py: forearm = elbow to wrist landmark of the pose model, hand = wrist to the middle of the index and
            little-finger knuckles (out/angles.npy; samples at frames c-300 .. c+59)
  outline   grip_sum.py: forearm = line through the middle of the forearm's outline above the wrist, hand = middle of
            the fingers on the cue to the middle of the wrist (out/grip.json)

Both are read at the SAME instants: the still set window that grip_sum.py finds (the 124 frames before the final
backswing starts), the top of the backswing, and the last frames before contact. Prints a per-shot table and the
medians, and writes out/grip_vs_pose.json.

Usage: python grip_vs_pose.py
"""
import json

import numpy as np

import paths

G = {(o["block"], o["n"]): o for o in json.load(open("out/grip.json"))}
A = np.load("out/angles.npy", allow_pickle=True).item()
JOBS = {(j[0], j[1]): j for j in paths.side_jobs()}
D1 = {s["n"]: s for s in json.load(open(paths.REPORT + "data.json"))["shots"]}

rows = []
for n in sorted(A):
    o = G.get(("stop", n))
    if o is None:
        continue
    c_pose, c_grip = D1[n]["c"], JOBS[("stop", n)][3]
    off = 300 + (c_grip - c_pose)                    # index into the pose arrays of grip frame k = 0
    sub, ks, kt = o["sub"], o["k_start"], o["k_top"]

    def win(arr, k0, k1):
        i0, i1 = int(round(k0 + off)), int(round(k1 + off)) + 1
        if i0 < 0 or i1 > len(arr):
            return np.nan
        return float(np.median(arr[i0:i1]))

    fv, fc, wr = A[n]["fore_vert"], A[n]["fore_cue"], A[n]["wrist"]
    r = dict(n=n, c_diff=c_grip - c_pose, k_start=ks, k_top=kt,
             # pose model, forearm against the picture's vertical (+ = hand ahead of the elbow)
             pose_fv_set=win(fv, ks - 124, ks - 4), pose_fv_top=win(fv, kt - 2, kt + 2), pose_fv_con=win(fv, sub - 3, sub),
             pose_fv_1200=win(fv, -292, -281),
             # pose model, forearm against the cue
             pose_fc_set=win(fc, ks - 124, ks - 4), pose_fc_top=win(fc, kt - 2, kt + 2), pose_fc_con=win(fc, sub - 3, sub),
             pose_fc_1200=win(fc, -292, -281),
             pose_wr_set=win(wr, ks - 124, ks - 4), pose_wr_top=win(wr, kt - 2, kt + 2), pose_wr_con=win(wr, sub - 3, sub),
             pose_wr_1200=win(wr, -292, -281),
             out_dphi_top=o["dphi_top"], out_dphi_con=o["dphi_con"], out_bend_top=o["bend_top"], out_bend_con=o["bend_con"],
             out_theta_top=o["theta_top"], out_theta_con=o["theta_con"])
    r["pose_dfv_top"] = r["pose_fv_top"] - r["pose_fv_set"]
    r["pose_dfv_con"] = r["pose_fv_con"] - r["pose_fv_set"]
    r["pose_dfv_con_1200"] = r["pose_fv_con"] - r["pose_fv_1200"]
    r["pose_dfc_top"] = r["pose_fc_top"] - r["pose_fc_set"]
    r["pose_dfc_con"] = r["pose_fc_con"] - r["pose_fc_set"]
    r["pose_dfc_con_1200"] = r["pose_fc_con"] - r["pose_fc_1200"]
    r["pose_dwr_top"] = r["pose_wr_top"] - r["pose_wr_set"]
    r["pose_dwr_con"] = r["pose_wr_con"] - r["pose_wr_set"]
    r["pose_dwr_con_1200"] = r["pose_wr_con"] - r["pose_wr_1200"]
    rows.append(r)

cols = ["pose_dfv_top", "out_dphi_top", "pose_dfv_con", "pose_dfv_con_1200", "pose_dfc_con", "pose_dfc_con_1200", "out_dphi_con",
        "pose_dwr_top", "out_bend_top", "pose_dwr_con", "pose_dwr_con_1200", "out_bend_con"]
print("  n kst ktop " + " ".join(f"{c.replace('pose_', 'P.').replace('out_', 'O.'):>13}" for c in cols))
for r in rows:
    print(f"{r['n']:3d} {r['k_start']:4d} {r['k_top']:4d} " + " ".join(f"{r[c]:13.1f}" if r[c] is not None else f"{'':>13}" for c in cols))
med = {c: float(np.nanmedian([r[c] if r[c] is not None else np.nan for r in rows])) for c in cols}
print("med          " + " ".join(f"{med[c]:13.1f}" for c in cols))
json.dump(dict(rows=rows, median=med), open("out/grip_vs_pose.json", "w"))
