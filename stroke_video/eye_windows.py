"""Front view: the frames of the set window around the player's eyes for every cut shot, saved for the iris fit.

For each of the 10 clips this keeps a 400 x 300 px crop around the eyes for the frames from 190 to 12 before the final
backswing starts (the window front_cal.py uses), as out/tmp/eyewin_<n>.npz, and the facts the iris fit starts from
(start of the final backswing, cue ball, the face model's iris points where it found a face) as out/tmp/eyeinfo.json.
eyes_direct.py and pupil_check.py read both.

The crop is placed on the face model's iris points (the median of mesh points 468 and 473 over that window), which
front_cal.solve() hands out whether or not the fitted irises of eyes_direct.py exist yet. So this step gives the same
crops before and after eyes_direct.py has run. Needs out/face/<n>.npz (face_pass.py) and out/front_cal.json from a
first run of front_cal.py, of which it uses the focal length only to call solve(); nothing it writes depends on it.

Usage: python eye_windows.py
"""
import json
import os

import cv2
import numpy as np

import front_cal as FC
import paths

SP = paths.SCRATCH
os.makedirs(SP, exist_ok=True)
CAL = json.load(open("out/front_cal.json"))
F = CAL["F"]
CLIPS = paths.clips("cut")
info = {}
rel = []
for n in range(1, 11):
    dbg = {}
    FC.solve(n, F, dbg=dbg)
    ks = dbg["k_start"]
    cx, cy, r = dbg["cb"]
    ir, il = dbg.get("mesh_ir"), dbg.get("mesh_il")          # None where the face model found no face in the window
    info[n] = dict(k_start=int(ks), cb=(float(cx), float(cy), float(r)), ir=None if ir is None else [float(v) for v in ir], il=None if il is None else [float(v) for v in il], c=int(dbg["c"]))
    if ir is not None:
        rel.append(((ir + il) / 2 - np.array([cx, cy])).tolist() + [n])
    print(n, "k_start", ks, "contact", dbg["c"], "cb", np.round([cx, cy, r], 1), "mesh iris R", None if ir is None else ir.round(1), "L", None if il is None else il.round(1))
print("eye midpoint relative to the cue ball (px):", [(int(a), int(b), n) for a, b, n in rel])
json.dump(info, open(SP + "eyeinfo.json", "w"))
# read the set-window frames once per clip and keep a generous crop around the head
for n in range(1, 11):
    I = info[n]
    if I["ir"] is not None:
        mx, my = (np.array(I["ir"]) + np.array(I["il"])) / 2
    else:   # no face found in this clip: place the crop where the eyes sit relative to the cue ball in the clips of the same cut direction
        same = [r_ for r_ in rel if (r_[2] <= 5) == (n <= 5)]
        mx, my = np.array(I["cb"][:2]) + np.mean([r_[:2] for r_ in same], axis=0)
    x0, y0 = int(mx - 200), int(my - 150)
    cap = cv2.VideoCapture(CLIPS[n - 1])
    k0, k1 = I["k_start"] - 190, I["k_start"] - 12
    cap.set(1, k0)
    fr_list = []
    for k in range(k0, k1 + 1):
        ok, fr = cap.read()
        if not ok:
            break
        fr_list.append(fr[y0:y0 + 300, x0:x0 + 400].copy())
    A = np.stack(fr_list)
    np.savez_compressed(SP + f"eyewin_{n}.npz", A=A, x0=x0, y0=y0, k0=k0)
    print(n, "frames", A.shape, "crop origin", (x0, y0))
