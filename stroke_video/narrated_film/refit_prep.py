"""Median rest frame of a front-view clip, as front2.py builds it (15 frames, c-420 .. c-252)."""
import sys, json
import cv2, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
SV = HERE.parent / "sv"
n = int(sys.argv[1]); clip = sys.argv[2]
d0 = np.load(SV / f"out/cut/{n}.npz")
c = int(d0["c"])
ks = set(c - 420 + 12 * i for i in range(15))
cap = cv2.VideoCapture(clip)
k = 0; fr_ = []
extra = {}
while k <= c + 2:
    ok, f = cap.read()
    if not ok: break
    if k in ks: fr_.append(f)
    if k in (c - 1, c, c - 300): extra[k] = f
    k += 1
med = np.median(np.stack(fr_), axis=0).astype(np.uint8)
cv2.imwrite(str(HERE / f"chk/med_{n}.png"), med)
for kk, f in extra.items(): cv2.imwrite(str(HERE / f"chk/f_{n}_{kk - c:+d}.png"), f)
d = np.load(SV / f"out/front/{n}.npz")
print(n, "c", c, "CBR", d["CBR"], "OBR", d["OBR"], med.shape, len(fr_))
