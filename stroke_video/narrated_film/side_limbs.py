"""Side views: does the ball centre the heights were measured from sit at the centre of the ball's picture?
Top rim and the dark line under the ball, from the median of 15 rest frames of each ball close-up."""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from limbs import limbs, lin, _half_mix

meta = json.loads((HERE / "cuts28.json").read_text())
D = json.loads((HERE.parent / "full/report/data.json").read_text())
recs = {("stop", s["n"]): s for s in D["shots"]}
for b in ("adraw", "afollow", "dstop", "dfollow", "ddraw"):
    for s in json.loads((HERE.parent / f"sv/out/{b}.json").read_text()):
        recs[(b, s["n"])] = s
rows = []
for name, m in sorted(meta.items()):
    if m["block"] in ("rear", "cut"):
        continue
    s = recs[(m["block"], m["n"])]
    bx, by, r = s["ball"]
    w, h, x0, y0 = m["crop"]
    cap = cv2.VideoCapture(str(HERE / f"src/crop28/{name}.mp4"))
    fr = []
    for j in range(0, 421, 30):
        cap.set(cv2.CAP_PROP_POS_FRAMES, j)
        ok, f = cap.read()
        if ok:
            fr.append(f)
    med = np.median(np.stack(fr), axis=0).astype(np.uint8)
    cv2.imwrite(str(HERE / f"chk/sidemed_{name}.png"), med)
    try:
        L = limbs(med, bx - x0, by - y0, r, cols=4)
    except Exception as e:
        L = {}
    if "yc" in L:
        rows.append((name, m["block"], bx - x0, by - y0, r, L["xc"], L["yc"], L["r"], L["a"], L["top"], L["bottom"], s["mm"]))
A = np.array([r[2:] for r in rows], float)
print("shots measured", len(rows), "of 70")
for blk in ("stop", "adraw", "afollow", "dstop", "dfollow", "ddraw"):
    g = np.array([r[1] == blk for r in rows])
    if not g.any():
        continue
    a = A[g]
    dy = a[:, 4] - a[:, 1]
    print(f"{blk:8s} n {g.sum():2d} | used r {a[:,2].mean():.2f} px, silhouette r {a[:,5].mean():.2f} (sd {a[:,5].std():.2f}), white half-width {a[:,6].mean():.2f} | "
          f"centre of the picture minus centre used: dy {dy.mean():+.2f} px (sd {dy.std():.2f}) = {np.mean(dy*a[:,9]):+.2f} mm; dx {np.mean(a[:,3]-a[:,0]):+.2f} px")
json.dump([dict(name=r[0], bx=r[2], by=r[3], r=r[4], xc=r[5], yc=r[6], rs=r[7], a=r[8], top=r[9], bottom=r[10], mm=r[11]) for r in rows], open(HERE / "side_limbs.json", "w"), indent=0)
