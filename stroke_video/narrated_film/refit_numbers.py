"""What the corrected cue-ball centre does to the front-view numbers: front_cal.solve with the published ball fits against
the same code with the cue ball's centre taken from its limbs (and, as a second case, the 1 ball's centre as well)."""
import os
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sv" / "code"))
sys.path.insert(0, str(HERE))
import front_cal as fc  # noqa: E402  (moves the working directory to the code folder)
from limbs import limbs  # noqa: E402

MED = Path(os.environ.get("STROKE_CLIPS", "clips")) / "film-cuts/refit"
_load = np.load
OVERRIDE: dict = {}


class Patched(dict):
    pass


def load(path, *a, **k):
    z = _load(path, *a, **k)
    p = str(path)
    if p.startswith("out/front/") and p[10:-4].isdigit() and int(p[10:-4]) in OVERRIDE:
        d = {key: z[key] for key in z.files}
        d.update(OVERRIDE[int(p[10:-4])])
        return d
    return z


np.load = load
fc.np.load = load
fits = {}
for n in range(1, 11):
    med = cv2.imread(str(MED / f"med_{n:02d}.png"))
    d = _load(f"out/front/{n}.npz")
    cb = limbs(med, *[float(v) for v in d["CBR"]])
    ob = limbs(med, *[float(v) for v in d["OBR"]], cols=12)
    fits[n] = dict(cb_old=[float(v) for v in d["CBR"]], ob_old=[float(v) for v in d["OBR"]], cb=cb, ob=ob)
    print(f"shot {n:2d}  cue ball: centre moves ({cb['xc']-d['CBR'][0]:+.2f}, {cb['yc']-d['CBR'][1]:+.2f}) px, silhouette r {cb['r']:.2f} (white part half-width {cb['a']:.2f}, old fit {d['CBR'][2]:.2f}); "
          f"top sd {cb['top_sd']:.2f} bottom sd {cb['bot_sd']:.2f} n {cb['n_top']}+{cb['n_bot']} | 1 ball: ({ob['xc']-d['OBR'][0]:+.2f}, {ob['yc']-d['OBR'][1]:+.2f}) r {ob['r']:.2f} (half-width {ob['a']:.2f}, old {d['OBR'][2]:.2f})")
json.dump(fits, open(HERE / "limb_fits.json", "w"), indent=1)


def run(case):
    OVERRIDE.clear()
    for n in range(1, 11):
        d = _load(f"out/front/{n}.npz")
        o = {}
        if case in ("cb", "both"):
            o["CBR"] = np.array([fits[n]["cb"]["xc"], fits[n]["cb"]["yc"], d["CBR"][2] + (fits[n]["cb"]["yc"] - d["CBR"][1]) - (fits[n]["cb"]["top"] - (d["CBR"][1] - d["CBR"][2])) * 0])
            # radius handed on so that the ball's top row (cy - r), which the stroke-phase rule uses, is the measured top limb
            o["CBR"][2] = o["CBR"][1] - fits[n]["cb"]["top"]
        if case == "both":
            o["OBR"] = np.array([fits[n]["ob"]["xc"], fits[n]["ob"]["yc"], d["OBR"][2]])
        if o:
            OVERRIDE[n] = o
    Fs = []
    for n in range(1, 11):
        d = load(f"out/front/{n}.npz")
        Fs.append(fc.calibrate(d["CBR"][:2], d["OBR"][:2], d["OBR"][2] + fc.OB_R_FIX))
    F = float(np.median(Fs))
    return F, [fc.solve(n, F) for n in range(1, 11)]


res = {c: run(c) for c in ("old", "cb", "both")}
pub = json.load(open("out/front_cal.json"))
print("\nfocal length: published %.0f, re-run old %.0f, cue ball corrected %.0f, both balls %.0f" % (pub["F"], res["old"][0], res["cb"][0], res["both"][0]))
keys = ["tip_right_addr", "tip_right_con", "aim_deg_addr", "aim_deg_con", "travel_deg", "squirt_deg", "b_imp", "cut_deg", "eye_mid", "cb_depth", "cb_r_std"]
out = {}
for k in keys:
    a = np.array([r.get(k, np.nan) for r in res["old"][1]], float)
    p = np.array([r.get(k, np.nan) for r in pub["shots"]], float)
    b = np.array([r.get(k, np.nan) for r in res["cb"][1]], float)
    c = np.array([r.get(k, np.nan) for r in res["both"][1]], float)
    out[k] = dict(old=a.tolist(), cb=b.tolist(), both=c.tolist())
    print(f"{k:15s} re-run==published: {np.nanmax(np.abs(a-p)):.4f} | change with cue ball corrected: mean {np.nanmean(b-a):+.3f} max |.| {np.nanmax(np.abs(b-a)):.3f} | both balls: mean {np.nanmean(c-a):+.3f} max |.| {np.nanmax(np.abs(c-a)):.3f}")
for n in (4, 9):
    o, b, c = res["old"][1][n - 1], res["cb"][1][n - 1], res["both"][1][n - 1]
    print(f"shot {n}: tip at set {o['tip_right_addr']:+.2f} -> {b['tip_right_addr']:+.2f} ({c['tip_right_addr']:+.2f}) mm; at contact {o['tip_right_con']:+.2f} -> {b['tip_right_con']:+.2f} ({c['tip_right_con']:+.2f}); "
          f"turn {o['aim_deg_con']-o['aim_deg_addr']:+.3f} -> {b['aim_deg_con']-b['aim_deg_addr']:+.3f} ({c['aim_deg_con']-c['aim_deg_addr']:+.3f}) deg")
turn = lambda rs: np.array([r["aim_deg_con"] - r["aim_deg_addr"] for r in rs if "aim_deg_con" in r and "aim_deg_addr" in r])
print("turn set->contact, mean over shots: old %.3f, cue ball corrected %.3f, both %.3f deg" % (turn(res["old"][1]).mean(), turn(res["cb"][1]).mean(), turn(res["both"][1]).mean()))
json.dump(dict(F={c: res[c][0] for c in res}, keys=out), open(HERE / "refit_numbers.json", "w"), indent=1)
