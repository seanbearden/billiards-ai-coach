"""Finishes the report's first data file, report/data.json, after export.py has started it with the long stops.

In this order (the order matters: each step reads what the one before left in the file):
  1  not-a-number values become empty
  2  long stops: arm angles and body heights frame by frame from the per-frame pose ("arm", "body" in every shot),
     and their medians at the set position, the top of the backswing, contact and 100 ms after ("arm_stats")
  3  spikes taken out of those series (a point more than 8 degrees or 10 mm from a 9-point running median)
  4  "dstop", "dstop_D"   side-pocket stops, one record per shot
  5  "types"              set position, contact and speed for every shot of the four first blocks
  6  "elbow_rise"         tip rise against elbow movement, first version (the page now uses the "arm" key of data2.json)
  7  "adraw", "afollow", "rear", "cut" and the long draw and slow follow in "types"; every number to 3 decimals
  8  long draw and slow follow: single-frame jumps taken out of the tip-height courses

Reads out/posei-<n>.npy and out/stop-<n>.npz, out/<block>.json (block.py), out/<block>/pose<n>.npy (pose_img.py),
out/rear.json (rear_sum.py) and out/cut.json (cutsum.py). Leaves "shots" and "stats" from export.py in place.

Usage: python export_blocks.py
"""
import json
import math

import numpy as np
from scipy.ndimage import median_filter

import paths
import settings
from armblock import arm

p = paths.REPORT + "data.json"
J = json.load(open(p))


# 1 ------------------------------------------------------------------------------------------------------------------
def fix(x):
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    if isinstance(x, list):
        return [fix(v) for v in x]
    if isinstance(x, dict):
        return {k: fix(v) for k, v in x.items()}
    return x


J = fix(J)
D = J["shots"]


# 2 ------------------------------------------------------------------------------------------------------------------
def ang(u, v):
    return np.degrees(np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], (u * v).sum(1)))


mf = lambda y: median_filter(np.nan_to_num(y, nan=np.nanmedian(y)), 3, mode="nearest")
idx = np.arange(1, 359, 2)
t = [round((k - 300) / 240 * 1000, 1) for k in idx]
res = {k: [] for k in ("elbow_ang", "fore_cue", "fore_vert", "wrist", "elbow", "head", "shoulder", "gap")}
for S in D:
    i, c = S["n"], S["c"]
    P = np.load(f"out/posei-{i}.npy")[:, :, :2]
    d = np.load(f"out/stop-{i}.npz")
    sh, el, wr = P[:, 12], P[:, 14], P[:, 16]
    kn = (P[:, 20] + P[:, 18]) / 2
    U, F, H = sh - el, wr - el, kn - wr
    L = d["line"][c - 300:c + 60]
    cue = np.c_[np.ones(len(L)), np.nan_to_num(L[:, 0], nan=np.nanmedian(L[:, 0]))]
    A = dict(elbow_ang=np.abs(ang(U, F)), fore_cue=np.abs(ang(F, cue)), fore_vert=np.degrees(np.arctan2(F[:, 0], F[:, 1])), wrist=ang(F, H))
    A["wrist"] = A["wrist"] - np.nanmedian(A["wrist"][0:60])
    Bd = {nm: -(P[:, j, 1] - np.nanmedian(P[0:60, j, 1])) * S["mm"] for nm, j in {"elbow": 14, "head": 0, "shoulder": 12}.items()}
    S["arm_t"] = t
    S["arm"] = {k: [round(float(v), 1) for v in mf(A[k])[idx]] for k in ("elbow_ang", "fore_cue", "wrist")}
    S["arm_ok"] = i != 12                      # the pose model loses the arm on long stop 12
    S["body"] = {k: [round(float(v), 1) for v in mf(Bd[k])[idx]] for k in Bd}
    S["body_t"] = t
    if i == 12:
        continue
    kk = np.arange(292, 300)
    for k in A:
        ct = np.polyval(np.polyfit(kk, A[k][kk], 1), 300)
        res[k].append([np.nanmedian(A[k][0:60]), np.nanmedian(A[k][270:280]), ct, np.nanmedian(A[k][322:328])])
    for k in Bd:
        res[k].append([np.nanmedian(Bd[k][294:300]), np.nanmedian(Bd[k][312:318]), np.nanmedian(Bd[k][322:328]), np.nanmedian(Bd[k][350:358])])
st = {}
for k, v in res.items():
    if not v:
        continue
    a = np.array(v)
    m = np.median(a, 0)
    q = np.percentile(a, [25, 75], 0)
    if k in ("elbow_ang", "fore_cue", "fore_vert", "wrist"):
        dd = a[:, 2] - a[:, 0]
        st[k] = [float(x) for x in m] + [float(np.median(dd))] + [float(x) for x in np.percentile(dd, [25, 75])]
    else:
        st[k] = [float(x) for x in m] + [float(q[0][0]), float(q[1][0])]
J["arm_stats"] = st
J = json.loads(json.dumps(J, separators=(",", ":"), allow_nan=False))


# 3 ------------------------------------------------------------------------------------------------------------------
def ds(y, thr):
    y = np.array(y, float)
    m = median_filter(y, 9, mode="nearest")
    bad = np.abs(y - m) > thr
    y[bad] = m[bad]
    return [round(float(v), 1) for v in median_filter(y, 3, mode="nearest")]


for S in J["shots"]:
    for k in S["arm"]:
        S["arm"][k] = ds(S["arm"][k], 8)
    for k in S["body"]:
        S["body"][k] = ds(S["body"][k], 10)

# 4 ------------------------------------------------------------------------------------------------------------------
def unt(s, nd=None):
    """For a shot whose line at contact cannot be trusted (runs with the reading of contact_height.py): the height that
    line gives, to show beside the shots that have a contact height. Nothing for every other shot."""
    u = s.get("contact_untrusted")
    return {} if u is None else {"contact_untrusted": u if nd is None else round(u, nd)}


B = json.load(open("out/dstop.json"))
grp = {"forward": "forward", "stun": "stopped", "dead": "stopped", "back": "back"}
out = []
for s in B:
    aud = [x for x in s["onsets"] if x > 60]
    con = s["contact"]                                     # None: no trusted contact height, so no backspin distance either
    be = None if con is None else 0.76 * con / 28.575
    v = s["v"]
    out.append(dict(n=s["n"], call=s["call"], group=grp[s["call"]], v=round(v, 3), addr=round(s["addr"], 1), contact=None if con is None else round(con, 1), t_ms=s["t_ms"], h=s["h"],
                    d_spin=None if be is None else round(v * v / (0.2 * 9.81) * be * (1 - be / 2) if be > 0 else 0, 2), dt_audio=aud[0] - settings.SOUND_DELAY_MS if aud else None,
                    v_cue=None if s["an"].get("v_cue_impact") is None or s["band_frac"] < 0.8 else round(float(s["an"]["v_cue_impact"]), 2), **unt(s, 1)))
J["dstop"] = out
J["dstop_D"] = settings.DSTOP_TRAVEL_M
J = json.loads(json.dumps(J, separators=(",", ":"), allow_nan=False))


# 5 ------------------------------------------------------------------------------------------------------------------
def blk(name, skip=()):
    rows = []
    for s in json.load(open(f"out/{name}.json")):
        if s["n"] in skip or s["addr"] is None or (s["contact"] is None and not unt(s)):
            continue
        vc = s["an"].get("v_cue_impact")
        rows.append(dict(n=s["n"], call=s["call"], v=round(s["v"], 2), addr=round(s["addr"], 1), contact=None if s["contact"] is None else round(s["contact"], 1),
                         v_cue=None if vc is None or s["band_frac"] < 0.8 else round(float(vc), 2), t_ms=s["t_ms"], h=s["h"], **unt(s, 1)))
    return rows


J["types"] = {"Long stop": [dict(n=s["n"], call=s["call"], v=s["v"], addr=s["addr"], contact=s["contact"], **unt(s)) for s in J["shots"] if s["addr"] is not None],
              "Side-pocket stop": [dict(n=s["n"], call=s["call"], v=s["v"], addr=s["addr"], contact=s["contact"], **unt(s)) for s in J["dstop"]],
              "Side-pocket follow": blk("dfollow", skip=(3,)),      # the camera zoomed during side-pocket follow 3
              "Side-pocket draw": blk("ddraw")}
J = json.loads(json.dumps(J, separators=(",", ":"), allow_nan=False))

# 6 ------------------------------------------------------------------------------------------------------------------
pts = []
for name, lab in (("dfollow", "Side-pocket follow"), ("dstop", "Side-pocket stop"), ("ddraw", "Side-pocket draw")):
    for s in json.load(open(f"out/{name}.json")):
        if s["addr"] is None or s["contact"] is None or (name == "dfollow" and s["n"] == 3):
            continue
        a = arm(np.load(f'out/{name}/pose{s["n"]}.npy')[:, :, :2], None, s["mm"])
        if abs(a["flen"] - 250) > 50:
            continue
        pts.append(dict(block=lab, n=s["n"], rise=round(s["addr"] - s["contact"], 1), elbow=round(a["elbow_dy_c"], 1)))
for s in J["shots"]:
    if s["addr"] is None or s["contact"] is None or s["n"] == 12:
        continue
    a = arm(np.load(f'out/posei-{s["n"]}.npy')[:, :, :2], None, s["mm"])
    pts.append(dict(block="Long stop", n=s["n"], rise=round(s["addr"] - s["contact"], 1), elbow=round(a["elbow_dy_c"], 1)))
pts = [q for q in pts if abs(q["elbow"]) < 25]
x = np.array([q["elbow"] for q in pts])
y = np.array([q["rise"] for q in pts])
sl, ic = np.polyfit(x, y, 1)
J["elbow_rise"] = dict(pts=pts, r=round(float(np.corrcoef(x, y)[0, 1]), 2), slope=round(float(sl), 3), intercept=round(float(ic), 2), n=len(x))
J = json.loads(json.dumps(J, separators=(",", ":"), allow_nan=False))

# 7 ------------------------------------------------------------------------------------------------------------------
A = json.load(open("out/adraw.json"))
Fo = json.load(open("out/afollow.json"))
Rr = json.load(open("out/rear.json"))
C = json.load(open("out/cut.json"))


def cl(o):
    if isinstance(o, dict):
        return {k: cl(v) for k, v in o.items()}
    if isinstance(o, list):
        return [cl(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else round(float(o), 3)
    if isinstance(o, np.integer):
        return int(o)
    return o


def side(rows):
    res_ = []
    for r in rows:
        hh = np.array([np.nan if q is None else q for q in r["h"]], float)
        res_.append(dict(n=r["n"], call=r["call"], hit=r["hit"], v=r["v"], addr=r["addr"], contact=r["contact"], dip=-float(np.nanmin(hh)), t_ms=r["t_ms"], h=list(r["h"]), **unt(r)))
    return res_


J["adraw"] = side(A)
J["afollow"] = side(Fo)
J["types"]["Long draw"] = [dict(n=r["n"], call=r["call"], v=r["v"] if np.isfinite(r["v"]) else 0, addr=r["addr"], contact=r["contact"], **unt(r)) for r in A]
J["types"]["Slow follow"] = [dict(n=r["n"], call=r["call"], v=r["v"], addr=r["addr"], contact=r["contact"], **unt(r)) for r in Fo]
J["rear"] = [{k: r[k] for k in ("n", "hit", "call", "tilt_addr", "tilt_c", "hand_back", "hand_c", "hand_v", "elbow_dx_c", "t", "hx", "tilt")} for r in Rr]
J["cut"] = [{k: r[k] for k in ("n", "call", "side", "lam", "ang_addr", "dt_ms")} for r in C]
J = json.loads(json.dumps(cl(J)))

# 8 ------------------------------------------------------------------------------------------------------------------
for k in ("adraw", "afollow"):
    for q in J[k]:
        h = np.array([np.nan if v is None else v for v in q["h"]], float)
        m = np.array([np.nanmedian(h[max(0, j - 6):j + 7]) for j in range(len(h))])
        bad = np.abs(h - m) > 4
        bad[-8:] = np.abs(h - m)[-8:] > 9          # the real climb at the end is fast; keep it
        h[bad] = np.nan
        q["h"] = [None if not np.isfinite(v) else round(float(v), 2) for v in h]
json.dump(J, open(p, "w"))
print("data.json keys:", list(J.keys()))
