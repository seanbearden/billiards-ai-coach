"""Adds two keys to the report's second data file, report/data2.json:
  "grip"  the grip section's numbers, from out/grip_stats.json (grip_stats.py) and out/grip.json (grip_sum.py),
  "arm"   the arm readings by one rule for all six shot types, from out/pose_contact.json (pose_contact.py).
Run it after export2.py, which writes that file from scratch.

Usage: python export_grip.py [report folder]
"""
import json
import os
import sys

import numpy as np

import paths

OUT = (sys.argv[1] if len(sys.argv) > 1 else paths.REPORT).rstrip("/") + "/"
BLOCKS = ["stop", "adraw", "afollow", "dstop", "dfollow", "ddraw"]
T0, T1 = -650.0, 200.0                     # the stretch of the time courses that is drawn

S = json.load(open("out/grip_stats.json"))
R = {(o["block"], o["n"]): o for o in json.load(open("out/grip.json"))}
PC = json.load(open("out/pose_contact.json"))
rd = lambda x, n=2: None if x is None or not np.isfinite(x) else round(float(x), n)

tg = np.array(S["tgrid"])
keep = (tg >= T0) & (tg <= T1)
cut = lambda v, n=2: [rd(x, n) for x, k in zip(v, keep) if k]

g = dict(t=[rd(x, 1) for x in tg[keep]], curves={}, shots=[], stop_lines=[])
for b in BLOCKS:
    c = S["curves"][b]
    g["curves"][b] = dict(n=c["n"], sf=cut(c["sf"]["med"]), F=cut(c["F"]["med"], 1), theta=cut(c["theta"]["med"], 1), dphi=cut(c["dphi"]["med"], 1), bend=cut(c["bend"]["med"], 1))

# one row per shot for the scatter charts
for o in S["shots"]:
    g["shots"].append(dict(b=o["block"], n=o["n"], F=rd(o["F_max"], 1), sf=rd(o["sf_pre"], 1), top=rd(o["sf_top"], 1), rest=rd(o["sf_rest"], 1), v=rd(o["v_pre"], 2),
                           swing=rd(o["dphi_top"], 1), turn=rd(o["theta_top"], 1), ratio=rd(o["ratio_top"], 2), keep=rd(o["keep_ratio"], 2),
                           wrist=rd(o["wrist_share"], 3), set_ok=o["set_ok"], top_ok=o["top_ok"], contact_ok=o["contact_ok"], cue_ok=o["cue_ok"],
                           gap=rd(o["gap_set"], 1), sm=rd(o["sm_pre"], 1), sm_top=rd(o["sm_top"], 1), Fm=rd(o["Fm_max"], 1)))

# the long stops, shot by shot, on the common time grid: forearm swing, hand turn, wrist
for (b, n), o in sorted(R.items(), key=lambda kv: kv[0][1]):
    if b != "stop":
        continue
    t = np.array([np.nan if v is None else v for v in o["series"]["t"]], float)
    row = dict(n=n)
    for key in ("dphi", "theta", "bend", "sf"):
        y = np.array([np.nan if v is None else v for v in o["series"][key]], float)
        if key == "sf" and o.get("src") != "tape":       # no direct reading of the cue's position at the hand in this clip
            y[:] = np.nan
        m = np.isfinite(y)
        if m.sum() < 20:
            row[key] = [None] * int(keep.sum())
            continue
        yi = np.interp(tg[keep], t[m], y[m], left=np.nan, right=np.nan)
        gap = np.interp(tg[keep], t[m], np.r_[np.diff(t[m]), 0.0]) > 5.5 * 1000 / 240
        yi[gap] = np.nan
        row[key] = [rd(v, 1) for v in yi]
    g["stop_lines"].append(row)

# block table
g["table"] = {}
for b in BLOCKS + ["all"]:
    B = S["blocks"][b]
    g["table"][b] = {k: dict(med=rd(B[k]["med"], 3), q1=rd(B[k]["q1"], 3), q3=rd(B[k]["q3"], 3), n=B[k]["n"]) for k in
                     ("F_max", "v_pre", "sf_top", "sf_pre", "step", "sf_rest", "dphi_top", "theta_top", "bend_top", "ratio_top", "dphi_con", "theta_con", "bend_con", "wrist_share",
                      "keep_ratio", "sf_sd_set", "theta_sd_set", "phi_sd_set", "gap_set", "sm_top", "sm_pre", "Fm_max")} | dict(n=B["n"])

# fits
g["fit"] = dict(force=S["compliance"], force_view=S["compliance_by_view"], force_split=S["compliance_split"], signs=S["signs"], turn=S["turn"], ratio=S["turn_ratio"], hand_len=S["hand_len"], wrist=S["wrist"],
                through_impact=S["turn_through_impact"], front_rear=S["front_rear"])

# the impact, pooled
I = S["impact"]
g["impact"] = dict(shots=I["shots"], firm_shots=I["firm"]["shots"], n_points=len(I["points"]),
                   pts=[[p["b"], p["n"], p["t"], p["s"]] for p in I["points"]],
                   all=dict(t=I["all"]["slip"]["t"], med=[rd(v) for v in I["all"]["slip"]["med"]], lo=[rd(v) for v in I["all"]["slip"]["lo"]], hi=[rd(v) for v in I["all"]["slip"]["hi"]],
                            lag=[rd(v) for v in I["all"]["lag"]["med"]], n=I["all"]["slip"]["n"]),
                   firm=dict(t=I["firm"]["slip"]["t"], med=[rd(v) for v in I["firm"]["slip"]["med"]], lo=[rd(v) for v in I["firm"]["slip"]["lo"]], hi=[rd(v) for v in I["firm"]["slip"]["hi"]],
                             lag=[rd(v) for v in I["firm"]["lag"]["med"]], n=I["firm"]["slip"]["n"]))
g["left_out"] = S["left_out"]
# the second reading (cue position from all its markings) against the one used (tape band beside the hand)
rq3 = lambda d_: dict(n=d_["n"], med=rd(d_["med"], 2), q1=rd(d_["q1"], 2), q3=rd(d_["q3"], 2))
g["cross"] = {name: {k: (rq3(v) if isinstance(v, dict) else (rd(v, 2) if isinstance(v, float) else v)) for k, v in c.items()} for name, c in S["cross"].items()}
g["tape"] = dict(n=S["tape"]["n"], without=S["tape"]["without"], gap=rq3(S["tape"]["gap"]), near_lo=rd(S["tape"]["near"]["lo"], 2), far_lo=rd(S["tape"]["far"]["lo"], 2))

# the arm readings (pose model), every shot type, one rule
rq = lambda d, n=1: dict(n=d["n"], med=rd(d["med"], n), q1=rd(d["q1"], n), q3=rd(d["q3"], n))
arm = dict(rule=PC["rule"], left_out=PC["skipped"], fit=PC["fit"]["new"], fit_old=PC["fit"]["old"], closure=PC["closure"], lever_grip=PC["lever_grip"], outline=PC["outline"], outline_by_block=PC["outline_by_block"],
           blocks={b: {k: (v if k == "n" else rq(v, 2)) for k, v in B.items()} for b, B in PC["blocks"].items()},
           pts=[dict(b=r["block"], n=r["n"], elbow=rd(r["elbow"][1], 1), elbow_old=rd(r["elbow_old"], 1), arc=rd(r["arc_drop"], 1), grip=rd(r["grip_drop"], 1), rise=rd(r["rise"], 1),
                     swing=rd(r["swing"], 1), fore_con=rd(r["fore_vert"][2], 1), cue_con=rd(r["fore_cue"][2], 1)) for r in PC["shots"]])

D = json.load(open(OUT + "data2.json"))
D["grip"] = g
D["arm"] = arm
json.dump(D, open(OUT + "data2.json", "w"), separators=(",", ":"))
print("grip and arm added to data2.json:", len(json.dumps(g, separators=(",", ":"))), "+", len(json.dumps(arm, separators=(",", ":"))), "bytes of", os.path.getsize(OUT + "data2.json"))
