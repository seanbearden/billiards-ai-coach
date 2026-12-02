"""Prints every number that the report's grip section quotes, from report/data2.json (keys "grip" and "arm").
Read the text of page/part2.html (section "grip"), page/part1.html and page/part3.html against this sheet after any re-run.

Usage: python grip_sheet.py [report folder]
"""
import json
import sys

import numpy as np

import paths

OUT = (sys.argv[1] if len(sys.argv) > 1 else paths.REPORT).rstrip("/") + "/"
D = json.load(open(OUT + "data2.json"))
g = D["grip"]
BL = ["stop", "adraw", "afollow", "dstop", "dfollow", "ddraw"]
NAME = dict(stop="Long stop", adraw="Long draw", afollow="Slow follow", dstop="Side-pocket stop", dfollow="Side-pocket follow", ddraw="Side-pocket draw", all="All")
fm = lambda d, p=2: "    -" if d is None or d.get("med") is None else f"{d['med']:+.{p}f} [{d['q1']:+.{p}f}, {d['q3']:+.{p}f}] n{d['n']}"

print("=== block table: median [q1, q3] n")
for key in ("sf_top", "sf_pre", "step", "sf_rest", "F_max", "v_pre", "dphi_top", "theta_top", "bend_top", "ratio_top", "dphi_con", "theta_con", "bend_con", "wrist_share", "keep_ratio",
            "sf_sd_set", "theta_sd_set", "phi_sd_set", "gap_set", "sm_top", "sm_pre", "Fm_max"):
    print(f"{key:13s}", " | ".join(f"{b}: {fm(g['table'][b].get(key))}" for b in BL + ["all"]))
print("n per block", {b: g["table"][b]["n"] for b in BL + ["all"]})

print("\n=== give per newton by block: median travel before contact / median hardest push")
for b in BL:
    T = g["table"][b]
    print(f"{NAME[b]:19s} {T['sf_pre']['med']:.2f} mm / {T['F_max']['med']:.1f} N = {T['sf_pre']['med'] / T['F_max']['med']:.3f} mm per N")

print("\n=== fits")
for k, v in g["fit"].items():
    print(k, json.dumps(v)[:700])

print("\n=== median curves by block at chosen times (ms from contact): finger travel mm, push N, hand turn deg, forearm swing deg, wrist deg")
t = np.array(g["t"], float)
num = lambda v: np.array([np.nan if x is None else x for x in v], float)
for b in BL:
    c = g["curves"][b]
    sf, F, th, dp, be = (num(c[k]) for k in ("sf", "F", "theta", "dphi", "bend"))
    pre = (t > -400) & (t < -2)
    i_top = int(np.nanargmin(np.where(pre, dp, np.nan)))               # forearm furthest back
    i_F = int(np.nanargmax(np.where(pre, F, np.nan)))                  # hardest push
    i_sf = int(np.nanargmax(np.where((t > -200) & (t < 60), sf, np.nan)))
    print(f"--- {NAME[b]} (n {c['n']}): forearm furthest back at {t[i_top]:.0f} ms; hardest push {F[i_F]:.1f} N at {t[i_F]:.0f} ms; largest travel {sf[i_sf]:.2f} mm at {t[i_sf]:.0f} ms")
    for tt in (-400, -300, -200, -150, -125, -100, -90, -80, -70, -60, -50, -40, -30, -20, -10, -4, 4, 8, 12, 20, 30, 40, 60, 80, 100, 150, 200):
        i = int(np.argmin(np.abs(t - tt)))
        print(f"   t {t[i]:6.0f}  travel {sf[i]:6.2f}  push {F[i]:6.1f}  hand {th[i]:6.1f}  forearm {dp[i]:6.1f}  wrist {be[i]:6.1f}")

print("\n=== impact, pooled")
I = g["impact"]
print("shots", I["shots"], "firm", I["firm_shots"], "points", I["n_points"])
for name in ("all", "firm"):
    A = I[name]
    print(name)
    for i, tt in enumerate(A["t"]):
        print(f"   t {tt:6.2f}  slip {A['med'][i]:+.2f} [{A['lo'][i]:+.2f}, {A['hi'][i]:+.2f}]  cue behind its pace {A['lag'][i]:+.2f}  n {A['n'][i]}")

print("\n=== the two readings of the cue's position (markings minus tape) and the tape bands")
for k, v in g["cross"].items():
    print(k, json.dumps(v)[:900])
print("tape", json.dumps(g["tape"]))
print("left out", json.dumps(g["left_out"]))

print("\n=== shots: counts behind the charts")
S = g["shots"]
ok = lambda o, *ks: all(o.get(k) is not None for k in ks)
print("force chart (F and sf):", sum(ok(o, "F", "sf") for o in S), "| turn chart (swing and turn, top_ok):", sum(ok(o, "swing", "turn") and o["top_ok"] for o in S),
      "| cue_ok:", sum(bool(o["cue_ok"]) for o in S), "of", len(S))
print("stop lines:", len(g["stop_lines"]), "with travel:", sum(any(v is not None for v in r["sf"]) for r in g["stop_lines"]))

print("\n=== arm (pose model) fits, unchanged by the grip reading except through the phases")
a = D["arm"]
for k in ("fit", "closure", "lever_grip"):
    print(k, json.dumps(a[k])[:500])
