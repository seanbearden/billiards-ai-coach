"""Writes out/side_jobs.json: one row [block, shot, clip path, contact frame, track file] for each of the 70 side-view
clips. The later side-view scripts (routine2.py, side_extra.py, grip.py, the figure scripts) take their clip and contact
frame from this list through paths.side_jobs().

The contact frame of a long stop comes from report/data.json (export.py), of the other blocks from out/<block>.json
(block.py), so run it after those.

Usage: python make_jobs.py
"""
import json
import os

import paths

jobs = []
for s in json.load(open(paths.REPORT + "data.json"))["shots"]:
    jobs.append(["stop", s["n"], paths.clip("stop", s["n"]), s["c"], f"out/stop-{s['n']}.npz"])
for b in ("adraw", "afollow", "dstop", "dfollow", "ddraw"):
    for r in json.load(open(f"out/{b}.json")):
        jobs.append([b, r["n"], paths.find(r["clip"]), r["c"], f"out/{b}/{r['n']}.npz"])
bad = [j for j in jobs if j[3] is None or not os.path.exists(j[4])]
assert not bad, bad
json.dump(jobs, open("out/side_jobs.json", "w"))
print(len(jobs), "side-view clips:", {b: sum(j[0] == b for j in jobs) for b in paths.SIDE})
