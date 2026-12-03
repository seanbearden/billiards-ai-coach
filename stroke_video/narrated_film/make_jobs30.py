"""Job list for the 30 Nov drill clips (4K, 120 fps): shots30.json and 30_cut30.list. Seek times come from each clip's
own frame timestamps, so every cut starts exactly 360 frames before the hit frame of the readings."""
from __future__ import annotations
import os
import csv, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RF = Path(os.environ.get("STROKE_CLIPS", "clips")) / "20261130/report-frames"
files = [l.strip() for l in (HERE / "pts/_files.txt").read_text().splitlines() if "20261130" in l]
by_clip = {Path(f).stem: f for f in files}
frames = {Path(e["file"]).stem: e for e in json.loads((RF / "frames.json").read_text())}
FEATURED = set("F2_r3_s08 F2_r6_s02 F2_r4_s05 F2_r5_s01 F2_r3_s09 F2_r3_s07 F2_r5_s03 F2_r4_s07 F2_r3_s01 F2_r2_s01 F2_r7_s03 "
               "F2_r6_s09 F2_r4_s03 F2_r3_s10 F2_r4_s08 F2_r6_s04 F2_r1_s08 F2_r2_s02 F2_r5_s04".split())
shots, order = {}, []
for r in csv.DictReader((RF / "shots.csv").open()):
    key = f"{r['drill']}_r{r['run']}_s{int(r['n']):02d}"
    rel = by_clip[r["clip"]]
    n = rel.replace("/", "_").replace(" ", "_")
    p = np.sort(np.loadtxt(HERE / f"pts/{n}.csv", delimiter=",", usecols=(0,), ndmin=1)) / 2400.0
    fps = (len(p) - 1) / (p[-1] - p[0])
    hit = int(r["hit_frame"])
    k0 = hit - 360
    nf = 960 if r["drill"] == "F4" else 720
    assert k0 >= 0 and hit + 1 < len(p), (key, hit, len(p))
    nf = min(nf, len(p) - k0)
    e = frames[key]
    feat = True  # full and zoom cuts are small (about 5 MB a shot), so every shot gets them
    shots[key] = dict(rel=rel, hit=hit, k0=k0, nf=nf, fps=round(fps, 5), ss=round(float(p[k0]) - 0.002, 5),
                      t_hit=round(float(p[hit]) - 0.002, 5), still=e["file"], ball_still=e["ball_centre_px"], featured=feat,
                      drill=r["drill"], run=int(r["run"]), n=int(r["n"]), position=int(r["position"]), outcome=r["outcome"])
    order.append((0 if key in FEATURED else 1 if r["drill"] == "F4" else 2, key))
(HERE / "jobs/shots30.json").write_text(json.dumps(shots, indent=1))
lines = [f'meta30/{k}.json\tpython3 "$CUTS/jobs/cut30.py" {k}' for _, k in sorted(order)]
(HERE / "jobs/30_cut30.list").write_text("\n".join(lines) + "\n")
print(len(shots), "shots,", sum(s["featured"] for s in shots.values()), "featured; short clips:", [(k, s["nf"]) for k, s in shots.items() if s["nf"] < (960 if s["drill"] == "F4" else 720)])
print(lines[0]); print(json.dumps(shots["F2_r3_s08"]))
