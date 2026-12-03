"""One 30 Nov drill shot: find the report still inside the full 4K hit frame (so the cue ball's place in the frame is known),
then cut the shot: wall (960x540 of the whole frame), crop (native 1280x720 round the cue ball) and, for featured shots,
full (whole frame at 1080p) and zoom (native 1920x1080 from the grip hand to the ball). Usage: cut30.py <key>"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np

key = sys.argv[1]
SRC, CUTS, TMP = os.environ["SRC"], os.environ["CUTS"], os.environ["TMP"]
s = json.load(open(os.path.join(CUTS, "jobs", "shots30.json")))[key]
src = os.path.join(SRC, s["rel"])
bmp = os.path.join(TMP, f"hit_{key}.bmp")
subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{s['t_hit']:.5f}", "-i", src, "-frames:v", "1", bmp], check=True)
full = cv2.imread(bmp)
os.remove(bmp)
still = cv2.imread(os.path.join(SRC, "20261130/report-frames", s["still"]))
H, W = full.shape[:2]
q = 4
small = lambda im: cv2.resize(im, None, fx=1 / q, fy=1 / q, interpolation=cv2.INTER_AREA)
res = cv2.matchTemplate(small(full), small(still), cv2.TM_CCOEFF_NORMED)
_, sc0, _, loc = cv2.minMaxLoc(res)
x0, y0, pad = loc[0] * q, loc[1] * q, 12
xa, ya = max(0, x0 - pad), max(0, y0 - pad)
win = full[ya:y0 + still.shape[0] + pad, xa:x0 + still.shape[1] + pad]
res = cv2.matchTemplate(win, still, cv2.TM_CCOEFF_NORMED)
_, sc, _, loc = cv2.minMaxLoc(res)
ox, oy = xa + loc[0], ya + loc[1]
bx, by = ox + s["ball_still"][0], oy + s["ball_still"][1]


def box(w, h, ax, ay):
    x = int(min(max(round(bx - ax), 0), W - w)) // 2 * 2
    y = int(min(max(round(by - ay), 0), H - h)) // 2 * 2
    return [w, h, x, y]


crop, zoom = box(1280, 720, 880, 300), box(1920, 1080, 1700, 480)
nf = s["nf"]
lim = ["-frames:v", str(nf), "-vsync", "0", "-an", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "veryfast"]
outs = [("wall30", "scale=960:540", "26"), ("crop30", "crop=%d:%d:%d:%d" % tuple(crop), "19")]
if s["featured"]:
    outs += [("full30", "scale=1920:1080", "20"), ("zoom30", "crop=%d:%d:%d:%d" % tuple(zoom), "19")]
fc = "[0:v]split=%d%s;" % (len(outs), "".join(f"[i{i}]" for i in range(len(outs))))
fc += ";".join(f"[i{i}]{f}[o{i}]" for i, (_, f, _) in enumerate(outs))
cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{s['ss']:.5f}", "-i", src, "-filter_complex", fc]
for i, (d, _, crf) in enumerate(outs):
    cmd += ["-map", f"[o{i}]"] + lim + ["-crf", crf, os.path.join(TMP, f"{d}_{key}.mp4")]
subprocess.run(cmd, check=True)
for d, _, _ in outs:
    os.makedirs(os.path.join(CUTS, d), exist_ok=True)
    subprocess.run(["mv", os.path.join(TMP, f"{d}_{key}.mp4"), os.path.join(CUTS, d, f"{key}.mp4")], check=True)
meta = dict(key=key, rel=s["rel"], hit=s["hit"], k0=s["k0"], nf=nf, fps=s["fps"], size=[W, H], origin=[int(ox), int(oy)],
            score=round(float(sc), 4), score_coarse=round(float(sc0), 4), ball=[round(bx, 1), round(by, 1)],
            crop=crop, zoom=zoom, featured=s["featured"])
os.makedirs(os.path.join(CUTS, "meta30"), exist_ok=True)
tmp = os.path.join(TMP, f"meta_{key}.json")
json.dump(meta, open(tmp, "w"))
subprocess.run(["mv", tmp, os.path.join(CUTS, "meta30", f"{key}.json")], check=True)
print(key, "score", meta["score"], "ball", meta["ball"])
