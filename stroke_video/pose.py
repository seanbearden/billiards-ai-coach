"""Pose landmarks (MediaPipe) over the final stroke. Usage: python pose.py <clip> <npz from track.py> <out.npy>"""
import sys, cv2, numpy as np, mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
from analyze import contact_frame
import os, paths
clip, npz, out = sys.argv[1:4]
if "CFRAME" in os.environ: c = int(os.environ["CFRAME"])     # contact frame handed over by run_all.py
else:
    d = np.load(npz); c, cs, v = contact_frame(d["lead"], 240.0, os.environ.get("REST", "local"))
opt = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=paths.model("pose.task")), running_mode=vision.RunningMode.VIDEO)
lm = vision.PoseLandmarker.create_from_options(opt)
f0, f1 = c - 480, c + 72
cap = cv2.VideoCapture(clip); cap.set(1, f0)
res = np.full((f1 - f0, 33, 4), np.nan)
for k in range(f0, f1):
    ok, fr = cap.read()
    if not ok: break
    r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)), int((k - f0) * 1000 / 240))
    if r.pose_landmarks:
        res[k - f0] = [(p.x * fr.shape[1], p.y * fr.shape[0], p.z, p.visibility) for p in r.pose_landmarks[0]]
np.save(out, res); print(out, c, int(np.isfinite(res[:, 0, 0]).sum()), "of", f1 - f0)
