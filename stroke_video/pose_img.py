"""Per-frame (unsmoothed) pose over the final stroke. Usage: python pose_img.py <clip> <npz> <out.npy> [f_before f_after]"""
import sys, cv2, numpy as np, mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
from analyze import contact_frame
clip, npz, out = sys.argv[1:4]
fb, fa = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (480, 72)
import os, paths
if "CFRAME" in os.environ: c = int(os.environ["CFRAME"])     # contact frame handed over by run_all.py
else:
    d = np.load(npz); c, cs, v = contact_frame(d["lead"], 240.0, os.environ.get("REST", "local"))
opt = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=paths.model("pose.task")), running_mode=vision.RunningMode.IMAGE)
lm = vision.PoseLandmarker.create_from_options(opt)
f0, f1 = c - fb, c + fa
cap = cv2.VideoCapture(clip); cap.set(1, f0)
res = np.full((f1 - f0, 33, 4), np.nan)
for k in range(f0, f1):
    ok, fr = cap.read()
    if not ok: break
    r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
    if r.pose_landmarks:
        res[k - f0] = [(p.x * fr.shape[1], p.y * fr.shape[0], p.z, p.visibility) for p in r.pose_landmarks[0]]
np.save(out, res); print(out, c, int(np.isfinite(res[:, 0, 0]).sum()), "of", f1 - f0)
