"""Sparse whole-clip pose (every STEP frames) for routine / stay-down / posture. Usage: python pose_sparse.py <clip> <contact frame> <out.npz> [step]"""
import sys, cv2, numpy as np, mediapipe as mp, time
from mediapipe.tasks.python import vision, BaseOptions
import paths
clip, c, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; step = int(sys.argv[4]) if len(sys.argv) > 4 else 12
opt = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=paths.model("pose.task")), running_mode=vision.RunningMode.IMAGE)
lm = vision.PoseLandmarker.create_from_options(opt)
cap = cv2.VideoCapture(clip); N = int(cap.get(7)); f0 = max(0, c - 14 * 240); f1 = min(N - 1, c + 4 * 240)
f0 = c - ((c - f0) // step) * step  # keep the contact frame on the sampling grid
idx = list(range(f0, f1 + 1, step)); res = np.full((len(idx), 33, 4), np.nan); t0 = time.time()
cap.set(1, f0); cur = f0; j = 0
while cur <= f1 and j < len(idx):
    if cur == idx[j]:
        ok, fr = cap.read()
        if not ok: break
        h, w = fr.shape[:2]
        r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
        if r.pose_landmarks: res[j] = [(p.x * w, p.y * h, p.z, p.visibility) for p in r.pose_landmarks[0]]
        j += 1
    else:
        if not cap.grab(): break
    cur += 1
np.savez(out, idx=np.array(idx), P=res, c=c, N=N)
print(clip.split('/')[-1], 'samples', len(idx), 'found', int(np.isfinite(res[:, 0, 0]).sum()), 'sec', round(time.time() - t0, 1))
