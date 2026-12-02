"""Face landmarks for a front-view clip. Usage: python face_pass.py <clip> <contact frame> <out.npz> [step=2] [pre_s=10] [post_s=3]"""
import sys, time
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

clip, c, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
step = int(sys.argv[4]) if len(sys.argv) > 4 else 2
pre_s = float(sys.argv[5]) if len(sys.argv) > 5 else 10
post_s = float(sys.argv[6]) if len(sys.argv) > 6 else 3
import paths

opt = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=paths.model("face.task")), running_mode=vision.RunningMode.IMAGE,
                                   output_face_blendshapes=True, output_facial_transformation_matrixes=True, num_faces=1,
                                   min_face_detection_confidence=0.4, min_face_presence_confidence=0.4)
lm = vision.FaceLandmarker.create_from_options(opt)
cap = cv2.VideoCapture(clip)
N = int(cap.get(7))
f0 = max(0, c - int(pre_s * 240))
f1 = min(N - 1, c + int(post_s * 240))
f0 = c - ((c - f0) // step) * step
idx = list(range(f0, f1 + 1, step))
L = np.full((len(idx), 478, 3), np.nan, np.float32)
B = np.full((len(idx), 52), np.nan, np.float32)
T = np.full((len(idx), 4, 4), np.nan, np.float32)
names = None
t0 = time.time()
cap.set(1, f0)
cur, j = f0, 0
while cur <= f1 and j < len(idx):
    if cur == idx[j]:
        ok, fr = cap.read()
        if not ok:
            break
        h, w = fr.shape[:2]
        r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
        if r.face_landmarks:
            L[j] = [(p.x * w, p.y * h, p.z * w) for p in r.face_landmarks[0]]
            if r.face_blendshapes:
                B[j] = [b.score for b in r.face_blendshapes[0]]
                names = [b.category_name for b in r.face_blendshapes[0]]
            if r.facial_transformation_matrixes:
                T[j] = r.facial_transformation_matrixes[0]
        j += 1
    else:
        if not cap.grab():
            break
    cur += 1
np.savez_compressed(out, idx=np.array(idx), L=L, B=B, T=T, names=np.array(names or []), c=c, N=N)
print(clip.split("/")[-1], "samples", len(idx), "found", int(np.isfinite(L[:, 0, 0]).sum()), "sec", round(time.time() - t0, 1))
