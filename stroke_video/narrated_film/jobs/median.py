"""Median of the PNG frames in a folder (the 15 rest frames front2.py uses), saved lossless."""
import sys, glob
import cv2, numpy as np
fs = sorted(glob.glob(sys.argv[1] + "/f_*.png"))
assert len(fs) == 15, len(fs)
med = np.median(np.stack([cv2.imread(f) for f in fs]), axis=0).astype(np.uint8)
cv2.imwrite(sys.argv[2], med)
