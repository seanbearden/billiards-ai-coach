"""Shared helpers for the report figures: frame grabbing, pose with a person mask, background softening, labels."""

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image, ImageDraw, ImageFont

import paths
from palette import BLU, CUE, CUE_TEXT, DARK, GRN, PNK, RED, WHT  # noqa: F401

# The colours are in palette.py; the figure scripts take them from here with `from figlib import *`.
OUT = paths.REPORT
_FONT_BOLD, _FONT_REG = paths.fonts()
FB = lambda s: ImageFont.truetype(_FONT_BOLD, int(s))
FR = lambda s: ImageFont.truetype(_FONT_REG, int(s))
BLOCKS = dict(stop="Long stop", adraw="Long draw", afollow="Slow follow", dstop="Side-pocket stop", dfollow="Side-pocket follow", ddraw="Side-pocket draw")
JOBS = {(j[0], j[1]): j for j in paths.side_jobs()}


def label(dr, xy, txt, font, fill=(255, 255, 255), bg=(20, 24, 28, 215), pad=6, anchor="la"):
    b = dr.textbbox(xy, txt, font=font, anchor=anchor)
    dr.rounded_rectangle((b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad), 5, fill=bg)
    dr.text(xy, txt, font=font, fill=fill, anchor=anchor)


def grab(path, ks):
    cap = cv2.VideoCapture(path)
    out = {}
    for k in sorted(set(int(k) for k in ks)):
        cap.set(1, k)
        ok, fr = cap.read()
        out[k] = fr if ok else None
    return out


_pose = None


def pose(fr):
    """Landmarks (33 x 4, pixels) and the person mask (float 0..1) for one frame. (None, None) if nobody is found."""
    global _pose
    if _pose is None:
        opt = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=paths.model("pose.task")), running_mode=vision.RunningMode.IMAGE,
                                           output_segmentation_masks=True)
        _pose = vision.PoseLandmarker.create_from_options(opt)
    r = _pose.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
    if not r.pose_landmarks:
        return None, None
    P = np.array([(p.x * fr.shape[1], p.y * fr.shape[0], p.z, p.visibility) for p in r.pose_landmarks[0]])
    m = r.segmentation_masks[0].numpy_view().copy() if r.segmentation_masks else None
    return P, m


def soften(fr, mask=None, keep=(), y_cut=None, sigma=9, dim=0.82, feather=50):
    """Blur and slightly dim the background: everything above row y_cut that is not the player (mask) or inside one of
    the keep boxes (x0, y0, x1, y1). Keeps the eye on the subject and makes bystanders unrecognisable."""
    h, w = fr.shape[:2]
    bg = np.ones((h, w), np.float32)
    if y_cut is not None:
        yy = np.arange(h, dtype=np.float32)[:, None]
        bg *= np.clip((y_cut - yy) / feather, 0, 1)
    if mask is not None:
        m = cv2.dilate((mask > 0.35).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
        bg *= 1 - cv2.GaussianBlur(m.astype(np.float32), (0, 0), 12)
    for x0, y0, x1, y1 in keep:
        k = np.zeros((h, w), np.float32)
        k[max(0, int(y0)):int(y1), max(0, int(x0)):int(x1)] = 1
        bg *= 1 - cv2.GaussianBlur(k, (0, 0), 10)
    bl = cv2.GaussianBlur(fr, (0, 0), sigma).astype(np.float32) * dim
    a = bg[:, :, None]
    return (fr.astype(np.float32) * (1 - a) + bl * a).astype(np.uint8)


def canvas(fr, box, Z):
    """Crop box (x0, y0, x1, y1) scaled by Z. Returns the RGBA image, an overlay, its draw object and the mapping P."""
    x0, y0, x1, y1 = [int(v) for v in box]
    im = Image.fromarray(cv2.cvtColor(cv2.resize(fr[y0:y1, x0:x1], None, fx=Z, fy=Z, interpolation=cv2.INTER_LANCZOS4 if Z > 1 else cv2.INTER_AREA),
                                      cv2.COLOR_BGR2RGB)).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    return im, ov, ImageDraw.Draw(ov), (lambda x, y: ((x - x0) * Z, (y - y0) * Z))


def dashed(dr, p0, p1, fill=WHT, width=3, dash=14, gap=10):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    L = np.linalg.norm(p1 - p0)
    if L < 1:
        return
    u = (p1 - p0) / L
    s = 0.0
    while s < L:
        e = min(L, s + dash)
        dr.line((*(p0 + u * s), *(p0 + u * e)), fill=fill, width=width)
        s += dash + gap


def dot(dr, xy, r=8, fill=CUE, outline=DARK, width=2):
    dr.ellipse((xy[0] - r, xy[1] - r, xy[0] + r, xy[1] + r), fill=fill, outline=outline, width=width)


def ring(dr, xy, r, outline=WHT, width=3):
    dr.ellipse((xy[0] - r, xy[1] - r, xy[0] + r, xy[1] + r), outline=outline, width=width)


def save(im, ov, name, q=86, maxw=None):
    out = Image.alpha_composite(im, ov).convert("RGB")
    if maxw and out.size[0] > maxw:
        out = out.resize((maxw, int(out.size[1] * maxw / out.size[0])), Image.LANCZOS)
    out.save(OUT + name, quality=q, optimize=True)
    return out.size


def side_track(block, n):
    return np.load(f"out/stop-{n}.npz" if block == "stop" else f"out/{block}/{n}.npz")


def cue_line(L, k, w=2):
    """Median cue line (slope, intercept, tip x) over frames k-w..k+w."""
    s = L[max(0, k - w):k + w + 1]
    return float(np.nanmedian(s[:, 0])), float(np.nanmedian(s[:, 1])), float(np.nanmedian(s[:, 2]))
