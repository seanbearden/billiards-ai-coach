"""Front view: gaze state (cue ball / object ball) from the face mesh 'eyeLookDown' blendshapes. Writes out/gaze.json.
Two-level segmentation of the smoothed signal in the time the player is down on the shot."""
import json
import numpy as np, cv2
from scipy.signal import medfilt

J = json.load(open("out/front_cal.json"))["shots"]
import paths
clips = paths.clips("cut")
out = []
for n in range(1, 11):
    fz = np.load(f"out/face/{n}.npz")
    L, idx, c, B = fz["L"], fz["idx"], int(fz["c"]), fz["B"]
    names = [str(x) for x in fz["names"]]
    t = (idx - c) / 240.0
    ld = 0.5 * (B[:, names.index("eyeLookDownLeft")] + B[:, names.index("eyeLookDownRight")])
    bl = 0.5 * (B[:, names.index("eyeBlinkLeft")] + B[:, names.index("eyeBlinkRight")])
    g = np.isfinite(ld) & np.isfinite(L[:, 468, 0]) & (t > -9) & (t < 0.02)
    r = J[n - 1]
    rec = dict(n=n, call=r["call"], side=r["side"], n_face=int(g.sum()))
    if g.sum() < 120:
        out.append(rec)
        continue
    tg, x = t[g], medfilt(ld[g], 11)
    # two levels: 1-D k-means
    lo, hi = np.percentile(x, 15), np.percentile(x, 85)
    for _ in range(20):
        lab = np.abs(x - hi) < np.abs(x - lo)
        if lab.all() or (~lab).all():
            break
        lo, hi = x[~lab].mean(), x[lab].mean()
    sep = (hi - lo) / np.sqrt(0.5 * (x[lab].var() + x[~lab].var()) + 1e-9)
    # hysteresis so that noise near the midpoint does not create switches
    mid, band = 0.5 * (lo + hi), 0.15 * (hi - lo)
    st = np.zeros(len(x), int)
    cur = int(x[0] > mid)
    for i, v in enumerate(x):
        if cur == 0 and v > mid + band:
            cur = 1
        elif cur == 1 and v < mid - band:
            cur = 0
        st[i] = cur
    # segments (state 1 = looking further down = cue ball; 0 = object ball), gaps in face tracking break a segment
    segs = []
    s0 = 0
    for i in range(1, len(x) + 1):
        if i == len(x) or st[i] != st[s0] or tg[i] - tg[i - 1] > 0.12:
            segs.append((float(tg[s0]), float(tg[i - 1]), int(st[s0])))
            s0 = i
    segs = [s for s in segs if s[1] - s[0] >= 0.06]
    last = segs[-1]
    rec.update(lo=float(lo), hi=float(hi), sep=float(sep), segs=[(round(a, 3), round(b, 3), s) for a, b, s in segs], final_state=last[2], final_fix=float(-last[0]),
               n_switch=int(sum(1 for a, b in zip(segs[:-1], segs[1:]) if a[2] != b[2])), frac_cb=float(np.mean(st)), t=[round(float(v), 3) for v in tg[::2]], x=[round(float(v), 4) for v in x[::2]],
               st=[int(v) for v in st[::2]], t_backswing=r.get("t_backswing"), t_top=r.get("t_top"))
    out.append(rec)
    print(n, r["call"], "levels", round(lo, 3), round(hi, 3), "sep", round(sep, 1), "switches", rec["n_switch"], "final state", "CB" if last[2] else "OB", "held for", round(-last[0], 2), "s | backswing starts", round(r.get("t_backswing", np.nan), 2), "top", round(r.get("t_top", np.nan), 2))
json.dump(out, open("out/gaze.json", "w"))
# visual check: eye crops in the two states for three clips
for n in (9, 7, 3):
    rec = out[n - 1]
    if "segs" not in rec:
        continue
    fz = np.load(f"out/face/{n}.npz")
    L, idx, c = fz["L"], fz["idx"], int(fz["c"])
    cap = cv2.VideoCapture(clips[n - 1])
    tiles = []
    for state in (1, 0):
        ss = sorted([s for s in rec["segs"] if s[2] == state], key=lambda s: s[0] - s[1])[:2]
        for a, b, s in ss:
            tm = 0.5 * (a + b)
            fin = np.isfinite(L[:, 33, 0]); k = int(np.flatnonzero(fin)[np.argmin(np.abs((idx[fin] - c) / 240.0 - tm))])
            cap.set(1, int(idx[k]))
            ok, fr = cap.read()
            ex = L[k, [33, 133, 362, 263], :2]
            x0, x1, y0, y1 = int(ex[:, 0].min() - 25), int(ex[:, 0].max() + 25), int(ex[:, 1].min() - 30), int(ex[:, 1].max() + 30)
            crop = cv2.resize(fr[y0:y1, x0:x1], (760, int(760 * (y1 - y0) / (x1 - x0))), interpolation=cv2.INTER_CUBIC)
            cv2.putText(crop, f"cut {n}  t={tm:+.2f}s  state {'DOWN (cue ball?)' if state else 'UP (object ball?)'}", (8, 22), 0, 0.6, (0, 255, 255), 2)
            tiles.append(crop)
    h = min(x.shape[0] for x in tiles)
    cv2.imwrite(f"out/diag/gaze{n}.jpg", np.vstack([x[:h] for x in tiles]), [cv2.IMWRITE_JPEG_QUALITY, 90])
