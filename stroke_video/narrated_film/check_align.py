"""Every 28 Nov cut must hold the frames the tracks refer to: the cue ball's first moved frame has to be cut frame 720
(the contact frame of the tracks). Measured on the ball close-ups from the ball's leading edge."""
import json
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
meta = json.loads((HERE / "cuts28.json").read_text())
bad = []
rows = {}
for name, m in sorted(meta.items()):
    if m["block"] in ("rear", "cut"):
        continue
    w, h, x0, y0 = m["crop"]
    z = np.load(HERE.parent / "sv" / ("out/stop-%d.npz" % m["n"] if m["block"] == "stop" else "out/%s/%d.npz" % (m["block"], m["n"])), allow_pickle=True)
    bx, by, r = [float(v) for v in z["ball0"]]
    cx, cy = bx - x0, by - y0
    cap = cv2.VideoCapture(str(HERE / f"src/crop28/{name}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 690)
    lead = []
    for j in range(690, 740):
        ok, fr = cap.read()
        if not ok:
            break
        hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
        ya, yb = int(cy - 0.6 * r), int(cy + 0.5 * r)
        xa = int(cx - r - 4)
        strip = hsv[ya:yb, xa:]
        wm = (strip[..., 1] < 95) & (strip[..., 2] > 100)
        cols = np.flatnonzero(wm.mean(0) > 0.6)
        lead.append(cols.max() + xa if cols.size else np.nan)
    lead = np.array(lead)
    rest = np.nanmedian(lead[:20])
    moved = np.flatnonzero(lead - rest > 2)
    first = 690 + int(moved[0]) if moved.size else None
    rows[name] = first
    if first != 720:
        bad.append((name, first, [None if np.isnan(v) else int(v - rest) for v in lead[24:36]]))
print("clips checked", len(rows), "first moved frame == 720 on", sum(v == 720 for v in rows.values()))
for b in bad:
    print("  ", b)
json.dump(rows, open(HERE / "align28.json", "w"))
