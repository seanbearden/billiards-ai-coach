"""Outline and cue-line checks on the hit frame of all 90 shots of 30 November (native crops)."""
import json

import cv2
import numpy as np

import d30
import outline

rows = []
for k in d30.keys("F2") + d30.keys("F4"):
    s = d30.shot(k)
    cap = cv2.VideoCapture(str(s.path("crop30")))
    fr = []
    for f in range(d30.F_HIT - 20, d30.F_HIT + 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        fr.append(im)
    rest = np.median(np.stack(fr[:16]), axis=0).astype(np.uint8)
    bc = s.in_crop(s.ball)
    row = dict(key=k, drill=s.drill, position=s.position, mm=s.mm, r_pub=s.r)
    try:
        m = outline.fit(rest, bc[0], bc[1], s.r, skip=(135.0, 235.0))
        chk = outline.check(fr[-1], m, skip=(135.0, 235.0))
        row.update(dx=m["cx"] - bc[0], dy=m["cy"] - bc[1], r_fit=m["r"], top=m["top"] - (bc[1] - s.r), bottom=m["bottom"] - (bc[1] + s.r),
                   out_med=chk["median"], out_p90=chk["p90"])
    except Exception as e:  # noqa: BLE001
        row["err"] = str(e)[:80]
    if s.line is not None:
        (x0, y0), (x1, y1) = s.line
        cx, cy = s.crop_xy
        a = (y1 - y0) / (x1 - x0)
        b = (y0 - cy) - a * (x0 - cx)
        hx = s.surface_hit()[0] - cx
        q = outline.check_line(fr[-1], a, b, hx - 200, hx - 40, 6.5)
        row.update(line_n=q["n"], line_med=q["median"])
    rows.append(row)
json.dump(rows, open("cache/survey30.json", "w"), indent=1)
ok = [r for r in rows if "dy" in r]
dy = np.array([r["dy"] * r["mm"] for r in ok]); dr = np.array([(r["r_fit"] - r["r_pub"]) * r["mm"] for r in ok])
print("shots", len(rows), "fitted", len(ok))
print("outline centre below the published centre (mm): mean %.2f sd %.2f median %.2f min %.2f max %.2f" % (dy.mean(), dy.std(), np.median(dy), dy.min(), dy.max()))
print("radius fit - published (mm): mean %.2f sd %.2f" % (dr.mean(), dr.std()))
print("top edge fit - published (px): median %.2f ; bottom edge: median %.2f" % (np.median([r["top"] for r in ok]), np.median([r["bottom"] for r in ok])))
print("outline check median px: median %.2f max %.2f" % (np.median([r["out_med"] for r in ok]), np.max([r["out_med"] for r in ok])))
ln = np.array([r["line_med"] for r in rows if np.isfinite(r.get("line_med", np.nan))])
print("cue line vs shaft (px, + = line above the shaft's middle?): n %d median %.2f sd %.2f max |.| %.2f" % (len(ln), np.median(ln), ln.std(), np.abs(ln).max()))
for d in ("F2", "F4"):
    sel = [r for r in ok if r["drill"] == d]
    print(d, "dy mm mean %.2f sd %.2f" % (np.mean([r["dy"] * r["mm"] for r in sel]), np.std([r["dy"] * r["mm"] for r in sel])))
