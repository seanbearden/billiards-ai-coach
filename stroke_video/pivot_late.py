"""How well the cue lines hold one point: early part of the stroke (fit) against the last 40 ms before contact (held out).

Writes out/pivot_late.json. Also prints, without saving it, the same test with nothing taken after the hit: the last
three frames before the contact time, and the line through the last eight of them read at the contact time
(contact_height.py), each against where the pivot says the cue's line should be."""
import json
import numpy as np
from scipy import stats
import contact_height as CH
import paths
import routine2 as R2

M = R2.meta()
RJ = {(r["block"], r["n"]): r for r in json.load(open("out/routine.json"))}
SE = {(s["block"], s["n"]): s for s in json.load(open("out/side_extra.json"))}
CS = {(q.block, q.n): q.cs for q in CH.saved_shots(paths.OUT)}
rows = []
before = {}                                    # printed only: the test on frames taken before the contact time
for key, r in RJ.items():
    if "err" in r or not r.get("ok") or not SE.get(key, {}).get("ok"):
        continue
    b, n = key
    m = M[key]
    c, mm = int(m["c"]), m["mm"]
    bx, by, rr = m["ball"]
    d = np.load(f"out/stop-{n}.npz" if b == "stop" else f"out/{b}/{n}.npz")
    L = d["line"].astype(float)
    ks = c + r["k_start"]
    h = (L[:, 0] * bx + L[:, 1] - by) * mm
    k = np.arange(max(0, ks - 10), c - 10)
    a, hh = L[k, 0], h[k]
    g = np.isfinite(a) & np.isfinite(hh)
    if g.sum() < 30:
        continue
    g &= np.abs(a - np.nanmedian(a[g])) < 0.06
    if np.ptp(a[g]) < 0.008:
        continue
    a, hh = a[g], hh[g]
    n0 = len(a)
    for _ in range(3):
        pp = np.polyfit(a, hh, 1)
        rs = hh - np.polyval(pp, a)
        keep = np.abs(rs) < 2.5 * max(rs.std(), 0.05 * mm)
        if keep.all():
            break
        a, hh = a[keep], hh[keep]
    pp = np.polyfit(a, hh, 1)
    rs = hh - np.polyval(pp, a)
    kl = np.arange(c - 9, c)
    rl = h[kl] - np.polyval(pp, L[kl, 0])
    last3 = float(np.nanmedian(rl[-3:]))
    da = float(np.nanmedian(L[c - 3:c, 0]) - np.nanmedian(L[max(0, ks - 12):ks + 1, 0]))
    kb = CH.last_frame_before(CS[key]) - np.arange(3)
    kk = CH.frames_before(h, c, CS[key])
    at = None
    if len(kk) >= CH.MIN_FRAMES:
        (sh, lh), (sa, la) = CH.theil_sen(kk.astype(float), h[kk]), CH.theil_sen(kk.astype(float), L[kk, 0])
        at = float(sh * CS[key] + lh - np.polyval(pp, sa * CS[key] + la))
    before[key] = (float(np.nanmedian(h[kb] - np.polyval(pp, L[kb, 0]))), at)
    rows.append(dict(block=b, n=n, sd=float(rs.std()), kept=len(a), n0=n0, late_mean=float(np.nanmean(rl)), late_max=float(np.nanmax(np.abs(rl))), last3=last3, D=float(pp[0]), da=da))
json.dump(rows, open("out/pivot_late.json", "w"))
A = lambda f, q: np.array([x[f] for x in q])
print("shots", len(rows), "frames kept", int(A("kept", rows).sum()), "of", int(A("n0", rows).sum()))
print("early SD: median %.2f, IQR %s, max %.2f" % (np.median(A("sd", rows)), np.round(np.percentile(A("sd", rows), [25, 75]), 2), A("sd", rows).max()))
l3 = A("last3", rows)
print("last three frames: mean %.2f, SD %.2f, median %.2f, |.|<1 mm on %d of %d, |.|<2 on %d; median |.| %.2f" % (l3.mean(), l3.std(ddof=1), np.median(l3), (np.abs(l3) < 1).sum(), len(l3), (np.abs(l3) < 2).sum(), np.median(np.abs(l3))))
print("late max |res| median %.2f, 90th pct %.2f" % (np.median(A("late_max", rows)), np.percentile(A("late_max", rows), 90)))
for b in R2.BLOCKS:
    q = [x for x in rows if x["block"] == b]
    if not q:
        continue
    l = A("last3", q)
    t = stats.ttest_1samp(l, 0)
    print("%-8s n %2d  early SD med %.2f  last3 mean %+.2f sd %.2f (p %.3g)  positive %d  D med %.0f  slope change %.2f deg  kept %.0f%%" % (b, len(q), np.median(A("sd", q)), l.mean(), l.std(ddof=1), t.pvalue, (l > 0).sum(), np.median(A("D", q)), np.degrees(np.median(A("da", q))), 100 * A("kept", q).sum() / A("n0", q).sum()))
    print("         ", np.round(l, 2))
print("\nwith nothing taken after the hit (mm, + = the cue's line lower than the pivot says): last three frames before the contact time, "
      "and the line through the last eight read at the contact time")
for b in R2.BLOCKS:
    q = [x for x in rows if x["block"] == b]
    if not q:
        continue
    l3 = np.array([before[(b, x["n"])][0] for x in q])
    at = np.array([before[(b, x["n"])][1] for x in q if before[(b, x["n"])][1] is not None])
    print("%-8s n %2d  last three as saved %+.2f  before the hit %+.2f (sd %.2f, largest change on a shot %.2f)   at the contact time %+.2f (sd %.2f, p %.3g, n %d)" % (
        b, len(q), A("last3", q).mean(), l3.mean(), l3.std(ddof=1), np.abs(l3 - A("last3", q)).max(), at.mean(), at.std(ddof=1), stats.ttest_1samp(at, 0).pvalue, len(at)))
    print("         ", ", ".join("%d: %+.1f" % (x["n"], before[(b, x["n"])][1]) for x in q if before[(b, x["n"])][1] is not None))
