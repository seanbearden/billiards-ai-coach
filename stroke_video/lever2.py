"""Same-frame check of the bridge lever: tip rise, band drop, cue straightness and pivot residual near contact.

The first lever fit compared the tip rise extrapolated to the contact instant with the band drop taken as the median of the
three frames before contact (about 8 ms earlier). The cue is still pitching then, so the band drop was under-read. Here both
are taken on the same frames.
"""
import json
import numpy as np
from scipy import stats
import routine2 as R2

M = R2.meta()
RJ = {(r["block"], r["n"]): r for r in json.load(open("out/routine.json"))}
SE = {(s["block"], s["n"]): s for s in json.load(open("out/side_extra.json"))}
rows = []
for key, r in RJ.items():
    if "err" in r or not r.get("ok"):
        continue
    se = SE.get(key, {})
    if not se.get("ok") or se.get("band_to_piv") is None or se.get("bridge_to_ball") is None:
        continue
    b, n = key
    m = M[key]
    c, mm = int(m["c"]), m["mm"]
    bx, by, rr = m["ball"]
    d = np.load(f"out/stop-{n}.npz" if b == "stop" else f"out/{b}/{n}.npz")
    L, B = d["line"].astype(float), d["band"].astype(float)
    ks = c + r["k_start"]
    sset = slice(max(0, ks - 12), ks + 1)
    a0, b0 = np.nanmedian(L[sset, 0]), np.nanmedian(L[sset, 1])
    h = (L[:, 0] * bx + L[:, 1] - by) * mm                    # mm below centre, every frame
    off_set = -(B[:, 1] - (a0 * B[:, 0] + b0)) * mm           # band above the set line (mm, up +)
    off_cur = -(B[:, 1] - (L[:, 0] * B[:, 0] + L[:, 1])) * mm  # band above the current shaft line
    h0, o0, e0 = np.nanmedian(h[sset]), np.nanmedian(off_set[sset]), np.nanmedian(off_cur[sset])
    last = slice(c - 3, c)
    if not (np.isfinite(h[last]).any() and np.isfinite(off_set[last]).any()):
        continue
    rise = h0 - np.nanmedian(h[last])
    drop = o0 - np.nanmedian(off_set[last])
    bend = np.nanmedian(off_cur[last]) - e0
    # pivot fit on frames up to 42 ms before contact, residual on the last three frames
    k = np.arange(max(0, ks - 10), c - 10)
    a, hh = L[k, 0], h[k]
    g = np.isfinite(a) & np.isfinite(hh)
    g &= np.abs(a - np.nanmedian(a[g])) < 0.06
    res_c = np.nan
    if g.sum() > 30 and np.ptp(a[g]) > 0.008:
        pp = np.polyfit(a[g], hh[g], 1)
        rs = hh[g] - np.polyval(pp, a[g])
        keep = np.abs(rs) < 2.5 * max(rs.std(), 0.05 * mm)
        pp = np.polyfit(a[g][keep], hh[g][keep], 1)
        res_c = float(np.nanmedian(h[last] - np.polyval(pp, L[last, 0])))
        Dfit = float(pp[0])
    else:
        Dfit = np.nan
    rows.append(dict(block=b, n=n, rise=float(rise), drop=float(drop), bend=float(bend), res_c=res_c, D=Dfit,
                     geo=se["bridge_to_ball"] / se["band_to_piv"], rise_old=-se.get("rise") if se.get("rise") is not None else np.nan,
                     drop_old=-se["butt_con"] if se.get("butt_con") is not None else np.nan, L=se["band_to_piv"]))

X = np.array([(q["drop"], q["rise"], q["geo"], q["bend"], q["res_c"], q["rise_old"], q["drop_old"]) for q in rows])
print("n", len(rows))
lr = stats.linregress(X[:, 0], X[:, 1])
print("same-frame: rise = %.3f (se %.3f) x drop + %.2f, r %.3f" % (lr.slope, lr.stderr, lr.intercept, lr.rvalue))
g = np.isfinite(X[:, 5]) & np.isfinite(X[:, 6])
lo = stats.linregress(X[g, 6], X[g, 5])
print("old: rise = %.3f (se %.3f) x drop + %.2f, r %.3f, n %d" % (lo.slope, lo.stderr, lo.intercept, lo.rvalue, g.sum()))
print("geo median %.3f IQR %s" % (np.median(X[:, 2]), np.round(np.percentile(X[:, 2], [25, 75]), 3)))
# through-origin slope and errors-in-variables (Deming, equal error variance)
print("through origin: %.3f" % (np.sum(X[:, 0] * X[:, 1]) / np.sum(X[:, 0] ** 2)))
sxx, syy, sxy = np.var(X[:, 0], ddof=1), np.var(X[:, 1], ddof=1), np.cov(X[:, 0], X[:, 1])[0, 1]
for lam in (1.0, 0.17):
    dem = (syy - lam * sxx + np.sqrt((syy - lam * sxx) ** 2 + 4 * lam * sxy**2)) / (2 * sxy)
    print("Deming slope (var ratio %.2f): %.3f" % (lam, dem))
print("bend (band vs current shaft line, contact minus set): mean %.2f sd %.2f median %.2f" % (np.nanmean(X[:, 3]), np.nanstd(X[:, 3], ddof=1), np.nanmedian(X[:, 3])))
print("pivot residual at last 3 frames: mean %.2f sd %.2f median %.2f n %d; t-test p %.3g" % (np.nanmean(X[:, 4]), np.nanstd(X[:, 4], ddof=1), np.nanmedian(X[:, 4]), np.isfinite(X[:, 4]).sum(), stats.ttest_1samp(X[np.isfinite(X[:, 4]), 4], 0).pvalue))
print("mean rise same-frame %.2f vs at contact %.2f ; mean drop same-frame %.2f vs old %.2f" % (X[:, 1].mean(), np.nanmean(X[:, 5]), X[:, 0].mean(), np.nanmean(X[:, 6])))
for b in R2.BLOCKS:
    q = [r for r in rows if r["block"] == b]
    if not q:
        continue
    A = np.array([(r["drop"], r["rise"], r["geo"], r["bend"], r["res_c"], r["D"]) for r in q])
    print("%-8s n %2d  rise %5.2f  drop %5.2f  rise/drop %.2f  geo %.2f  bend %5.2f  res_c %5.2f (sd %.2f)  D %.0f" % (b, len(q), A[:, 1].mean(), A[:, 0].mean(), A[:, 1].mean() / A[:, 0].mean(), np.median(A[:, 2]), np.nanmean(A[:, 3]), np.nanmean(A[:, 4]), np.nanstd(A[:, 4], ddof=1), np.nanmedian(A[:, 5])))
json.dump(rows, open("out/lever2.json", "w"))
