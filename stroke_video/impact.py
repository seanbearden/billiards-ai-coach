"""Cue speed through impact by equivalent-time sampling.

Every clip samples the cue (rear tape band) every 4.17 ms, but the impact falls at a random phase inside a frame and the
sub-frame impact time is known from the ball's leading edge. Pooling all shots on a clock that starts at impact gives a
dense picture of cue position against time, far finer than one frame.
"""
import json
import numpy as np
import routine2 as R2

M = R2.meta()
R = {(r["block"], r["n"]): r for r in json.load(open("out/routine.json"))}
pts = []  # (block, n, t_ms, xi_ms, v_pre)
per = []
for key, r in R.items():
    if "err" in r:
        continue
    b, n = key
    m = M[key]
    c = int(m["c"])
    bx, by, rr = m["ball"]
    d = np.load(f"out/stop-{n}.npz" if b == "stop" else f"out/{b}/{n}.npz")
    tip, bnd, a0 = R2.sources(d, c, bx, rr)
    sub = r["sub"]
    k = np.arange(c - 14, c + 16)
    k = k[(k >= 0) & (k < len(bnd))]
    x = bnd[k] * m["mm"]
    t = (k - sub) / 240 * 1000
    pre = (t < -0.3) & (t > -26) & np.isfinite(x)
    post = (t > 0.3) & np.isfinite(x)
    if pre.sum() < 5 or post.sum() < 6 or abs(sub - c) > 1.2:
        continue
    p = np.polyfit(t[pre], x[pre], 2)  # mm vs ms
    v0 = p[1]  # mm/ms = m/s at t=0
    x0 = p[2]
    if not (0.8 < v0 < 6):
        continue
    xi = (x - x0) / v0
    for tt, xx in zip(t, xi):
        if np.isfinite(xx):
            pts.append((b, n, float(tt), float(xx), float(v0)))
    per.append(dict(block=b, n=n, v0=float(v0), vb=m["v"], a0=float(2 * p[0] * 1000)))
P = np.array([(t, x) for _, _, t, x, _ in pts])
print("shots", len(per), "points", len(P))
json.dump(dict(pts=[(b, n, round(t, 2), round(x, 3)) for b, n, t, x, _ in pts], per=per), open("out/impact.json", "w"))
# binned medians
edges = np.arange(-24, 60.1, 2.0)
for a, e in zip(edges[:-1], edges[1:]):
    g = (P[:, 0] >= a) & (P[:, 0] < e)
    if g.sum() > 4:
        res = P[g, 1] - P[g, 0]
        print(f"{a:6.1f}..{e:5.1f} n {g.sum():3d} xi-t median {np.median(res):7.2f} ms  iqr {np.subtract(*np.percentile(res, [75, 25])):.2f}")
# model: free flight after impact with speed ratio rho0, relaxing to rho1 with time constant tau, impact at t0
from scipy.optimize import least_squares
post = (P[:, 0] > -20)
def model(par, t):
    t0, rho0, rho1, tau = par
    s = np.clip(t - t0, 0, None)
    # v/v0 = rho1 - (rho1 - rho0) exp(-s/tau)  ->  xi = t (pre) ; t0 + rho1 s - (rho1-rho0) tau (1-exp(-s/tau))
    return np.where(t < t0, t, t0 + rho1 * s - (rho1 - rho0) * tau * (1 - np.exp(-s / tau)))
def resid(par):
    return model(par, P[post, 0]) - P[post, 1]
best = None
for tau0 in (2, 5, 10, 20):
    sol = least_squares(resid, [0.0, 0.6, 0.85, tau0], bounds=([-3, 0.2, 0.3, 0.3], [3, 1.0, 1.2, 80]), loss="soft_l1", f_scale=0.5)
    if best is None or sol.cost < best.cost:
        best = sol
print("fit t0 %.2f ms, rho0 %.3f, rho1 %.3f, tau %.1f ms, rms %.2f ms" % (*best.x, np.sqrt(np.mean(resid(best.x) ** 2))))
