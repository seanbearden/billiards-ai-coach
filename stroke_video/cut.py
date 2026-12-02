"""Front (aiming-line) view of a cut shot. Usage: python cut.py <clip> <out.npz> [debug prefix]
Pass 1 (every frame, quarter size): cue-ball and object-ball blobs -> shot frame and collision frame.
Pass 2 (full size, last 1.5 s before contact to collision): ball circles and the shaft line above the cue ball."""
import sys, cv2, numpy as np
import collision
def blobs(hsv, kind, ymin=0):
    H, S, V = cv2.split(hsv)
    m = ((S < 75) & (V > 165)) if kind == 'cb' else ((H >= 12) & (H <= 30) & (S > 140) & (V > 120))
    m = m.astype(np.uint8); m[:ymin] = 0
    k = 3 if kind == 'ob' else (9 if m.shape[0] < 600 else 41)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    best = None
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if a < 60 or not (0.6 < w / h < 1.6): continue
        cnt = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
        hull = cv2.convexHull(cnt); ha = cv2.contourArea(hull)
        if ha < 60 or a / ha < 0.75: continue
        (ex, ey), er = cv2.minEnclosingCircle(hull)
        if ha / (np.pi * er * er) < 0.72: continue
        M = cv2.moments(hull)
        if best is None or ha > best[3]: best = (M['m10'] / M['m00'], M['m01'] / M['m00'], np.sqrt(ha / np.pi), ha, x, y, w, h)
    return best
clip, outp = sys.argv[1], sys.argv[2]; dbg = sys.argv[3] if len(sys.argv) > 3 else None
cap = cv2.VideoCapture(clip); N = int(cap.get(7)); CB = np.full((N, 3), np.nan); OB = np.full((N, 3), np.nan)
for i in range(N):
    ok, fr = cap.read()
    if not ok: break
    q = cv2.cvtColor(cv2.resize(fr, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    b = blobs(q, 'cb', 150); o = blobs(q, 'ob', 150)
    if b: CB[i] = [4 * b[0], 4 * b[1], 4 * b[2]]
    if o: OB[i] = [4 * o[0], 4 * o[1], 4 * o[2]]
# collision: the first frame from which the object ball moves away from its rest position (the rule, and why it works
# on pairs of frames, is in collision.py)
coll, ob0, rest_px = collision.find(OB)
if coll is None:
    np.savez(outp.replace('.npz', '.noshot.npz'), CB=CB, OB=OB)       # the first-pass tracks, to look at what happened
    sys.exit(f"{clip.split('/')[-1]} NO SHOT: the object ball never leaves its rest position (rule in collision.py)")
# pass 2
f0 = coll - 480; cap.set(1, f0); n2 = coll + 24 - f0
cb = np.full((n2, 3), np.nan); ob = np.full((n2, 3), np.nan); ln = np.full((n2, 4), np.nan)  # line: slope dx/dy, intercept, y range
cb0 = np.nanmedian(CB[coll - 480:coll - 80], 0)
for j in range(n2):
    ok, fr = cap.read()
    if not ok: break
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    b = blobs(hsv, 'cb', 500); o = blobs(hsv, 'ob', 500)
    if b: cb[j] = b[:3]
    if o: ob[j] = o[:3]
    if True:
        bx, by, r = cb0
        y1 = int(by - r - 6); y0 = max(0, int(by - r - 260)); x0 = int(bx - 220); x1 = int(bx + 220)
        H, S, V = cv2.split(hsv[y0:y1, max(0, x0):x1])
        wood = ((H >= 8) & (H <= 34) & (S >= 35) & (S <= 185) & (V >= 150)) | ((S < 60) & (V > 190))
        pts = []
        for yy in range(wood.shape[0]):
            xs = np.where(wood[yy])[0]
            if xs.size < 6: continue
            sp = np.split(xs, np.where(np.diff(xs) > 2)[0] + 1)
            sp = [s for s in sp if 8 <= len(s) <= 48]
            if not sp: continue
            # the run nearest the previous row's centre (start from the row nearest the ball)
            pts.append((yy + y0, [(s[0] + s[-1]) / 2 + max(0, x0) for s in sp]))
        if len(pts) > 25:
            # walk up from the ball end, following the nearest run
            pts = pts[::-1]; cur = min(pts[0][1], key=lambda v: abs(v - bx)); P = []
            for yy, cands in pts:
                v = min(cands, key=lambda q: abs(q - cur))
                if abs(v - cur) < 6: P.append((yy, v)); cur = v
            P = np.array(P)
            if len(P) > 25:
                p = np.polyfit(P[:, 0], P[:, 1], 1); res = P[:, 1] - np.polyval(p, P[:, 0]); g = np.abs(res) < 2.5
                if g.sum() > 20: p = np.polyfit(P[g, 0], P[g, 1], 1); ln[j] = [p[0], p[1], P[g, 0].min(), P[g, 0].max()]
    if dbg and (j in (60, 300) or f0 + j == coll - 1 or f0 + j == coll + 6):
        v = fr.copy()
        for q, col in ((cb[j], (0, 0, 255)), (ob[j], (255, 0, 0))):
            if np.isfinite(q[0]): cv2.circle(v, (int(q[0]), int(q[1])), int(q[2]), col, 2)
        if np.isfinite(ln[j, 0]):
            for yy in (int(ln[j, 2]), int(ln[j, 3] + 150)): pass
            cv2.line(v, (int(np.polyval(ln[j, :2], ln[j, 2])), int(ln[j, 2])), (int(np.polyval(ln[j, :2], ln[j, 3] + 120)), int(ln[j, 3] + 120)), (0, 255, 255), 2)
        cv2.imwrite(f'{dbg}_{j}.jpg', cv2.resize(v[400:], None, fx=0.5, fy=0.5))
rest = np.nanmedian(cb[:300], 0); dd = np.hypot(cb[:, 0] - rest[0], cb[:, 1] - rest[1]); c = None
for j in range(n2 - 30, 100, -1):
    if np.isfinite(dd[j]) and dd[j] < 2.5: c = f0 + j + 1; break
np.savez(outp, CB=CB, OB=OB, c=c, coll=coll, rest=rest, f0=f0, cb=cb, ob=ob, ln=ln)
print(clip.split('/')[-1], 'N', N, 'contact', c, round(c / 240, 3), 'collision', coll, 'dt ms', round((coll - c) / 240 * 1000), 'line frames', int(np.isfinite(ln[:, 0]).sum()), 'cb r', np.round(rest, 1), 'ob', np.round(ob0, 1), 'ob rest px', rest_px)
