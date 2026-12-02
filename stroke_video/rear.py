"""Rear view: forearm line and grip hand from skin segmentation. Usage: python rear.py <clip> <contact_s> <out.npy> [debug.jpg]"""
import sys, cv2, numpy as np
X0, X1, Y0, Y1 = 200, 800, 250, 1250
def measure(fr, dbg=False):
    roi = fr[Y0:Y1, X0:X1]; hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV); H, S, V = cv2.split(hsv)
    m = ((H <= 22) & (S >= 45) & (S <= 190) & (V >= 105)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2: return None
    k = 1 + int(np.argmax(st[1:, 4])); b = (lab == k)
    ys = np.where(b.any(1))[0]; top = ys[0]
    rows = []; 
    for y in range(top, min(top + 700, b.shape[0])):
        xs = np.where(b[y])[0]
        if xs.size < 8: break
        # longest run
        sp = np.split(xs, np.where(np.diff(xs) > 3)[0] + 1); r = max(sp, key=len)
        rows.append((y, r[0], r[-1]))
    rows = np.array(rows, float)
    if len(rows) < 150: return None
    w = rows[:, 2] - rows[:, 1]; cx = (rows[:, 1] + rows[:, 2]) / 2
    # wrist: narrowest row in the lower 60% of the blob
    lo = int(len(rows) * 0.45); wi = lo + int(np.argmin(np.convolve(w, np.ones(9) / 9, 'same')[lo:len(rows) - 20]))
    L = wi  # forearm rows: top..wrist
    a, bb = int(L * 0.30), int(L * 0.90)
    p = np.polyfit(rows[a:bb, 0], cx[a:bb], 1)
    hand = rows[wi:]; hx = float(np.average((hand[:, 1] + hand[:, 2]) / 2, weights=hand[:, 2] - hand[:, 1])); hy = float(hand[:, 0].mean())
    # elbow point: centre of the blob 12% of forearm length below its top
    e = int(L * 0.12); out = dict(tilt=float(np.degrees(np.arctan(p[0]))), ex=cx[e] + X0, ey=rows[e, 0] + Y0, topy=top + Y0, wx=cx[wi] + X0, wy=rows[wi, 0] + Y0, hx=hx + X0, hy=hy + Y0, p0=p[0], p1=p[1], ww=float(w[wi]), fw=float(np.median(w[a:bb])), bot=rows[-1, 0] + Y0)
    if dbg: out['mask'] = b; out['rows'] = rows
    return out
KEYS = ['tilt', 'ex', 'ey', 'topy', 'wx', 'wy', 'hx', 'hy', 'ww', 'fw', 'bot']
if __name__ == '__main__':
    clip, tc, outp = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    cap = cv2.VideoCapture(clip); fps = cap.get(5); c = int(round(tc * fps)); f0 = c - 360; cap.set(1, f0)
    R = np.full((420, len(KEYS)), np.nan)
    for i in range(420):
        ok, fr = cap.read()
        if not ok: break
        o = measure(fr, dbg=(len(sys.argv) > 4 and i in (60, 360)))
        if o:
            R[i] = [o[k] for k in KEYS]
            if 'mask' in o:
                v = fr.copy(); roi = v[Y0:Y1, X0:X1]; roi[o['mask']] = (0.5 * roi[o['mask']] + np.array([0, 127, 0])).astype(np.uint8)
                ya, yb = o['topy'], o['wy']; pt = lambda y: (int(np.polyval([o['p0'], o['p1']], y - Y0) + X0), int(y))
                cv2.line(v, pt(ya), pt(yb), (0, 255, 255), 3); cv2.circle(v, (int(o['wx']), int(o['wy'])), 10, (0, 0, 255), -1); cv2.circle(v, (int(o['hx']), int(o['hy'])), 10, (255, 0, 0), -1); cv2.circle(v, (int(o['ex']), int(o['ey'])), 10, (255, 255, 255), -1)
                cv2.imwrite(sys.argv[4].replace('.jpg', f'_{i}.jpg'), cv2.resize(v[200:1300], None, fx=0.5, fy=0.5))
    np.save(outp, R); print(clip.split('/')[-1], 'ok frames', int(np.isfinite(R[:, 0]).sum()), 'tilt addr', np.round(np.nanmedian(R[0:80, 0]), 1), 'contact', np.round(np.nanmedian(R[352:360, 0]), 1))
