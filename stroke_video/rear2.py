"""Rear view, pass 2: contact time from audio, foot placement repeatability by template matching against clip 4,
and the grip-hand / forearm track extended through the follow-through. Writes out/rear2.json and out/rear2/{n}.npy."""
import json, os, subprocess
import cv2, numpy as np
import rear

import paths
clips = paths.clips("rear")
os.makedirs("out/rear2", exist_ok=True)


def audio_env(f):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-map", "0:a:0", "-ac", "1", "-ar", "48000", "-f", "f32le", "-"], capture_output=True).stdout
    x = np.diff(np.frombuffer(raw, np.float32), prepend=0)
    return np.convolve(x ** 2, np.ones(96) / 96, "same")


def clicks(f):
    """Tip click, ball click (cue ball on the 1 ball) and the click after it (1 ball on the 2 ball at the foot cushion).
    The ball click is the loud onset that has a quieter onset 0.10-0.20 s before it and, when it can be heard, another
    0.25-0.55 s after it."""
    e = audio_env(f)
    e2 = e.copy()
    cand = []
    for _ in range(12):
        k = int(np.argmax(e2))
        cand.append((k, float(e2[k])))
        e2[max(0, k - 2400):k + 2400] = 0
    best, score = None, -1.0
    for kb, ab in cand:
        a, b = kb - int(0.20 * 48000), kb - int(0.10 * 48000)
        if a < 48000:
            continue
        kt = a + int(np.argmax(e[a:b]))
        noise = np.median(e[kb - int(1.2 * 48000):kb - int(0.25 * 48000)])
        if e[kt] < 15 * noise or e[kt] < 0.03 * ab:
            continue
        p0, p1 = kb + int(0.25 * 48000), min(len(e), kb + int(0.55 * 48000))
        has_p = p1 > p0 and e[p0:p1].max() > 0.1 * ab
        sc = ab * (3.0 if has_p else 1.0)
        if sc > score:
            best, score = (kt / 48000, kb / 48000, float(e[kt] / ab), bool(has_p)), sc
    return best


REF = 2
ANCH = dict(leg=(670, 1050, 790, 1120), rail=(880, 690, 1040, 760), apron=(700, 800, 860, 900))


def addr_frame(n, c):
    cap = cv2.VideoCapture(clips[n - 1])
    fr = []
    for k in range(c - 330, c - 250, 16):
        cap.set(1, k)
        ok, f = cap.read()
        fr.append(f)
    return np.median(np.stack(fr), 0).astype(np.uint8)


res = []
C = {}
for n in range(1, 11):
    cl = clicks(clips[n - 1])
    fps = cv2.VideoCapture(clips[n - 1]).get(5)
    C[n] = (int(round(cl[0] * fps)), cl)
    print(n, "tip click", round(cl[0], 3), "ball click", round(cl[1], 3), "gap", round(cl[1] - cl[0], 3), "rel amp", round(cl[2], 3), "third click", cl[3])
ref = addr_frame(REF, C[REF][0])
cv2.imwrite("out/rear2/ref_addr.png", ref)
refg = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
for n in range(1, 11):
    c = C[n][0]
    A = addr_frame(n, c)
    cv2.imwrite(f"out/rear2/addr{n}.jpg", A, [cv2.IMWRITE_JPEG_QUALITY, 88])
    g = cv2.cvtColor(A, cv2.COLOR_BGR2GRAY)
    rec = dict(n=n, c=c, t_tip=C[n][1][0], t_ball=C[n][1][1], has_third=C[n][1][3])
    for name, (x0, y0, x1, y1) in ANCH.items():
        tpl = refg[y0:y1, x0:x1]
        m = 50
        r = cv2.matchTemplate(g[y0 - m:y1 + m, x0 - m:x1 + m], tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(r)
        rec["a_" + name] = (float(loc[0] - m), float(loc[1] - m), float(mx))
    hsv = cv2.cvtColor(A, cv2.COLOR_BGR2HSV)
    msk = ((hsv[:, :, 2] > 158) & (hsv[:, :, 1] < 75)).astype(np.uint8)
    msk[:1150] = 0
    msk[:1260, 480:] = 0
    msk[:, 820:] = 0
    msk = cv2.morphologyEx(msk, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    msk = cv2.morphologyEx(msk, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    nl, lab, st, cen = cv2.connectedComponentsWithStats(msk)
    comps = sorted([(int(st[j, 4]), j) for j in range(1, nl) if st[j, 4] > 3000], reverse=True)[:2]
    comps = sorted(comps, key=lambda z: -cen[z[1]][1])
    for nm, (area, j) in zip(("rear", "front"), comps):
        x, y, w, h = st[j, :4]
        ys, xs = np.nonzero(lab == j)
        rec[nm + "_foot"] = dict(area=area, x0=int(x), x1=int(x + w), y0=int(y), y1=int(y + h), cx=float(cen[j][0]), cy=float(cen[j][1]),
                                 bottom=float(np.percentile(ys, 99)), heel_x=float(np.percentile(xs, 1)), toe_x=float(np.percentile(xs, 99)))
    # hand / forearm track through the follow-through
    cap = cv2.VideoCapture(clips[n - 1])
    f0 = c - 360
    cap.set(1, f0)
    R = np.full((660, len(rear.KEYS)), np.nan)
    for i in range(660):
        ok, fr = cap.read()
        if not ok:
            break
        o = rear.measure(fr)
        if o:
            R[i] = [o[k] for k in rear.KEYS]
    np.save(f"out/rear2/{n}.npy", R)
    rec["ok_frames"] = int(np.isfinite(R[:, 0]).sum())
    res.append(rec)
    print(n, rec.get("a_leg"), rec.get("a_rail"), {k: rec.get(k, {}).get("cx") for k in ("rear_foot", "front_foot")}, rec["ok_frames"])
json.dump(res, open("out/rear2.json", "w"))
