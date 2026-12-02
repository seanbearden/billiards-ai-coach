"""Grip hand, side views: what the hand does on the cue, measured in the cue's own frame.

Every frame of the final stroke is turned so the cue is level. A hand clamped to the cue would not move at all against
the cue's own markings (sleeve pattern, wrap ends, tape band), so the hand is measured against those and not against
the picture. Per frame this stores:
  prof        colour of the cue along its axis (a strip just under the axis): the cue's own markings, with the fingers
              on top of them. grip_sum.py lines these profiles up to get the cue's position along its axis.
  xr, xf      rear and front edge of the fingers on the cue's axis (px along the cue line)
  mid, wid    middle and width of the bare skin (hand, wrist, forearm) at each height above the cue axis
The forearm and hand directions are worked out from that outline in grip_sum.py. No pose or hand model is used.

Usage: python grip.py run [block ...]                       -> out/grip/<block>_<n>.npz
       python grip.py show <block> <n> <frame offsets> <out.png>   check picture for single frames
"""
import json
import sys

import cv2
import numpy as np

import paths
import routine2 as R2

J = {(j[0], j[1]): j for j in paths.side_jobs()}
RJ = {(r["block"], r["n"]): r for r in json.load(open("out/routine.json"))}
META = R2.meta()
H0, H1 = -60, 340            # strip rows: 60 px below the cue axis to 340 px above it
WS = 1250                    # strip width (px along the cue line from the picture's left edge)
HS = np.arange(8, H1 - 4)    # heights above the axis at which the outline is stored


def cue_lines(L, win=2):
    """Slope and intercept of the tracked cue line for every frame: wild fits dropped (slope more than 0.03 from the
    41-frame running median), then a 5-frame median, gaps filled by interpolation."""
    n = len(L)
    L = np.array(L[:, :2], dtype=np.float64)
    ok = np.isfinite(L[:, 0])
    for k in np.flatnonzero(ok):
        seg = L[max(0, k - 20):k + 21, 0]
        seg = seg[np.isfinite(seg)]
        if len(seg) >= 5 and abs(L[k, 0] - np.median(seg)) > 0.03:
            ok[k] = False
    L[~ok] = np.nan
    out = np.full((n, 2), np.nan)
    for k in range(n):
        seg = L[max(0, k - win):k + win + 1]
        seg = seg[np.isfinite(seg[:, 0])]
        if len(seg):
            out[k] = np.median(seg[:, 0]), np.median(seg[:, 1])
    ok = np.isfinite(out[:, 0])
    if ok.sum() > 10:
        idx = np.arange(n)
        for j in (0, 1):
            out[:, j] = np.interp(idx, idx[ok], out[ok, j])
    return out


def cue_line(L, k, win=2):
    return tuple(cue_lines(L[max(0, k - 40):k + 41], win)[min(k, 40)])


def strip(fr, a, b):
    """The picture turned about (0, b) so the cue line is level; column = distance along the line, row = H1 - height."""
    th = np.degrees(np.arctan(a))
    M = cv2.getRotationMatrix2D((0.0, float(b)), th, 1.0)
    M[1, 2] += H1 - b
    return cv2.warpAffine(fr, M, (WS, H1 - H0), flags=cv2.INTER_LINEAR)


def masks(C):
    hsv = cv2.cvtColor(C, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(np.int16), hsv[..., 1].astype(np.int16), hsv[..., 2].astype(np.int16)
    warm = (h <= 24) | (h >= 175)
    skin = warm & (((s >= 70) & (v >= 45)) | ((s >= 50) & (v >= 120))) & (s <= 215)
    return skin, v.astype(np.float32), h, s


def runs_of(m, min_len=1):
    out, start = [], None
    for i, v in enumerate(np.r_[m, False]):
        if v and start is None:
            start = i
        if not v and start is not None:
            if i - start >= min_len:
                out.append((start, i - 1))
            start = None
    return out


def half_cross(p, i0, rising, span=9):
    """Sub-pixel position near i0 where profile p crosses half-way between its two plateaus."""
    a_, b_ = max(0, i0 - span), min(len(p) - 1, i0 + span)
    seg = p[a_:b_ + 1]
    lo, hi = np.percentile(seg, 10), np.percentile(seg, 90)
    if hi - lo < 25:
        return np.nan
    lvl = (lo + hi) / 2
    idx = np.where((seg[:-1] < lvl) & (seg[1:] >= lvl))[0] if rising else np.where((seg[:-1] >= lvl) & (seg[1:] < lvl))[0]
    if len(idx) == 0:
        return np.nan
    i = idx[np.argmin(np.abs(idx + a_ - i0))]
    return a_ + i + (lvl - seg[i]) / (seg[i + 1] - seg[i])


def blue_blobs(C, K, x_lo, x_hi, loose=False):
    """Blue tape bands on the cue: blue blobs of the right size within 30 mm of the strip's axis, between columns
    x_lo and x_hi. Returns a list of (x, h, area): centre along the strip, centre height above the axis, pixels."""
    x_lo, x_hi = int(max(0, x_lo)), int(min(C.shape[1], x_hi))
    r0, r1 = int(H1 - 30 * K), int(H1 + 30 * K)
    if x_hi - x_lo < 6:
        return []
    hsv = cv2.cvtColor(C[r0:r1 + 1, x_lo:x_hi], cv2.COLOR_BGR2HSV)
    m = (hsv[..., 0] >= 95) & (hsv[..., 0] <= 125) & (hsv[..., 1] >= (45 if loose else 70)) & (hsv[..., 2] >= (50 if loose else 70))
    n, _, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        w, h, area = st[i, 2], st[i, 3], st[i, 4]
        if area >= 45 * K * K and 4 * K <= w <= 42 * K and 8 * K <= h <= 40 * K:
            out.append((x_lo + float(cen[i][0]), float(H1 - (r0 + cen[i][1])), int(area)))
    return out


class Tapes:
    """Follows the blue tape bands on the cue (one on the wrap just in front of the grip hand where there is one, one
    further up the cue) from frame to frame. A band runs right round the cue, so its centre is on the cue's own axis:
    two bands give the axis near the hand directly, one band gives its height. The tracked cue line, which is fitted
    to the shaft, can be 5 to 15 px off at the butt, most of all deep in the backswing."""

    def __init__(self, K):
        self.K = K
        self.pos = {"near": None, "far": None}      # last (x, h)
        self.vel = {"near": 0.0, "far": 0.0}
        self.lost = {"near": 0, "far": 0}

    def start(self, C, xf):
        K = self.K
        B = [q for q in blue_blobs(C, K, 0, C.shape[1]) if abs(q[1]) <= 14 * K]
        near = [q for q in B if 3 * K <= q[0] - xf <= 115 * K]
        far = [q for q in B if 240 * K <= q[0] - xf <= 680 * K]
        if near:
            self.pos["near"] = min(near, key=lambda q: q[0])[:2]
        if far:
            self.pos["far"] = max(far, key=lambda q: q[2])[:2]
        return self.pos["near"] is not None or self.pos["far"] is not None

    def step(self, C):
        """Find each band near where it should be now. Returns {name: (x, h)} for the bands found."""
        K = self.K
        got = {}
        for name in ("near", "far"):
            p = self.pos[name]
            if p is None:
                continue
            xp = p[0] + self.vel[name]
            half = 22 * K + 1.5 * abs(self.vel[name]) + min(self.lost[name], 10) * 2.0
            B = blue_blobs(C, K, xp - half - 20 * K, xp + half + 20 * K, loose=True)
            B = [q for q in B if abs(q[0] - xp) <= half and abs(q[1]) <= 26 * K]
            if B:
                q = min(B, key=lambda q: abs(q[0] - xp))
                self.vel[name] = float(np.clip(q[0] - p[0], -16, 16)) if self.lost[name] == 0 else 0.0
                self.pos[name] = (q[0], q[1])
                self.lost[name] = 0
                got[name] = (q[0], q[1])
            else:
                self.lost[name] += 1
                self.pos[name] = (xp, p[1])
                if self.lost[name] > 40:
                    self.pos[name] = None
        return got


def corrected_line(a, b, got):
    """The cue line through the tape bands found in the strip built on line (a, b). got = {name: (x_s, h)}.
    Two bands fix height and slope; one band fixes the height and keeps the tracked slope."""
    if not got:
        return a, b
    if len(got) == 2 and abs(got["far"][0] - got["near"][0]) > 120:
        m = (got["far"][1] - got["near"][1]) / (got["far"][0] - got["near"][0])
        c0 = got["near"][1] - m * got["near"][0]
        if abs(m) > 0.06:
            return a, b
    else:
        q = got.get("near") or got.get("far")
        m, c0 = 0.0, q[1]
    th = np.arctan(a)
    al, be = np.cos(th), np.sin(th)
    a2 = (be - al * m) / (al + be * m)
    b2 = b - al * c0 - a2 * be * c0
    return float(a2), float(b2)


def measure(C, K, prev=None):
    """prev = dict with the last good xw and arm centre, to keep hold of the same hand and mark."""
    out = dict(xr=np.nan, xf=np.nan, arm=np.nan, prof=np.zeros((WS, 3), np.uint8), mid=np.full(len(HS), np.nan, np.float32), wid=np.full(len(HS), np.nan, np.float32))
    skin, V, hue, sat = masks(C)
    r = lambda h: int(round(H1 - h))
    # 1. the cue along its axis, just under it (the top of the wrap carries a highlight)
    band = C[r(1 * K):r(-7 * K) + 1, :].astype(np.float32).mean(axis=0)
    out["prof"] = band.round().astype(np.uint8)
    # red minus blue along the axis: skin and wood are strongly positive, the black wrap is near zero, blue tape negative
    Q = np.convolve(band[:, 2] - band[:, 0], np.ones(3) / 3, mode="same")
    # 2. the arm: columns that are skin through a band above the cue (the cue's own wood never reaches that high), with
    #    fingers on the axis below them and the wrap (or the tape on it) in front of those fingers
    A = skin[r(105 * K):r(32 * K), :].mean(axis=0)
    A = np.convolve(A, np.ones(5) / 5, mode="same")
    cand = []
    for q in runs_of(A > 0.55, int(34 * K)):
        if q[1] - q[0] > 170 * K or q[0] <= 5:
            continue
        i_mid = int((q[0] + q[1]) / 2)
        level = float(np.percentile(Q[q[0]:q[1] + 1], 80))            # the fingers' own level
        if level < 25:
            continue
        lit = Q > level / 2
        # the fingers spread on the backswing and dark gaps open between them: bridge gaps narrower than a finger
        kw = int(round(7 * K)) | 1
        lit = cv2.morphologyEx(lit.astype(np.uint8).reshape(1, -1), cv2.MORPH_CLOSE, np.ones((1, kw), np.uint8)).ravel().astype(bool)
        if not lit[max(0, i_mid - 3):i_mid + 4].any():
            continue
        i_f = i_mid
        while i_f < WS - 2 and lit[i_f + 1]:
            i_f += 1
        if i_f - i_mid > 110 * K or lit[i_f + 1:i_f + 1 + int(60 * K)].mean() > 0.25:
            continue
        i_r = i_mid
        while i_r > 1 and lit[i_r - 1]:
            i_r -= 1
        cand.append((i_mid, i_r, i_f, float(A[q[0]:q[1] + 1].mean())))
    if not cand:
        return out, skin
    if prev is not None and np.isfinite(prev.get("arm", np.nan)):
        cand.sort(key=lambda q: abs(q[0] - prev["arm"]))
        if abs(cand[0][0] - prev["arm"]) > 60 * K:
            return out, skin
    else:
        cand.sort(key=lambda q: -q[3])
    i_mid, i_r, i_f, _ = cand[0]
    out["arm"] = float(i_mid)
    out["xf"] = half_cross(Q, i_f, False)
    if 40 * K <= i_f - i_r <= 150 * K:
        out["xr"] = half_cross(Q, i_r, True)
        ref = (i_r + i_f) / 2
    else:
        ref = i_f - 48 * K
    # 3. the outline of the bare skin above the cue: middle and width at each height
    for j, h in enumerate(HS):
        cols = np.flatnonzero(skin[r(h)])
        if len(cols) < 12 * K:
            continue
        brk = np.where(np.diff(cols) > 4)[0]
        segs = [s_ for s_ in np.split(cols, brk + 1) if len(s_) >= 14 * K]
        if not segs:
            continue
        s_ = min(segs, key=lambda q: abs((q[0] + q[-1]) / 2 - ref) - 0.25 * len(q))
        if abs((s_[0] + s_[-1]) / 2 - ref) > 40 * K + 0.5 * len(s_):
            continue
        out["mid"][j] = (s_[0] + s_[-1]) / 2
        out["wid"][j] = s_[-1] - s_[0] + 1
        ref = out["mid"][j]
    return out, skin


def window(block, n):
    """Frames to measure, counted from the contact frame: from just before the set pause (as found by routine2.py),
    and never less than 300 frames (1.25 s) before contact, to 84 frames (0.35 s) after it."""
    k0 = RJ.get((block, n), {}).get("k_set0") or -420
    return max(min(int(k0) - 12, -300), -520), 84


def run_shot(block, n):
    j = J[(block, n)]
    z = np.load(j[4])
    c = j[3]
    K = 1.022 / META[(block, n)]["mm"]
    k0, k1 = window(block, n)
    AB = cue_lines(z["line"])
    cap = cv2.VideoCapture(j[2])
    N = k1 - k0 + 1
    # the tape bands: found once, in the first frame where the hand is found on the tracked line
    tapes = Tapes(K)
    cap.set(1, c + k0)
    for i in range(min(N, 240)):
        ok, fr = cap.read()
        if not ok:
            break
        a, b = AB[c + k0 + i]
        if not np.isfinite(a):
            continue
        C = strip(fr, a, b)
        m, _ = measure(C, K)
        if np.isfinite(m["xf"]) and np.isfinite(m["mid"]).sum() > 150 * K:
            tapes.start(C, m["xf"])
            break
    cap.set(1, c + k0)
    R = dict(k=np.arange(k0, k1 + 1), a=np.full(N, np.nan), b=np.full(N, np.nan), a0=np.full(N, np.nan), b0=np.full(N, np.nan), ntape=np.zeros(N, np.int8),
             xr=np.full(N, np.nan), xf=np.full(N, np.nan), arm=np.full(N, np.nan),
             prof=np.zeros((N, WS, 3), np.uint8), mid=np.full((N, len(HS)), np.nan, np.float32), wid=np.full((N, len(HS)), np.nan, np.float32))
    prev = None
    for i in range(N):
        ok, fr = cap.read()
        if not ok:
            break
        a, b = AB[c + k0 + i]
        if not np.isfinite(a):
            continue
        C = strip(fr, a, b)
        got = tapes.step(C)
        a2, b2 = corrected_line(a, b, got)
        if (a2, b2) != (a, b):
            C = strip(fr, a2, b2)
        m, _ = measure(C, K, prev)
        R["a"][i], R["b"][i], R["a0"][i], R["b0"][i], R["ntape"][i] = a2, b2, a, b, len(got)
        for key in ("xr", "xf", "arm"):
            R[key][i] = m[key]
        R["prof"][i], R["mid"][i], R["wid"][i] = m["prof"], m["mid"], m["wid"]
        if np.isfinite(m["arm"]):
            prev = dict(arm=m["arm"])
    np.savez_compressed(f"out/grip/{block}_{n}.npz", K=K, c=c, hs=HS, **R)
    f = lambda v: f"{np.isfinite(v).mean():.2f}"
    print(block, n, "frames", N, "front edge", f(R["xf"]), "rear edge", f(R["xr"]), "outline", f(R["mid"][:, 60]),
          "tapes 2/1/0", f"{(R['ntape'] == 2).mean():.2f}/{(R['ntape'] == 1).mean():.2f}/{(R['ntape'] == 0).mean():.2f}", flush=True)


def draw(C, m):
    D = C.copy()
    r = lambda h: int(round(H1 - h))
    cv2.line(D, (0, r(0)), (D.shape[1], r(0)), (0, 196, 255), 1, cv2.LINE_AA)
    for key, colr in (("xr", (255, 255, 255)), ("xf", (255, 255, 255))):
        if np.isfinite(m[key]):
            x = int(round(m[key]))
            cv2.line(D, (x, r(16)), (x, r(-16)), colr, 1, cv2.LINE_AA)
    for h, u in zip(HS, m["mid"]):
        if np.isfinite(u) and int(h) % 3 == 0:
            cv2.circle(D, (int(u), r(h)), 1, (255, 220, 120), -1)
    return D


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "show":
        block, n = sys.argv[2], int(sys.argv[3])
        j = J[(block, n)]
        z = np.load(j[4])
        c = j[3]
        K = 1.022 / META[(block, n)]["mm"]
        cap = cv2.VideoCapture(j[2])
        tiles = []
        for o in [int(v) for v in sys.argv[4].split(",")]:
            cap.set(1, c + o)
            ok, fr = cap.read()
            a, b = cue_line(z["line"], c + o)
            C = strip(fr, a, b)
            m, S = measure(C, K)
            print(block, n, o, {kk: round(float(m[kk]), 1) for kk in ("xr", "xf", "arm")}, "outline rows", int(np.isfinite(m["mid"]).sum()))
            D = draw(C, m)
            x0 = int(np.clip((m["arm"] if np.isfinite(m["arm"]) else 400) - 260, 0, WS - 620))
            ov = C.copy()
            ov[S] = (0.5 * ov[S] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
            t = np.hstack([D[:, x0:x0 + 620], ov[:, x0:x0 + 620]])
            cv2.putText(t, f"{block} {n} {o / 240 * 1000:+.0f} ms", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            tiles.append(t)
        cv2.imwrite(sys.argv[5], np.vstack(tiles))
    elif cmd == "run":
        blocks = sys.argv[2:] or ["stop", "adraw", "afollow", "dstop", "dfollow", "ddraw"]
        failed = 0
        for key in sorted(J):
            if key[0] in blocks:
                try:
                    run_shot(*key)
                except Exception as e:                      # one bad clip must not stop the block ...
                    failed += 1
                    print(key, "failed:", repr(e), flush=True)
        if failed:                                          # ... but the run must not pass as complete
            sys.exit(f"{failed} clips failed")
