"""Every reading the report takes from the pose model at the set position, the top of the backswing and contact,
by one rule, for all 70 side-view shots. Replaces the first pass's inline code and arm_contact.py.

Why this exists. The first pass read the pose model at different instants in different places:
  arm angles (tip-height section)     a line through frames c-8..c-1 read AT frame c. Frame c is the first frame after
                                      contact; the contact instant is 0.85 frames earlier on average.
  elbow, head, shoulder heights       the median of frames c-6..c-1, which is centred 11 ms BEFORE the contact instant.
  both                                against "set" = the first 250 ms of the tracked window, whatever the cue was doing.
The forearm turns 2.4 degrees per frame and the elbow falls about 1 mm per ms there, so the instant matters.

The rule used here, for every quantity:
  set      the median over the still stretch before the final backswing, frames k_start-124 .. k_start-4
           (k_start, k_top and the contact instant "sub" come from out/grip.json, written by grip_sum.py; they are
           frame numbers relative to frame c),
  top      the median over k_top-2 .. k_top+2,
  contact  a straight line through the eight frames before the contact instant, read at the contact instant
           (nothing after contact enters, as for the cue line),
  +100     the median over 90 to 115 ms after the contact instant.
Landmarks are used as the model gives them, frame by frame, with no filter. A frame counts only while the model is on
the player's arm (its forearm within 20 % of the length it has in the 0.4 s before the forward stroke).
The first pass's readings are computed beside the new ones so the difference can be seen.

Also read here, because it closes the sum: how far the cue's axis at the grip hand is lower at contact than at the set
position, from the tape-anchored axis of grip.py (no pose model in it).

Inputs   out/grip.json, out/grip/<block>_<n>.npz, out/posei-<n>.npy (long stops) and out/<block>/pose<n>.npy (pose.py,
         360 frames from c-300), the cue line in out/stop-<n>.npz and out/<block>/<n>.npz, shot records through
         routine2.meta(), out/<block>.json and report/data.json for the tip heights.
Output   out/pose_contact.json: one row per shot, block medians, the long-stop arm table, the comparison with the
         forearm outline, and the fit of tip rise against elbow movement.

Usage: python pose_contact.py
"""
import json
import os

import numpy as np
from scipy import stats

import paths
import routine2 as R2

BLOCKS = list(R2.BLOCKS)
NAMES = dict(stop="Long stop", adraw="Long draw", afollow="Slow follow", dstop="Side-pocket stop", dfollow="Side-pocket follow", ddraw="Side-pocket draw")
NOSE, RSH, REL, RWR, RPINKY, RINDEX = 0, 12, 14, 16, 18, 20
POINTS = dict(elbow=REL, head=NOSE, shoulder=RSH)
ANGLES = ("elbow_ang", "fore_vert", "fore_cue", "wrist")
L_FOREARM = 250.0          # mm, elbow to wrist as the pose model sees it
FLEN_TOL = 50.0            # a shot is used only if the model's forearm is within this of L_FOREARM at the set position
LEFT_OUT = {("stop", 12): "the pose model lost the arm at contact", ("dfollow", 3): "the camera zoomed during the clip"}
GRIP_DIR = os.environ.get("GRIP_DIR", "out/grip")
K_REL = np.arange(360) - 300


def load_pose(b, n):
    """Landmarks (360, 33, 2) in pixels; sample j is frame c - 300 + j."""
    return np.load(f"out/posei-{n}.npy" if b == "stop" else f"out/{b}/pose{n}.npy")[:, :, :2].astype(float)


def cue_slope(b, n, c):
    """Slope of the tracked cue line for frames c-300 .. c+59 (gaps filled with the median)."""
    a = np.load(f"out/stop-{n}.npz" if b == "stop" else f"out/{b}/{n}.npz")["line"][c - 300:c + 60, 0].astype(float)
    a = np.r_[a, np.full(360 - len(a), np.nan)]
    return np.where(np.isfinite(a), a, np.nanmedian(a))


def tip_heights():
    """Tip height below centre at the set position and at contact, mm, from the cue tracker."""
    T = {("stop", s["n"]): (s.get("addr"), s.get("contact")) for s in json.load(open(paths.REPORT + "data.json"))["shots"]}
    for b in BLOCKS[1:]:
        for s in json.load(open(f"out/{b}.json")):
            T[(b, s["n"])] = (s.get("addr"), s.get("contact"))
    return T


def ang(u, v):
    return np.degrees(np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], (u * v).sum(1)))


def read(y, ok, sub, ks, kt):
    """[set, top, contact, +100] of one series by the rule above; NaN where there are too few frames."""
    j = np.arange(len(y))
    f = np.isfinite(y) & ok
    m = f & (K_REL >= ks - 124) & (K_REL <= ks - 4)
    v_set = float(np.median(y[m])) if m.sum() >= 12 else np.nan
    m = f & (K_REL >= kt - 2) & (K_REL <= kt + 2)
    v_top = float(np.median(y[m])) if m.sum() >= 3 else np.nan
    m = f & (K_REL >= sub - 8) & (K_REL <= sub)
    v_con = float(np.polyval(np.polyfit(j[m], y[m], 1), 300 + sub)) if m.sum() >= 6 else np.nan
    t = (K_REL - sub) / 240 * 1000
    m = f & (t >= 90) & (t <= 115)
    v_100 = float(np.median(y[m])) if m.sum() >= 3 else np.nan
    return [v_set, v_top, v_con, v_100]


def first_pass(y, kind):
    """What the first pass read: [set, top, contact, +100]."""
    kk = np.arange(292, 300)
    if kind == "angle":
        con = float(np.polyval(np.polyfit(kk, y[kk], 1), 300)) if np.isfinite(y[kk]).all() else np.nan
    else:
        con = float(np.nanmedian(y[294:300]))
    return [float(np.nanmedian(y[0:60])), float(np.nanmedian(y[270:280])), con, float(np.nanmedian(y[322:328]))]


def grip_drop(b, n, g):
    """mm the cue's axis at the grip hand is lower at the contact instant than at the set position (grip.py's axis)."""
    try:
        z = np.load(f"{GRIP_DIR}/{b}_{n}.npz")
    except FileNotFoundError:
        return np.nan
    k, sub, ks = z["k"].astype(int), g["sub"], g["k_start"]
    s = z["xf"] - 48 * float(z["K"])                                   # grip centre, px along the cue line
    setw = (k >= ks - 124) & (k <= ks - 4)
    if np.isfinite(s[setw]).sum() < 12:
        return np.nan
    y = z["b"] + np.nanmedian(s[setw]) * np.sin(np.arctan(z["a"]))     # image row of the axis at that place on the cue
    m = (k >= sub - 8) & (k <= sub) & np.isfinite(y)
    if m.sum() < 6 or np.isfinite(y[setw]).sum() < 12:
        return np.nan
    return float((np.polyval(np.polyfit(k[m], y[m], 1), sub) - np.nanmedian(y[setw])) / float(z["K"]))      # K = px per mm at the cue


def shot(b, n, g, meta):
    P = load_pose(b, n)
    mm, sub, ks, kt = meta["mm"], g["sub"], g["k_start"], g["k_top"]
    sh, el, wr = P[:, RSH], P[:, REL], P[:, RWR]
    kn = (P[:, RINDEX] + P[:, RPINKY]) / 2
    U, F, H = sh - el, wr - el, kn - wr
    flen = np.hypot(*F.T) * mm
    ok = np.abs(flen - np.nanmedian(flen[190:285])) < 0.2 * np.nanmedian(flen[190:285])
    setw = ok & (K_REL >= ks - 124) & (K_REL <= ks - 4)
    row = dict(block=b, n=n, sub=sub, flen=float(np.nanmedian(flen[setw])) if setw.sum() >= 12 else np.nan, n_set=int(setw.sum()))
    a = cue_slope(b, n, meta["c"])
    A = dict(elbow_ang=np.abs(ang(U, F)), fore_vert=np.degrees(np.arctan2(F[:, 0], F[:, 1])),      # + = hand ahead of the elbow
             fore_cue=np.abs(ang(F, np.c_[np.ones(360), a])), wrist=ang(F, H))
    for key in ANGLES:
        row[key] = read(A[key], ok, sub, ks, kt)
        row[key + "_old"] = first_pass(A[key], "angle")
    for key in ("wrist", "wrist_old"):
        row[key] = [v - row[key][0] for v in row[key]]                 # the wrist is quoted as a change from the set position
    fv = row["fore_vert"]
    row["swing"] = fv[2] - fv[0]
    row["swing_top"] = fv[1] - fv[0]
    row["arc_drop"] = L_FOREARM * (np.cos(np.radians(fv[2])) - np.cos(np.radians(fv[0])))          # hand lower on its arc, mm
    row["swing_old"] = row["fore_vert_old"][2] - row["fore_vert_old"][0]
    row["arc_drop_old"] = L_FOREARM * (np.cos(np.radians(row["fore_vert_old"][2])) - np.cos(np.radians(row["fore_vert_old"][0])))
    for name, j in POINTS.items():
        y = -P[:, j, 1] * mm                                           # mm, up positive
        r = read(y, ok, sub, ks, kt)
        row[name] = [v - r[0] for v in r[1:]]                          # top, contact, +100 relative to the set position
        o = first_pass(y, "height")
        row[name + "_old"] = o[2] - o[0]
    row["grip_drop"] = grip_drop(b, n, g)
    row["out_swing_top"], row["out_swing"], row["out_wrist"] = g.get("dphi_top"), g.get("dphi_con"), g.get("bend_con")
    return row


def q(v):
    v = np.array([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(v):
        return dict(n=0, med=None, q1=None, q3=None)
    return dict(n=int(len(v)), med=float(np.median(v)), q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)))


def fit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    sl, ic = np.polyfit(x, y, 1)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(x), (4000, len(x)))
    bs = np.array([np.polyfit(x[i], y[i], 1) for i in idx])
    sp = stats.spearmanr(x, y)
    return dict(n=int(len(x)), r=float(np.corrcoef(x, y)[0, 1]), slope=float(sl), intercept=float(ic), slope_ci=[float(v) for v in np.percentile(bs[:, 0], [2.5, 97.5])],
                intercept_ci=[float(v) for v in np.percentile(bs[:, 1], [2.5, 97.5])], spearman=float(sp[0]), spearman_p=float(sp[1]), x_mean=float(x.mean()), x_sd=float(x.std(ddof=1)))


if __name__ == "__main__":
    G = {(o["block"], o["n"]): o for o in json.load(open("out/grip.json"))}
    M, T = R2.meta(), tip_heights()
    rows, skipped = [], []
    for b in BLOCKS:
        for (bb, n), g in sorted(G.items(), key=lambda kv: kv[0][1]):
            if bb != b:
                continue
            if (b, n) in LEFT_OUT:
                skipped.append((b, n, LEFT_OUT[(b, n)]))
                continue
            try:
                row = shot(b, n, g, M[(b, n)])
            except FileNotFoundError:
                skipped.append((b, n, "no pose file"))
                continue
            if not np.isfinite(row["flen"]) or abs(row["flen"] - L_FOREARM) > FLEN_TOL:
                skipped.append((b, n, f"forearm reads {row['flen']:.0f} mm at the set position ({row['n_set']} frames)"))
                continue
            a, c = T.get((b, n), (None, None))
            row["rise"] = None if a is None or c is None else float(a - c)
            rows.append(row)
    out = dict(rule="set = k_start-124..k_start-4; top = k_top+-2; contact = line through the 8 frames before the contact instant, read there; +100 = 90..115 ms after",
               shots=rows, skipped=[list(s) for s in skipped], blocks={}, fit={}, table={}, outline={})
    f = lambda d, nd=1: "    n/a           " if d["med"] is None else f"{d['med']:6.{nd}f} [{d['q1']:6.{nd}f}, {d['q3']:6.{nd}f}]"
    print("block              n | elbow at contact, mm: first pass | this rule | elbow +100 ms | head at contact | shoulder at contact | forearm swing set to contact, deg | "
          "arc drop, mm | cue axis at the grip lower, mm | elbow drop + arc | tip rise, mm")
    for b in BLOCKS + ["all"]:
        R = [r for r in rows if b in ("all", r["block"])]
        d = dict(n=len(R), elbow_old=q([r["elbow_old"] for r in R]), elbow=q([r["elbow"][1] for r in R]), elbow_100=q([r["elbow"][2] for r in R]), elbow_top=q([r["elbow"][0] for r in R]),
                 head_old=q([r["head_old"] for r in R]), head=q([r["head"][1] for r in R]), head_100=q([r["head"][2] for r in R]),
                 shoulder_old=q([r["shoulder_old"] for r in R]), shoulder=q([r["shoulder"][1] for r in R]), shoulder_100=q([r["shoulder"][2] for r in R]),
                 swing=q([r["swing"] for r in R]), swing_old=q([r["swing_old"] for r in R]), arc_drop=q([r["arc_drop"] for r in R]), arc_drop_old=q([r["arc_drop_old"] for r in R]),
                 grip_drop=q([r["grip_drop"] for r in R]), chain=q([r["arc_drop"] - r["elbow"][1] for r in R]), rise=q([r["rise"] for r in R]))
        for key in ANGLES:
            for i, when in enumerate(("set", "top", "con", "100")):
                d[f"{key}_{when}"] = q([r[key][i] for r in R])
                d[f"{key}_{when}_old"] = q([r[key + "_old"][i] for r in R])
        out["blocks"][b] = d
        print(f"{NAMES.get(b, 'All'):18s} {d['n']:3d} | {f(d['elbow_old'])} | {f(d['elbow'])} | {f(d['elbow_100'])} | {f(d['head'])} | {f(d['shoulder'])} | {f(d['swing'])} | "
              f"{f(d['arc_drop'])} | {f(d['grip_drop'])} | {f(d['chain'])} | {f(d['rise'])}")
    print("head and shoulder at contact and elbow 100 ms after, first pass reading against this rule:")
    for b in BLOCKS:
        d = out["blocks"][b]
        print(f"   {NAMES[b]:18s} head {f(d['head_old'])} -> {f(d['head'])}   shoulder {f(d['shoulder_old'])} -> {f(d['shoulder'])}")
    print("arm angles by block, this rule:   set | top of backswing | contact | 100 ms after")
    for b in BLOCKS:
        d = out["blocks"][b]
        for key in ANGLES:
            print(f"   {NAMES[b]:18s} {key:10s} " + " | ".join(f(d[f'{key}_{w}']) for w in ("set", "top", "con", "100")))
    d = out["blocks"]["stop"]
    print(f"--- long stop, first pass reading of the same {d['n']} shots:")
    for key in ANGLES:
        print(f"   {key:10s} " + " | ".join(f(d[f'{key}_{w}_old']) for w in ("set", "top", "con", "100")))
    print(f"   forearm swing set to contact {f(d['swing_old'])} deg -> {f(d['swing'])};  hand lower on a {L_FOREARM:.0f} mm arc {f(d['arc_drop_old'])} mm -> {f(d['arc_drop'])}")
    # pose model against the forearm outline (grip_sum.py), long stops
    R = [r for r in rows if r["block"] == "stop" and r["out_swing"] is not None]
    pt, pc = np.array([r["swing_top"] for r in R]), np.array([r["swing"] for r in R])
    ot, oc = np.array([r["out_swing_top"] for r in R]), np.array([r["out_swing"] for r in R])
    pw, ow = np.array([r["wrist"][2] for r in R]), np.array([r["out_wrist"] for r in R])
    out["outline"] = dict(n=len(R), pose_top=q(pt), out_top=q(ot), pose_con=q(pc), out_con=q(oc), pose_wrist=q(pw), out_wrist=q(ow),
                          diff_top=dict(mean=float(np.mean(pt - ot)), sd=float(np.std(pt - ot, ddof=1))), diff_con=dict(mean=float(np.mean(pc - oc)), sd=float(np.std(pc - oc, ddof=1))),
                          diff_wrist=dict(mean=float(np.nanmean(pw - ow)), sd=float(np.nanstd(pw - ow, ddof=1))),
                          r_con=float(np.corrcoef(pc, oc)[0, 1]), r_top=float(np.corrcoef(pt, ot)[0, 1]))
    o = out["outline"]
    print(f"--- pose model against the forearm outline, {o['n']} long stops: swing set to top {f(o['pose_top'])} against {f(o['out_top'])}; set to contact {f(o['pose_con'])} against {f(o['out_con'])}; "
          f"wrist at contact {f(o['pose_wrist'])} against {f(o['out_wrist'])}; pose minus outline top {o['diff_top']['mean']:+.1f} +- {o['diff_top']['sd']:.1f}, contact {o['diff_con']['mean']:+.1f} +- {o['diff_con']['sd']:.1f}, "
          f"wrist {o['diff_wrist']['mean']:+.1f} +- {o['diff_wrist']['sd']:.1f}; shot-by-shot r top {o['r_top']:.2f}, contact {o['r_con']:.2f}")
    # the forearm's angle to the cue, pose model against the outline, every shot type (0 = square to the cue, - = hand behind the elbow)
    out["outline_by_block"] = {}
    print("--- forearm from square to the cue, pose model against the forearm outline:   set (pose | outline)   contact (pose | outline)")
    for b in BLOCKS:
        R = [r for r in rows if r["block"] == b and G[(b, r["n"])].get("phi_set") is not None]
        ps, pc = [90 - r["fore_cue"][0] for r in R], [90 - r["fore_cue"][2] for r in R]
        os_, oc = [G[(b, r["n"])]["phi_set"] for r in R], [G[(b, r["n"])]["phi_set"] + G[(b, r["n"])]["dphi_con"] for r in R]
        out["outline_by_block"][b] = dict(n=len(R), pose_set=q(ps), out_set=q(os_), pose_con=q(pc), out_con=q(oc))
        d = out["outline_by_block"][b]
        print(f"   {NAMES[b]:18s} {d['n']:2d}   {d['pose_set']['med']:6.1f} | {d['out_set']['med']:6.1f}     {d['pose_con']['med']:6.1f} | {d['out_con']['med']:6.1f}")
    # tip rise against elbow movement at contact
    for name, key in (("first pass reading", "old"), ("this rule", "new")):
        R = [r for r in rows if r["rise"] is not None and np.isfinite(r["elbow"][1]) and np.isfinite(r["elbow_old"])]
        x = np.array([r["elbow_old"] if key == "old" else r["elbow"][1] for r in R])
        y = np.array([r["rise"] for r in R])
        keep = np.abs(x) < 30
        F = fit(x[keep], y[keep])
        F["dropped"] = [[r["block"], r["n"]] for r, k_ in zip(R, keep) if not k_]
        F["within"] = {}
        for b in BLOCKS:
            m = keep & np.array([r["block"] == b for r in R])
            if m.sum() >= 5:
                F["within"][b] = dict(n=int(m.sum()), r=float(np.corrcoef(x[m], y[m])[0, 1]))
        out["fit"][key] = F
        print(f"--- tip rise against elbow movement at contact, {name}: n {F['n']}, r {F['r']:.2f}, Spearman {F['spearman']:.2f} (p {F['spearman_p']:.1e}), "
              f"slope {F['slope']:.2f} [{F['slope_ci'][0]:.2f}, {F['slope_ci'][1]:.2f}] mm per mm, intercept {F['intercept']:.1f} [{F['intercept_ci'][0]:.1f}, {F['intercept_ci'][1]:.1f}] mm; "
              f"within blocks {', '.join(f'{b} {v['r']:.2f} (n {v['n']})' for b, v in F['within'].items())}; dropped {F['dropped']}")
    # do the two chains agree shot by shot? cue axis at the grip (cue tracker) against elbow drop + forearm arc (pose model)
    R = [r for r in rows if np.isfinite(r["grip_drop"]) and np.isfinite(r["elbow"][1]) and np.isfinite(r["arc_drop"])]
    x, y = np.array([r["grip_drop"] for r in R]), np.array([r["arc_drop"] - r["elbow"][1] for r in R])
    out["closure"] = dict(n=len(R), r=float(np.corrcoef(x, y)[0, 1]), mean_diff=float(np.mean(y - x)), sd_diff=float(np.std(y - x, ddof=1)), se_diff=float(np.std(y - x, ddof=1) / np.sqrt(len(R))),
                          r_elbow_only=float(np.corrcoef(x, np.array([-r["elbow"][1] for r in R]))[0, 1]),
                          by={b: dict(n=int(sum(r["block"] == b for r in R)), mean_diff=float(np.mean([yy - xx for r, xx, yy in zip(R, x, y) if r["block"] == b])),
                                      sd_diff=float(np.std([yy - xx for r, xx, yy in zip(R, x, y) if r["block"] == b], ddof=1))) for b in BLOCKS})
    c = out["closure"]
    print(f"--- cue axis at the grip (cue tracker) against elbow drop + forearm arc (pose model), shot by shot: n {c['n']}, r {c['r']:.2f}, pose sum minus cue {c['mean_diff']:+.1f} +- {c['sd_diff']:.1f} mm "
          f"(standard error {c['se_diff']:.1f}); by block " + ", ".join(f"{b} {v['mean_diff']:+.1f} +- {v['sd_diff']:.1f}" for b, v in c["by"].items()))
    RR = [r for r in R if r["rise"] is not None]
    xr, yr = np.array([r["grip_drop"] for r in RR]), np.array([r["rise"] for r in RR])
    out["lever_grip"] = fit(xr, yr)
    print(f"--- tip rise against the drop of the cue axis at the grip: n {len(RR)}, r {out['lever_grip']['r']:.2f}, slope {out['lever_grip']['slope']:.2f} "
          f"[{out['lever_grip']['slope_ci'][0]:.2f}, {out['lever_grip']['slope_ci'][1]:.2f}], intercept {out['lever_grip']['intercept']:.1f}")
    print("left out:", skipped)
    json.dump(out, open("out/pose_contact.json", "w"))
