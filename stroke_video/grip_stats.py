"""Grip statistics by shot type from out/grip.json (written by grip_sum.py). Prints the tables used in the report and
writes out/grip_stats.json: block summaries, per-shot rows, the fits, the pooled impact picture and the median time
courses for the charts.

What is worked out here, and how:

  blocks       median, quartiles and range of every per-shot number, by shot type
  compliance   finger travel just before contact against the peak force of the forward stroke, one point per shot:
               least-squares line, with a 95 % interval from resampling shots (bootstrap, 4000 draws)
  split        the pooled compliance line mixes how the six shot types differ with how single shots of one type
               differ. "within" is the line through each shot's distance from its own type's median, "between" the line
               through the six type medians.
  signs        whether the two grip signs move together: the share of the forearm's swing that the cue turns in the
               hand (ratio_top) against the give per newton (travel before contact / peak push). Rank correlation
               between the six type medians, and inside the types (each shot against its type's median).
  turn         how far the hand has turned on the cue at the top of the backswing against how far the forearm has
               swung: line and interval as above, and the ratio of the two per shot
  wrist        how fast the wrist angle is changing in the last 25 ms before contact, and what that is in cue speed
               (rate x hand length), as a share of the cue's speed at contact
  impact       every frame from 26 ms before to 50 ms after contact, of every shot whose contact instant is trusted,
               on one clock that starts at the contact instant (known to a fraction of a frame). 240 frames per second
               gives one sample per 4.2 ms per shot; the shots land at different moments inside a frame, so pooled
               they sample the first milliseconds densely. Medians per time bin, with a 95 % interval from resampling
               whole shots (points of one shot are not independent).
  curves       median and quartiles across shots, per shot type, on a common time grid

  cross        the finger travel and the peak push read a second way (cue position from lining up all the cue's
               markings, grip_sum.register) against the reading used (cue position from the tape band beside the hand)

Shots are left out of a number only for a stated reason: set_ok (the still set position is shorter than 12 frames or
the finger edge wanders more than 1.5 mm in it), top_ok (the cue was not followed through the top of the backswing),
contact_ok (cue speed after contact not between 30 % and 100 % of the speed before: the contact instant is off),
cue_ok (the tape band beside the hand is not visible in the clip, so the cue's position at the hand is not read
directly: finger travel and push are left out, the angles are kept).

Usage: python grip_stats.py
"""
import json
import os

import numpy as np
from scipy.stats import spearmanr

import paths  # noqa: F401  (importing it moves the working directory to this folder, where out/ is)

BLOCKS = ["stop", "adraw", "afollow", "dstop", "dfollow", "ddraw"]
NAMES = dict(stop="Long stop", adraw="Long draw", afollow="Slow follow", dstop="Side-pocket stop", dfollow="Side-pocket follow", ddraw="Side-pocket draw")
M_CUE = 0.54
FRAME = 1000.0 / 240.0
TGRID = np.arange(-700.0, 340.1, FRAME)
IMPACT_BINS = [-26, -18, -12, -8, -4, 0, 2, 4, 6.5, 9, 13, 18, 25, 35, 50]
SEED = 7


def fin(v):
    return v is not None and np.isfinite(v)


def q(vals):
    v = np.array([x for x in vals if fin(x)], float)
    if len(v) == 0:
        return dict(n=0, med=None, q1=None, q3=None, lo=None, hi=None)
    return dict(n=int(len(v)), med=float(np.median(v)), q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)), lo=float(v.min()), hi=float(v.max()))


def boot_slope(x, y, n=4000, seed=SEED):
    """Least-squares line y = slope * x + icpt, with a bootstrap 95 % interval of the slope over shots."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    p = np.polyfit(x, y, 1)
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) > 0:
            bs.append(np.polyfit(x[i], y[i], 1)[0])
    r = float(np.corrcoef(x, y)[0, 1])
    res = y - np.polyval(p, x)
    return dict(slope=float(p[0]), icpt=float(p[1]), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), r=r, n=int(len(x)),
                resid_sd=float(np.std(res, ddof=2)), x_lo=float(x.min()), x_hi=float(x.max()))


def boot_median(v, n=4000, seed=SEED):
    v = np.array([x for x in v if fin(x)], float)
    if len(v) < 3:
        return dict(n=int(len(v)), med=None, lo=None, hi=None)
    rng = np.random.default_rng(seed)
    bs = np.median(v[rng.integers(0, len(v), (n, len(v)))], axis=1)
    return dict(n=int(len(v)), med=float(np.median(v)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))


def series(o, key):
    return np.array([np.nan if v is None else v for v in o["series"][key]], float)


def on_grid(o, key):
    t, y = series(o, "t"), series(o, key)
    m = np.isfinite(y)
    if m.sum() < 20:
        return np.full(len(TGRID), np.nan)
    out = np.interp(TGRID, t[m], y[m], left=np.nan, right=np.nan)
    # do not bridge gaps longer than 5 frames
    gap = np.interp(TGRID, t[m], np.r_[np.diff(t[m]), 0.0]) > 5.5 * FRAME
    out[gap] = np.nan
    return out


def impact_points(o):
    """Frames around contact of one shot: time from the contact instant (ms), finger travel against its value at the
    contact instant (mm), and how far the cue is behind the pace it had coming into the ball (mm)."""
    t, sf, d = series(o, "t"), series(o, "sf"), series(o, "d")
    m0 = (t > -27) & (t <= 0)
    ms, md = m0 & np.isfinite(sf), m0 & np.isfinite(d)
    if ms.sum() < 4 or md.sum() < 5:
        return None
    ds = sf - np.polyval(np.polyfit(t[ms], sf[ms], 1), 0.0)
    lag = d - np.polyval(np.polyfit(t[md], d[md], 2), t)
    m = (t > IMPACT_BINS[0]) & (t < IMPACT_BINS[-1]) & np.isfinite(ds) & np.isfinite(lag)
    return t[m], ds[m], lag[m]


def binned(T, Y, sid, n_boot=2000, seed=SEED):
    """Median of Y in each time bin, with a 95 % interval from resampling whole shots."""
    rng = np.random.default_rng(seed)
    ids = np.unique(sid)
    idx = {i: np.flatnonzero(sid == i) for i in ids}
    which = np.digitize(T, IMPACT_BINS) - 1
    nb = len(IMPACT_BINS) - 1
    med = [float(np.median(Y[which == b])) if (which == b).sum() >= 3 else None for b in range(nb)]
    cnt = [int((which == b).sum()) for b in range(nb)]
    bs = np.full((n_boot, nb), np.nan)
    for r in range(n_boot):
        pick = np.concatenate([idx[i] for i in rng.choice(ids, len(ids))])
        w, y = which[pick], Y[pick]
        for b in range(nb):
            if (w == b).sum() >= 3:
                bs[r, b] = np.median(y[w == b])
    with np.errstate(all="ignore"):
        lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
    return dict(t=[round((IMPACT_BINS[b] + IMPACT_BINS[b + 1]) / 2, 2) for b in range(nb)], med=med, n=cnt,
                lo=[None if m_ is None else float(v) for v, m_ in zip(lo, med)], hi=[None if m_ is None else float(v) for v, m_ in zip(hi, med)])


def main():
    R = json.load(open("out/grip.json"))
    for o in R:
        o["set_ok"] = bool(o["n_set"] >= 12 and fin(o.get("sf_sd_set")) and o["sf_sd_set"] <= 1.5)
        o["cue_ok"] = o.get("src") == "tape"
        o["contact_ok"] = bool(fin(o.get("v_pre")) and fin(o.get("v_post")) and 0.3 < o["v_post"] / o["v_pre"] < 1.0)
        o["keep_ratio"] = o["v_post"] / o["v_pre"] if o["contact_ok"] else None
        o["keep13"] = o["v_post13"] / o["v_pre"] if o["contact_ok"] and fin(o.get("v_post13")) else None
        if not o["top_ok"]:
            for kk in ("dphi_top", "theta_top", "thetaL_top", "bend_top", "share_back", "share_fwd", "sf_top", "sh_top"):
                o[kk] = None
        if not o["set_ok"]:                          # everything measured against the set position goes with it
            for kk in ("sf_top", "sf_pre", "sf_post", "sf_late", "sf_rest", "sh_top", "sh_pre", "sh_post", "sh_late", "sr_pre", "dphi_top", "theta_top", "bend_top",
                       "dphi_con", "theta_con", "bend_con", "thetaL_top", "thetaL_con"):
                o[kk] = None
        if not o["cue_ok"]:                          # no direct reading of the cue's position at the hand in this clip
            for kk in ("sf_top", "sf_pre", "sf_post", "sf_late", "sf_rest", "sh_top", "sh_pre", "sh_post", "sh_late", "sr_pre", "F_max", "a_max", "a_min_post", "back_mm"):
                o[kk] = None
            for kk in ("sf", "sh", "sr", "a", "d"):
                o["series"][kk] = [None] * len(o["series"]["t"])
        o["ratio_top"] = o["theta_top"] / o["dphi_top"] if fin(o.get("theta_top")) and fin(o.get("dphi_top")) and abs(o["dphi_top"]) > 8 else None
        o["stiff"] = o["F_max"] / o["sf_pre"] if fin(o.get("F_max")) and fin(o.get("sf_pre")) and o["sf_pre"] > 1.5 else None
        o["step"] = o["sf_post"] - o["sf_pre"] if fin(o.get("sf_post")) and fin(o.get("sf_pre")) and o["contact_ok"] else None
        # the wrist just before contact. bend = forearm swing minus hand turn, so a rising bend means the forearm is
        # turning forward faster than the hand: the wrist is giving way, which takes speed off the cue
        if fin(o.get("bend_rate_pre")) and fin(o.get("v_pre")) and o["v_pre"] > 0.5:
            w = np.radians(o["bend_rate_pre"]) * 1000.0                          # rad/s
            o["wrist_v"] = -w * o["wrist_mm"] / 1000.0                           # m/s added to the cue by the wrist joint (negative = taken off)
            o["wrist_share"] = o["wrist_v"] / o["v_pre"]
            wf, wh = np.radians(o["dphi_rate_pre"]) * 1000.0, np.radians(o["theta_rate_pre"]) * 1000.0
            # cue speed = forearm length x forearm rate + hand length x hand rate (elbow still): the forearm length this needs
            o["forearm_len"] = (o["v_pre"] - o["wrist_mm"] / 1000.0 * wh) / wf * 1000.0 if wf > 2 else None
        else:
            o["wrist_v"] = o["wrist_share"] = o["forearm_len"] = None
        # does the hand stop turning on the cue at impact (a clench would lock it)? rate of hand turn after against before
        t_, th_ = series(o, "t"), series(o, "theta")
        m1 = (t_ >= 4) & (t_ <= 30) & np.isfinite(th_)
        o["theta_rate_post"] = float(np.polyfit(t_[m1], th_[m1], 1)[0]) if m1.sum() >= 5 else None
        o["turn_rate_ratio"] = (o["theta_rate_post"] / o["theta_rate_pre"] if o["theta_rate_post"] is not None and fin(o.get("theta_rate_pre")) and o["theta_rate_pre"] > 0.15
                                and o["contact_ok"] else None)
    out = dict(blocks={}, shots=[], curves={}, names=NAMES)
    keys = ["sf_pre", "sh_pre", "sf_top", "sf_post", "sf_late", "sf_rest", "step", "F_max", "v_pre", "keep_ratio", "keep13", "dphi_top", "theta_top", "bend_top", "ratio_top",
            "share_back", "dphi_con", "theta_con", "bend_con", "stiff", "sf_sd_set", "theta_sd_set", "phi_sd_set", "cc_med", "e_top", "e_con", "e_late", "back_mm",
            "wrist_mm", "wrist_auto_mm", "phi_set", "psi_set", "bend_rate_pre", "theta_rate_pre", "dphi_rate_pre", "wrist_v", "wrist_share", "forearm_len", "a_min_post",
            "theta_rate_post", "turn_rate_ratio", "gap_set", "tape_near", "tape_far", "sm_top", "sm_pre", "sm_post", "sm_late", "sm_rest", "Fm_max", "dm_rms",
            "em_top", "em_con", "em_late"]
    show = ["sf_top", "sf_pre", "sf_post", "sf_late", "sf_rest", "F_max", "v_pre", "keep_ratio", "dphi_top", "theta_top", "ratio_top", "dphi_con", "theta_con", "bend_con", "wrist_share"]
    print(f"{'block':19s} n  " + " ".join(f"{k[:9]:>10s}" for k in show))
    for b in BLOCKS + ["long", "side", "all"]:
        S = [o for o in R if b == "all" or o["block"] == b or (b == "long" and o["block"] in BLOCKS[:3]) or (b == "side" and o["block"] in BLOCKS[3:])]
        st = {k: q([o.get(k) for o in S]) for k in keys}
        st["n"] = len(S)
        out["blocks"][b] = st
        f = lambda k: "         -" if st[k]["n"] == 0 else f"{st[k]['med']:6.2f}({st[k]['n']:2d})"
        print(f"{NAMES.get(b, b):19s} {len(S):2d} " + " ".join(f(k) for k in show))
    left = [(o["block"], o["n"], [w for w, g in (("set", o["set_ok"]), ("top", o["top_ok"]), ("contact", o["contact_ok"]), ("tape", o["cue_ok"])) if not g]) for o in R]
    out["left_out"] = [dict(block=b, n=n, why=w) for b, n, w in left if w]
    print("left out of some numbers:", [(b, n, w) for b, n, w in left if w])
    # per-shot rows
    for o in R:
        out["shots"].append({k: (None if not fin(o.get(k)) else round(float(o[k]), 3)) for k in keys + ["frac_ok", "fwd_cov"]} |
                            dict(block=o["block"], n=o["n"], top_ok=o["top_ok"], set_ok=o["set_ok"], contact_ok=o["contact_ok"], cue_ok=o["cue_ok"]))
    # the second reading: cue position from all the cue's markings against the tape band beside the hand
    out["cross"] = {}
    for name, bl in (("long", BLOCKS[:3]), ("side", BLOCKS[3:]), ("all", BLOCKS)):
        S = [o for o in R if o["block"] in bl and o["cue_ok"] and o["set_ok"]]
        dif = lambda a_, b_: q([o[a_] - o[b_] for o in S if fin(o.get(a_)) and fin(o.get(b_))])
        both = [(o["sf_pre"], o["sm_pre"]) for o in S if fin(o.get("sf_pre")) and fin(o.get("sm_pre"))]
        out["cross"][name] = dict(n=len(S), top=dif("sm_top", "sf_top"), pre=dif("sm_pre", "sf_pre"), late=dif("sm_late", "sf_late"), rest=dif("sm_rest", "sf_rest"), F=dif("Fm_max", "F_max"),
                                  rms=q([o["dm_rms"] for o in S]), r_pre=float(np.corrcoef([a_ for a_, _ in both], [b_ for _, b_ in both])[0, 1]) if len(both) > 3 else None,
                                  e_top=q([o["e_top"] for o in S]), em_top=q([o["em_top"] for o in S]), e_late=q([o["e_late"] for o in S]), em_late=q([o["em_late"] for o in S]))
        c = out["cross"][name]
        print(f"markings minus tape, {name} (n {c['n']}): travel at top {c['top']['med']:+.2f} [{c['top']['q1']:+.2f}, {c['top']['q3']:+.2f}], before contact {c['pre']['med']:+.2f} "
              f"[{c['pre']['q1']:+.2f}, {c['pre']['q3']:+.2f}], late {c['late']['med']:+.2f}, rest {c['rest']['med']:+.2f} mm; peak push {c['F']['med']:+.2f} [{c['F']['q1']:+.2f}, {c['F']['q3']:+.2f}] N (n {c['F']['n']}); "
              f"rms {c['rms']['med']:.2f} mm; r(before contact) {c['r_pre']:.2f}; stretch at top tape {c['e_top']['med']:+.2f} % markings {c['em_top']['med']:+.2f} %, late {c['e_late']['med']:+.2f} % / {c['em_late']['med']:+.2f} %")
    out["tape"] = dict(gap=q([o["gap_set"] for o in R if o["cue_ok"]]), near=q([o["tape_near"] for o in R if o["cue_ok"]]), far=q([o["tape_far"] for o in R if o["cue_ok"]]),
                       n=sum(o["cue_ok"] for o in R), without=[dict(block=o["block"], n=o["n"]) for o in R if not o["cue_ok"]])
    print("tape: shots read from the near band", out["tape"]["n"], "of", len(R), "; without", out["tape"]["without"], "; gap finger to band at set (mm)",
          {k: (round(v, 1) if isinstance(v, float) else v) for k, v in out["tape"]["gap"].items()}, "; near band found in", round(out["tape"]["near"]["lo"], 2), "to 1.00 of frames, far", round(out["tape"]["far"]["lo"], 2))
    # compliance: finger travel before contact against the peak drive force, one point per shot
    P = [(o["F_max"], o["sf_pre"], o["block"]) for o in R if fin(o.get("F_max")) and fin(o.get("sf_pre"))]
    out["compliance"] = boot_slope([p[0] for p in P], [p[1] for p in P])
    print("travel vs force:", {k: round(v, 3) for k, v in out["compliance"].items()})
    out["compliance_by_view"] = {}
    for name, bl in (("long", BLOCKS[:3]), ("side", BLOCKS[3:])):
        Pv = [p for p in P if p[2] in bl]
        out["compliance_by_view"][name] = boot_slope([p[0] for p in Pv], [p[1] for p in Pv])
        print("   ", name, {k: round(v, 3) for k, v in out["compliance_by_view"][name].items()})
    # the pooled line mixes how the shot types differ with how single shots of one type differ: split the two
    Pb = {b: np.array([(p[0], p[1]) for p in P if p[2] == b], float) for b in BLOCKS}
    dev = np.vstack([Pb[b] - np.median(Pb[b], axis=0) for b in BLOCKS if len(Pb[b]) >= 5])
    meds = np.array([np.median(Pb[b], axis=0) for b in BLOCKS if len(Pb[b]) >= 5])
    rho, pv = spearmanr(dev[:, 0], dev[:, 1])
    out["compliance_split"] = dict(within=boot_slope(dev[:, 0], dev[:, 1]) | dict(rho=float(rho), p=float(pv)),
                                   between=dict(slope=float(np.polyfit(meds[:, 0], meds[:, 1], 1)[0]), icpt=float(np.polyfit(meds[:, 0], meds[:, 1], 1)[1]), n=int(len(meds))))
    c = out["compliance_split"]
    print(f"    inside the shot types (each shot against its type's median): slope {c['within']['slope']:.3f} [{c['within']['lo']:.3f}, {c['within']['hi']:.3f}], rank correlation {rho:+.2f} (p {pv:.3f}), "
          f"n {c['within']['n']}; between the {c['between']['n']} type medians: slope {c['between']['slope']:.3f}")
    # do the two signs move together? share of the swing that the cue turns in the hand, against give per newton
    Q = [(o["ratio_top"], o["sf_pre"] / o["F_max"], o["block"]) for o in R if fin(o.get("ratio_top")) and fin(o.get("F_max")) and fin(o.get("sf_pre"))]
    Qb = {b: np.array([(p[0], p[1]) for p in Q if p[2] == b], float) for b in BLOCKS}
    dev = np.vstack([Qb[b] - np.median(Qb[b], axis=0) for b in BLOCKS if len(Qb[b]) >= 5])
    meds = np.array([np.median(Qb[b], axis=0) for b in BLOCKS if len(Qb[b]) >= 5])
    (rw, pw), (rb, pb) = spearmanr(dev[:, 0], dev[:, 1]), spearmanr(meds[:, 0], meds[:, 1])
    out["signs"] = dict(n=len(Q), within=dict(rho=float(rw), p=float(pw), n=int(len(dev))), between=dict(rho=float(rb), p=float(pb), n=int(len(meds))),
                        by_block={b: dict(n=int(len(Qb[b])), rho=float(spearmanr(Qb[b][:, 0], Qb[b][:, 1])[0]), ratio=float(np.median(Qb[b][:, 0])), give=float(np.median(Qb[b][:, 1])))
                                  for b in BLOCKS if len(Qb[b]) >= 5})
    print(f"the two signs (cue turn in the hand at the top, give per newton): between the {len(meds)} type medians rank correlation {rb:+.2f} (p {pb:.3f}); inside the types {rw:+.2f} (p {pw:.3f}), n {len(dev)};",
          {b: round(v["rho"], 2) for b, v in out["signs"]["by_block"].items()})
    # hand turn against forearm swing at the top of the backswing
    P2 = [(o["dphi_top"], o["theta_top"]) for o in R if fin(o.get("dphi_top")) and fin(o.get("theta_top"))]
    out["turn"] = boot_slope([p[0] for p in P2], [p[1] for p in P2])
    out["turn_ratio"] = q([o["ratio_top"] for o in R]) | dict(boot=boot_median([o["ratio_top"] for o in R]))
    print("hand turn vs forearm swing at the top:", {k: round(v, 3) for k, v in out["turn"].items()})
    print("   ratio", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out["turn_ratio"].items() if k != "boot"}, "boot", out["turn_ratio"]["boot"])
    # how much the split between hand and wrist depends on the hand length used
    out["hand_len"] = {}
    for name in ("85", "115"):
        p = f"out/grip_rw{name}.json"
        if os.path.exists(p):
            Rv = json.load(open(p))
            base = {(o["block"], o["n"]): o for o in R}
            rat = [o["theta_top"] / o["dphi_top"] for o in Rv if o["top_ok"] and base[(o["block"], o["n"])]["set_ok"] and abs(o["dphi_top"]) > 8]
            ref = [o["ratio_top"] for o in R if o["block"] in BLOCKS[:3] and fin(o["ratio_top"])]
            out["hand_len"][name] = dict(ratio=q(rat), ref=q(ref), bend_con=q([o["bend_con"] for o in Rv]), theta_con=q([o["theta_con"] for o in Rv]))
            print(f"   hand length {name} mm: ratio {np.median(rat):.2f} (n {len(rat)}) against {np.median(ref):.2f} at 100 mm on the same blocks")
    # the wrist before contact
    out["wrist"] = dict(share=boot_median([o["wrist_share"] for o in R]), v=boot_median([o["wrist_v"] for o in R]), forearm_len=q([o["forearm_len"] for o in R if o["block"] in BLOCKS[:3]]))
    print("wrist before contact: share of cue speed", out["wrist"]["share"], "forearm length the angles need (long shots, mm)",
          {k: (round(v, 0) if isinstance(v, float) else v) for k, v in out["wrist"]["forearm_len"].items()})
    out["turn_through_impact"] = dict(ratio=boot_median([o["turn_rate_ratio"] for o in R]), pre=q([o["theta_rate_pre"] for o in R if o["turn_rate_ratio"] is not None]),
                                      post=q([o["theta_rate_post"] for o in R if o["turn_rate_ratio"] is not None]))
    print("hand turn rate after / before contact:", out["turn_through_impact"]["ratio"], "pre", round(out["turn_through_impact"]["pre"]["med"], 3), "post",
          round(out["turn_through_impact"]["post"]["med"], 3), "deg/ms")
    # where both finger edges are on the wrap: rear against front
    fr = []
    for o in R:
        t, sr, sf = series(o, "t"), series(o, "sr"), series(o, "sf")
        pre = (t > -27) & (t <= 0)
        if o["set_ok"] and np.isfinite(sr[pre]).sum() >= 4 and np.isfinite(sf[pre]).sum() >= 4:
            fr.append((float(np.nanmedian(sf[pre])), float(np.nanmedian(sr[pre]))))
    out["front_rear"] = dict(n=len(fr), front=float(np.median([a for a, _ in fr])), rear=float(np.median([b_ for _, b_ in fr])), diff=q([a - b_ for a, b_ in fr]),
                             r=float(np.corrcoef([a for a, _ in fr], [b_ for _, b_ in fr])[0, 1]))
    print("front vs rear edge before contact: n", out["front_rear"]["n"], "front", round(out["front_rear"]["front"], 1), "rear", round(out["front_rear"]["rear"], 1),
          "r", round(out["front_rear"]["r"], 2), {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out["front_rear"]["diff"].items()})
    # the impact, pooled over shots on a clock that starts at the contact instant
    T, DS, LAG, SID, BLK = [], [], [], [], []
    pts = []
    for j, o in enumerate(R):
        if not (o["contact_ok"] and o["set_ok"]):
            continue
        r = impact_points(o)
        if r is None:
            continue
        T += list(r[0]); DS += list(r[1]); LAG += list(r[2]); SID += [j] * len(r[0]); BLK += [o["block"]] * len(r[0])
        pts += [dict(b=o["block"], n=o["n"], t=round(float(a), 2), s=round(float(b_), 2), lag=round(float(c), 2)) for a, b_, c in zip(*r)]
    T, DS, LAG, SID, BLK = np.array(T), np.array(DS), np.array(LAG), np.array(SID), np.array(BLK)
    firm = np.isin(BLK, ["stop", "adraw", "ddraw", "dstop"])
    out["impact"] = dict(bins=IMPACT_BINS, shots=int(len(np.unique(SID))), points=pts,
                         all=dict(slip=binned(T, DS, SID), lag=binned(T, LAG, SID)),
                         firm=dict(slip=binned(T[firm], DS[firm], SID[firm]), lag=binned(T[firm], LAG[firm], SID[firm]), shots=int(len(np.unique(SID[firm])))),
                         by_block={b: dict(slip=binned(T[BLK == b], DS[BLK == b], SID[BLK == b], n_boot=400), lag=binned(T[BLK == b], LAG[BLK == b], SID[BLK == b], n_boot=400),
                                           shots=int(len(np.unique(SID[BLK == b])))) for b in BLOCKS})
    for name in ("all", "firm"):
        I = out["impact"][name]
        print(f"impact, {name}: bin centre (ms), finger travel against its value at contact (mm) [95 %], cue behind its pace (mm), points")
        for i in range(len(IMPACT_BINS) - 1):
            if I["slip"]["med"][i] is not None:
                print(f"   {I['slip']['t'][i]:6.1f}  {I['slip']['med'][i]:5.2f} [{I['slip']['lo'][i]:5.2f}, {I['slip']['hi'][i]:5.2f}]   {I['lag']['med'][i]:7.2f}   {I['slip']['n'][i]}")
    # median time courses per block: finger travel, force on the cue, hand turn, forearm swing
    for b in BLOCKS:
        S = [o for o in R if o["block"] == b and o["set_ok"]]
        cur = {}
        for key in ("sf", "a", "theta", "dphi", "bend", "v"):
            M = np.array([on_grid(o, key) for o in S])
            n = np.isfinite(M).sum(axis=0)
            with np.errstate(all="ignore"):
                med, q1, q3 = np.nanmedian(M, axis=0), np.nanpercentile(M, 25, axis=0), np.nanpercentile(M, 75, axis=0)
            ok = n >= max(4, int(0.6 * len(S)))
            scale = M_CUE if key == "a" else 1.0
            cur["F" if key == "a" else key] = dict(med=[None if not g else round(float(v * scale), 2) for v, g in zip(med, ok)],
                                                  q1=[None if not g else round(float(v * scale), 2) for v, g in zip(q1, ok)],
                                                  q3=[None if not g else round(float(v * scale), 2) for v, g in zip(q3, ok)])
        cur["n"] = len(S)
        out["curves"][b] = cur
    out["tgrid"] = [round(float(v), 1) for v in TGRID]
    json.dump(out, open("out/grip_stats.json", "w"))
    return out


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
