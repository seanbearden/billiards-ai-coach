"""Second data file for the full report: everything measured after the first stop-shot draft. Writes report/data2.json."""
import csv
import collections
import json
import warnings

import numpy as np
from scipy import stats
from scipy.optimize import least_squares

import paths
import routine2 as R2

warnings.filterwarnings("ignore")
OUT = paths.REPORT
M = R2.meta()
RL = json.load(open("out/routine.json"))
R = {(r["block"], r["n"]): r for r in RL}
SE = {(s["block"], s["n"]): s for s in json.load(open("out/side_extra.json"))}
PS = {(s["block"], s["n"]): s for s in json.load(open("out/pose_side.json"))}
D = json.load(open(OUT + "data.json"))
BL = ["stop", "adraw", "afollow", "dstop", "dfollow", "ddraw"]
NAME = dict(stop="Long stop", adraw="Long draw", afollow="Slow follow", dstop="Side-pocket stop", dfollow="Side-pocket follow", ddraw="Side-pocket draw")
HT = {}
HU = {}     # shots whose line at contact cannot be trusted (a run with the reading of contact_height.py): the height that line gives
for s in D["shots"]:
    HT[("stop", s["n"])] = (s["addr"], s["contact"])
    HU[("stop", s["n"])] = s.get("contact_untrusted")
for nm, key in (("Side-pocket stop", "dstop"), ("Side-pocket follow", "dfollow"), ("Side-pocket draw", "ddraw"), ("Long draw", "adraw"), ("Slow follow", "afollow")):
    for s in D["types"][nm]:
        HT[(key, s["n"])] = (s["addr"], s["contact"])
        HU[(key, s["n"])] = s.get("contact_untrusted")
ok = lambda x: x is not None and isinstance(x, (int, float)) and np.isfinite(x)
rd = lambda x, n=2: None if not ok(x) else round(float(x), n)
arr = lambda xs, n=2: [rd(x, n) for x in xs]
med = lambda xs: float(np.median([x for x in xs if ok(x)])) if any(ok(x) for x in xs) else None
out = {}

# ---------------------------------------------------------------- shots: one row per side-view shot
shots = []
for b in BL:
    for n in sorted(k[1] for k in M if k[0] == b):
        m, r, se, ps = M[(b, n)], R.get((b, n), {}), SE.get((b, n), {}), PS.get((b, n), {})
        a, c = HT.get((b, n), (None, None))
        good = bool(r.get("ok"))
        row = dict(block=b, n=n, call=m["call"], hit=m["hit"], v=rd(m["v"], 3), addr=rd(a, 1), contact=rd(c, 1), ok=good)
        if HU.get((b, n)) is not None:
            row["contact_untrusted"] = rd(HU[(b, n)], 1)
        if good:
            row.update(t_over=rd(r["t_over_ball"]), n_warm=r["n_warm"], warm=[rd(w["t"]) for w in r["warm"] if w["big"]], adj=[rd(w["t"]) for w in r["warm"] if not w["big"]], set_pause=rd(r["set_pause"]),
                       back=rd(r["back_len"], 0), t_back=rd(r["t_back"], 3), t_fwd=rd(r["t_fwd"], 3), dwell=rd(r["dwell_top"], 3), v_c=rd(r["v_c"], 3),
                       a_c=rd(r["a_c"], 1), peak_ms=rd(r["peak_ms"], 1), follow=rd(r["follow"], 0), travel=rd(r.get("gap_travel"), 1), t_start=rd(r["k_start"] / 240, 3),
                       t_top=rd(r["k_top"] / 240, 3), t_set0=rd(r["k_set0"] / 240, 3), t_down=rd(r["k_down"] / 240, 3), freeze=rd(r.get("freeze_cue")))
        if se.get("ok"):
            row.update(bridge=rd(se.get("bridge_len"), 0), piv_ball=rd(se.get("bridge_to_ball"), 0), piv_h=rd(se.get("piv_h"), 0), band_piv=rd(se.get("band_to_piv"), 0),
                       el_a=rd(se.get("elev_addr")), el_t=rd(se.get("elev_top")), el_c=rd(se.get("elev_con")), butt_top=rd(se.get("butt_top"), 1), butt_con=rd(se.get("butt_con"), 1))
        if ps:
            row.update(head_c=rd(ps.get("nose_dy"), 1), head_25=rd(ps.get("nose_dy25"), 1), head_x25=rd(ps.get("nose_dx25"), 1), sh_c=rd(ps.get("rsh_dy"), 1),
                       stay=rd(ps.get("stay_down")), settled=rd(ps.get("t_settled")), elb_a=rd(ps.get("elbow_addr"), 0), elb_c=rd(ps.get("elbow_con"), 0),
                       nose_cue=rd(ps.get("nose_above_cue"), 0), eye_cue=rd(ps.get("eye_above_cue"), 0), torso=rd(ps.get("torso_tilt"), 0), uarm=rd(ps.get("upper_arm_tilt"), 0))
        shots.append(row)
out["shots"] = shots
out["names"] = NAME

# ---------------------------------------------------------------- stroke signature: speed and position against time
sig = {}
T = np.arange(-900, 201, 8.0)
for b in BL:
    S_, V_ = [], []
    per = []
    for n in sorted(k[1] for k in R if k[0] == b):
        r = R[(b, n)]
        if not r.get("ok"):
            continue
        t = np.array(r["tr_t"], float)
        s = np.array([np.nan if x is None else x for x in r["tr_s"]], float)
        v = np.array([np.nan if x is None else x for x in r["tr_v"]], float)
        si = np.interp(T, t, s, left=np.nan, right=np.nan)
        g = np.isfinite(v)
        vi = np.interp(T, t[g], v[g], left=np.nan, right=np.nan) if g.sum() > 5 else np.full(len(T), np.nan)
        vi[T > t[g].max()] = np.nan
        S_.append(si)
        V_.append(vi)
        per.append(dict(n=n, s=arr(si, 1), v=arr(vi, 3)))
    S_, V_ = np.array(S_), np.array(V_)
    sig[b] = dict(n=len(per), s_med=arr(np.nanmedian(S_, 0), 1), v_med=arr(np.nanmedian(V_, 0), 3), shots=per)
out["sig"] = dict(t=T.tolist(), blocks=sig)

# ---------------------------------------------------------------- impact (equivalent-time sampling)
I = json.load(open("out/impact.json"))
out["impact"] = dict(pts=[[p[0], p[1], p[2], round(p[3] - p[2], 3)] for p in I["pts"] if -22 < p[2] < 42], n_shots=len(I["per"]))
# speed kept over the first 13 ms: slope of equivalent time against real time, per shot then averaged
kept = {}
allk = []
rng = np.random.default_rng(7)
for b in BL:
    ks = []
    for n in sorted({p[1] for p in I["pts"] if p[0] == b}):
        q = np.array([(p[2], p[3]) for p in I["pts"] if p[0] == b and p[1] == n and 0.5 < p[2] < 13.5])
        if len(q) >= 2 and np.ptp(q[:, 0]) > 3:
            ks.append(float(np.polyfit(q[:, 0], q[:, 1], 1)[0]))
    if len(ks) >= 3:
        kept[b] = [round(float(np.mean(ks)), 3), round(float(np.std(ks, ddof=1) / np.sqrt(len(ks))), 3), len(ks)]
        allk += ks
out["impact"]["kept"] = kept
e_tip, mr = 0.73, 0.315
out["impact"]["free"] = round((1 - e_tip * mr) / (1 + mr), 3)
out["impact"]["all"] = [round(float(np.mean(allk)), 3), round(float(np.std(allk, ddof=1) / np.sqrt(len(allk))), 3), len(allk)]
print("speed kept 0.5-13 ms (mean, se, n):", kept, "all", out["impact"]["all"], "free cue", out["impact"]["free"])

# ---------------------------------------------------------------- speed ratio against tip offset
# rat_all: every shot with both speeds, for the ratio of each block; rat: those that also have a contact height, for the fit
rat_all = [dict(block=s["block"], n=s["n"], ratio=round(s["v"] / s["v_c"], 3), off=s["contact"]) for s in shots if s["ok"] and ok(s.get("v_c")) and ok(s["v"])]
rat = [r for r in rat_all if ok(r["off"])]
A = np.array([(r["ratio"], abs(r["off"])) for r in rat])
fe = least_squares(lambda p: (1 + p[0]) / (1 + 0.315 + 2.5 * (0.76 * A[:, 1] / 28.575) ** 2) - A[:, 0], [0.7], loss="soft_l1", f_scale=0.1)
sp = stats.spearmanr(A[:, 1], A[:, 0])
out["ratio"] = dict(pts=rat, e=round(float(fe.x[0]), 3), mr=0.315, k=0.76, spearman=round(float(sp[0]), 2), p=float(sp[1]), n=len(rat),
                    by={b: [round(float(np.mean([r["ratio"] for r in rat_all if r["block"] == b])), 3), round(float(np.std([r["ratio"] for r in rat_all if r["block"] == b], ddof=1)), 3),
                            sum(r["block"] == b for r in rat_all)] for b in BL})
print("ratio:", out["ratio"]["by"], "e", out["ratio"]["e"], "spearman", out["ratio"]["spearman"], out["ratio"]["p"])

# ---------------------------------------------------------------- lever: tip rise against band drop
lev = [dict(block=s["block"], n=s["n"], rise=round(-se["rise"], 1), drop=round(-se["butt_con"], 1), geo=round(se["bridge_to_ball"] / se["band_to_piv"], 3))
       for s in shots for se in [SE.get((s["block"], s["n"]), {})] if se.get("ok") and ok(se.get("butt_con")) and ok(se.get("rise")) and ok(se.get("band_to_piv"))]
X = np.array([(l["drop"], l["rise"], l["geo"]) for l in lev])
lr = stats.linregress(X[:, 0], X[:, 1])
out["lever"] = dict(pts=lev, slope=round(lr.slope, 3), se=round(lr.stderr, 3), intercept=round(lr.intercept, 2), r=round(lr.rvalue, 3), n=len(lev),
                    geo=round(float(np.median(X[:, 2])), 3), geo_q=[round(float(x), 3) for x in np.percentile(X[:, 2], [25, 75])])
print("lever:", {k: v for k, v in out["lever"].items() if k != "pts"})

# ---------------------------------------------------------------- variance split of contact height, per block
var = {}
for b in BL:
    q = np.array([HT[k] for k in HT if k[0] == b and ok(HT[k][0]) and ok(HT[k][1])], float)
    ad, co = q[:, 0], q[:, 1]
    ri = ad - co
    var[b] = dict(n=len(q), addr=round(ad.mean(), 2), addr_sd=round(ad.std(ddof=1), 2), rise=round(ri.mean(), 2), rise_sd=round(ri.std(ddof=1), 2),
                  contact=round(co.mean(), 2), contact_sd=round(co.std(ddof=1), 2), r=round(float(np.corrcoef(ad, ri)[0, 1]), 2),
                  rise_ci=round(1.96 * ri.std(ddof=1) / np.sqrt(len(q)), 2))
out["var"] = var

# ---------------------------------------------------------------- block summary (tempo, consistency, bridge, body)
summ = {}
for b in BL:
    ss = [s for s in shots if s["block"] == b]
    g = [s for s in ss if s["ok"]]
    f = lambda k, src=g: np.array([s[k] for s in src if ok(s.get(k))], float)
    v = f("v", ss)
    summ[b] = dict(name=NAME[b], n=len(ss), n_ok=len(g), v=rd(v.mean()), v_cv=rd(100 * v.std(ddof=1) / v.mean(), 1), vc=rd(np.median(f("v_c"))), vc_cv=rd(100 * f("v_c").std(ddof=1) / f("v_c").mean(), 1),
                   t_over=rd(np.median(f("t_over")), 1), t_over_sd=rd(f("t_over").std(ddof=1), 1), warm=rd(np.median(f("n_warm")), 1), warm_lo=int(f("n_warm").min()), warm_hi=int(f("n_warm").max()),
                   pause=rd(np.median(f("set_pause"))), pause_lo=rd(f("set_pause").min()), pause_hi=rd(f("set_pause").max()),
                   back=rd(np.median(f("back")), 0), back_sd=rd(f("back").std(ddof=1), 0), t_back=rd(np.median(f("t_back"))), t_back_sd=rd(f("t_back").std(ddof=1)),
                   t_fwd=rd(np.median(f("t_fwd")), 3), dwell=rd(np.median(f("dwell")), 3), a_c=rd(med(f("a_c")), 0), peak_ms=rd(np.median(f("peak_ms")), 1),
                   follow=rd(med(f("follow")), 0), travel=rd(med(f("travel")), 1), bridge=rd(med(f("bridge", ss)), 0), piv_ball=rd(med(f("piv_ball", ss)), 0), piv_h=rd(med(f("piv_h", ss)), 0),
                   el_a=rd(med(f("el_a", ss))), el_t=rd(med(f("el_t", ss))), el_c=rd(med(f("el_c", ss))),
                   head_c=rd(med(f("head_c", ss)), 1), head_25=rd(med(f("head_25", ss)), 1), sh_c=rd(med(f("sh_c", ss)), 1), stay=rd(med(f("stay", ss))),
                   settled=rd(med(f("settled", ss)), 1), elb_a=rd(med(f("elb_a", ss)), 0), elb_c=rd(med(f("elb_c", ss)), 0), nose_cue=rd(med(f("nose_cue", ss)), 0),
                   eye_cue=rd(med(f("eye_cue", ss)), 0), torso=rd(med(f("torso", ss)), 0), uarm=rd(med(f("uarm", ss)), 0))
out["summ"] = summ
for b in BL:
    print(b, {k: v for k, v in summ[b].items() if k in ("n_ok", "v", "v_cv", "vc", "t_over", "warm", "pause", "back", "t_back", "t_fwd", "bridge", "head_c", "head_25", "stay")})

# head height against time: per-block median curve
hd = {}
TT = np.arange(-6.0, 3.01, 0.05)
for b in BL:
    Y = []
    for (bb, n), ps in PS.items():
        if bb != b or "hd_t" not in ps:
            continue
        t, y = np.array(ps["hd_t"], float), np.array(ps["hd_y"], float)
        g = np.isfinite(y)
        if g.sum() < 20:
            continue
        yi = np.interp(TT, t[g], y[g], left=np.nan, right=np.nan)   # mm above the set position, already scaled
        Y.append(yi)
    Y = np.array(Y)
    hd[b] = dict(n=len(Y), med=arr(np.nanmedian(Y, 0), 0), q1=arr(np.nanpercentile(Y, 25, 0), 0), q3=arr(np.nanpercentile(Y, 75, 0), 0))
out["head"] = dict(t=[round(float(x), 2) for x in TT], blocks=hd)
print("head at +0.25 s (median, mm up):", {b: hd[b]["med"][int(np.argmin(np.abs(TT - 0.25)))] for b in BL})

# ---------------------------------------------------------------- where the 1 ball hit the 2 ball (shot log, all straight-in blocks)
rows = list(csv.DictReader(open(paths.SHOT_LOG)))
hits = collections.OrderedDict()
lab = dict(stop="Long stop, take 1", stop_take2="Long stop, take 2 (filmed)", draw="Long draw", slow_follow="Slow follow", fast_follow="Fast follow")
for r in rows:
    if r["block"] not in lab:
        continue
    h = r["hit_on_2"].strip()
    key = {"left": "left", "right": "right", "full": "full", "near full": "full", "missed left": "missed_left", "missed": "missed"}[h]
    hits.setdefault(lab[r["block"]], collections.Counter())[key] += 1
out["hits"] = {k: dict(v) for k, v in hits.items()}
tot = collections.Counter()
for v in hits.values():
    tot.update(v)
L_, R_, F_ = tot["left"] + tot["missed_left"], tot["right"], tot["full"]
pb = stats.binomtest(L_, L_ + R_, 0.5).pvalue
za, zb = stats.norm.ppf(L_ / (L_ + R_ + F_)), stats.norm.ppf(1 - R_ / (L_ + R_ + F_))
sig_w = 2 / (zb - za)
mu_w = -1 - za * sig_w
out["hits_model"] = dict(left=L_, right=R_, full=F_, missed=tot["missed"], p_binom=float(pb), sigma_w=round(sig_w, 2), mu_w=round(mu_w, 2))
print("hits:", out["hits"], out["hits_model"])

# ---------------------------------------------------------------- cut shots (front view, calibrated)
CAL = json.load(open("out/front_cal.json"))
cut = []
REF = float(np.mean([abs(s["ob_dir"]) for s in CAL["shots"] if s["call"] == "made"]))
for s in CAL["shots"]:
    left = "left" in s["side"]
    sg = 1.0 if left else -1.0     # multiply by sg so that + = toward the outside of the cut ... kept raw below; sg used for 'inside'
    tt, ta, tb = np.array(s["ts_t"]), np.array(s["ts_a"]), np.array(s["ts_b"])
    g = tt > -1.6
    step = max(1, int(g.sum() / 130))
    row = dict(n=s["n"], call=s["call"], side="left" if left else "right", tip_a=rd(s["tip_right_addr"], 1), tip_c=rd(s.get("tip_right_con"), 1), aim_a=rd(s["aim_deg_addr"]),
               aim_c=rd(s.get("aim_deg_con")), travel=rd(s["travel_deg"]), b=rd(s["b_imp"], 1), ob=rd(s["ob_dir"], 1), ob_geo=rd(s["ob_dir_geo"], 1),
               err=rd(abs(s["ob_dir"]) - REF, 1), err_pocket=rd(abs(s["ob_dir"]) - abs(s["pocket_deg"]), 1), throw=rd(abs(s["ob_dir_geo"]) - abs(s["ob_dir"]), 1),
               v=rd(s["v_cb"]), v_ob=rd(s.get("v_ob")), squirt=rd(s.get("squirt_deg")), path_addr=rd(s["path_minus_addr_deg"]), cut=rd(s["cut_deg"], 1),
               t_back=rd(s["t_backswing"]), t_top=rd(s["t_top"]), eye_mid=rd(s.get("eye_mid"), 1), eye_lo=rd(s.get("eye_mid_h77"), 1), eye_hi=rd(s.get("eye_mid_h137"), 1),
               eye_tilt=rd(s.get("eye_tilt"), 1), yaw=rd(s.get("head_yaw"), 1), ipd=rd(s.get("ipd_mm"), 0), eye_behind=rd(s.get("eye_behind_cb"), 0),
               nose_c=[rd(s.get("nose_dx_con"), 1), rd(s.get("nose_dy_con"), 1)], nose_25=[rd(s.get("nose_dx_p25"), 1), rd(s.get("nose_dy_p25"), 1)],
               nose_100=[rd(s.get("nose_dx_p100"), 1), rd(s.get("nose_dy_p100"), 1)],
               ts_t=arr(tt[g][::step] * 1000, 0), ts_a=arr(ta[g][::step] - s["aim_deg_addr"], 3), ts_b=arr(tb[g][::step] - s["tip_right_addr"], 2),
               ft_t=s.get("ft_t", [])[::2], ft_a=arr(np.array(s.get("ft_a", []))[::2] - s["aim_deg_addr"], 3), ft_b=arr(np.array(s.get("ft_b", []))[::2] - s["tip_right_addr"], 2),
               ft33=[rd(s.get("ft_db_33"), 1), rd(s.get("ft_da_33"))], ft100=[rd(s.get("ft_db_100"), 1), rd(s.get("ft_da_100"))], ft250=[rd(s.get("ft_db_250"), 1), rd(s.get("ft_da_250"))])
    if ok(s.get("ft_da_250")) and abs(s["ft_da_250"]) > 0.5:
        row["pivot"] = rd(s["ft_db_250"] / np.radians(s["ft_da_250"]), 0)
    cut.append(row)
# front_cal.py gives no tip position or aim at contact for a shot with fewer than 3 cue lines in the last frames before
# the hit (on another machine's frames that happened on two thin cuts). Such a shot stays in the list with None there,
# and the fit and the means below use the shots that have the value.
sq = np.array([(c["tip_c"], c["squirt"]) for c in cut if ok(c["tip_c"]) and ok(c["squirt"])])
lq = stats.linregress(sq[:, 0], sq[:, 1])
amp = stats.linregress([c["travel"] for c in cut], [c["ob_geo"] for c in cut])
trv = np.array([c["travel"] for c in cut])
aim = np.array([c["aim_a"] for c in cut])
sdl, sdr = trv[:5].std(ddof=1), trv[5:].std(ddof=1)
piv = [c["pivot"] for c in cut if "pivot" in c and 150 < c["pivot"] < 700]
win = 0.11
p_make = lambda sd: float(2 * stats.norm.cdf(win / sd) - 1)
sd_pool = float(np.sqrt((sdl ** 2 + sdr ** 2) / 2))
out["cut"] = dict(shots=cut, ref=round(REF, 2), pocket=26.57, F=round(CAL["F"]), yh=CAL["yh"], squirt=dict(slope=round(lq.slope, 3), r=round(lq.rvalue, 2), p=float(lq.pvalue), intercept=round(lq.intercept, 3)),
                  amp=round(amp.slope, 1), sd_travel=[round(float(sdl), 2), round(float(sdr), 2)], sd_aim=[round(float(aim[:5].std(ddof=1)), 2), round(float(aim[5:].std(ddof=1)), 2)],
                  sd_pool=round(sd_pool, 2), window=win, p_make=round(p_make(sd_pool), 3), pivot_med=rd(np.median(piv), 0), pivot_rng=[rd(min(piv), 0), rd(max(piv), 0)], n_pivot=len(piv),
                  path_addr=[rd(np.mean([c["path_addr"] for c in cut[:5]])), rd(np.mean([c["path_addr"] for c in cut[5:]])), rd(np.mean([c["path_addr"] for c in cut]))],
                  rot=[rd(np.mean([c["aim_c"] - c["aim_a"] for c in cut[:5] if ok(c["aim_c"])])), rd(np.mean([c["aim_c"] - c["aim_a"] for c in cut[5:] if ok(c["aim_c"])]))],
                  throw=rd(np.mean([c["throw"] for c in cut]), 1), throw_rng=[rd(min(c["throw"] for c in cut), 1), rd(max(c["throw"] for c in cut), 1)],
                  p_ge3=round(float(1 - stats.binom.cdf(2, 10, p_make(sd_pool))), 2))
print("cut:", {k: v for k, v in out["cut"].items() if k != "shots"})
print("cut errs vs made line:", [c["err"] for c in cut], "throw:", [c["throw"] for c in cut])
print("ft33:", [c["ft33"] for c in cut], "\nft250:", [c["ft250"] for c in cut], "pivot", [c.get("pivot") for c in cut])
print("nose 250 ms (right, up):", [c["nose_25"] for c in cut], "contact:", [c["nose_c"] for c in cut])

# ---------------------------------------------------------------- calibration: apparent radius against image row
calpts = dict(far=[], cb=[], ob=[])
for b in json.load(open("out/front/ballsize2.json")):
    if b["name"] in ("t2 orange", "t3 red", "t3 orange"):
        calpts["far"].append([round(b["y"], 1), round(b["r"], 2)])
ratio = []
for n in range(1, 11):
    z = np.load(f"out/front/size{n}.npz")
    d = np.load(f"out/front/{n}.npz")
    c, coll = int(z["c"]), int(z["coll"])
    cb = z["cb"]
    cb = cb[(cb[:, 0] < coll - 1)]
    for row in cb[::3]:
        calpts["cb"].append([round(float(row[2]), 1), round(float(row[3]), 2), n])
    calpts["ob"].append([round(float(d["OBR"][1]), 1), round(float(d["OBR"][2] - 0.45), 2), n])
out["cal"] = dict(pts=calpts, yh=-235, alpha=round(104.14 / (1634.8 + 235), 5), ratio=0.9738, ratio_sd=0.0074)

# ---------------------------------------------------------------- rear view
R2J = json.load(open("out/rear2.json"))
RD = {r["n"]: r for r in D["rear"]}
MMPX = 318.0 / 294.0
rear = []
for r in R2J:
    ax, ay = r["a_leg"][:2]
    rf, ff = r["rear_foot"], r["front_foot"]
    o = RD[r["n"]]
    rear.append(dict(n=r["n"], hit=o["hit"], call=o["call"], tilt_a=rd(o["tilt_addr"], 1), tilt_c=rd(o["tilt_c"], 1), hand_back=rd(o["hand_back"], 1), hand_c=rd(o["hand_c"], 1),
                     rx=rd((rf["cx"] - ax) * MMPX, 0), ry=rd((rf["cy"] - ay) * MMPX, 0), fx=rd((ff["cx"] - ax) * MMPX, 0), fy=rd((ff["cy"] - ay) * MMPX, 0),
                     gap=rd(r["t_ball"] - r["t_tip"], 3)))
for k in ("rx", "ry", "fx", "fy"):
    mu = np.mean([q[k] for q in rear])
    for q in rear:
        q[k] = rd(q[k] - mu, 0)
out["rear2"] = dict(shots=rear, sd=dict(rx=rd(np.std([q["rx"] for q in rear], ddof=1), 0), ry=rd(np.std([q["ry"] for q in rear], ddof=1), 0),
                                        fx=rd(np.std([q["fx"] for q in rear], ddof=1), 0), fy=rd(np.std([q["fy"] for q in rear], ddof=1), 0)),
                    tilt=[rd(np.mean([q["tilt_a"] for q in rear]), 1), rd(np.std([q["tilt_a"] for q in rear], ddof=1), 1)],
                    hand_back=[rd(np.mean([q["hand_back"] for q in rear]), 1), rd(np.std([q["hand_back"] for q in rear], ddof=1), 1)],
                    hand_c=[rd(np.mean([q["hand_c"] for q in rear]), 1), rd(np.std([q["hand_c"] for q in rear], ddof=1), 1)],
                    v_avg=[rd(0.578 / q["gap"]) for q in rear])
print("rear2:", {k: v for k, v in out["rear2"].items() if k != "shots"})
print("rear feet mm:", [(q["n"], q["rx"], q["ry"], q["fx"], q["fy"]) for q in rear])

# ---------------------------------------------------------------- bridge pivot demo: height at the ball against cue elevation, one shot
def piv_demo(b, n):
    """One shot's cue lines as (elevation, height at the ball). The pivot is fitted on the frames up to 42 ms before contact;
    the last ten frames are held out and returned separately."""
    m, r = M[(b, n)], R[(b, n)]
    c, mm = int(m["c"]), m["mm"]
    bx, by, rr = m["ball"]
    d = np.load(f"out/stop-{n}.npz" if b == "stop" else f"out/{b}/{n}.npz")
    L = d["line"].astype(float)
    ks, kt = c + r["k_start"], c + r["k_top"]
    h_all = (L[:, 0] * bx + L[:, 1] - by) * mm  # mm below centre
    k = np.arange(max(0, ks - 10), c - 10)
    a, h = L[k, 0], h_all[k]
    g = np.isfinite(a) & np.isfinite(h)
    g &= np.abs(a - np.nanmedian(a[g])) < 0.06
    k, a, h = k[g], a[g], h[g]
    n0 = len(a)
    for _ in range(3):
        pp = np.polyfit(a, h, 1)
        res = h - np.polyval(pp, a)
        keep = np.abs(res) < 2.5 * max(res.std(), 0.05)
        if keep.all():
            break
        k, a, h = k[keep], a[keep], h[keep]
    pp = np.polyfit(a, h, 1)
    res = h - np.polyval(pp, a)
    kl = np.arange(c - 10, c)
    al, hl = L[kl, 0], h_all[kl]
    rl = hl - np.polyval(pp, al)
    el = np.degrees(np.arctan(a))
    return dict(block=b, n=n, el=[round(float(x), 3) for x in el], h=[round(float(x), 2) for x in h], t=[round(float((kk - c) / 240 * 1000), 1) for kk in k],
                phase=[0 if kk <= kt else 1 for kk in k], dist=round(float(pp[0]), 0), sd=round(float(res.std()), 2), n_fr=int(len(a)), n_all=int(n0),
                slope_deg=round(float(pp[0] * np.pi / 180), 2), icpt=round(float(pp[1]), 2),
                el_late=[round(float(x), 3) for x in np.degrees(np.arctan(al))], h_late=[round(float(x), 2) for x in hl],
                t_late=[round(float((kk - c) / 240 * 1000), 1) for kk in kl], res_late=[round(float(x), 2) for x in rl],
                last3=round(float(np.nanmedian(rl[-3:])), 2), late_max=round(float(np.nanmax(np.abs(rl))), 2))


out["piv_demo"] = piv_demo("stop", 8)
print("pivot demo:", {k: v for k, v in out["piv_demo"].items() if k not in ("el", "h", "t", "phase", "el_late", "h_late", "t_late")})
# glove centre to ball (independent of the pivot fit), long blocks only: the colour segmentation fails from position D
GL = collections.defaultdict(list)
for q in json.load(open("out/side_extra.json")):
    if q.get("glove_c_to_ball") is not None and q["block"] in ("stop", "adraw", "afollow") and 300 < q["glove_c_to_ball"] < 480:
        GL[q["block"]].append(round(q["glove_c_to_ball"]))
out["glove"] = {b: dict(n=len(v), med=rd(np.median(v), 0), sd=rd(np.std(v, ddof=1), 0), v=v) for b, v in GL.items()}
print("glove centre to ball:", {b: (g["n"], g["med"], g["sd"]) for b, g in out["glove"].items()})
piv = {}
for b in BL:
    v = np.array([q["bridge_to_ball"] for q in json.load(open("out/side_extra.json")) if q["block"] == b and q.get("ok") and q.get("bridge_to_ball") is not None])
    sdv = np.array([q["piv_sd"] for q in json.load(open("out/side_extra.json")) if q["block"] == b and q.get("ok") and q.get("piv_sd") is not None])
    piv[b] = dict(n=len(v), med=rd(np.median(v), 0), q1=rd(np.percentile(v, 25), 0), q3=rd(np.percentile(v, 75), 0), sd_med=rd(np.median(sdv)), sd_max=rd(sdv.max()))
out["pivot"] = piv
# the pivot fitted without the last 40 ms, and where the last three frames before contact then fall (pivot_late.py)
PL = json.load(open("out/pivot_late.json"))
_l3 = np.array([q["last3"] for q in PL])
_sd = np.array([q["sd"] for q in PL])
out["pivot_late"] = dict(
    n=len(PL), kept=int(sum(q["kept"] for q in PL)), frames=int(sum(q["n0"] for q in PL)), sd_med=rd(np.median(_sd), 2), sd_q=[rd(x, 2) for x in np.percentile(_sd, [25, 75])], sd_max=rd(_sd.max(), 2),
    last3_mean=rd(_l3.mean(), 2), last3_sd=rd(_l3.std(ddof=1), 2), last3_medabs=rd(np.median(np.abs(_l3)), 2), within1=int((np.abs(_l3) < 1).sum()), within2=int((np.abs(_l3) < 2).sum()),
    by={b: dict(n=len(v), sd_med=rd(np.median([q["sd"] for q in PL if q["block"] == b]), 2), mean=rd(v.mean(), 2), sd=rd(v.std(ddof=1), 2), se=rd(v.std(ddof=1) / np.sqrt(len(v)), 2),
                p=float(stats.ttest_1samp(v, 0).pvalue), pos=int((v > 0).sum()), pts=[[q["n"], rd(q["last3"], 2)] for q in PL if q["block"] == b])
        for b in BL for v in [np.array([q["last3"] for q in PL if q["block"] == b])]})
print("pivot late:", {k: v for k, v in out["pivot_late"].items() if k != "by"})
print("  by block:", {b: (q["n"], q["sd_med"], q["mean"], q["se"], q["pos"]) for b, q in out["pivot_late"]["by"].items()})
# the band against the shaft line, and the lever with rise and drop taken on the same frames (lever2.py)
L2 = json.load(open("out/lever2.json"))
_X = np.array([(q["drop"], q["rise"], q["bend"]) for q in L2])
_lr = stats.linregress(_X[:, 0], _X[:, 1])
out["lever2"] = dict(n=len(L2), slope=round(_lr.slope, 3), se=round(_lr.stderr, 3), intercept=round(_lr.intercept, 2), r=round(_lr.rvalue, 3), bend_sd=rd(_X[:, 2].std(ddof=1), 2),
                     by={b: dict(n=len(v), rise=rd(np.mean([q["rise"] for q in L2 if q["block"] == b]), 2), drop=rd(np.mean([q["drop"] for q in L2 if q["block"] == b]), 2),
                                 bend=rd(v.mean(), 2), bend_se=rd(v.std(ddof=1) / np.sqrt(len(v)), 2), p=float(stats.ttest_1samp(v, 0).pvalue))
                         for b in BL for v in [np.array([q["bend"] for q in L2 if q["block"] == b])]})
print("lever, same frames:", {k: v for k, v in out["lever2"].items() if k != "by"})
print("  band against the shaft line:", {b: (q["n"], q["bend"], q["bend_se"]) for b, q in out["lever2"]["by"].items()})
print("pivot to ball:", piv)

# ---------------------------------------------------------------- hits on the 2 ball in real units: where the 1 ball arrives, as a normal distribution
from scipy.stats import norm as _norm
from scipy.optimize import minimize as _minimize
E_MM = 57.15  # centre offset beyond which the 1 ball passes the 2 ball
L12 = (50 - 1.125 - 2.25) * 25.4  # mm from the centre spot to contact with a 2 ball frozen to the foot cushion
LC = (25 - 2.25) * 25.4  # mm the cue ball travels to the 1 ball
AMP = LC / 57.15
CNT = dict(miss_left=13, left=30, full=9, right=11, miss_unknown=2)


def _nll(p):
    mu, s, w = p[0], np.exp(p[1]), np.exp(p[2])
    P = lambda a, b: max(_norm.cdf((b - mu) / s) - _norm.cdf((a - mu) / s), 1e-12)
    return -(CNT["miss_left"] * np.log(P(-1e9, -E_MM)) + CNT["left"] * np.log(P(-E_MM, -w)) + CNT["full"] * np.log(P(-w, w)) + CNT["right"] * np.log(P(w, E_MM))
             + CNT["miss_unknown"] * np.log(P(-1e9, -E_MM) + P(E_MM, 1e9)))


_best = None
for mu0 in (-10, -25, -40):
    for s0 in (20, 40, 60):
        _r = _minimize(_nll, [mu0, np.log(s0), np.log(8)], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-9, maxiter=5000))
        if _best is None or _r.fun < _best.fun:
            _best = _r


def _prof(idx, val):
    def f(q):
        pp, j = [0, 0, 0], 0
        for i in range(3):
            if i == idx:
                pp[i] = val
            else:
                pp[i] = q[j]
                j += 1
        return _nll(pp)
    return _minimize(f, [_best.x[i] for i in range(3) if i != idx], method="Nelder-Mead").fun


def _ci(idx, grid):
    ok = grid[np.array([_prof(idx, g) for g in grid]) < _best.fun + 1.92]
    return float(ok.min()), float(ok.max())


_mu, _sg, _w = float(_best.x[0]), float(np.exp(_best.x[1])), float(np.exp(_best.x[2]))
_mci = _ci(0, np.linspace(-60, 5, 131))
_sci = tuple(float(np.exp(x)) for x in _ci(1, np.linspace(np.log(15), np.log(90), 121)))
_deg = lambda x: float(np.degrees(np.arctan(x / L12)))
_P = lambda a, b: float(_norm.cdf((b - _mu) / _sg) - _norm.cdf((a - _mu) / _sg))
out["hits_fit"] = dict(mu=round(_mu, 1), sigma=round(_sg, 1), w=round(_w, 1), mu_ci=[round(x, 1) for x in _mci], sigma_ci=[round(x, 1) for x in _sci], edge=E_MM, l12=round(L12), lc=round(LC), amp=round(AMP, 1),
                       ob_mean=round(_deg(_mu), 2), ob_sd=round(_deg(_sg), 2), cb_mean=round(_deg(_mu) / AMP, 3), cb_sd=round(_deg(_sg) / AMP, 3),
                       cb_mean_ci=[round(_deg(x) / AMP, 3) for x in _mci], cb_sd_ci=[round(_deg(x) / AMP, 3) for x in _sci], counts=CNT,
                       fit=dict(miss_left=round(_P(-1e9, -E_MM), 3), left=round(_P(-E_MM, -_w), 3), full=round(_P(-_w, _w), 3), right=round(_P(_w, E_MM), 3), miss_right=round(_P(E_MM, 1e9), 3)))
print("hits fit:", out["hits_fit"])

# ---- the cue's line in the frames around the hit (contact_height.kick_summary), in a run with the reading that leaves
# the frames after the hit out. Times in ms after contact, distances in mm away from the ball's centre.
import settings
if settings.CONTACT_READING == "before_hit":
    import contact_height
    _k = contact_height.kick_summary(contact_height.saved_shots(paths.OUT))
    _ms = 1000 / 240
    out["kick"] = dict(
        frames=[dict(block=f["block"], n=f["n"], t=round(f["t"] * _ms, 2), d=round(f["d"], 2)) for f in _k["frames"]],
        n_lines=_k["n_lines"], late=dict(n=_k["late"]["n"], median=rd(_k["late"]["median"])), other=dict(n=_k["other"]["n"], median=rd(_k["other"]["median"])),
        bins=[dict(lo=round(b["lo"] * _ms, 2), hi=round(b["hi"] * _ms, 2), n=b["n"], q1=round(b["q1"], 2), median=round(b["median"], 2), q3=round(b["q3"], 2),
                   away=b["away"], toward=b["toward"]) for b in _k["bins"]],
        first=dict(away=_k["first"]["away"], n=_k["first"]["n"], p=_k["first"]["p"]),
        left=dict(n=_k["left"]["n"], median=rd(_k["left"]["median"]), away=_k["left"]["away"], p=_k["left"]["p"]),
        shots=[dict(block=r["block"], n=r["n"], offset=round(r["offset"], 2), v=round(r["v"], 3), u=round(r["u"], 3), d=round(r["d"], 2)) for r in _k["shots"]],
        rank={key: [round(v[0], 3), v[1]] for key, v in _k["rank"].items()},
        by_block={b: {key: (v if key in ("n", "p") else rd(v, 3)) for key, v in q.items()} for b, q in _k["by_block"].items()},
        fit={key: round(v, 3) for key, v in _k["fit"].items()})
    print("kick:", {key: out["kick"][key] for key in ("n_lines", "late", "other", "first", "left", "rank", "fit")}, "bins", [(b["lo"], b["hi"], b["n"], b["median"]) for b in out["kick"]["bins"]])
    # ---- which heights follow ball speed over cue speed more closely on the same shots: the first reading's or this
    # run's (contact_height.against_outside). "all": every shot with both speeds and both readings, the untrusted ones
    # at the height their line gives; "trusted": without the shots this run leaves out.
    _sv = {(s.block, s.n): s for s in contact_height.saved_shots(paths.OUT) if (s.block, s.n) not in contact_height.ZOOMED}
    _rows = []
    for r in rat_all:
        s = _sv.get((r["block"], r["n"]))
        f, g = (None, None) if s is None else (contact_height.first_reading(s.h, s.c, s.cs), contact_height.reading(s.h, s.c, s.cs))
        if f is not None and g is not None:
            _rows.append((f, g.height, r["ratio"], g.ok))
    _chk = {}
    for name, sel in (("all", _rows), ("trusted", [q for q in _rows if q[3]])):
        c = contact_height.against_outside(np.array([q[0] for q in sel]), np.array([q[1] for q in sel]), np.array([q[2] for q in sel]))
        _chk[name] = {key: (v if key in ("n", "p") else round(v, 3)) for key, v in c.items()}
    out["ratio"]["check"] = _chk
    print("ratio check:", _chk)

json.dump(out, open(OUT + "data2.json", "w"), separators=(",", ":"))
import os
print("data2.json", os.path.getsize(OUT + "data2.json"), "bytes")
