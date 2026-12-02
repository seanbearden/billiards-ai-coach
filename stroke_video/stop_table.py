"""Long stops (position A, 15 clips): the per-shot table, out/stop_side_results.csv, and a plot of the tip height over
the last 550 ms, out/stop_tip_height.png.

For every shot: the cue ball's speed from the picture and from the sound, where the cue's line meets the ball at the set
position and at contact (mm below centre), the cue's angle, its speed and acceleration at contact, backswing, pause and
follow-through, how fast the cue's line is rising at contact, and the distance over which the backspin would last.

  speed from the sound   the cue ball travels settings.LONG_TRAVEL_M to the object ball; the time is the first click
                         later than 60 ms after the contact frame (audio.clicks) minus settings.SOUND_DELAY_MS
  tip at contact         the reading of contact_height.py (settings.CONTACT_READING, by default before_hit): a line
                         through frames taken before the hit only, read at the sub-frame contact time, and six more
                         columns that say how many frames lay on the line. A shot whose line cannot be trusted
                         gets no contact height, rise rate or backspin distance (settings.CONTACT_UNTRUSTED).
                         With STROKE_CONTACT_READING=first: the first version's straight line through the cue
                         line's height over the 8 frames before contact, and no extra columns
  backspin distance      v^2 / (mu g) * b (1 - b / 2) with b = 0.76 * (tip offset / ball radius) and mu = 0.2

Reads out/stop_results.json (runall.py), out/stop-<n>.npz (track.py) and the clips' sound. export.py reads the table.

Usage: python stop_table.py
"""
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import audio
import contact_height
import paths
import settings
from analyze import contact_frame

R = json.load(open("out/stop_results.json"))
col = {"forward": "#d1495b", "stun": "#2e7d32", "dead": "#2e7d32", "back": "#1565c0"}
fig, ax = plt.subplots(figsize=(9, 5))
rows = []
for i in range(1, 16):
    o = R[i - 1]
    d = np.load(f"out/stop-{i}.npz")
    L = d["line"]
    c, cs, v = contact_frame(d["lead"], 240.0, "global")
    bx, by, rf = o["ball_fit"]
    rpx = 28.9 * 0.989 / o["mm_per_px"]
    h = -((L[:, 0] * bx + L[:, 1]) - by) / np.hypot(L[:, 0], 1) / rpx          # cue line height at the ball, in ball radii (+ = above centre)
    k = np.arange(c - 132, c)
    hs = np.array([np.nanmedian(h[j - 2:j + 3]) for j in k]) * 28.575
    if i != 14:
        ax.plot((k - c) / 240 * 1000, hs, color=col[o["cb"]], lw=1.2, alpha=.8)
    # the cue ball's click on the object ball: first click later than 60 ms after contact, to 0.1 ms
    late = [t for t, _ in audio.clicks(i) if t > 60]
    click = round(float(late[0]), 1)
    typed = settings.STOP_CLICK_MS_FIRST_RUN.get(i)
    if typed is not None and abs(click - typed) > 0.15:
        print(f"NOTE shot {i}: click at {click} ms by the rule, {typed} ms typed in the first run")
    good = o.get("band_frac", 0) >= 0.8
    row = dict(shot=i, hit_on_2=o["hit"], cue_ball=o["cb"], cb_speed_mps=o["v_cb"],
               cb_speed_audio_avg_mps=round(settings.LONG_TRAVEL_M / ((click - settings.SOUND_DELAY_MS) / 1000), 2),
               tip_mm_below_centre_address=round(-o["tip_offset_addr_r"] * 28.575, 1) if "tip_offset_addr_r" in o else "",
               tip_mm_below_centre_contact=round(-o["tip_offset_r"] * 28.575, 1), cue_elev_deg_contact=o["cue_elev_deg"],
               cue_speed_mps=o["v_cue_impact"] if good else "", cue_accel_mps2=o["accel_at_impact"] if good else "",
               backswing_mm=o["backswing_mm"] if good else "", pause_s=o["pause_s"] if good else "", follow_mm=o["follow_mm"] if good else "")
    # tip at contact from a line through the last 8 frames, read at the sub-frame contact time
    kk = np.arange(c - 8, c)
    ok = np.isfinite(h[kk])
    pf = np.polyfit(kk[ok], h[kk][ok], 1)
    b = -np.polyval(pf, cs)
    more: dict[str, object] = {}
    trusted = True
    if settings.CONTACT_READING == "before_hit":       # only frames taken before the hit, and a line that ignores outliers
        rd = contact_height.reading(h * 28.575, c, cs)  # in mm, as its limit for "on the line" is
        if rd is None:
            raise SystemExit(f"long stop {i}: fewer than {contact_height.MIN_FRAMES} frames with a cue line before contact")
        more = contact_height.saved_fields(rd, round(b * 28.575, 1))
        if more["contact_untrusted"] is not None:
            more["contact_untrusted"] = round(float(more["contact_untrusted"]), 1)
        trusted = contact_height.for_the_run(rd, settings.CONTACT_UNTRUSTED) is not None
        b, pf = -rd.height / 28.575, np.array([rd.slope / 28.575, 0.0])
    be = 0.76 * b
    dst = o["v_cb"] ** 2 / (0.2 * 9.81) * be * (1 - be / 2) if be > 0 else 0
    row["tip_mm_below_centre_contact"] = round(b * 28.575, 1)
    row["rise_rate_mm_per_ms"] = round(pf[0] * 240 / 1000 * 28.575, 3)
    row["pred_backspin_distance_m"] = round(dst, 2)
    if not trusted:                                     # no contact height for this shot: the three cells stay empty
        row.update(tip_mm_below_centre_contact="", rise_rate_mm_per_ms="", pred_backspin_distance_m="")
    row.update(more)
    rows.append(row)
ax.axhline(0, color="k", lw=.6)
ax.set_xlabel("time before contact (ms)")
ax.set_ylabel("cue line height at cue ball (mm, 0 = centre)")
ax.set_title("Stop shots, side view: where the cue points during the final stroke\nred = ran forward, green = stun/dead, blue = came back (stop-14 omitted, noisy)")
ax.grid(alpha=.3)
fig.tight_layout()
fig.savefig("out/stop_tip_height.png", dpi=140)
with open(paths.STOP_TABLE, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("wrote", paths.STOP_TABLE, len(rows), "rows; mean tip below centre at contact",
      round(float(np.mean([r["tip_mm_below_centre_contact"] for r in rows if r["tip_mm_below_centre_contact"] != ""])), 2), "mm")
