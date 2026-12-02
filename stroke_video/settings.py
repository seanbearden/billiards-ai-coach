"""Every value that was set by hand, or read off a printout and typed in, during the analysis of the 2026-11-28 clips.

Each entry says where it came from, so it can be checked, or read again for a new set of clips. The scripts hold two
more kinds of choice that belong to single shots, each with its reason beside it: which shot a figure shows (the
fig_*.py and frames*.py scripts), and the two shots left out of the arm readings (long stop 12, where the pose model
loses the arm, and side-pocket follow 3, where the camera zoomed during the clip: pose_contact.py, export_blocks.py).
"""
from __future__ import annotations

import os
from math import nan

# --- cue tracker (track.py), settings per clip, passed as environment variables by run_all.py ----------------------
# Camera position A (long shots) is what track.py's defaults were set for. Position D (side-pocket shots) has a
# different framing: RSCALE is the size of the picture relative to position A (0.73, from the ball's radius in px);
# CLOTH=1 accepts a shaft column only where open cloth shows just above it and fits the cue's line from the stretch
# nearest the ball outwards (in this view the hand and the bridge overlap the shaft); BANDSPAN=260 keeps the rear tape
# band within 260 px left of the search limit, which lies 900 px behind the ball. Found by trying the tracker on
# side-pocket stop 1.
CAMERA_D = {"RSCALE": "0.73", "CLOTH": "1", "BANDSPAN": "260"}

# Three tracker rules were changed while the clips were first being tracked (2026-11-29, times in UTC). Each clip is
# tracked here under the rules that were in force when its saved track was made, so that every track, and with it every
# published number, comes out again exactly. The README's section on sensitivity gives how far the numbers move when
# every clip is tracked under the final rules instead.
#   first rules  (04:40)  the rear tape band needs the dark wrap on both sides; the ball is locked onto wherever it
#                         first stands still; one lock per clip                       -> long stops 2-8 and 10-15
#   second rules (04:47)  the band needs the dark wrap on one side only; the ball is locked onto only right of column
#                         1400 (in long stops 1 and 9 the ball sits close to the frame's edge and the first rules
#                         found no band or locked too early)                          -> long stops 1 and 9, position D
#   final rules  (06:27)  as the second, and the ball is looked for again after 30 frames without one and locked again
#                         when it rests somewhere else (re-spotted ball, zoom change) -> long draw, slow follow
# For a new set of clips use the final rules for everything: an empty dict.
FIRST_RULES = {"BAND_DARK": "2", "LOCK_XMIN": "0", "RELOCK": "0"}
SECOND_RULES = {"BAND_DARK": "1", "LOCK_XMIN": "1400", "RELOCK": "0"}
FINAL_RULES: dict[str, str] = {}
TRACK_ENV: dict[str, dict[int, dict[str, str]]] = {
    "stop": {n: (SECOND_RULES if n in (1, 9) else FIRST_RULES) for n in range(1, 16)},
    "adraw": {n: FINAL_RULES for n in range(1, 16)},
    "afollow": {n: FINAL_RULES for n in range(1, 11)},
    "dstop": {n: {**SECOND_RULES, **CAMERA_D} for n in range(1, 11)},
    "dfollow": {n: {**SECOND_RULES, **CAMERA_D} for n in range(1, 11)},
    "ddraw": {n: {**SECOND_RULES, **CAMERA_D} for n in range(1, 11)},
}
FINAL_RULES_EVERYWHERE = os.environ.get("STROKE_FINAL_RULES", "0") == "1"     # the sensitivity run: STROKE_FINAL_RULES=1


def track_env(block: str, n: int) -> dict[str, str]:
    """Environment variables for track.py on shot n of a block."""
    env = TRACK_ENV[block][n]
    if FINAL_RULES_EVERYWHERE:
        env = {k: v for k, v in env.items() if k in CAMERA_D}
    return env


# --- contact frames set by hand (block.py) -----------------------------------------------------------------------
# {block: {shot: (first frame the ball has moved, sub-frame contact index, ball speed in px/s)}}
# Long draw 1, 11 and 12: the cue ball sits at the edge of the frame, so its leading edge leaves the picture within a
# frame or two and the automatic search fails (11, 12) or finds a later movement (1). The frames were read by stepping
# through the clips. The ball speed of 11 and 12 could not be read and stays empty.
CONTACT_BY_HAND: dict[str, dict[int, tuple[int, float, float]]] = {
    "adraw": {1: (2452, 2451.8, 4320.0), 11: (1920, 1919.3, nan), 12: (2331, 2330.5, nan)},
}

# --- tip height at contact, side views (block.py, stop_table.py) ---------------------------------------------------
# "before_hit"  the reading of contact_height.py, which the published report uses since 2026-11-30, 17:54 UTC: a line
#               that ignores outliers, through the last 8 frames taken before the contact time. A shot with fewer than
#               6 frames on that line is marked as not to be trusted.
# "first"       the reading of the report as first published (its versions up to 2026-11-30, 04:16 UTC): a least-squares
#               line through the 8 frames before the first frame in which the ball has moved, read at the contact time.
#               On 26 of the 70 side-view shots the last of those frames was taken just after the hit, and the height
#               comes out too far from the centre.
# The evidence, and how far each block's numbers move, is in contact_height.py and in the README's section on what
# should be done differently. A run gives the published numbers without a setting; STROKE_CONTACT_READING=first gives
# the first version's files again, byte for byte.
CONTACT_READING = os.environ.get("STROKE_CONTACT_READING", "before_hit")
if CONTACT_READING not in ("first", "before_hit"):
    raise SystemExit(f"STROKE_CONTACT_READING={CONTACT_READING!r}: use first or before_hit")
# What a run with "before_hit" does with a shot whose height cannot be trusted:
# "leave_out"   it saves no contact height for the shot, so every figure that uses the height (tip rise, the scatter of
#               a block, the fits against elbow, lever and speed ratio) leaves the shot out, as it does for a shot that
#               was not measured. The height the line gives is saved beside it as contact_untrusted and shown as such.
# "keep"        it saves that height like any other, to see how far the results depend on these shots.
# Set with STROKE_CONTACT_UNTRUSTED=keep. It changes nothing in a run with the reading "first".
CONTACT_UNTRUSTED = os.environ.get("STROKE_CONTACT_UNTRUSTED", "leave_out")
if CONTACT_UNTRUSTED not in ("leave_out", "keep"):
    raise SystemExit(f"STROKE_CONTACT_UNTRUSTED={CONTACT_UNTRUSTED!r}: use leave_out or keep")

# --- rear view, first pass (rear.py, frames3.py) -------------------------------------------------------------------
# Time of the tip-on-ball click in each rear clip, in seconds from the start of the clip. Seven are the quiet click
# 0.12 to 0.16 s before the loud ball-on-ball click in the printout of onsets.py; IMG_1094, 1098 and 1099 were read
# with a finer search around that place because the tip click is not among the eight loudest onsets there.
# rear2.py (second pass) finds the same click by rule: within 1 ms on eight clips and 4 ms later on 1098 and 1099.
REAR_TIP_CLICK_S: dict[str, float] = {
    "IMG_1094.MOV": 10.084, "IMG_1095.MOV": 12.243, "IMG_1096.MOV": 13.460, "IMG_1097.MOV": 13.081, "IMG_1098.MOV": 13.466,
    "IMG_1099.MOV": 14.876, "IMG_1100.MOV": 13.517, "IMG_1101.MOV": 13.279, "IMG_1102.MOV": 15.913, "IMG_1103.MOV": 16.087,
}

# --- long stops: the cue ball's speed from the sound (stop_table.py) ----------------------------------------------
# LONG_TRAVEL_M: the cue ball's travel from the tip's hit to the object ball: head spot to centre spot on a 9 ft table
# (25 in = 0.635 m) less one ball diameter (57.15 mm).
# SOUND_DELAY_MS: where the tip's own click sits on the clock of audio.py, which counts from the contact the picture
# shows. Read from the two long stops where that click can be heard: 6.7 ms (long stop 4) and 7.8 ms (long stop 6).
# It lumps together the sound's travel to the phone (about 2 m, 6 ms), the clock difference between the 240 frames per
# second the code counts with and the clips' 239.9 (about 5 ms at 12 s into a clip) and any offset between a clip's
# sound and picture. The ball-on-ball click is read on the same clock, so the speed uses the difference of the two; what
# is left is the clip-to-clip variation of the lump, about 2 ms in 150 ms, or 1.5 percent of the speed.
# stop_table.py takes the first click later than 60 ms after the contact frame. STOP_CLICK_MS_FIRST_RUN holds what was
# typed from audio.py's printout the first time, as a check: stop_table.py reports any shot where the rule and the
# typed value differ by more than 0.15 ms.
LONG_TRAVEL_M = 0.578
SOUND_DELAY_MS = 7.0
STOP_CLICK_MS_FIRST_RUN: dict[int, float] = {1: 148.4, 2: 164.6, 3: 150.9, 4: 146.8, 5: 145.8, 6: 155.0, 7: 160.5, 8: 143.4,
                                             9: 146.8, 10: 144.6, 11: 154.3, 12: 178.4, 13: 144.2, 14: 138.9, 15: 170.2}

# --- side-pocket stop: cue-ball travel to the object ball (export_blocks.py) ---------------------------------------
# From the sound: the time between the two clicks times the ball speed read from the picture, median over the block.
DSTOP_TRAVEL_M = 0.345

# --- the tip's shape (tip_shape.py) ----------------------------------------------------------------------------------
# One photo of the tip from the side against a dark card, taken on 2026-11-30, two days after the session (inputs/).
# Its scale is the ferrule's width, taken as the shaft's diameter at the tip end: 11.75 mm, the maker's figure for
# this shaft. The radius in ferrule widths does not depend on that figure.
TIP_PHOTO = "tip_2026-11-30.jpg"
SHAFT_TIP_MM = 11.75
