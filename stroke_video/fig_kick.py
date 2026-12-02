#!/usr/bin/env python3
"""Picture of the cue's line before and after the hit on one shot: fig_kick_1.jpg .. fig_kick_4.jpg in the report folder.

Long draw 13 (the shot of the strip in the report's section 02) in four frames in a row, from the last frame taken
before the contact time to the third frame after it. On each tile:

  white ring     the cue ball where it lay before the hit, with its horizontal centre line
  dashed white   the line through the frames a full frame or more before contact, carried on to this frame's time
                 (the line contact_height.after_the_hit measures against, so no frame shown helped to make it)
  violet         the cue's line as the tracker fitted it in this frame
  labels         the frame's time from contact, and how far the violet line lies from the dashed one where they pass
                 the ball's centre (+ = farther from the centre)

Reads report/data.json (long stop) or out/<block>.json, the shot's track and its clip. The picture does not depend on how a run reads the contact
height (settings.CONTACT_READING), because it shows single frames and the line before the hit only.

Usage: python fig_kick.py [block] [shot]        default: adraw 13
"""
from __future__ import annotations

import sys

import numpy as np

import contact_height as ch
import figlib as fl
import paths
import routine2

ZOOM = 6
BOX = (-140, -50, 60, 50)          # crop around the ball's centre in the clip's pixels: left, top, right, bottom
FRAMES_SHOWN = 4


def line_before(shot: ch.Shot, line: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Theil-Sen lines through the frames a full frame or more before contact: (slope, level) of the cue line's height
    at the ball in mm, and (slope, level) of the cue line's own slope in the picture, both against the frame number.
    None when those frames do not lie on a line (as in contact_height.after_the_hit)."""
    kk = ch.frames_before(shot.h, shot.c, shot.cs, gap=1.0)
    if len(kk) < ch.MIN_NEAR:
        return None
    x = kk.astype(float)
    height = ch.theil_sen(x, shot.h[kk])
    if 1.4826 * float(np.median(np.abs(shot.h[kk] - (height[0] * x + height[1])))) > ch.NEAR_MM:
        return None
    return height, ch.theil_sen(x, line[kk, 0])


def main(block: str, n: int) -> None:
    shot = next(s for s in ch.saved_shots(paths.OUT) if (s.block, s.n) == (block, n))
    job = fl.JOBS[(block, n)]
    clip = job[2]
    track = fl.side_track(block, n)
    line = track["line"].astype(float)
    meta = routine2.meta()[(block, n)]                        # contact frame, mm per pixel and the ball's centre
    bx, by, px_per_mm = meta["ball"][0], meta["ball"][1], 1.0 / meta["mm"]
    radius = ch.BALL_RADIUS_MM * px_per_mm
    before = line_before(shot, line)
    if before is None:
        raise SystemExit(f"{ch.BLOCKS[block]} {n}: the frames before contact do not lie on a line, choose another shot")
    (sh, lh), (sa, la) = before
    side = float(np.sign(sh * shot.cs + lh))                    # +1 for a hit above the centre, -1 below
    first = ch.last_frame_before(shot.cs)
    frames = fl.grab(clip, range(first, first + FRAMES_SHOWN))
    for j, k in enumerate(range(first, first + FRAMES_SHOWN), 1):
        box = (bx + BOX[0], by + BOX[1], bx + BOX[2], by + BOX[3])
        im, ov, dr, at = fl.canvas(frames[k], box, ZOOM)
        centre = at(bx, by)
        fl.ring(dr, centre, radius * ZOOM, width=2)
        dr.line((centre[0] - radius * ZOOM - 14, centre[1], centre[0] + radius * ZOOM + 14, centre[1]), fill=(255, 255, 255, 200), width=1)
        a0 = sa * k + la                                        # the line before the hit, carried on to frame k
        b0 = by - (sh * k + lh) * float(np.hypot(a0, 1)) * px_per_mm - a0 * bx
        fl.dashed(dr, at(box[0], a0 * box[0] + b0), at(bx + radius, a0 * (bx + radius) + b0), width=3, dash=12, gap=9)
        a1, b1 = float(line[k, 0]), float(line[k, 1])           # the cue's line in this frame
        dr.line((*at(box[0], a1 * box[0] + b1), *at(bx + radius, a1 * (bx + radius) + b1)), fill=fl.CUE, width=4)
        fl.dot(dr, at(bx, a0 * bx + b0), r=7, fill=fl.WHT)
        fl.dot(dr, at(bx, a1 * bx + b1), r=9)
        away = float(shot.h[k] - (sh * k + lh)) * side
        ms = (k - shot.cs) / 240 * 1000
        when = f"{abs(ms):.1f} ms {'before' if ms < -0.05 else 'after'} contact" if abs(ms) > 0.05 else "At contact"
        fl.label(dr, (18, 18), when, fl.FB(44))
        text = "On the line it was following" if abs(away) < 0.3 else f"{abs(away):.1f} mm {'farther from' if away > 0 else 'nearer to'} centre"
        fl.label(dr, (18, (BOX[3] - BOX[1]) * ZOOM - 22), text, fl.FB(42), anchor="ls")
        size = fl.save(im, ov, f"fig_kick_{j}.jpg", q=88)
        print(f"fig_kick_{j}.jpg {size}: frame {k}, {ms:+.1f} ms, {away:+.2f} mm away from the centre")
    u = ch.surface_speed(shot.v, sh * shot.cs + lh) if shot.v else float("nan")
    print(f"{ch.BLOCKS[block]} {n}: ball {shot.v:.2f} m/s, line before the hit {abs(sh * shot.cs + lh):.1f} mm from centre at contact, "
          f"surface speed at the tip {u:.2f} m/s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "adraw", int(sys.argv[2]) if len(sys.argv) > 2 else 13)
