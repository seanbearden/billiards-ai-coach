"""Colours drawn on the report's pictures (RGBA), in one place so that a change reaches every picture.

CUE is the cue's line and every other mark that carries the picture's main measurement (the point where the line meets
the ball, the forearm line seen from behind, the cue ball's path, the rings and ticks of "now" against the set
position). It was amber, (255, 196, 0), until 2026-11-30. Amber is as light as the palest things in the pictures (the
lit shaft, the ball) and close to the wood in hue, and what is left, a difference between blue and yellow, is what the
eye resolves worst in a line a few pixels wide. As drawn, 45 percent of the amber marks' pixels on wood and skin
differed from the pixel they covered by less than the floor at which two colours can be told apart. `line_colour.py`
measures that on the report's own pictures and searches the sRGB cube for the colour that stands out most from what
lies under and beside the marks, from the other colours below, and for red-green colour-vision deficiency as well.
The result is this violet: darker than most of what it crosses, lighter than the glove, far in hue from all of it.
README section 11 has the numbers.

  STROKE_CUE=R,G,B[,A]    draws the pictures with another colour for CUE, for a trial. With A = 0 nothing is drawn in
                          its place: that is how line_colour.py gets pictures that show what lies under the lines.
                          Unset, which is how the report is built, CUE is (150, 0, 255, 255).
"""
from __future__ import annotations

import os

RGBA = tuple[int, int, int, int]


def cue_colour(text: str | None) -> RGBA:
    """CUE from the text of STROKE_CUE ("R,G,B" or "R,G,B,A", each 0 to 255); the report's violet if it is empty."""
    if not text:
        return (150, 0, 255, 255)
    try:
        parts = [int(v) for v in text.split(",")]
    except ValueError:
        parts = []
    if len(parts) == 3:
        parts.append(255)
    if len(parts) != 4 or not all(0 <= v <= 255 for v in parts):
        raise ValueError(f"STROKE_CUE must be R,G,B or R,G,B,A with values from 0 to 255, not {text!r}")
    return (parts[0], parts[1], parts[2], parts[3])


CUE: RGBA = cue_colour(os.environ.get("STROKE_CUE"))   # cue line and the picture's main measurement
CUE_TEXT = (214, 190, 255)            # a number that belongs to a CUE mark, written on a dark label
WHT: RGBA = (255, 255, 255, 240)      # ball outline, forearm, references
BLU: RGBA = (120, 200, 255, 255)      # upper arm
PNK: RGBA = (255, 130, 170, 255)      # hand
GRN: RGBA = (90, 230, 160, 255)       # good / reference path
RED: RGBA = (255, 110, 100, 255)
DARK: RGBA = (20, 24, 28, 255)        # outlines of dots, label boxes
