"""Front view (cut.py): the frame in which the object ball is struck, found as the first frame from which it moves away
from its rest position.

Input is the object ball's track from the first pass of cut.py: one row [x, y, r] per frame, in pixels of the full
frame, NaN where no ball was found.

Why this needs care. The hall lights flicker at 120 Hz and the clips run at 240 frames per second, so every other frame
is lit differently. The ball's blob is cut out by colour thresholds, so its outline, and with it the detected centre,
alternates between two places from one frame to the next: by 0.8 to 7.8 px in the ten cut clips of 2026-11-28. Seen
from one fixed point, a ball at rest is then close in one frame and several px away in the next.

The rule. Frame i is the collision when
  1. the ball moves away: in each of the frames i to i+4 it is more than MOVED_PX from its rest position, and farther
     in every frame than in the one before;
  2. it was at rest before: over the REST_FRAMES frames before i, the median distance from the rest position is under
     a limit. This is measured on the mean of each pair of neighbouring frames, in which the flicker cancels.
The first such frame counts. The search runs twice. The first pass takes the rest position from the last three quarters
of the clip and allows LOOSE_PX, because the ball's detected place over the whole clip lies up to 3 px from its place
just before the shot. The second pass takes the rest position from the REF_FRAMES frames before the collision that the
first pass found, and allows STRICT_PX. If the second pass finds a frame, that frame counts, otherwise the first pass's.

History. Until 2026-11-30 condition 2 used the single frames, with a limit of 3 px in both passes. With flicker the
median distance of single frames can be as large as half the jump between the two places. On cut shot 6 (jump 7.8 px)
the first pass measured 2.94 px on the machine of the first run, where the search passed, and 3.87 px on a Mac, where
it found no shot. On frame pairs the ten clips give at most 3.1 px in the first pass and 0.3 to 1.7 px in the second
(3.07 and 0.80 px for cut shot 6), and the same collision frame in all ten.

Limit. Condition 1 still looks at single frames, as it always did, so that this session's collision frames stay what
they are. A flicker jump larger than MOVED_PX could therefore make the last frame at rest look like the first frame of
the move. Of the ten clips only cut shot 6 comes near: every other frame at rest is 5.7 to 6.1 px from the rest
position, and the last one before the collision is 1.9 px from it. For a new session, judge the move on frame pairs too.

  python collision.py out/cut/*.npz     replays the rule on saved tracks: frame saved, frame found, the two rest values
"""
from __future__ import annotations

import sys

import numpy as np

MOVED_PX = 6.0        # farther than this from the rest position counts as having moved away
LOOSE_PX = 6.0        # "at rest", first pass: against the rest position over the last three quarters of the clip
                      # (as far as MOVED_PX: the ball has not moved away)
STRICT_PX = 3.0       # "at rest", second pass: against the rest position in the REF_FRAMES frames before the collision
REST_FRAMES = 60      # frames before the collision over which the ball must have been at rest
REF_FRAMES = 300      # frames before the collision from which the second pass takes the rest position
FIRST_FRAME = 200     # the search starts here


def pair_mean(track: np.ndarray) -> np.ndarray:
    """The mean of each frame with the next one. Where one of the two is missing, the other; the last frame as it is."""
    a, b = track[:-1], track[1:]
    out = track.copy()
    out[:-1] = np.where(np.isnan(a), b, np.where(np.isnan(b), a, (a + b) / 2))
    return out


def find(ob: np.ndarray) -> tuple[int | None, np.ndarray, list[float]]:
    """The collision frame (None if the ball never leaves), the ball's rest position [x, y, r] from the single frames,
    and the rest value of each pass that found a frame: the median distance of the frame pairs from the rest position
    over the REST_FRAMES frames before that frame, in px, to set against LOOSE_PX and STRICT_PX."""
    n = len(ob)
    obp = pair_mean(ob)
    ob0, ob0p = np.nanmedian(ob[n // 4:], 0), np.nanmedian(obp[n // 4:], 0)
    coll: int | None = None
    rest_px: list[float] = []
    for limit in (LOOSE_PX, STRICT_PX):
        dd = np.hypot(ob[:, 0] - ob0[0], ob[:, 1] - ob0[1])
        ddp = np.hypot(obp[:, 0] - ob0p[0], obp[:, 1] - ob0p[1])
        for i in range(FIRST_FRAME, n - 6):
            if np.all(dd[i:i + 5] > MOVED_PX) and np.all(np.diff(dd[i:i + 5]) > 0) and np.nanmedian(ddp[i - REST_FRAMES:i]) < limit:
                coll = i
                rest_px.append(round(float(np.nanmedian(ddp[i - REST_FRAMES:i])), 2))
                break
        if coll:
            ob0, ob0p = np.nanmedian(ob[coll - REF_FRAMES:coll - 5], 0), np.nanmedian(obp[coll - REF_FRAMES:coll - 5], 0)
    return coll, ob0, rest_px


if __name__ == "__main__":
    print(f"limits: first pass {LOOSE_PX} px, second pass {STRICT_PX} px")
    for path in sys.argv[1:]:
        d = np.load(path)
        coll, _, rest_px = find(d["OB"])
        saved = int(d["coll"]) if "coll" in d.files else None
        print(f"{path}: saved {saved}, found {coll}, {'same' if coll == saved else 'DIFFERENT'}, rest px {rest_px}")
