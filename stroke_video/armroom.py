"""Room between the stroking arm and the body, from behind (camera B, the ten fast follow clips).

In every second frame of the last five seconds before contact (the warm-up strokes and the final stroke) the bare
forearm and hand, the shirt and the trousers are found by colour. Three things are read from them, in the picture's
plane and in millimetres at the hand's distance (the scale of rear.py, from the forearm's length, about +/-10%):

  to_trousers   the nearest approach of the hand's outline to the outline of the trousers (hip and thigh)
  to_shirt      the nearest approach of the hand's outline to the outline of the shirt
  shirt_meets   how far above the bottom of the hand the shirt's outline first touches the arm's inner edge

A gap seen from behind is a floor for the true distance: two outlines that are apart in the picture cannot touch,
whatever their distances from the camera. Outlines that meet in the picture may or may not touch. The cue's butt end
is not part of the hand's outline; fig_rear.py draws the frames so that it can be judged by eye.

  python armroom.py [shot ...]                    writes out/armroom/<n>.npy for those shots (all ten without
                                                  arguments) and out/armroom.json, the summary of all shots on disk
  python armroom.py --summary                     writes out/armroom.json again from the tracks on disk
  python armroom.py --numbers                     prints what the page's sentences quote from this measurement
  python armroom.py --show N FOLDER OFFSET ...    overlay pictures of shot N at frame offsets from contact
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
from scipy import stats

import paths

X0, X1, Y0, Y1 = 0, 900, 450, 1400    # part of the 1080 x 1920 frame that holds the arm, the hip and the thigh
BEFORE, AFTER, STEP = 1200, 8, 2       # frames before and after contact, and the stride (240 frames per second)
FPS = 240.0
HAND_MM = 90.0                         # the lowest 90 mm of the bare arm is the hand
ARM_MM = 200.0                         # the shirt's meeting point is searched up to here above the bottom of the hand
TOUCH_PX = 3                           # outlines closer than this count as meeting
REAR_KEYS = ["tilt", "ex", "ey", "topy", "wx", "wy", "hx", "hy", "ww", "fw", "bot"]   # columns of out/rear/<n>.npy (rear.KEYS)
REAR_CONTACT = slice(348, 360)         # rows of out/rear/<n>.npy just before contact, as rear_sum.py takes them
FOOT_MM = 318.0 / 294.0                # millimetres per pixel at the feet, as export2.py takes it
SEED = (60, 300, 560, 760)             # x0, x1, y0, y1 inside the crop: hip and upper thigh, trousers in every frame
FINAL_S = 1.0                          # the final stroke: the last second before contact
KEYS = ["to_trousers", "to_shirt", "shirt_meets", "hand_x", "hand_y", "near_x", "near_y", "far_x", "far_y"]
K7, K9, K15 = np.ones((7, 7), np.uint8), np.ones((9, 9), np.uint8), np.ones((15, 15), np.uint8)


def big(mask: np.ndarray, area: int) -> np.ndarray:
    """The connected parts of a mask that cover at least `area` pixels."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return np.isin(lab, [k for k in range(1, n) if st[k, 4] >= area])


def seeded(mask: np.ndarray, seed: tuple[int, int, int, int] = SEED) -> np.ndarray:
    """The connected parts of a mask that reach into the seed box (x0, x1, y0, y1)."""
    _, lab = cv2.connectedComponents(mask.astype(np.uint8))
    x0, x1, y0, y1 = seed
    return np.isin(lab, [k for k in np.unique(lab[y0:y1, x0:x1]) if k])


def colours(bgr: np.ndarray, seed: tuple[int, int, int, int] = SEED) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Masks of the bare arm, the shirt and the trousers in a cropped frame.

    The arm is the skin-coloured part with the most pixels of skin proper: lit trousers pass the loose skin rule of
    rear.py but not the strict one. The table's wood has the trousers' colour, so the trousers are the parts that
    survive a 15 px opening (the wood's trim strips are thinner) and reach into the seed box."""
    h, s, v = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    loose = cv2.morphologyEx(((h <= 22) & (s >= 45) & (s <= 190) & (v >= 105)).astype(np.uint8), cv2.MORPH_OPEN, K7)
    n, lab = cv2.connectedComponents(loose)
    arm = np.zeros(loose.shape, bool)
    if n > 1:
        votes = np.bincount(lab[(h <= 20) & (s >= 105) & (v >= 115)], minlength=n)
        votes[0] = 0
        if votes.max() > 0:              # no skin proper anywhere: no arm in this frame
            arm = lab == int(np.argmax(votes))
    shirt = big(cv2.morphologyEx(((h >= 150) & (h <= 178) & (s >= 50) & (v >= 40)).astype(np.uint8), cv2.MORPH_OPEN, K9), 3000)
    cloth = (h >= 6) & (h <= 26) & (s >= 45) & (s <= 118) & (v >= 40) & (v <= 215) & ~arm & ~shirt
    trousers = seeded(cv2.morphologyEx(cloth.astype(np.uint8), cv2.MORPH_OPEN, K15), seed)
    return arm, shirt, trousers


def nearest(hand: np.ndarray, other: np.ndarray) -> tuple[float, tuple[int, int], tuple[int, int]] | None:
    """Smallest distance in pixels between two masks, with the point of each where it is reached (x, y)."""
    if not hand.any() or not other.any():
        return None
    far, lab = cv2.distanceTransformWithLabels((~other).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    k = int(np.argmin(np.where(hand, far, np.inf)))
    y, x = divmod(k, hand.shape[1])
    oy, ox = np.nonzero(other & (lab == lab[y, x]))
    return float(far[y, x]), (x, y), (int(ox[0]), int(oy[0]))


def measure(bgr: np.ndarray, mm: float, seed: tuple[int, int, int, int] = SEED) -> dict | None:
    """The readings of one cropped frame (KEYS, positions in crop pixels), or None when the arm is not found."""
    arm, shirt, trousers = colours(bgr, seed)
    rows = np.flatnonzero(arm.any(1))
    if rows.size < 150:
        return None
    bottom = int(rows[-1])
    hand = arm.copy()
    hand[: max(0, bottom - int(HAND_MM / mm))] = False
    ys, xs = np.nonzero(hand)
    out = dict.fromkeys(KEYS, np.nan)
    out.update(hand_x=float(xs.mean()), hand_y=float(ys.mean()))
    hit = nearest(hand, trousers)
    if hit:
        out.update(to_trousers=hit[0] * mm, near_x=hit[1][0], near_y=hit[1][1], far_x=hit[2][0], far_y=hit[2][1])
    hit = nearest(hand, shirt)
    if hit:
        out["to_shirt"] = hit[0] * mm
    for y in range(bottom, max(0, bottom - int(ARM_MM / mm)), -1):   # up the arm's inner (left) edge
        cols = np.flatnonzero(arm[y])
        if cols.size and shirt[y, max(0, cols[0] - TOUCH_PX):cols[0]].any():
            out["shirt_meets"] = (bottom - y) * mm
            break
    out["masks"] = {"arm": arm, "shirt": shirt, "trousers": trousers, "hand": hand}
    return out


def load(name: str) -> list[dict]:
    """A result file of the run's out/ folder: one dict per shot."""
    with open(paths.OUT + name) as fh:
        return json.load(fh)


def shot(n: int) -> tuple[int, float, str]:
    """Contact frame, millimetres per pixel at the hand, and clip path of rear shot n."""
    c = next(q["c"] for q in load("rear2.json") if q["n"] == n)
    mm = next(q["mm"] for q in load("rear.json") if q["n"] == n)
    return c, mm, paths.clips("rear")[n - 1]


def times() -> np.ndarray:
    """Seconds relative to contact of the rows of a track."""
    return (np.arange(0, BEFORE + AFTER + 1, STEP) - BEFORE) / FPS


def track(n: int) -> np.ndarray:
    """Readings of shot n, one row per second frame from BEFORE frames ahead of contact to AFTER frames past it."""
    c, mm, clip = shot(n)
    cap = cv2.VideoCapture(clip)
    cap.set(cv2.CAP_PROP_POS_FRAMES, c - BEFORE)
    res = np.full((len(times()), len(KEYS)), np.nan)
    for i in range(BEFORE + AFTER + 1):
        ok, fr = cap.read()
        if not ok:
            break
        if i % STEP:
            continue
        o = measure(fr[Y0:Y1, X0:X1], mm)
        if o:
            res[i // STEP] = [o[k] for k in KEYS]
    return res


def summary(n: int, res: np.ndarray, mm: float) -> dict:
    """One shot's row of out/armroom.json from its track and its scale in mm per pixel. "In the stance" starts when
    the shirt's outline first meets the arm: until then the player is still getting down."""
    t = times()
    gap, meets = res[:, 0], res[:, 2]
    at_shirt = res[:, 1] / mm < TOUCH_PX
    down = np.flatnonzero(np.isfinite(meets) & at_shirt)
    stance = t >= (t[down[0]] if down.size else t[0])
    final = t >= -FINAL_S
    k = int(np.flatnonzero(final)[np.nanargmin(gap[final])])
    j = int(np.flatnonzero(stance)[np.nanargmin(gap[stance])])
    at_contact = (t >= -0.02) & (t <= 0)
    return {"n": n, "frames": int(np.isfinite(gap).sum()), "stance_s": round(float(-t[stance][0]), 2),
            "final_min": round(float(gap[k]), 1), "final_min_ms": round(float(t[k]) * 1000), "final_min_frame": round(float(t[k]) * FPS),
            "stance_min": round(float(gap[j]), 1), "stance_min_s": round(float(t[j]), 2),
            "contact": round(float(np.nanmedian(gap[at_contact])), 1),
            "shirt_meets": round(float(np.nanmedian(meets[stance])), 0), "shirt_share": round(float(np.mean(at_shirt[stance])), 2)}


def outside(n: int, mm: float, rows: slice = REAR_CONTACT) -> float:
    """How far the hand's centre is outside the elbow point, in mm, over rows of rear.py's track (at contact by default)."""
    r = np.load(paths.OUT + f"rear/{n}.npy")
    return float(np.nanmedian((r[:, REAR_KEYS.index("hx")] - r[:, REAR_KEYS.index("ex")])[rows]) * mm)


def numbers() -> None:
    """Prints what the page quotes: the room, what a plumb forearm would leave of it, and what it goes with."""
    rows = load("armroom.json")
    rear = {q["n"]: q for q in load("rear.json")}
    feet = {q["n"]: q for q in load("rear2.json")}
    tracks = [np.load(paths.OUT + f"armroom/{r['n']}.npy") for r in rows]
    gaps = np.concatenate([t[:, 0] for t in tracks])
    px = np.concatenate([t[:, 0] / rear[r["n"]]["mm"] for t, r in zip(tracks, rows)])
    print(f"{len(rows)} shots, {int(np.isfinite(gaps).sum())} frames with a reading of {len(gaps)}; smallest gap on any frame {np.nanmin(gaps):.1f} mm;"
          f" frames where the hand's outline meets the trousers' outline: {int(np.sum(px < TOUCH_PX))}")
    for key, what in (("final_min", "closest in the final stroke"), ("contact", "at contact"), ("stance_min", "closest in the stance, warm-up strokes included"),
                      ("final_min_ms", "time of the closest moment, ms"), ("shirt_meets", "shirt meets the arm, mm above the bottom of the hand"),
                      ("shirt_share", "share of frames on which it does")):
        v = np.array([r[key] for r in rows], float)
        print(f"  {what}: median {np.median(v):.1f}, {v.min():.1f} to {v.max():.1f}; by shot {[r[key] for r in rows]}")
    out = np.array([outside(r["n"], rear[r["n"]]["mm"]) for r in rows])
    left = np.array([r["contact"] for r in rows]) - out
    print(f"hand's centre outside the elbow point at contact: median {np.median(out):.1f} mm, {out.min():.1f} to {out.max():.1f}")
    print(f"  room at contact with the forearm plumb from the same elbow: median {np.median(left):.1f} mm; by shot {[round(float(x), 1) for x in left]}")
    out = np.array([outside(r["n"], rear[r["n"]]["mm"], slice(REAR_CONTACT.stop + r["final_min_frame"] - 2, REAR_CONTACT.stop + r["final_min_frame"] + 3)) for r in rows])
    left = np.array([r["final_min"] for r in rows]) - out
    print(f"  the same at the closest moment of the final stroke: hand {np.median(out):.1f} mm outside, room left {np.median(left):.1f} mm at the median;"
          f" by shot {[round(float(x), 1) for x in left]}")
    room = np.array([r["final_min"] for r in rows])
    order = np.argsort(room)
    back = np.array([rear[r["n"]]["hand_back"] for r in rows])
    print(f"hand's sideways move at the top of the backswing: {back[order[:4]].mean():.1f} mm on the four shots with the least room"
          f" ({sorted(int(rows[k]['n']) for k in order[:4])}), {back[order[4:]].mean():.1f} mm on the other six (negative is toward the body)")
    tried = {"hand's move at the top of the backswing": back,
             "forearm tilt at the set position": np.array([rear[r["n"]]["tilt_addr"] for r in rows]),
             "rear foot across the shot line (larger is toward the cue's side)": np.array([(feet[r["n"]]["rear_foot"]["cx"] - feet[r["n"]]["a_leg"][0]) * FOOT_MM for r in rows]),
             "rear foot along the shot line": np.array([(feet[r["n"]]["rear_foot"]["cy"] - feet[r["n"]]["a_leg"][1]) * FOOT_MM for r in rows]),
             "front foot across the shot line": np.array([(feet[r["n"]]["front_foot"]["cx"] - feet[r["n"]]["a_leg"][0]) * FOOT_MM for r in rows]),
             "shot order": np.array([r["n"] for r in rows], float)}
    print(f"rank correlation of the room (closest in the final stroke) with, {len(tried)} comparisons tried:")
    for name, v in tried.items():
        c = stats.spearmanr(room, v)
        print(f"  {name}: {c.statistic:+.2f} (p {c.pvalue:.2g}, n {len(room)})")


def show(n: int, folder: str, offsets: list[int]) -> None:
    """Overlay pictures for checking the masks by eye."""
    c, mm, clip = shot(n)
    cap = cv2.VideoCapture(clip)
    os.makedirs(folder, exist_ok=True)
    for off in offsets:
        cap.set(cv2.CAP_PROP_POS_FRAMES, c + off)
        ok, fr = cap.read()
        o = measure(fr[Y0:Y1, X0:X1], mm) if ok else None
        if not o:
            print(n, off, "arm not found")
            continue
        v = fr[Y0:Y1, X0:X1].copy()
        for name, col in (("shirt", (255, 255, 0)), ("trousers", (0, 255, 0)), ("arm", (0, 160, 255)), ("hand", (0, 0, 255))):
            v[cv2.morphologyEx(o["masks"][name].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)] = col
        if np.isfinite(o["near_x"]):
            cv2.line(v, (int(o["near_x"]), int(o["near_y"])), (int(o["far_x"]), int(o["far_y"])), (255, 255, 255), 2)
        text = f"{off / FPS * 1000:+.0f} ms  trousers {o['to_trousers']:.0f} mm  shirt {o['to_shirt']:.0f} mm  meets {o['shirt_meets']:.0f} mm up"
        cv2.putText(v, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(folder, f"armroom_{n}_{off:+05d}.jpg"), v, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(n, off, {k: (round(float(o[k]), 1) if np.isfinite(o[k]) else None) for k in KEYS})


def main(argv: list[str]) -> None:
    if argv and argv[0] == "--show":
        show(int(argv[1]), argv[2], [int(a) for a in argv[3:]])
        return
    if argv and argv[0] == "--numbers":
        numbers()
        return
    os.makedirs(paths.OUT + "armroom", exist_ok=True)
    if argv != ["--summary"]:
        for n in [int(a) for a in argv] or list(range(1, 11)):
            np.save(paths.OUT + f"armroom/{n}.npy", track(n))
    rows = [summary(n, np.load(paths.OUT + f"armroom/{n}.npy"), shot(n)[1]) for n in range(1, 11) if os.path.exists(paths.OUT + f"armroom/{n}.npy")]
    with open(paths.OUT + "armroom.json", "w") as fh:
        json.dump(rows, fh, indent=1)
    for r in rows:
        print(r)
    for key in ("final_min", "contact", "stance_min", "shirt_meets"):
        v = np.array([r[key] for r in rows])
        print(f"{key:12s} median {np.median(v):.1f}  smallest {v.min():.1f}  largest {v.max():.1f}  ({len(v)} shots)")


if __name__ == "__main__":
    main(sys.argv[1:])
