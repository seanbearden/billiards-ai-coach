"""Preview a scene: python preview.py <id> [--times 1,3.5,..] [--video] [--cols 3] [--width 1500]

Without --video: a contact sheet of frames (evenly spread unless --times) at out/tmp/prev_<id>.jpg.
With --video: a silent draft at out/tmp/prev_<id>.mp4.
"""

from __future__ import annotations

import argparse
import importlib
import time

import cv2
import numpy as np

import core
import fx


def all_scenes() -> list[dict]:
    out = []
    for mod in ("scenes_a", "scenes_b", "scenes_c", "scenes_d", "scenes_e", "scenes_f", "scenes_g"):
        try:
            m = importlib.import_module(mod)
        except ModuleNotFoundError as e:
            if e.name != mod:
                raise
            continue
        out += m.SCENES
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sid")
    ap.add_argument("--times", default="")
    ap.add_argument("--n", type=int, default=9)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--width", type=int, default=1560)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--every", type=int, default=1)
    a = ap.parse_args()
    sc = {s["id"]: s for s in all_scenes()}[a.sid]
    c = core.draft_ctx(sc)
    core.TMP.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.video:
        out = core.TMP / f"prev_{a.sid}.mp4"
        core.render(sc, c, out, crf=23, every=a.every)
        print(f"{out}  {c.dur:.1f} s  rendered in {time.time() - t0:.0f} s; checks: {len(c.checks)}")
    else:
        frame = sc["fn"](c)
        ts = [float(x) for x in a.times.split(",")] if a.times else list(np.linspace(0.4, c.dur - 0.4, a.n))
        tw = a.width // a.cols
        th = tw * 9 // 16
        tiles = []
        for t in ts:          # in order: clips are read forward
            img = frame(t).copy()
            core.progress(img, c, t)
            small = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
            cv2.putText(small, f"{t:.1f}s", (tw - 78, th - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            tiles.append(small)
        while len(tiles) % a.cols:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + a.cols]) for i in range(0, len(tiles), a.cols)])
        out = core.TMP / f"prev_{a.sid}.jpg"
        cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 84])
        print(f"{out}  scene {c.dur:.1f} s, cues {({k: round(c.cue(k), 1) for k in c.cues})}  {time.time() - t0:.0f} s")
    bad = [k for k in c.checks if k["what"] in ("ball outline", "cue line") and abs(k["median_px"]) > (0.8 if k["what"] == "ball outline" else 1.5)]
    print("checks:", len(c.checks), "over tolerance:", bad)


if __name__ == "__main__":
    main()
