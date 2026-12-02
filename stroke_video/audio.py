"""Long stops: the clicks in each clip's sound around the contact frame.

clicks(i) returns the onsets between 0.2 s before and 1.0 s after the contact the picture shows, as
(ms after that contact, loudness relative to the loudest onset). The first one, a few ms after contact, is the tip on
the cue ball when it can be heard; the next, 140 to 180 ms later, is the cue ball on the object ball. stop_table.py uses
that second click for the cue ball's speed from the sound.

Times are counted at 240 frames per second. The clips run at 239.88 to 239.90, so a click 13 s into a clip reads about
5 ms late against the picture. The 7 ms allowance in settings.py was read from the tip click on the same clock, so the
difference between the two clicks, which is what the speed uses, is not affected.

Usage: python audio.py        prints the clicks of the 15 long stops
"""
import json
import subprocess

import numpy as np

import paths
from analyze import contact_frame


def clicks(i: int) -> list[tuple[float, float]]:
    f = paths.clip("stop", i)
    d = np.load(f"out/stop-{i}.npz")
    c, cs, v = contact_frame(d["lead"], 240.0, "global")
    tc = cs / 240
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{tc - 0.2:.4f}", "-t", "1.2", "-i", f, "-map", "0:a:0", "-ac", "1", "-ar", "48000", "-f", "f32le", "-"],
                         capture_output=True).stdout
    x = np.frombuffer(raw, np.float32)
    x = np.diff(x, prepend=0)                      # crude high-pass
    e = np.convolve(x ** 2, np.ones(48) / 48, "same")  # 1 ms energy
    thr = np.median(e) * 50
    on, k = [], 0
    while k < len(e):
        if e[k] > thr and e[k] > 0.02 * e.max():
            j = k + int(np.argmax(e[k:k + 480]))
            on.append(((k / 48000 - 0.2) * 1000, e[j] / e.max()))
            k += int(0.04 * 48000)
        else:
            k += 1
    return on


if __name__ == "__main__":
    R = json.load(open("out/stop_results.json"))
    for i in range(1, 16):
        on = clicks(i)
        print(i, R[i - 1]["cb"], "vcb", R[i - 1]["v_cb"], " onsets ms rel video contact:", [(round(float(t), 1), round(float(a), 2)) for t, a in on[:6]])
