"""Writes clips.csv: one row per filmed clip with its block, shot number, file name, size, SHA-256 and video facts.

This is the one place where the folder layout of the clips is read. Shot numbers follow the order the clips were filmed
in, which is the order of the file names inside each block's folder. The long-stop block is the exception: its clips
were staged one folder per shot (behind-stop/stop-<n>/ and stop-13/), so there the folder name gives the shot number
(shot 14 is IMG_0999.MOV, filmed before the others and kept).

Run it once when the clips are first laid down, then keep clips.csv with the code: every later run finds the clips by
file name and checks nothing else, and `python make_manifest.py --check` verifies the files on disk against the list.

Usage: python make_manifest.py            write clips.csv from the folders below STROKE_CLIPS
       python make_manifest.py --check    compare size and SHA-256 of every clip on disk with clips.csv
"""
from __future__ import annotations

import csv
import glob
import hashlib
import os
import re
import sys

import cv2

import paths

FIELDS = ["block", "n", "file", "bytes", "sha256", "frames", "fps", "width", "height"]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def video_facts(path: str) -> dict:
    cap = cv2.VideoCapture(path)
    out = {"frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), "fps": round(cap.get(cv2.CAP_PROP_FPS), 3),
           "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()
    return out


def block_clips(block: str) -> list[tuple[int, str]]:
    """(shot number, path) for every clip of a block, read from the folder layout."""
    root, folder = paths.CLIPS_ROOT, paths.BLOCKS[block][0]
    if block == "stop":
        hits = glob.glob(f"{root}**/behind-stop/stop-*/*.MOV", recursive=True) + glob.glob(f"{root}**/side-a-stop/stop-*/*.MOV", recursive=True)
        seen = {int(re.search(r"stop-(\d+)/", f).group(1)) for f in hits}
        hits += [f for f in glob.glob(f"{root}stop-*/*.MOV") if int(re.search(r"stop-(\d+)/", f).group(1)) not in seen]   # shot 13 was staged on its own
        return sorted((int(re.search(r"stop-(\d+)/", f).group(1)), f) for f in hits)
    files = sorted(glob.glob(f"{root}**/{folder}/*.MOV", recursive=True), key=os.path.basename)
    return list(enumerate(files, 1))


if __name__ == "__main__":
    if "--check" in sys.argv:
        bad = 0
        for r in paths.manifest():
            f = paths.find(r["file"], r["bytes"])
            ok = os.path.getsize(f) == r["bytes"] and sha256(f) == r["sha256"]
            bad += not ok
            if not ok:
                print("DIFFERENT", r["block"], r["n"], f)
        print(len(paths.manifest()), "clips checked,", bad, "different from clips.csv")
        sys.exit(1 if bad else 0)
    rows = []
    for block in paths.BLOCKS:
        for n, f in block_clips(block):
            rows.append(dict(block=block, n=n, file=os.path.basename(f), bytes=os.path.getsize(f), sha256=sha256(f), **video_facts(f)))
        print(block, sum(r["block"] == block for r in rows), "clips")
    with open(paths.MANIFEST, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print("wrote", paths.MANIFEST, len(rows), "rows,", round(sum(r["bytes"] for r in rows) / 1e9, 2), "GB")
