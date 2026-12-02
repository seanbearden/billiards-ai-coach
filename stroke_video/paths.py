"""Folder locations and the clip list for the stroke-video analysis.

Every script takes its locations from here, so nothing else holds an absolute path. To run the analysis somewhere else,
set these environment variables before starting (each has a default that fits the machine the analysis was first run on):

  STROKE_CLIPS    folder that holds the filmed clips, at any depth below it (default: the staged upload folder)
  STROKE_REPORT   folder the report is built in: data.json, data2.json, the figures and index.html (default: ../report)
  STROKE_MODELS   folder with the MediaPipe model files pose.task and face.task (default: models/ beside this file)

Tracks and results always go to out/ beside this file. Importing this module moves the working directory to this
folder, so the relative "out/..." names used across the scripts resolve the same way from a shell, from run_all.py and
from an IDE. For a second, independent run, copy the folder and run the copy.

The clip list is clips.csv (written once by make_manifest.py): one row per clip with its block, its shot number in the
block, its file name, size and SHA-256. A clip is found by file name anywhere below STROKE_CLIPS, so the folder layout
there does not matter. The shot number is the row's "n", never the position of the file in a folder listing.
"""
from __future__ import annotations

import csv
import glob
import os

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)


def _folder(name: str, default: str) -> str:
    return os.path.abspath(os.path.expanduser(os.environ.get(name, default))) + "/"


CLIPS_ROOT = _folder("STROKE_CLIPS", os.path.join(HERE, "clips"))
REPORT = _folder("STROKE_REPORT", os.path.join(HERE, "..", "report"))
MODELS = _folder("STROKE_MODELS", os.path.join(HERE, "models"))
OUT = os.path.join(HERE, "out") + "/"
SCRATCH = OUT + "tmp/"                                   # large intermediate files that can be deleted after a run
INPUTS = os.path.join(HERE, "inputs") + "/"
SHOT_LOG = INPUTS + "2026-11-28_shot_log.csv"            # what was called at the table for every shot (typed during the session)
STOP_TABLE = OUT + "stop_side_results.csv"               # long-stop table written by stop_table.py, read by export.py
MANIFEST = os.path.join(HERE, "clips.csv")

# block name in the code -> (folder name the clips were filmed into, block name in the shot log, camera position)
BLOCKS = {
    "stop": ("side-a-stop", "stop_take2", "A"),          # long stop, 15 shots (staged here as behind-stop/stop-<n>/ and stop-13/)
    "adraw": ("side-a-draw", "draw", "A"),               # long draw, 15
    "afollow": ("side-a-slow-follow", "slow_follow", "A"),   # slow follow, 10
    "dstop": ("side-d-stop", "side_pocket_stop", "D"),   # side-pocket stop, 10
    "dfollow": ("side-d-follow", "side_pocket_follow", "D"),
    "ddraw": ("side-d-draw", "side_pocket_draw", "D"),
    "rear": ("rear-fast-follow", "fast_follow", "B"),    # fast follow from behind, 10
    "cut": ("front-cut", "cut", "C"),                    # cut shots from the front, 10
}
SIDE = ("stop", "adraw", "afollow", "dstop", "dfollow", "ddraw")

# SHA-256 of the MediaPipe model files the published numbers were made with (models/README.txt says where they come from)
MODEL_SHA256 = {
    "pose.task": "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b",
    "face.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
}

_rows: list[dict] | None = None
_index: dict[str, list[str]] | None = None


def manifest() -> list[dict]:
    """Rows of clips.csv: block, n, file, bytes, sha256, frames, fps, width, height."""
    global _rows
    if _rows is None:
        with open(MANIFEST, newline="") as fh:
            _rows = [dict(r, n=int(r["n"]), bytes=int(r["bytes"])) for r in csv.DictReader(fh)]
    return _rows


def find(name: str, size: int | None = None) -> str:
    """Absolute path of the clip with this file name, searched below STROKE_CLIPS. With several hits the size decides."""
    global _index
    if _index is None:
        _index = {}
        for f in glob.glob(CLIPS_ROOT + "**/*.MOV", recursive=True):
            _index.setdefault(os.path.basename(f), []).append(f)
    hits = sorted(_index.get(name, []))
    if size is not None and len(hits) > 1:
        hits = [f for f in hits if os.path.getsize(f) == size] or hits
    if not hits:
        raise FileNotFoundError(f"{name} is not below {CLIPS_ROOT} (set STROKE_CLIPS to the folder that holds the clips)")
    return hits[0]


def clips(block: str) -> list[str]:
    """Clip paths of a block in shot order: clips(block)[n - 1] is shot n."""
    rows = sorted((r for r in manifest() if r["block"] == block), key=lambda r: r["n"])
    if not rows:
        raise KeyError(f"no block {block!r} in {MANIFEST}")
    assert [r["n"] for r in rows] == list(range(1, len(rows) + 1)), f"shot numbers of {block} are not 1..{len(rows)}"
    return [find(r["file"], r["bytes"]) for r in rows]


def clip(block: str, n: int) -> str:
    """Clip path of shot n of a block."""
    return clips(block)[n - 1]


def side_jobs() -> list[list]:
    """Rows [block, n, clip path, contact frame, track file] for the 70 side-view clips, from out/side_jobs.json
    (make_jobs.py). The clip is looked up again by its file name, so the list still works after the clips have moved."""
    import json

    with open(OUT + "side_jobs.json") as fh:
        return [[b, n, find(os.path.basename(f)), c, npz] for b, n, f, c, npz in json.load(fh)]


def model(name: str) -> str:
    """Path of a MediaPipe model file, with a clear error if it is missing."""
    p = MODELS + name
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} is missing: see models/README.txt for where the model files come from")
    return p


def fonts() -> tuple[str, str]:
    """(bold, regular) DejaVu Sans for the figure labels: the system copy if there is one, else the copy inside matplotlib."""
    sys_fonts = glob.glob("/usr/share/fonts/**/*.ttf", recursive=True)
    bold = [f for f in sys_fonts if f.endswith("/DejaVuSans-Bold.ttf")]
    reg = [f for f in sys_fonts if f.endswith("/DejaVuSans.ttf")]
    if bold and reg:
        return bold[0], reg[0]
    import matplotlib

    d = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    return os.path.join(d, "DejaVuSans-Bold.ttf"), os.path.join(d, "DejaVuSans.ttf")


if __name__ == "__main__":
    print("clips  ", CLIPS_ROOT, "\nreport ", REPORT, "\nmodels ", MODELS, "\nout    ", OUT, "\nfonts  ", fonts())
    for b in BLOCKS:
        c = clips(b)
        print(f"{b:8s} {len(c):2d} clips, first {os.path.relpath(c[0], CLIPS_ROOT)}")
