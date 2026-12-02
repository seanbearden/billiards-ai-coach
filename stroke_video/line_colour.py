#!/usr/bin/env python3
"""Which colour should the cue line have? Measured on the report's own pictures.

  python line_colour.py draw TRIAL                  draw every picture of the report three more times: into TRIAL/plain
                                                    with the marks left out, into TRIAL/black and TRIAL/white with the
                                                    marks in black and in white (side by side, about 9 minutes)
  python line_colour.py draw TRIAL 255,196,0        once more with the marks in a colour to try, into TRIAL/255-196-0
  python line_colour.py measure TRIAL [FOLDER ...]  the table of colours and a search for the best one; for every FOLDER
                                                    of pictures drawn with a colour (../report, TRIAL/255-196-0) also how
                                                    far its marks stand out as drawn
      --try R,G,B     add a colour to the table (may be repeated)
      --list FILE     read only the pictures named in FILE, one per line (the report folder's files.txt)
      --top N         how many colours of the search to print (default 10)
      --no-search     leave the search out

"The marks" are everything the figure scripts draw in palette.CUE: the cue's line, its dots, rings and ticks, the cue
ball's path. `draw` sets STROKE_CUE and STROKE_REPORT and runs the commands run_all.py runs for the pictures; it writes
the folder TRIAL and appends to out/logs/pictures.log and figures.log, nothing else. `measure` writes nothing.

How it measures.
1. Where the marks are. A pixel belongs to a mark if its lightness in the black drawing or in the white drawing
   differs from the plain picture by more than 25 of 100. Black finds the marks on everything light and white on
   everything dark, and neither has a hue that the JPEG compression could smear into the neighbouring pixels. The
   colour under test plays no part in finding the marks, so a colour that hides on a surface cannot hide that surface.
2. What a mark has to stand out from: the pixels of the plain picture under the marks and up to 8 pixels beside
   them, sorted by colour into surfaces (black and dark, the blue cloth, wood and skin, white and grey, the rest).
3. For a colour, per surface, the 5th percentile of its distance to those pixels: 95 percent of what lies under and
   beside the marks is further from the colour than that. Distances are Euclidean in OKLab times 100 (Ottosson 2020).
   The thresholds are borrowed from a palette check for chart colours: 15 is its floor for two colours that have to
   be told apart, 8 its target under a colour-vision deficiency. The lightness difference alone is given too, because
   a line a few pixels wide is seen mainly by its lightness: the eye resolves colour differences more coarsely than
   lightness differences (Mullen 1985, J. Physiol. 359, 381-400), and the centre of the fovea, about 25 minutes of
   arc across, has no working blue-sensitive cones (Williams, MacLeod and Hayhoe 1981, Vision Research 21,
   1341-1356), so a thin mark that differs from its ground only in blue against yellow is the hardest to see. Each
   number is repeated for red-green and blue-yellow colour-vision deficiency, simulated at full severity (Machado,
   Oliveira and Fernandes 2009).
4. The search runs over the whole sRGB cube in steps of 15 and ranks by the smallest of: the per-surface 5th
   percentiles, the distance to the other colours drawn on the pictures, and 15/8 times the same two under the two
   red-green deficiencies (so that the target 8 there weighs like the floor 15 in normal vision).
5. As drawn. For a folder of pictures drawn with a colour: how far each pixel of a mark differs from the pixel of the
   plain picture it covers. This is the mark as it reaches the page: JPEG stores colour at half the resolution of
   lightness, so a line three pixels wide keeps its lightness and loses part of its colour to its neighbours.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

import palette

RGB = tuple[int, int, int]
REFERENCE = {"plain": "0,0,0,0", "black": "0,0,0", "white": "255,255,255"}          # folder under TRIAL -> STROKE_CUE
OTHER: dict[str, RGB] = {"white": palette.WHT[:3], "light blue": palette.BLU[:3], "pink": palette.PNK[:3],
                         "green": palette.GRN[:3], "red": palette.RED[:3]}           # what else is drawn on the pictures
NAMED: dict[str, RGB] = {"violet": palette.cue_colour(None)[:3], "amber": (255, 196, 0), "magenta": (255, 0, 220),
                         "red": (235, 0, 40), "cyan": (0, 229, 255), "lime": (170, 255, 0), "black": palette.DARK[:3]}
MACHADO = {"protan": ((0.152286, 1.052583, -0.204868), (0.114503, 0.786281, 0.099216), (-0.003882, -0.048116, 1.051998)),
           "deutan": ((0.367322, 0.860646, -0.227968), (0.280085, 0.672501, 0.047413), (-0.011820, 0.042940, 0.968881)),
           "tritan": ((1.255528, -0.076749, -0.178779), (-0.078411, 0.930809, 0.147602), (0.004733, 0.691367, 0.303900))}
VISIONS = ("normal", "protan", "deutan", "tritan")
SURFACES = ("black and dark", "blue cloth", "wood and skin", "white and grey", "other")
MARK = 25.0                 # lightness step (of 100) between the plain picture and the black or white drawing that makes a mark
BESIDE = 8                  # pixels beside a mark that count as its surroundings
FLOOR = 15.0                # OKLab distance below which two colours cannot be relied on to be told apart
PER_SURFACE = 8000          # pixels kept per surface for the table and the search
MIN_SHARE = 0.01            # a surface below this share of the surroundings does not enter the ranking
CVD_WEIGHT = 15 / 8


def linear(rgb: np.ndarray) -> np.ndarray:
    """sRGB 0..255 to linear RGB 0..1."""
    c = np.asarray(rgb, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def oklab(lin: np.ndarray) -> np.ndarray:
    """Linear RGB to OKLab, times 100."""
    lms = np.cbrt(lin @ np.array([[0.4122214708, 0.2119034982, 0.0883024619], [0.5363325363, 0.6806995451, 0.2817188376],
                                  [0.0514459929, 0.1073969566, 0.6299787005]]))
    return 100 * lms @ np.array([[0.2104542553, 1.9779984951, 0.0259040371], [0.7936177850, -2.4285922050, 0.7827717662],
                                 [-0.0040720468, 0.4505937099, -0.8086757660]])


def seen(rgb: np.ndarray, vision: str) -> np.ndarray:
    """OKLab (times 100) of sRGB colours as seen with the given vision."""
    lin = linear(rgb)
    if vision != "normal":
        lin = np.clip(lin @ np.array(MACHADO[vision]).T, 0, 1)
    return oklab(lin)


def marks(plain: np.ndarray, black: np.ndarray, white: np.ndarray) -> np.ndarray:
    """True where a mark was drawn: where the lightness of the black or of the white drawing differs from the plain
    picture by more than MARK. The three are the same picture (h x w x 3, RGB) with the marks left out, black, white."""
    light = seen(plain, "normal")[..., 0]
    return (np.abs(seen(black, "normal")[..., 0] - light) > MARK) | (np.abs(seen(white, "normal")[..., 0] - light) > MARK)


def surroundings(mark: np.ndarray) -> np.ndarray:
    """True under the marks and up to BESIDE pixels beside them."""
    return cv2.dilate(mark.astype(np.uint8), np.ones((2 * BESIDE + 1, 2 * BESIDE + 1), np.uint8)).astype(bool)


def surface(rgb: np.ndarray) -> np.ndarray:
    """Index into SURFACES for each pixel (n x 3, RGB), from lightness, chroma and hue in OKLab."""
    lab = seen(rgb, "normal")
    light, chroma = lab[:, 0], np.hypot(lab[:, 1], lab[:, 2])
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360
    out = np.full(len(rgb), 4)
    out[(chroma >= 3) & (hue >= 20) & (hue <= 110)] = 2
    out[(chroma >= 4) & (hue >= 195) & (hue <= 285)] = 1
    out[chroma < 3] = 3
    out[light < 35] = 0
    return out


def score(cands: np.ndarray, band: np.ndarray, kind: np.ndarray, shares: np.ndarray) -> dict[str, np.ndarray]:
    """For each candidate (n x 3 RGB): per vision the per-surface 5th percentile of the distance to the surroundings
    `band` (`bg`, n x visions x surfaces), of the lightness difference (`dl`), and the distance to the nearest other
    overlay colour (`other`, n x visions); `rank` is the number the search maximises."""
    n = len(cands)
    bg, dl = np.full((n, len(VISIONS), len(SURFACES)), np.nan), np.full((n, len(VISIONS), len(SURFACES)), np.nan)
    other = np.zeros((n, len(VISIONS)))
    for v, vision in enumerate(VISIONS):
        lab_c, lab_b = seen(cands, vision), seen(band, vision)
        other[:, v] = np.min(np.linalg.norm(lab_c[:, None, :] - seen(np.array(list(OTHER.values())), vision)[None], axis=-1), axis=1)
        for s in range(len(SURFACES)):
            px = lab_b[kind == s]
            if len(px) == 0:
                continue
            for i0 in range(0, n, 256):
                diff = lab_c[i0:i0 + 256, None, :] - px[None]
                bg[i0:i0 + 256, v, s] = np.percentile(np.linalg.norm(diff, axis=-1), 5, axis=1)
                dl[i0:i0 + 256, v, s] = np.percentile(np.abs(diff[..., 0]), 5, axis=1)
    use = shares >= MIN_SHARE
    worst_bg = np.nanmin(bg[:, :, use], axis=2)                                      # n x visions
    rank = np.minimum(np.minimum(worst_bg[:, 0], other[:, 0]),
                      CVD_WEIGHT * np.minimum(np.minimum(worst_bg[:, 1], worst_bg[:, 2]), np.minimum(other[:, 1], other[:, 2])))
    return {"bg": bg, "dl": dl, "other": other, "rank": rank}


def as_drawn(drawn: np.ndarray, under: np.ndarray, kind: np.ndarray) -> list[tuple[str, int, float, float, float, float]]:
    """How far the pixels of the marks (`drawn`, n x 3 RGB) differ from the pixels of the plain picture they cover
    (`under`, with their surfaces `kind`). One row per surface that occurs and one for all: name, pixels, median,
    5th percentile, share below FLOOR, and the smaller of the two medians under red-green deficiency."""
    dist = {v: np.linalg.norm(seen(drawn, v) - seen(under, v), axis=-1) for v in ("normal", "protan", "deutan")}
    rows = []
    for name, sel in [(SURFACES[s], kind == s) for s in range(len(SURFACES))] + [("all", np.ones(len(kind), bool))]:
        if sel.any():
            d = dist["normal"][sel]
            rows.append((name, int(sel.sum()), float(np.median(d)), float(np.percentile(d, 5)), float(np.mean(d < FLOOR)),
                         float(min(np.median(dist["protan"][sel]), np.median(dist["deutan"][sel])))))
    return rows


def parse_rgb(text: str) -> RGB:
    r, g, b = (int(v) for v in text.split(","))
    return r, g, b


def read(folder: str, name: str) -> np.ndarray:
    return np.asarray(Image.open(os.path.join(folder, name)).convert("RGB")).astype(int)


def measure(trial: str, folders: list[str], tries: list[RGB], names_file: str | None, top: int, search: bool) -> None:
    ref = {k: os.path.join(trial, k) for k in REFERENCE}
    names = sorted(n for n in os.listdir(ref["plain"]) if n.endswith(".jpg"))
    if names_file:
        with open(names_file) as f:
            wanted = {line.strip() for line in f}
        names = [n for n in names if n in wanted]
    near: list[np.ndarray] = []
    under: list[np.ndarray] = []
    drawn: dict[str, list[np.ndarray]] = {f: [] for f in folders}
    for name in names:
        plain = read(ref["plain"], name)
        mark = marks(plain, read(ref["black"], name), read(ref["white"], name))
        if not mark.any():
            continue                                          # a picture without marks
        near.append(plain[surroundings(mark)])
        under.append(plain[mark])
        for f in folders:
            pic = read(f, name)
            if pic.shape != plain.shape:
                raise SystemExit(f"{name} in {f} has another size than in {ref['plain']}: not the same drawing")
            drawn[f].append(pic[mark])
    if not near:
        raise SystemExit(f"no marks found: {ref['black']} and {ref['white']} do not differ from {ref['plain']}")
    band, covered = np.concatenate(near), np.concatenate(under)
    kind = surface(band)
    shares = np.bincount(kind, minlength=len(SURFACES)) / len(kind)
    print(f"{len(near)} of {len(names)} pictures carry marks: {len(covered)} pixels of marks, {len(band)} pixels under and up to {BESIDE} px beside them")
    for s, name in enumerate(SURFACES):
        med = np.median(band[kind == s], axis=0).astype(int).tolist() if shares[s] else "-"
        print(f"  {name:15s} {100 * shares[s]:5.1f} % of those pixels, median colour {med}")
    rng = np.random.default_rng(1)
    keep = np.concatenate([rng.permutation(np.flatnonzero(kind == s))[:PER_SURFACE] for s in range(len(SURFACES))])
    band, kind = band[keep], kind[keep]
    use = shares >= MIN_SHARE

    def table(title: str, labels: list[str], cands: np.ndarray) -> None:
        r = score(cands, band, kind, shares)
        print(f"\n{title}\n  5th percentile of the distance to each surface (in brackets: of the lightness difference alone), then the"
              "\n  nearest other overlay colour, then the same two as the smallest over red-green deficiency, then the rank number")
        print("  " + " " * 24 + "".join(f"{n:>17s}" for n in SURFACES) + "   other | r-g: surface other tritan: surface | rank")
        for i, label in enumerate(labels):
            cells = "".join(f"{r['bg'][i, 0, s]:9.1f} ({r['dl'][i, 0, s]:4.1f})" if shares[s] else f"{'-':>17s}" for s in range(len(SURFACES)))
            rg_bg = min(np.nanmin(r["bg"][i, 1, use]), np.nanmin(r["bg"][i, 2, use]))
            print(f"  {label:24s}{cells} {r['other'][i, 0]:7.1f} | {rg_bg:12.1f} {min(r['other'][i, 1], r['other'][i, 2]):5.1f} "
                  f"{np.nanmin(r['bg'][i, 3, use]):15.1f} | {r['rank'][i]:4.1f}")

    named = {**{f"{k} {v}": v for k, v in NAMED.items()}, **{f"{c[0]},{c[1]},{c[2]}": c for c in tries}}
    table("Named colours", list(named), np.array(list(named.values())))
    if search:
        steps = np.arange(0, 256, 15)
        grid = np.array([(r, g, b) for r in steps for g in steps for b in steps])
        best = grid[np.argsort(-score(grid, band, kind, shares)["rank"])[:top]]
        table(f"Best {top} of {len(grid)} colours of the sRGB cube (steps of 15)", [f"{c[0]},{c[1]},{c[2]}" for c in best], best)
    kind_under = surface(covered)
    for f in folders:
        print(f"\nAs drawn in {f}: distance between a pixel of a mark and the pixel of the plain picture it covers"
              f"\n  {'':15s} {'pixels':>8s} {'median':>7s} {'5th pct':>8s} {'below ' + format(FLOOR, '.0f'):>9s} {'red-green median':>17s}")
        for name, n, med, low, below, rg in as_drawn(np.concatenate(drawn[f]), covered, kind_under):
            print(f"  {name:15s} {n:8d} {med:7.1f} {low:8.1f} {100 * below:7.1f} % {rg:17.1f}")


def draw_one() -> None:
    """Draw every picture of the report into STROKE_REPORT with STROKE_CUE, both taken from the environment: the four
    first pictures of the stages stop_sum, side_d and data1 of run_all.py, then its stage figures."""
    import run_all  # here and not at the top: importing it moves the working directory to this folder

    run_all.run("pictures", [run_all.cmd(run_all.PY, *args) for args in (("frames.py",), ("frames2.py", 5), ("fig_dstop.py",), ("frames3.py",))])
    run_all.figures()


def draw(trial: str, colours: list[str]) -> None:
    """Start draw_one once per folder, side by side: TRIAL/plain, black and white, or one folder per colour given."""
    jobs = {c.replace(",", "-"): c for c in colours} if colours else REFERENCE
    for colour in jobs.values():
        try:
            palette.cue_colour(colour)                        # refuse a colour that cannot be read before any picture is drawn
        except ValueError:
            raise SystemExit(f"cannot read the colour {colour!r}: give R,G,B or R,G,B,A with values from 0 to 255") from None
    trial = os.path.abspath(trial)                            # before paths is imported: that moves the working directory
    import paths

    running = []
    for name, colour in jobs.items():
        folder = os.path.join(trial, name)
        os.makedirs(folder, exist_ok=True)
        shutil.copyfile(paths.REPORT + "data.json", os.path.join(folder, "data.json"))     # some figure scripts read it there
        env = {**os.environ, "STROKE_REPORT": folder, "STROKE_CUE": colour}
        running.append((folder, subprocess.Popen([sys.executable, os.path.abspath(__file__), "draw-one"], env=env)))
    failed = [folder for folder, p in running if p.wait() != 0]
    if failed:
        raise SystemExit(f"drawing failed for {', '.join(failed)}: see out/logs/pictures.log and figures.log")
    print("drawn:", ", ".join(folder for folder, _ in running))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    d = sub.add_parser("draw", help="draw the pictures once more, without the marks and with them in black and white, or in given colours")
    d.add_argument("trial", help="folder to draw into (made if it is not there)")
    d.add_argument("colours", nargs="*", help="R,G,B or R,G,B,A; without any: plain, black and white")
    sub.add_parser("draw-one", help="what `draw` starts for each folder (STROKE_REPORT and STROKE_CUE from the environment)")
    m = sub.add_parser("measure", help="the table of colours, the search, and the marks as drawn in the given folders")
    m.add_argument("trial", help="folder with plain/, black/ and white/ from `draw`")
    m.add_argument("folders", nargs="*", help="folders of pictures drawn with a colour")
    m.add_argument("--try", dest="tries", type=parse_rgb, action="append", default=[], help="a colour to add to the table, R,G,B")
    m.add_argument("--list", dest="names", help="a file with one file name per line: read only those pictures")
    m.add_argument("--top", type=int, default=10)
    m.add_argument("--no-search", action="store_true")
    a = ap.parse_args()
    if a.what == "draw":
        draw(a.trial, a.colours)
    elif a.what == "draw-one":
        draw_one()
    else:
        measure(a.trial, a.folders, a.tries, a.names, a.top, not a.no_search)


if __name__ == "__main__":
    main()
