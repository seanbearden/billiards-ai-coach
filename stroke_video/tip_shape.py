"""Shape of the tip from one side photo: the dome's outline, a circle fitted to it, and a nickel and a dime beside it.

The outline of the dome against the dark card is found column by column (the row where the brightness crosses half
way from the card to the tip, to a fraction of a pixel). A circle is fitted to the middle part of it by least squares
on the distances. The ferrule's two edges give the scale: the ferrule is as wide as the shaft's tip end.

  python tip_shape.py [photo] [ferrule width in mm]      default: the photo and the width named in settings.py

Prints the radius for five spans, the symmetry of the two sides and the gaps to a nickel and to a dime, and draws
report/tip_shape.jpg. Coin radii are half the US Mint's diameters: nickel 21.21 mm, dime 17.91 mm.
"""
from __future__ import annotations

import sys

import numpy as np
from PIL import Image

import paths
import settings

NICKEL_MM, DIME_MM = 21.21 / 2, 17.91 / 2
SPAN = 0.9          # the fit uses the middle 90% of the tip's width


def luma(path: str) -> np.ndarray:
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=float)
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def smooth(a: np.ndarray, k: int = 5) -> np.ndarray:
    """Box blur of size k along both axes."""
    ker = np.ones(k) / k
    a = np.apply_along_axis(lambda v: np.convolve(v, ker, mode="same"), 0, a)
    return np.apply_along_axis(lambda v: np.convolve(v, ker, mode="same"), 1, a)


def crossing(profile: np.ndarray, level: float) -> float | None:
    """First index where the profile rises through level, linearly interpolated."""
    above = profile >= level
    idx = np.flatnonzero(above[1:] & ~above[:-1])
    if idx.size == 0:
        return None
    i = int(idx[0])
    return i + (level - profile[i]) / (profile[i + 1] - profile[i])


def fit_circle(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """Least-squares circle through points: centre x, centre y, radius, rms distance of the points from it."""
    a = np.c_[2 * x, 2 * y, np.ones_like(x)]
    sol, *_ = np.linalg.lstsq(a, x**2 + y**2, rcond=None)
    cx, cy = float(sol[0]), float(sol[1])
    r = float(np.sqrt(sol[2] + cx**2 + cy**2))
    for _ in range(50):   # Gauss-Newton on the geometric distances
        dx, dy = x - cx, y - cy
        d = np.hypot(dx, dy)
        step, *_ = np.linalg.lstsq(np.c_[-dx / d, -dy / d, -np.ones_like(d)], -(d - r), rcond=None)
        cx, cy, r = cx + step[0], cy + step[1], r + step[2]
        if np.abs(step).max() < 1e-9:
            break
    return cx, cy, r, float(np.sqrt(np.mean((np.hypot(x - cx, y - cy) - r) ** 2)))


def ferrule(g: np.ndarray, card: float) -> tuple[float, float, float]:
    """Width in pixels, centre column and tilt in degrees of the ferrule, from rows 72% to 86% down the photo."""
    h, w = g.shape
    edges = []
    for r in range(int(0.72 * h), int(0.86 * h), 20):
        level = (card + float(np.percentile(g[r], 90))) / 2
        left, right = crossing(g[r], level), crossing(g[r][::-1], level)
        if left is not None and right is not None:
            edges.append((r, left, w - 1 - right))
    e = np.array(edges)
    mid = (e[:, 1] + e[:, 2]) / 2
    return float((e[:, 2] - e[:, 1]).mean()), float(mid.mean()), float(np.degrees(np.arctan(np.polyfit(e[:, 0], mid, 1)[0])))


def outline(g: np.ndarray, card: float, xc: float, fw: float) -> np.ndarray:
    """Points (column, row) on the dome's upper outline, every fourth column across the tip."""
    pts = []
    for c in range(int(xc - 0.5 * fw), int(xc + 0.5 * fw), 4):
        col = g[: int(0.6 * g.shape[0]), c]
        top = float(np.percentile(col, 97))
        y = crossing(col, (card + top) / 2) if top - card >= 25 else None
        if y is not None:
            pts.append((c, y))
    return np.array(pts)


def measure(path: str, ferrule_mm: float) -> dict:
    """The ferrule's width and axis, the outline, a circle for each of five spans, and the gaps to the two coins."""
    g = smooth(luma(path))
    card = float(np.median(g[: g.shape[0] // 8]))
    fw, xc, tilt = ferrule(g, card)
    p = outline(g, card, xc, fw)
    mm = ferrule_mm / fw
    fits = {}
    for span in (0.5, 0.6, 0.7, 0.8, 0.9):
        m = np.abs(p[:, 0] - xc) <= span * fw / 2
        cx, cy, r, rms = fit_circle(p[m, 0], p[m, 1])
        fits[span] = {"cx": cx, "cy": cy, "r": r, "rms": rms, "widths": r / fw, "mm": r * mm}
    f = fits[SPAN]
    apex = f["cy"] - f["r"]
    off = np.abs(p[:, 0] - f["cx"]) * mm
    inside = off <= SPAN * ferrule_mm / 2
    drop = (p[:, 1] - apex) * mm                       # how far the outline is below the fitted apex, mm
    gaps = {name: float(np.max(np.abs(drop[inside] - (rad - np.sqrt(rad**2 - off[inside] ** 2)))))
            for name, rad in (("nickel", NICKEL_MM), ("dime", DIME_MM))}
    left, right = p[p[:, 0] < xc], p[p[:, 0] >= xc]
    sym = max(abs(float(np.interp(xc - a * fw, left[:, 0], left[:, 1]) - np.interp(xc + a * fw, right[:, 0], right[:, 1]))) for a in (0.1, 0.2, 0.3, 0.4, 0.45)) * mm
    return {"fw": fw, "xc": xc, "tilt": tilt, "mm": mm, "pts": p, "fits": fits, "apex": apex, "gaps": gaps, "sym": sym, "off_axis": (f["cx"] - xc) * mm}


def draw(path: str, m: dict, ferrule_mm: float) -> None:
    from PIL import ImageDraw

    import figlib
    from palette import BLU, CUE, WHT

    f = m["fits"][SPAN]
    fw, xc = m["fw"], m["xc"]
    x0, y0 = int(xc - 0.8 * fw), int(m["apex"] - 0.28 * fw)
    box = (x0, y0, int(xc + 0.8 * fw), int(m["apex"] + 0.95 * fw))
    z = 900 / (box[2] - box[0])
    im = Image.open(path).convert("RGB").crop(box)
    im = im.resize((900, int(im.size[1] * z)), Image.LANCZOS).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    pm = lambda x, y: ((x - x0) * z, (y - y0) * z)

    def arc(radius_px: float, half_width: float, fill, width: int, dash: bool) -> None:
        xs = np.linspace(-half_width, half_width, 121)
        pts = [pm(f["cx"] + a, m["apex"] + radius_px - np.sqrt(radius_px**2 - a**2)) for a in xs]
        for i in range(len(pts) - 1):
            if not dash or (i // 4) % 2 == 0:
                dr.line((*pts[i], *pts[i + 1]), fill=fill, width=width)

    arc(DIME_MM / m["mm"], 0.5 * fw, BLU, 3, True)
    arc(NICKEL_MM / m["mm"], 0.5 * fw, WHT, 3, True)
    arc(f["r"], SPAN * fw / 2, CUE, 4, False)
    ya = pm(0, m["apex"] + 0.80 * fw)[1]
    dr.line((pm(xc - fw / 2, 0)[0], ya, pm(xc + fw / 2, 0)[0], ya), fill=WHT, width=3)
    for x in (xc - fw / 2, xc + fw / 2):
        dr.line((pm(x, 0)[0], ya - 10, pm(x, 0)[0], ya + 10), fill=WHT, width=3)
    figlib.label(dr, (pm(xc, 0)[0], ya - 16), f"ferrule {ferrule_mm:g} mm", figlib.FB(22), anchor="ms")
    figlib.label(dr, (14, 14), "The tip, side on: its dome against a nickel and a dime", figlib.FB(26))
    figlib.label(dr, (14, 62), f"violet: circle fitted to the dome, radius {f['mm']:.1f} mm", figlib.FR(21))
    figlib.label(dr, (14, 98), f"dashed white: nickel, {NICKEL_MM:.1f} mm    dashed blue: dime, {DIME_MM:.1f} mm", figlib.FR(21))
    print("tip_shape.jpg", figlib.save(im, ov, "tip_shape.jpg", q=88))


def main(argv: list[str]) -> None:
    path = argv[0] if argv else paths.INPUTS + settings.TIP_PHOTO
    ferrule_mm = float(argv[1]) if len(argv) > 1 else settings.SHAFT_TIP_MM
    m = measure(path, ferrule_mm)
    print(f"ferrule {m['fw']:.1f} px wide, tilt {m['tilt']:.2f} deg, {m['mm'] * 1000:.2f} micrometres per pixel, {len(m['pts'])} outline points")
    for span, f in m["fits"].items():
        print(f"middle {span:.0%} of the width: radius {f['widths']:.3f} ferrule widths = {f['mm']:.2f} mm, rms {f['rms'] * m['mm']:.3f} mm")
    print(f"centre of the fitted circle {m['off_axis']:+.3f} mm from the ferrule's axis; the two sides differ by at most {m['sym']:.3f} mm")
    print(f"largest gap over the middle {SPAN:.0%}: to a nickel {m['gaps']['nickel']:.3f} mm, to a dime {m['gaps']['dime']:.3f} mm")
    draw(path, m, ferrule_mm)


if __name__ == "__main__":
    main(sys.argv[1:])
