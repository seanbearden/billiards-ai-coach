"""Static README figure: F2 stop-shot tip height (from video) against ladder position (from the drill log)."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "stroke_video" / "f2_in_drill" / "inputs" / "shots_2026-11-30.csv"
OUT = ROOT / "examples" / "stroke_video" / "f2_height_vs_position.png"
TIP_MM = 11.75  # shaft diameter: one tip width
WINDOW_MM = 1.5


def main() -> None:
    rows = [r for r in csv.DictReader(SHOTS.open()) if r["drill"] == "F2" and r["height_mm"]]
    good: dict[int, list[float]] = defaultdict(list)
    for r in rows:
        if r["outcome"] == "good":
            good[int(r["position"])].append(float(r["height_mm"]))
    means = {p: sum(v) / len(v) for p, v in sorted(good.items()) if len(v) >= 2}

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    for outcome, style in (("not good", dict(marker="x", color="#e4572e", s=36, label="not good")),
                           ("good", dict(marker="o", color="#17a673", s=30, label="good stop"))):
        pts = [(int(r["position"]), float(r["height_mm"])) for r in rows if r["outcome"] == outcome]
        jitter = [(p + (0.12 if outcome == "good" else -0.12), h) for p, h in pts]
        ax.scatter(*zip(*jitter), alpha=0.8, **style)
    xs, ys = list(means), list(means.values())
    ax.plot(xs, ys, color="#333", lw=1.5, label="mean of good stops")
    ax.fill_between(xs, [y - WINDOW_MM for y in ys], [y + WINDOW_MM for y in ys], color="#999", alpha=0.18,
                    label=f"±{WINDOW_MM} mm window")
    ax.invert_yaxis()
    ax.set_xlabel("ladder position (cue ball farther from the object ball →)")
    ax.set_ylabel("cue line below centre at the hit (mm)")
    sec = ax.secondary_yaxis("right", functions=(lambda mm: mm / TIP_MM, lambda t: t * TIP_MM))
    sec.set_ylabel("tip widths below centre")
    ax.set_title("F2 stop shot: tip height read from 120 fps video, scored by the drill ladder (70 shots)")
    ax.title.set_fontsize(10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
