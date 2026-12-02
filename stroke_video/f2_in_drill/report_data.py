"""Write the numbers behind the follow-up report's charts to report_data.json.

Everything is computed from inputs/shots_2026-11-30.csv with the functions of f2_session.py, so the
page holds no number that this script does not print.

    python report_data.py [--out report_data.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from f2_session import SHOTS, WINDOW_MM, Shot, goods_line, read_shots, scatter, stop_rate

Z90 = 1.6449


def wilson(k: int, n: int, z: float = Z90) -> tuple[float, float]:
    """Wilson score interval for a rate k/n (90% by default); sound at k = 0 and k = n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def known(shots: list[Shot], drill: str) -> list[Shot]:
    """Shots of one drill; read_shots already leaves out the shots without a result."""
    return [s for s in shots if s.drill == drill]


def by_position(shots: list[Shot]) -> list[dict[str, float | int]]:
    rows = []
    for p in sorted({s.position for s in shots}):
        here = [s for s in shots if s.position == p]
        k = sum(s.good for s in here)
        low, high = wilson(k, len(here))
        rows.append({"position": p, "good": k, "shots": len(here), "rate": k / len(here), "low": low, "high": high})
    return rows


def leave_one_out(goods: list[Shot]) -> float:
    """RMS distance of each good shot from the line fitted to the other good shots."""
    out = []
    for i, s in enumerate(goods):
        line = goods_line(goods[:i] + goods[i + 1 :])
        out.append(s.height_mm - line.at(s.position))
    return float(np.sqrt(np.mean(np.square(out))))


def points(shots: list[Shot]) -> list[dict[str, object]]:
    return [
        {
            "run": s.run,
            "n": s.n,
            "position": s.position,
            "height_mm": s.height_mm,
            "speed_m_s": s.speed_m_s,
            "outcome": "good" if s.good else "not good",
        }
        for s in shots
    ]


def build(shots: list[Shot]) -> dict[str, object]:
    f2, f4 = known(shots, "F2"), known(shots, "F4")
    line = goods_line(f2)
    sc = scatter(f2, line)
    goods = [s for s in f2 if s.good]
    return {
        "f2": {
            "shots": len(f2),
            "good": len(goods),
            "by_position": by_position(f2),
            "by_run": [
                {"run": r, "good": sum(s.good for s in f2 if s.run == r), "shots": sum(s.run == r for s in f2)}
                for r in sorted({s.run for s in f2})
            ],
            "line": {"means": line.means, "counts": line.counts, "slope": line.slope, "intercept": line.intercept},
            "scatter": {"mean": sc.mean, "sd": sc.sd, "sd_low": sc.sd_low, "sd_high": sc.sd_high},
            "predicted_rate": stop_rate(sc.sd, WINDOW_MM, sc.mean),
            "goods_leave_one_out_rms": leave_one_out(goods),
            "window_mm": WINDOW_MM,
            "points": points(f2),
        },
        "f4": {"shots": len(f4), "good": sum(s.good for s in f4), "by_position": by_position(f4), "points": points(f4)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--shots", type=Path, default=SHOTS)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("report_data.json"))
    args = parser.parse_args()
    data = build(read_shots(args.shots))
    with args.shots.open(newline="") as handle:
        data["pending_last_shots"] = [
            {"drill": row["drill"], "run": int(row["run"]), "position": int(row["position"])}
            for row in csv.DictReader(handle)
            if row["outcome"] == "unknown"
        ]
    args.out.write_text(json.dumps(data, indent=1))
    f2 = data["f2"]
    print(
        f"F2 {f2['good']}/{f2['shots']}; predicted {f2['predicted_rate']:.0%}; "  # type: ignore[index]
        f"goods leave-one-out RMS {f2['goods_leave_one_out_rms']:.2f} mm"
    )  # type: ignore[index]
    for row in f2["by_position"] + data["f4"]["by_position"]:  # type: ignore[index,operator]
        print(row)


if __name__ == "__main__":
    main()
