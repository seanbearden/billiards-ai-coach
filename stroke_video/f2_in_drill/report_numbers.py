"""Numbers behind the follow-up report on the filmed F2 and F4 runs of 2026-11-30.

Reads inputs/frames_pass_2026-11-30.csv (the 90 shots with bridge, set height and stopping point) and
prints every number the page's text uses; `numbers()` returns them for build_page.py.

    python report_numbers.py
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from f2_session import BALL_RADIUS_MM, ROLLING_RESISTANCE, STOP_TOLERANCE_MM, TIP_FACTOR, G
from report_data import wilson

FRAMES = Path(__file__).with_name("inputs") / "frames_pass_2026-11-30.csv"
LATE_RUNS = (5, 6, 7)  # filmed after the cue "bridge hand closer"
RECTANGLE_MM = (420.0, 1050.0)  # F4: draw-back distance that ends inside the rectangle, along the line


def load(path: Path = FRAMES) -> pd.DataFrame:
    shots = pd.read_csv(path)
    shots["good"] = shots["outcome"] == "good"
    shots["flags"] = shots["flags"].fillna("").astype(str)
    return shots


def goods_line(f2: pd.DataFrame) -> tuple[dict[int, float], float, float]:
    """Mean height of the good stops by position, and the straight line through positions 2 to 5."""
    means = f2[f2.good].groupby("position").height_mm.mean().to_dict()
    slope, intercept = np.polyfit([2, 3, 4, 5], [means[p] for p in (2, 3, 4, 5)], 1)
    return means, float(slope), float(intercept)


def with_residual(f2: pd.DataFrame) -> pd.DataFrame:
    means, slope, intercept = goods_line(f2)
    out = f2.copy()
    out["line"] = [means.get(p, intercept + slope * p) for p in out.position]
    out["res"] = out.height_mm - out.line
    out["rise"] = out.set_height_mm - out.height_mm
    out["late"] = out.run.isin(LATE_RUNS)
    return out


def equivalent_error_mm(stop_mm: float, speed: float) -> float:
    """Cue-line height error that leaves the cue ball `stop_mm` from the hit at cue-ball speed `speed`.

    Spin of surface speed u left at the hit ends as rolling at (2/7) u and rolls (2u/7)^2 / (2 mu_r g).
    A contact-offset error db leaves u = (5/2) v db. Solved for db, in mm of cue-line height
    (contact height = TIP_FACTOR x cue-line height). Positive = too high (ball runs forward).
    """
    u = 3.5 * math.sqrt(2 * ROLLING_RESISTANCE * G * abs(stop_mm) / 1000.0)
    return math.copysign(u / (2.5 * speed) * BALL_RADIUS_MM / TIP_FACTOR, stop_mm)


def rate_rows(shots: pd.DataFrame) -> list[dict[str, float | int]]:
    rows = []
    for position, group in shots.groupby("position"):
        k, n = int(group.good.sum()), len(group)
        low, high = wilson(k, n)
        rows.append({"position": int(position), "good": k, "shots": n, "rate": k / n, "low": low, "high": high})
    return rows


def numbers(shots: pd.DataFrame | None = None) -> dict[str, object]:
    shots = load() if shots is None else shots
    f2 = with_residual(shots[shots.drill == "F2"])
    f4 = shots[shots.drill == "F4"].copy()
    means, slope, _ = goods_line(f2)
    out: dict[str, object] = {}

    out["f2_shots"], out["f2_good"] = len(f2), int(f2.good.sum())
    out["f2_rates"] = rate_rows(f2)
    out["f2_runs"] = [int(v) for v in f2.groupby("run").good.sum()]
    out["line_means"] = {int(k): round(float(v), 2) for k, v in means.items()}
    out["line_slope"] = slope
    out["scatter_sd"] = float(f2.res.std(ddof=1))
    out["scatter_mean"] = float(f2.res.mean())

    # stopping point against the height read
    st = f2.dropna(subset=["stop_from_contact_mm"]).copy()
    out["stop_n"] = len(st)
    out["stop_spearman"] = tuple(float(v) for v in stats.spearmanr(st.res, st.stop_from_contact_mm))
    fit = stats.linregress(st.res, st.stop_from_contact_mm)
    out["stop_slope"] = (float(fit.slope), float(fit.stderr))
    not_good = st[~st.good]
    out["notgood_with_stop"] = len(not_good)
    out["notgood_inside"] = int((not_good.stop_from_contact_mm.abs() <= STOP_TOLERANCE_MM).sum())
    out["notgood_forward"] = int((not_good.stop_from_contact_mm > STOP_TOLERANCE_MM).sum())
    out["notgood_back"] = int((not_good.stop_from_contact_mm < -STOP_TOLERANCE_MM).sum())
    out["good_stop_median"] = float(st[st.good].stop_from_contact_mm.abs().median())
    st["eq"] = [equivalent_error_mm(s, v) for s, v in zip(st.stop_from_contact_mm, st.speed_m_s, strict=True)]
    outside = st[(~st.good) & (st.stop_from_contact_mm.abs() > STOP_TOLERANCE_MM)]
    out["eq_outside"] = sorted(round(float(abs(v)), 1) for v in outside["eq"])
    out["eq_outside_median"] = float(outside["eq"].abs().median())
    out["eq_sd_all"] = float(st["eq"].std(ddof=1))
    out["stop_missing"] = int(f2.stop_from_contact_mm.isna().sum())
    out["window_4"] = equivalent_error_mm(STOP_TOLERANCE_MM, 4.0)

    # set height and the rise to contact
    se = f2.dropna(subset=["set_height_mm"])
    out["set_n"] = len(se)
    out["set_by_position"] = {
        int(k): round(float(v), 1) for k, v in se.groupby("position").set_height_mm.mean().items()
    }
    mid = se[se.position.between(2, 5)]
    out["set_slope"] = float(stats.linregress(mid.position, mid.set_height_mm).slope)
    out["rise_median"], out["rise_sd"] = float(se.rise.median()), float(se.rise.std(ddof=1))
    out["rise_by_position"] = {int(k): round(float(v), 1) for k, v in se.groupby("position").rise.mean().items()}
    set_res = se.set_height_mm - se.groupby("position").set_height_mm.transform("mean")
    hit_res = se.height_mm - se.groupby("position").height_mm.transform("mean")
    out["set_sd_within"], out["hit_sd_within"] = float(set_res.std(ddof=1)), float(hit_res.std(ddof=1))
    out["set_hit_r"] = tuple(float(v) for v in stats.pearsonr(set_res, hit_res))

    # bridge before and after the cue
    bridge = {}
    for position in (2, 3, 4, 5):
        early = f2[(f2.position == position) & ~f2.late].bridge_mm
        late = f2[(f2.position == position) & f2.late].bridge_mm
        p = float(stats.mannwhitneyu(early, late).pvalue) if len(early) > 2 and len(late) > 2 else float("nan")
        bridge[position] = (round(float(early.mean())), len(early), round(float(late.mean())), len(late), p)
    out["bridge"] = bridge
    out["late_rate"] = (int(f2[f2.late].good.sum()), int(f2.late.sum()))
    out["early_rate"] = (int(f2[~f2.late].good.sum()), int((~f2.late).sum()))
    out["late_scatter"] = (float(f2[f2.late].res.std(ddof=1)), float(f2[f2.late].res.mean()))
    out["early_scatter"] = (float(f2[~f2.late].res.std(ddof=1)), float(f2[~f2.late].res.mean()))
    out["late_set"] = {
        int(p): (round(float(g[~g.late].set_height_mm.mean()), 1), round(float(g[g.late].set_height_mm.mean()), 1))
        for p, g in f2[f2.position.isin((3, 4))].groupby("position")
    }

    # F4
    f4["back"] = -f4.stop_from_contact_mm
    f4["spin"] = f4.height_mm * f4.speed_m_s
    out["f4_shots"], out["f4_good"] = len(f4), int(f4.good.sum())
    out["f4_rates"] = rate_rows(f4)
    out["f4_good_back"] = (float(f4[f4.good].back.min()), float(f4[f4.good].back.max()))
    out["f4_table"] = f4[["run", "n", "position", "height_mm", "speed_m_s", "spin", "back", "good"]].round(1)
    out["f4_closed"] = int(f4["flags"].str.contains("c").sum())
    return out


def main() -> None:
    for key, value in numbers().items():
        print(f"{key}:")
        print(value if isinstance(value, pd.DataFrame) else f"  {value}")


if __name__ == "__main__":
    main()
