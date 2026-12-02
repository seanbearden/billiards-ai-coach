"""Stop shots filmed inside the F2 ladder drill, 2026-11-30: the numbers behind the follow-up report.

Reads one row per shot (ladder position, cue-line height at the hit, outcome) and prints

* the good shots' height at each ladder position (the "line"),
* how far all shots scatter about that line,
* the stop rate that scatter implies for a window of a given half-width, and the window the drill's own
  rule (stop within one ball of the ghost ball) implies from first principles,
* the not-good shots that lie beyond the reading error, by side,
* runs of consecutive not-good shots on one side of the line,
* a held-out comparison: later runs against the line and scatter of the reference runs.

Usage::

    python f2_session.py                          # every section, runs 1 to 4 as reference
    python f2_session.py --holdout 5 6 7          # compare runs 5 to 7 against the reference
    python f2_session.py --shots inputs/other.csv

Heights are the cue's line on the cue ball in the last frame before the hit, in mm below centre, read to
about 2 mm. That is the aim point of the shaft, not the contact point of the tip.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
SHOTS = HERE / "inputs" / "shots_2026-11-30.csv"

REFERENCE_RUNS = (1, 2, 3, 4)
READING_ERROR_MM = 2.0  # the quick reading's stated limit, taken as about two standard deviations
FAR_MM = 2.5  # a not-good shot farther than this from the line counts as off in height
WINDOW_MM = 1.5  # half-width of the stop window in cue-line height, from the good shots' spread

# the table and the balls
G = 9.81
BALL_RADIUS_MM = 28.575
DIAMOND_IN = 12.5  # 9 ft table
OBJECT_BALL_IN = 6.25  # object ball at the half-diamond position (BU Exam I, F2 sheet)
BALL_DIAMETER_IN = 2.25

# assumed, not measured that evening
TIP_FACTOR = 0.74  # contact point over the shaft line's offset, fitted on the session of 2026-11-28
SLIDING_FRICTION = 0.2
ROLLING_RESISTANCE = 0.01  # deceleration of a rolling ball over g, a usual value for pool cloth
STOP_TOLERANCE_MM = 2 * BALL_RADIUS_MM  # the stopped cue ball must overlap the ghost ball's outline
LEVER_RATIO = 0.62  # predicted scatter with a 10 in bridge over scatter with the 14 in one (plan, lever test)


@dataclass(frozen=True)
class Shot:
    drill: str
    run: int
    n: int
    position: int
    height_mm: float
    speed_m_s: float | None
    good: bool
    direction: str
    outcome_source: str


@dataclass(frozen=True)
class Line:
    """The good shots' mean height by ladder position, with a straight line through positions 2 to 5."""

    means: dict[int, float]
    counts: dict[int, int]
    slope: float
    intercept: float

    def at(self, position: int) -> float:
        return self.means.get(position, self.intercept + self.slope * position)


@dataclass(frozen=True)
class Scatter:
    n: int
    mean: float  # negative = hit higher (nearer the centre) than the good shots there
    sd: float
    sd_low: float
    sd_high: float


def read_shots(path: Path = SHOTS) -> list[Shot]:
    with path.open(newline="") as handle:
        return [
            Shot(
                drill=row["drill"],
                run=int(row["run"]),
                n=int(row["n"]),
                position=int(row["position"]),
                height_mm=float(row["height_mm"]),
                speed_m_s=float(row["speed_m_s"]) if row["speed_m_s"] else None,
                good=row["outcome"] == "good",
                direction=row["direction"],
                outcome_source=row["outcome_source"],
            )
            for row in csv.DictReader(handle)
            if row["outcome"] in ("good", "not good")
        ]


def in_runs(shots: list[Shot], runs: tuple[int, ...], drill: str = "F2") -> list[Shot]:
    return [s for s in shots if s.run in runs and s.drill == drill]


def goods_line(shots: list[Shot]) -> Line:
    by_position: dict[int, list[float]] = {}
    for s in shots:
        if s.good:
            by_position.setdefault(s.position, []).append(s.height_mm)
    means = {p: float(np.mean(v)) for p, v in sorted(by_position.items())}
    counts = {p: len(v) for p, v in sorted(by_position.items())}
    fit = [p for p in means if p >= 2]  # position 1 may be set anywhere between 1 and 2, so it is left out
    slope, intercept = np.polyfit(fit, [means[p] for p in fit], 1)
    return Line(means=means, counts=counts, slope=float(slope), intercept=float(intercept))


def residuals(shots: list[Shot], line: Line) -> np.ndarray:
    return np.array([s.height_mm - line.at(s.position) for s in shots])


def sd_interval(sd: float, dof: int, level: float = 0.90) -> tuple[float, float]:
    low = sd * math.sqrt(dof / stats.chi2.ppf(0.5 + level / 2, dof))
    high = sd * math.sqrt(dof / stats.chi2.ppf(0.5 - level / 2, dof))
    return float(low), float(high)


def scatter(shots: list[Shot], line: Line) -> Scatter:
    res = residuals(shots, line)
    sd = float(res.std(ddof=1))
    low, high = sd_interval(sd, len(res) - 1)
    return Scatter(n=len(res), mean=float(res.mean()), sd=sd, sd_low=low, sd_high=high)


def stop_rate(sd: float, window: float = WINDOW_MM, bias: float = 0.0) -> float:
    """Share of shots inside the window if the height is normal about (line + bias) with this spread."""
    return float(stats.norm.cdf((window - bias) / sd) - stats.norm.cdf((-window - bias) / sd))


def travel_m(position: int) -> float:
    """Distance the cue ball's centre travels to the hit from ladder position k."""
    return (DIAMOND_IN * position - OBJECT_BALL_IN - BALL_DIAMETER_IN) * 0.0254


def stun_offset(distance_m: float, speed: float, friction: float = SLIDING_FRICTION) -> float:
    """Contact offset over the ball's radius at which backspin is just used up on arrival.

    Solves d = (v^2 / (mu g)) b (1 - b / 2) for b.
    """
    x = distance_m * friction * G / speed**2
    return 1.0 - math.sqrt(max(0.0, 1.0 - 2.0 * x))


def window_from_rule(speed: float, tolerance_mm: float = STOP_TOLERANCE_MM) -> float:
    """Half-width of the stop window in cue-line height (mm) from the drill's own rule.

    A ball left with spin of surface speed u and no forward speed ends rolling at (2/7) u and rolls
    (2u/7)^2 / (2 mu_r g). Setting that to the tolerance gives u; a change db of the contact offset changes the
    surface speed on arrival by (5/2) v db.
    """
    rolling = math.sqrt(2 * ROLLING_RESISTANCE * G * tolerance_mm / 1000)
    surface = 3.5 * rolling
    return surface / (2.5 * speed) * BALL_RADIUS_MM / TIP_FACTOR


def far_shots(shots: list[Shot], line: Line, limit: float = FAR_MM) -> list[tuple[Shot, float]]:
    out = []
    for s in shots:
        if not s.good:
            delta = s.height_mm - line.at(s.position)
            if abs(delta) > limit:
                out.append((s, delta))
    return out


def streaks(shots: list[Shot], line: Line, length: int = 3) -> list[list[tuple[Shot, float]]]:
    """Runs of at least `length` consecutive not-good shots within one run, all on one side of the line."""
    found: list[list[tuple[Shot, float]]] = []
    for run in sorted({s.run for s in shots}):
        current: list[tuple[Shot, float]] = []
        for s in sorted((x for x in shots if x.run == run), key=lambda x: x.n):
            delta = s.height_mm - line.at(s.position)
            same_side = not current or (delta > 0) == (current[-1][1] > 0)
            if not s.good and same_side:
                current.append((s, delta))
                continue
            if len(current) >= length:
                found.append(current)
            current = [(s, delta)] if not s.good else []
        if len(current) >= length:
            found.append(current)
    return found


def variance_test(reference: np.ndarray, held_out: np.ndarray) -> tuple[float, float]:
    """Mean square about the reference line: held out over reference, and the one-sided p that it is smaller."""
    ratio = float(np.mean(held_out**2) / reference.var(ddof=1))
    return ratio, float(stats.f.cdf(ratio, len(held_out), len(reference) - 1))


def variance_test_power(n_reference: int, n_held: int, sd_ratio: float, alpha: float = 0.05) -> float:
    critical = stats.f.ppf(alpha, n_held, n_reference - 1)
    return float(stats.f.cdf(critical / sd_ratio**2, n_held, n_reference - 1))


def observed_ratio(true_ratio: float, sd_observed: float, reading_sd: float = READING_ERROR_MM / 2) -> float:
    """Ratio of observed spreads when only the stroke's own spread shrinks and the reading error stays."""
    own = max(sd_observed**2 - reading_sd**2, 0.0)
    return math.sqrt((own * true_ratio**2 + reading_sd**2) / sd_observed**2)


def report(shots: list[Shot], holdout: tuple[int, ...]) -> None:
    ref = in_runs(shots, REFERENCE_RUNS)
    line = goods_line(ref)
    sc = scatter(ref, line)
    goods = [s for s in ref if s.good]
    print(f"== reference: F2 runs {REFERENCE_RUNS}: {len(ref)} shots, {len(goods)} good ({len(goods) / len(ref):.0%})")
    for p, m in line.means.items():
        print(
            f"  good shots from position {p}: mean {m:.2f} mm below centre (n {line.counts[p]}),"
            f" travel {travel_m(p):.2f} m"
        )
    print(f"  line through positions 2 to 5: {line.slope:.2f} mm lower per position")
    good_sd = float(residuals(goods, line).std(ddof=len(line.means)))
    dof = len(goods) - len(line.means)
    print(f"  good shots about their position's mean: SD {good_sd:.2f} mm ({dof} degrees of freedom)")
    print(
        f"  all shots about the line: SD {sc.sd:.2f} mm (90% interval {sc.sd_low:.2f} to {sc.sd_high:.2f}),"
        f" mean {sc.mean:+.2f} mm (negative = nearer the centre)"
    )
    for run in REFERENCE_RUNS:
        one = in_runs(ref, (run,))
        s1 = scatter(one, line)
        print(f"    run {run}: {sum(s.good for s in one)} good of {len(one)}, SD {s1.sd:.2f}, mean {s1.mean:+.2f}")

    print("== stop rate implied by the scatter")
    for w in (1.0, WINDOW_MM, 2.0):
        print(
            f"  window +/-{w:.1f} mm: {stop_rate(sc.sd, w):.0%} centred,"
            f" {stop_rate(sc.sd, w, sc.mean):.0%} with the mean as it is;"
            f" half the scatter {stop_rate(sc.sd / 2, w):.0%};"
            f" scatter x{LEVER_RATIO} {stop_rate(sc.sd * LEVER_RATIO, w):.0%}"
        )
    for v in (3.0, 4.0):
        w_rule = window_from_rule(v)
        print(f"  window from the drill's rule (one ball) at {v:.0f} m/s: +/-{w_rule:.2f} mm of cue-line height")

    print("== not-good shots against the line")
    far = far_shots(ref, line)
    high = [x for x in far if x[1] < 0]
    print(
        f"  {sum(not s.good for s in ref)} not good; {len(far)} more than {FAR_MM} mm off:"
        f" {len(high)} nearer the centre, {len(far) - len(high)} lower"
    )
    for s, d in far:
        call = s.direction or "-"
        print(
            f"    run {s.run} shot {s.n}, position {s.position}: {s.height_mm} mm,"
            f" {d:+.1f} from the line, call '{call}'"
        )
    for st in streaks(ref, line):
        first = st[0][0]
        deltas = ", ".join(f"{d:+.1f}" for _, d in st)
        print(f"  streak: run {first.run} shots {first.n} to {st[-1][0].n}: {deltas} mm")

    print("== stun model against the measured speeds (friction 0.2, tip factor 0.74)")
    for p in (2, 3, 4, 5):
        speeds = [s.speed_m_s for s in goods if s.position == p and s.speed_m_s]
        if speeds:
            v = float(np.mean(speeds))
            model = stun_offset(travel_m(p), v) * BALL_RADIUS_MM / TIP_FACTOR
            read = line.means[p]
            print(f"  position {p}: goods at {v:.1f} m/s; model {model:.1f} mm of cue-line height, read {read:.1f}")

    obs = observed_ratio(LEVER_RATIO, sc.sd)
    print("== held-out test, fixed before runs 5 to 7 were read")
    print(
        f"  mean square of the held-out shots about the reference line over the reference variance, one-sided F."
        f" If the stroke's own scatter falls to x{LEVER_RATIO}, the read scatter falls to x{obs:.2f};"
        f" 30 shots then find it with power {variance_test_power(len(ref), 30, obs):.0%}"
        f" (20 shots {variance_test_power(len(ref), 20, obs):.0%},"
        f" 10 shots {variance_test_power(len(ref), 10, obs):.0%})"
    )
    held = in_runs(shots, holdout)
    if held:
        res = residuals(held, line)
        ratio, p = variance_test(residuals(ref, line), res)
        good_h = sum(s.good for s in held)
        table = [[good_h, len(held) - good_h], [len(goods), len(ref) - len(goods)]]
        p_rate = stats.fisher_exact(table, alternative="greater")[1]
        print(
            f"  runs {holdout}: {len(held)} shots, {good_h} good ({good_h / len(held):.0%});"
            f" root mean square about the reference line {math.sqrt(np.mean(res**2)):.2f} mm, mean {res.mean():+.2f};"
            f" variance ratio {ratio:.2f}, p {p:.3f}; stop rate against the reference, Fisher one-sided p {p_rate:.3f}"
        )
    else:
        print("  no held-out shots in the file yet")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--shots", type=Path, default=SHOTS)
    parser.add_argument("--holdout", type=int, nargs="*", default=[5, 6, 7])
    args = parser.parse_args()
    report(read_shots(args.shots), tuple(args.holdout))


if __name__ == "__main__":
    main()
