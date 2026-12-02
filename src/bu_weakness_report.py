# %% [markdown]
# # BU Weakness Report (Exams I-VII)
#
# Reads the shot-level log (v2 schema with exam/level/value columns) and
# produces the diagnostics the paper score sheets can't.
#
# Input: `--shots` is either one CSV, or a directory holding the per-session
# shards downloaded from Drive (`BU_shots_S001.csv`, `BU_shots_S002.csv`,
# ..., or a session's numbered parts `BU_shots_S008_p1.csv`, `_p2.csv`).
# Only live shards are read from a directory — archived shards and the
# retired monolithic `BU_shots.csv` are ignored (see bu_scoring.list_shards).
#
# Exam I gets the full treatment (it's the fundamentals baseline):
#   1. Normalized drill scores per session and trend vs the 50/70 placement
#      lines.
#   2. Position-difficulty curves for F1-F5: empirical P(success | attempted
#      position) with Wilson 95% intervals. The ~0.5 crossing is the current
#      skill frontier for that fundamental.
#   3. Failure-mode decomposition: miss_pot (aiming) vs miss_position
#      (cue-ball control) vs foul.
#   4. Item-level breakdowns: F6 per shot, F7 per target ball, F8 per target.
#
# Other exams get pooled success tables plus exam-specific summaries:
#   PPC per-layout mean deductions, RDS ending-level trend, and per-cell
#   heatmaps for the matrix drills (DMX, and the supplemental FMX) when
#   data exists.
#
# Repeat runs: shots tagged run=N (N>=2) score separately per the
# protocol; success rates and frontiers pool all runs, while session
# exam totals use run 1 only (the canonical pass). Drill instances ruled
# `unscored` in notes (an invalid instance of the drill, e.g. tracker
# position-call errors) are kept in the shot-level statistics — the shots
# themselves are real observations — but produce no drill score.
#
# Statistical honesty: per-session counts are tiny. Pool across sessions and
# read the intervals, not the point estimates. Natural upgrade once data
# accumulates: beta-binomial shrinkage per item, or a Rasch-style
# P(success) = sigma(theta - b_item).
#
# Usage (CLI):     python bu_weakness_report.py --shots shards/ --out report/
#                  python bu_weakness_report.py --shots BU_shots_S007.csv
# Usage (PyCharm): run cells top to bottom; set SHOTS_PATH below.

# %%
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bu_scoring import (
    DRILL_TOPICS,
    EXAM_I_DRILLS,
    PPC_LAYOUTS,
    PROGRESSIVE_DRILLS,
    SFBA_DRILLS,
    ShotRecord,
    derive_drill_scores,
    list_shards,
    run_of,
)

SHOTS_PATH = "shards"          # a directory of BU_shots_Snnn.csv, or one CSV
OUT_DIR = Path("report")


# %% ------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval — preferred over Wald at small n and extreme
    p-hat (Brown, Cai & DasGupta 2001, Statistical Science 16(2))."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return (max(0.0, center - half), min(1.0, center + half))


def _ci_plot(ax, xs, ks, ns):
    ps, lo_e, hi_e = [], [], []
    for k, n in zip(ks, ns, strict=False):
        lo, hi = wilson_interval(k, n)
        p = k / n
        ps.append(p)
        lo_e.append(p - lo)
        hi_e.append(hi - p)
    ax.errorbar(xs, ps, yerr=[lo_e, hi_e], fmt="o-", capsize=3)
    return ps


# %% ------------------------------------------------------------------------
# Load, validate, and re-score through the official engine
# ---------------------------------------------------------------------------

def shot_files(path: str | Path) -> list[Path]:
    """Resolve a shots argument to the CSV files to read.

    A directory expands to its live shards (`BU_shots_Snnn.csv`, session
    order); archives and the old monolithic master are ignored. A file is
    used as given.
    """
    p = Path(path)
    if p.is_dir():
        try:
            names = list_shards(str(p))     # whole shards or numbered parts
        except ValueError as exc:
            sys.exit(str(exc))
        return [p / n for n in names]
    return [p]


def load_shots(path: str | Path) -> pd.DataFrame:
    frames = [
        pd.read_csv(f, dtype={
            "session_id": str, "date": str, "exam": str, "level": str,
            "drill": str, "outcome": str, "fail_detail": str, "notes": str,
        })
        for f in shot_files(path)
    ]
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        sys.exit("Shot log is empty — nothing to analyze yet.")
    for col in ("seq", "item", "sub_attempt"):
        df[col] = pd.to_numeric(df[col], errors="raise").astype(int)
    df["value"] = pd.to_numeric(df.get("value"), errors="coerce")
    for col in ("level", "fail_detail", "notes"):
        df[col] = df[col].fillna("")
    df["success"] = df["outcome"].eq("success")
    df["run"] = df["notes"].map(run_of).astype(int)
    df["unscored"] = df["notes"].str.lower().str.contains("unscored")
    return df


def rescore(df: pd.DataFrame) -> pd.DataFrame:
    """Replay every scoreable drill instance through bu_scoring.

    Grouping (session, exam, level, drill, run) and the `unscored` skip
    both live in bu_scoring.derive_drill_scores, so this is the same
    computation "save session" uses to write BU_drill_scores.csv.
    """
    shots = [
        ShotRecord(
            session_id=str(r.session_id), date=str(r.date),
            exam=str(r.exam), level=str(r.level), drill=str(r.drill),
            seq=int(r.seq), item=int(r.item),
            sub_attempt=int(r.sub_attempt), outcome=str(r.outcome),
            value=None if pd.isna(r.value) else float(r.value),
            fail_detail=str(r.fail_detail), notes=str(r.notes),
        )
        for r in df.itertuples(index=False)
    ]
    scores, skipped = derive_drill_scores(shots)
    for key in skipped:
        print(f"note: {key[0]} {key[3]} run {key[4]} is unscored by ruling — "
              "shots kept, no drill score", file=sys.stderr)
    rows = [{
        "session_id": d.session_id, "date": d.date, "exam": d.exam,
        "level": d.level, "drill": d.drill, "run": run_of(d.notes),
        "score": d.score, "max": d.max, "pct": d.score / d.max,
        "final_position": d.final_position, "bonus": d.bonus,
        "n_shots": d.n_shots, "notes": d.notes,
    } for d in scores]
    out = pd.DataFrame(rows)
    out["date"] = pd.to_datetime(out["date"])
    return out.sort_values(["date", "exam", "drill", "run"]).reset_index(drop=True)


# %% ------------------------------------------------------------------------
# Pooled success table (all exams) — the headline
# ---------------------------------------------------------------------------

def weakness_table(df: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (exam, level, drill), grp in df.groupby(["exam", "level", "drill"]):
        k, n = int(grp["success"].sum()), len(grp)
        lo, hi = wilson_interval(k, n)
        mask = (
            (scores["exam"] == exam) & (scores["level"] == level)
            & (scores["drill"] == drill)
        )
        rows.append({
            "exam": exam, "level": level, "drill": drill,
            "topic": DRILL_TOPICS.get(drill, ""), "attempts": n,
            "successes": k, "success_rate": round(k / n, 3),
            "wilson_95": f"[{lo:.2f}, {hi:.2f}]",
            "mean_score_pct": round(scores.loc[mask, "pct"].mean(), 3),
            "small_n": "*" if n < 20 else "",
        })
    return (pd.DataFrame(rows)
            .sort_values("success_rate")
            .reset_index(drop=True))


# %% ------------------------------------------------------------------------
# Exam I diagnostics
# ---------------------------------------------------------------------------

def plot_exam_i_drill_pct(scores: pd.DataFrame, out: Path) -> None:
    s1 = scores[scores["exam"] == "I"]
    if s1.empty:
        return
    pivot = s1.pivot_table(index="session_id", columns="drill", values="pct",
                           aggfunc="mean")
    order = s1.drop_duplicates("session_id").set_index("session_id")["date"]
    pivot = pivot.loc[order.sort_values().index]
    fig, ax = plt.subplots(figsize=(9, 5))
    for drill in [d for d in EXAM_I_DRILLS if d in pivot.columns]:
        ax.plot(pivot.index, pivot[drill], marker="o",
                label=f"{drill} ({DRILL_TOPICS[drill]})")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score / max")
    ax.set_title("Exam I drill scores, normalized")
    ax.legend(ncols=2, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "exam1_drill_pct.png", dpi=150)
    plt.close(fig)


def plot_position_curves(df: pd.DataFrame, out: Path) -> None:
    prog = df[(df["exam"] == "I") & df["drill"].isin(PROGRESSIVE_DRILLS)]
    if prog.empty:
        return
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2), sharey=True)
    for ax, drill in zip(axes, PROGRESSIVE_DRILLS, strict=False):
        stats = (prog[prog["drill"] == drill]
                 .groupby("item")["success"].agg(["sum", "count"]))
        stats = stats[stats["count"] > 0]
        if not stats.empty:
            _ci_plot(ax, stats.index, stats["sum"], stats["count"])
        ax.axhline(0.5, color="gray", ls="--", lw=0.8)
        ax.set_xlim(0.5, 7.5)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xticks(range(1, 8))
        ax.set_title(f"{drill} {DRILL_TOPICS[drill]}", fontsize=10)
        ax.set_xlabel("position")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("P(success)")
    fig.suptitle("Exam I progressives: success vs position (Wilson 95%)")
    fig.tight_layout()
    fig.savefig(out / "exam1_position_curves.png", dpi=150)
    plt.close(fig)


def plot_failure_modes(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Failure-mode split for every drill with data, across exams."""
    df = df.assign(key=df["exam"] + df["level"].where(df["level"] == "", "-"
                                                      + df["level"])
                   + " " + df["drill"])
    counts = (df.pivot_table(index="key", columns="outcome", values="seq",
                             aggfunc="count", fill_value=0))
    for col in ("success", "miss_pot", "miss_position", "foul"):
        if col not in counts:
            counts[col] = 0
    frac = counts.div(counts.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(max(8, 0.5 * len(frac)), 4.5))
    bottom = pd.Series(0.0, index=frac.index)
    palette = {"success": "#2a9d8f", "miss_pot": "#e76f51",
               "miss_position": "#f4a261", "foul": "#6c757d"}
    for col in ("success", "miss_pot", "miss_position", "foul"):
        ax.bar(frac.index, frac[col], bottom=bottom, label=col,
               color=palette[col])
        bottom += frac[col]
    ax.set_ylabel("fraction of attempts")
    ax.set_title("Failure modes per drill (miss_pot = aiming, "
                 "miss_position = CB control)")
    ax.tick_params(axis="x", rotation=60, labelsize=7)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "failure_modes.png", dpi=150)
    plt.close(fig)
    return counts


def plot_exam_i_items(df: pd.DataFrame, out: Path) -> None:
    d1 = df[df["exam"] == "I"]
    if d1.empty:
        return
    specs = [("F6", "shot", range(1, 11)), ("F7", "target ball", range(1, 11)),
             ("F8", "target", range(1, 6))]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for ax, (drill, label, rng) in zip(axes, specs, strict=False):
        stats = (d1[d1["drill"] == drill]
                 .groupby("item")["success"].agg(["sum", "count"])
                 .reindex(rng).dropna())
        if not stats.empty:
            ax.bar(stats.index, stats["sum"] / stats["count"], color="#457b9d")
            _ci_plot(ax, stats.index, stats["sum"].astype(int),
                     stats["count"].astype(int))
        ax.set_ylim(0, 1.05)
        ax.set_xticks(list(rng))
        ax.set_title(f"{drill} by {label}", fontsize=10)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("P(success)")
    fig.tight_layout()
    fig.savefig(out / "exam1_item_breakdowns.png", dpi=150)
    plt.close(fig)


def plot_exam_i_total_trend(scores: pd.DataFrame, out: Path) -> pd.DataFrame:
    s1 = scores[(scores["exam"] == "I") & (scores["run"] == 1)]
    if s1.empty:
        return pd.DataFrame()
    totals = (s1.groupby(["session_id", "date"], as_index=False)["score"]
              .sum().rename(columns={"score": "total"}).sort_values("date"))
    complete = s1.groupby("session_id")["drill"].nunique().eq(8)
    totals["full_exam"] = totals["session_id"].map(complete)
    fig, ax = plt.subplots(figsize=(8, 4))
    full, part = totals[totals["full_exam"]], totals[~totals["full_exam"]]
    ax.plot(full["date"], full["total"], "o-", label="full exam (max 100)")
    if not part.empty:
        ax.plot(part["date"], part["total"], "x", color="gray",
                label="partial session")
    for y, name in ((50, "Masters"), (70, "Doctorate")):
        ax.axhline(y, ls="--", lw=0.8, color="gray")
        ax.annotate(name, (0.01, y + 1), xycoords=("axes fraction", "data"),
                    fontsize=8, color="gray")
    ax.set_ylabel("Exam I total")
    ax.set_title("Exam I total over time")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "exam1_total_trend.png", dpi=150)
    plt.close(fig)
    return totals


# %% ------------------------------------------------------------------------
# Other-exam summaries
# ---------------------------------------------------------------------------

def fit_logistic_threshold(levels, y, ridge=1e-4, iters=50):
    """2-parameter logistic MLE via IRLS; returns (theta, se, slope) or None.

    P(success | level) = sigma(b0 + b1*level); the 50% frontier is
    theta = -b0/b1, with SE by the delta method. This pools every logged
    shot, unlike the ladder's final position, which is a single noisy
    realization of the same quantity (up-down staircases converge on the
    50% point: Wetherill & Levitt 1965, Br J Math Stat Psychol;
    Garcia-Perez 1998, Vision Res, for convergence caveats).
    """
    x = np.asarray(levels, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 8 or len(np.unique(x)) < 2 or y.min() == y.max():
        return None
    X = np.column_stack([np.ones_like(x), x])
    beta = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ beta))
        w = np.clip(p * (1 - p), 1e-9, None)
        H = X.T @ (X * w[:, None]) + ridge * np.eye(2)
        step = np.linalg.solve(H, X.T @ (y - p))
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    b0, b1 = beta
    if not np.isfinite(beta).all() or b1 > -1e-3:
        return None                     # no usable negative difficulty slope
    cov = np.linalg.inv(X.T @ (X * np.clip(
        (p := 1 / (1 + np.exp(-X @ beta))) * (1 - p), 1e-9, None)[:, None])
        + ridge * np.eye(2))
    theta = -b0 / b1
    g = np.array([-1 / b1, -theta / b1])
    se = float(np.sqrt(g @ cov @ g))
    return float(theta), se, float(b1)


def ladder_frontier_table(df: pd.DataFrame) -> pd.DataFrame:
    """Pooled 50%-frontier estimates for ladder drills (F1-F5, SFBA)."""
    ladders = df[((df["exam"] == "I") & df["drill"].isin(PROGRESSIVE_DRILLS))
                 | ((df["exam"] == "X") & df["drill"].isin(SFBA_DRILLS))]
    rows = []
    for (exam, drill), grp in ladders.groupby(["exam", "drill"]):
        fit = fit_logistic_threshold(grp["item"], grp["success"])
        rows.append({
            "exam": exam, "drill": drill,
            "topic": DRILL_TOPICS.get(drill, ""), "n": len(grp),
            "levels": f"{grp['item'].min()}-{grp['item'].max()}",
            "frontier_50pct": None if fit is None else round(fit[0], 2),
            "se": None if fit is None else round(fit[1], 2),
            "note": ("thin/degenerate data - frontier not estimable"
                     if fit is None else
                     "below drill range (floor)" if fit[0] < grp["item"].min()
                     else "above drill range (ceiling)" if fit[0] > grp["item"].max()
                     else "wide - collect more shots" if fit[1] > 1.0 else ""),
        })
    return pd.DataFrame(rows)


def geometry_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-pocket success splits from `pocket=`/`cb=` tokens in notes."""
    g = df.assign(
        pocket=df["notes"].str.extract(r"pocket=([a-z-]+)")[0],
        cb=df["notes"].str.extract(r"cb=([a-z-]+)")[0],
    ).dropna(subset=["pocket"])
    if g.empty:
        return pd.DataFrame(), pd.DataFrame()

    def _table(grouped):
        rows = []
        for key, grp in grouped:
            k, n = int(grp["success"].sum()), len(grp)
            lo, hi = wilson_interval(k, n)
            key = key if isinstance(key, tuple) else (key,)
            names = (grouped.keys if isinstance(grouped.keys, list)
                     else [grouped.keys])
            rows.append({**dict(zip(names, key, strict=False)), "attempts": n,
                         "successes": k, "success_rate": round(k / n, 3),
                         "wilson_95": f"[{lo:.2f}, {hi:.2f}]",
                         "small_n": "*" if n < 20 else ""})
        return pd.DataFrame(rows).sort_values("success_rate").reset_index(drop=True)

    return (_table(g.groupby("pocket")),
            _table(g.groupby(["drill", "pocket"])))


def ppc_layout_table(df: pd.DataFrame) -> pd.DataFrame:
    ppc = df[df["exam"] == "V"]
    if ppc.empty:
        return pd.DataFrame()
    t = (ppc.groupby("item")["value"]
         .agg(["mean", "count"]).reindex(range(1, 19)))
    t["layout"] = [PPC_LAYOUTS[i - 1][0] for i in t.index]
    t["balls"] = [PPC_LAYOUTS[i - 1][1] for i in t.index]
    return (t.rename(columns={"mean": "mean_deduction", "count": "n"})
            [["layout", "balls", "mean_deduction", "n"]]
            .sort_values("mean_deduction", ascending=False))


def matrix_heatmaps(df: pd.DataFrame, out: Path) -> None:
    """Per-cell success heatmaps for the matrix drills (DMX, FMX)."""
    for exam, drill, hi in (("VII", "DMX", 4), ("VIII", "FMX", 5)):
        m = df[(df["exam"] == exam) & (df["drill"] == drill)]
        if m.empty:
            continue
        cb, dist = m["item"] // 10, m["item"] % 10
        stats = (m.assign(cb=cb, dist=dist)
                 .groupby(["cb", "dist"])["success"].agg(["mean", "count"]))
        fig, ax = plt.subplots(figsize=(1.1 * hi + 2, 1.1 * hi + 1.5))
        grid = stats["mean"].unstack().reindex(index=range(1, hi + 1),
                                               columns=range(1, hi + 1))
        im = ax.imshow(grid, vmin=0, vmax=1, cmap="RdYlGn",
                       origin="lower", extent=(0.5, hi + 0.5, 0.5, hi + 0.5))
        for (r, c), row in stats.iterrows():
            ax.text(c, r, f"{row['mean']:.2f}\nn={int(row['count'])}",
                    ha="center", va="center", fontsize=8)
        ax.set_xticks(range(1, hi + 1))
        ax.set_yticks(range(1, hi + 1))
        ax.set_xlabel(f"{'draw' if drill == 'DMX' else 'follow'} distance "
                      "(diamonds)")
        ax.set_ylabel("CB-OB distance (diamonds)")
        ax.set_title(f"{drill}: P(success) per cell")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        fig.savefig(out / f"{drill.lower()}_cells.png", dpi=150)
        plt.close(fig)


def rds_trend(scores: pd.DataFrame) -> pd.DataFrame:
    r = scores[scores["exam"] == "IV"]
    if r.empty:
        return pd.DataFrame()
    return r[["session_id", "date", "score", "notes"]].rename(
        columns={"score": "ending_level"}
    )


# %% ------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(shots_path: str | Path = SHOTS_PATH,
         out_dir: str | Path = OUT_DIR) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = load_shots(shots_path)
    scores = rescore(df)

    plot_exam_i_drill_pct(scores, out)
    plot_position_curves(df, out)
    plot_failure_modes(df, out)
    plot_exam_i_items(df, out)
    totals = plot_exam_i_total_trend(scores, out)
    matrix_heatmaps(df, out)

    table = weakness_table(df, scores)
    table.to_csv(out / "weakness_table.csv", index=False)
    scores.to_csv(out / "drill_scores_rescored.csv", index=False)

    n_files = len(shot_files(shots_path))
    print(f"Loaded {len(df)} shots from {n_files} file(s); "
          f"{df['session_id'].nunique()} sessions; "
          f"{int(df['unscored'].sum())} shots in unscored instances "
          "(kept for shot-level stats).")
    print("\n=== Pooled success rates (worst -> best; * = n < 20) ===")
    print(table.to_string(index=False))
    if not totals.empty:
        print("\n=== Exam I session totals ===")
        print(totals.to_string(index=False))
    frontiers = ladder_frontier_table(df)
    if not frontiers.empty:
        print("\n=== Ladder frontiers: pooled logistic 50% estimates ===")
        print(frontiers.to_string(index=False))
    by_pocket, by_drill_pocket = geometry_tables(df)
    if not by_pocket.empty:
        print("\n=== Success by pocket (geometry tokens; * = n < 20) ===")
        print(by_pocket.to_string(index=False))
        print("\n=== Success by drill x pocket ===")
        print(by_drill_pocket.to_string(index=False))
    ppc = ppc_layout_table(df)
    if not ppc.empty:
        print("\n=== PPC mean deduction per layout ===")
        print(ppc.to_string())
    rds = rds_trend(scores)
    if not rds.empty:
        print("\n=== RDS ending level by session ===")
        print(rds.to_string(index=False))
    print(f"\nPlots and tables written to {out.resolve()}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="BU weakness report")
    p.add_argument("--shots", default=SHOTS_PATH,
                   help="one shots CSV, or a directory of BU_shots_Snnn.csv "
                        "shards (default: shards/)")
    p.add_argument("--out", default=str(OUT_DIR))
    args = p.parse_args()
    main(args.shots, args.out)
