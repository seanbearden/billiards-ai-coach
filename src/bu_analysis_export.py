"""Export the weakness-report + skill-model outputs as one JSON sidecar.

Runs the same fits as bu_weakness_report.py and bu_skill_model.py (importing
their functions — nothing re-implemented) and writes analysis.json for
bu_weekly_digest.py --analysis. Run only after `bu_scoring.py check <dir>
--full` reports 0 errors.

    python bu_analysis_export.py --shots <shard-dir> --out analysis.json
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import date

import bu_skill_model as sm
import bu_weakness_report as wr


def _clean(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def records(df, extra_ci: bool = False) -> list[dict]:
    rows = df.to_dict(orient="records")
    for r in rows:
        for k, v in list(r.items()):
            if hasattr(v, "item"):
                r[k] = v.item()
            r[k] = _clean(r[k])
        if extra_ci:
            lo, hi = wr.wilson_interval(int(r["successes"]), int(r["attempts"]))
            r["ci_lo"], r["ci_hi"] = round(lo, 3), round(hi, 3)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--shots", required=True)
    p.add_argument("--out", default="analysis.json")
    a = p.parse_args()

    df = wr.load_shots(a.shots)
    scores = wr.rescore(df)
    sess_dates = df.groupby("session_id")["date"].min().to_dict()

    families = []
    fams = sm.load_ladder_shots(a.shots)
    for fam in ("stop", "follow", "draw", "cut", "stun"):
        rows = fams.get(fam, [])
        if not rows:
            continue
        fit = sm.fit_family([(ins, lvl, hit) for _, ins, lvl, hit in rows])
        if fit is None:
            families.append({"family": fam, "n": len(rows), "unfittable": True})
            continue
        fit.family = fam
        exam_drill = {v: k for k, v in sm.EXAM_I_FAMILY.items()}[fam]
        cur, lev = sm.exam_leverage(fit, exam_drill)
        shaky = (not math.isfinite(fit.se_theta_ref)
                 or fit.se_theta_ref > 1.5 or abs(fit.slope) > 5)
        families.append({
            "family": fam, "ref": fit.ref, "n": len(rows),
            "theta_ref": _clean(round(fit.theta_ref, 2)),
            "se": _clean(round(fit.se_theta_ref, 2)),
            "slope": _clean(round(fit.slope, 3)),
            "offsets": {k: round(v, 2) for k, v in sorted(fit.offsets.items())},
            "counts": dict(sorted(fit.n.items())),
            "exam_drill": exam_drill,
            "expected_score": _clean(round(cur, 1)),
            "leverage": _clean(round(lev, 2)),
            "unreliable": bool(shaky),
            "resources": sm.FAMILY_RESOURCES[fam],
            "sessions": [
                {"sid": sid, "date": str(sess_dates.get(sid, "")),
                 "theta": _clean(round(th, 2)), "se": _clean(round(se, 2)),
                 "n": n}
                for sid, (th, se, n) in sm.session_thetas(rows, fit).items()
            ],
        })

    pockets, drill_pockets = wr.geometry_tables(df)
    counts = (df.assign(key=df["exam"]
                        + df["level"].where(df["level"] == "", "-" + df["level"])
                        + " " + df["drill"])
              .pivot_table(index="key", columns="outcome", values="seq",
                           aggfunc="count", fill_value=0))
    for col in ("success", "miss_pot", "miss_position", "foul"):
        if col not in counts:
            counts[col] = 0
    failure = [{"key": k, **{c: int(counts.loc[k, c]) for c in
                             ("success", "miss_pot", "miss_position", "foul")}}
               for k in counts.index]

    out = {
        "generated": date.today().isoformat(),
        "as_of": str(df["date"].max()),
        "n_shots": int(len(df)),
        "n_sessions": int(df["session_id"].nunique()),
        "families": families,
        "ladders": records(wr.ladder_frontier_table(df)),
        "pooled": records(wr.weakness_table(df, scores), extra_ci=True),
        "pockets": records(pockets, extra_ci=True) if len(pockets) else [],
        "drill_pockets": (records(drill_pockets, extra_ci=True)
                          if len(drill_pockets) else []),
        "failure_modes": failure,
    }
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {a.out}: {len(out['pooled'])} pooled rows, "
          f"{len(out['ladders'])} ladders, {len(families)} families, "
          f"as_of {out['as_of']}")


if __name__ == "__main__":
    main()
