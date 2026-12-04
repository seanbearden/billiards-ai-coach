# Data

A scrubbed snapshot of my practice log: every shot from 29 sessions, 2026-08-26 to 2026-11-30 (2,796 rows). The live log is in a private repository with the same layout, and this copy is exported from it.

| File | What it is |
|---|---|
| `BU_shots_S<nnn>.csv` | **The shot log**, one immutable file per session. This is the only hand-entered data. |
| `BU_drill_scores.csv` | One row per drill instance, **derived**. `python src/bu_scoring.py rebuild-scores data 0` regenerates it from the shot files. |
| `BU_sessions.csv` | One row per session: date, mode, drills run, warm-up, fatigue, exam total and placement |

The column definitions, outcome codes and `notes` tokens (`pocket=`, `cb=`, `run=`, `unscored`, `blocked`) are in section 5 of [`docs/drill-protocol.md`](../docs/drill-protocol.md).

Venue, table numbers and other people's names were removed from the free-text notes, and the `table` column of the sessions file is blank. Shots, outcomes, scores and dates are unchanged. `python src/bu_scoring.py check data --full` reports 0 errors on this copy. Its few warnings come from notes written before the rule against restating derived numbers, and are kept as recorded.
