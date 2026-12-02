# Data

My own practice log: every shot from 29 sessions, 2026-08-26 to 2026-11-30 (2,796 rows).

| File | What it is |
|---|---|
| `BU_shots_S<nnn>.csv`, `BU_shots_S<nnn>_pK.csv` | **The shot log**, one immutable shard per session (split into parts when a shard passed the storage connector's write ceiling). This is the only hand-entered data. |
| `BU_drill_scores_pK.csv` | One row per drill instance, **derived**: `python src/bu_scoring.py rebuild-scores data` regenerates it from the shards |
| `BU_sessions_pK.csv` | One row per session: date, mode, drills run, warm-up, fatigue, exam total and placement |

The column definitions, outcome codes and `notes` tokens (`pocket=`, `cb=`, `run=`, `unscored`, `blocked`) are in section 5 of [`docs/drill-protocol.md`](../docs/drill-protocol.md).

Before publishing, venue, table numbers and other people's names were removed from the free-text notes, and the `table` column of the sessions master was blanked. Shots, outcomes, scores and dates are unchanged, and `python src/bu_scoring.py check data --full` reports 0 errors on this copy. A few of its warnings are kept on purpose, because they are part of the record (for example, notes written before the no-derived-numbers rule).
