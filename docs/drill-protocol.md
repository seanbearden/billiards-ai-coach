# Billiards Practice Protocol & Data Dictionary
## (practice-first; BU Exams I–VIII as assessments)

The contract between the player and Claude for recording drill sessions:
how results are captured (filmed runs first, calls as the fallback), the
per-exam scoring rules, the data dictionary, and how a session is saved to
the data repository. The BU exam PDFs hold the table set-ups and diagrams;
this document holds the recording and scoring contract.

## 1. Roles & philosophy

**Practice is the core of this project; exams are instruments.** Practice
sessions — SFBA ladders, exam drills run as practice, targeted work on
weaknesses — generate the data. The BU exams (I–VIII) are run
periodically in official/assessment mode to gauge progress on a
calibrated scale. Don't run official exams every session: daily testing
grooves the test and degrades its value as a measurement (Jewett's own
warning about grooving applies doubly to the instrument itself).

**The improvement loop:** practice → weakness report → pick drills that
attack the worst frontiers/failure modes (the drill→skill→resource
tables in `BU_Exam_Instructions.pdf` route each weakness to specific
VEPS/VEPP/BU-DVD sections) → practice → periodic exam to measure.

**Why ladders work (the math):** a ±1 ladder is an up–down staircase; it
converges on the level where P(success) = 50% (Wetherill & Levitt 1965).
The final position is one noisy realization of that threshold; the
weakness report improves on it by pooling every logged shot into a
logistic fit P(success|level) = σ(β₀+β₁·level) and reporting the frontier
θ = −β₀/β₁ with a delta-method SE. Asymmetric variants (Jewett's
2-easier/1-harder) target other quantiles (67% there). Run drills on
both sides under different `pocket=` tags to quantify the weak side.

**Recording: filmed runs first.** The default is one video per run, with
no calls sent while shooting. Claude reads the results from the video: on
a ladder, each shot's result from the next set-up position, and the run's
last shot from the player's thumbs up (good) or down (not good) to the
camera. The stroke-video pipeline measures every shot in the same clips,
so every measured stroke has a score. Video runs inside drills and exams,
never as separate filming sessions.

When calls are sent instead (typed or spoken, §3), Claude is the state
machine and scribe: it tracks the exam, drill, item/position, attempt
counts, running score and any lock/transition conditions, and records
every attempt with its failure mode. Ask "status" any time.

## 2. Session lifecycle

- "Start session" → Claude assigns `session_id` (`Snnn`), confirms the date
  and asks the mode: **official exam** (full exam, in order, no mid-drill
  coaching) or **practice** (any subset; coaching allowed). It also asks for
  warm-up minutes and fatigue (1–5); blanks are fine. The table is assumed
  to be 9 ft unless the player says otherwise.
- Name the work: "Start Exam I, F3" / "Start Exam II Masters, S4" /
  "Start RDS at level 7" / "Start PPC" / "Safety challenge" / "Draw matrix".
- At the start of each drill Claude names it in words with its code ("F2,
  the stop shot drill"), says what counts as a make, and shows its set-up
  diagram. The player calls the shot geometry (§3.2), or "not relevant".
- **Filmed run:** the player shoots the run on video and sends the clip.
  Claude reads positions and outcomes from it and never asks for a result
  the video shows; the pipeline measures each stroke.
- After each drill (or RDS block / PPC layout set), Claude reads back the
  recorded sequence and score and locks it without asking; "undo" corrects
  a wrong readback. In exams the readback gives the drill score as X of max
  and the running exam total.
- "Save session" commits the session to the data repository (§6). It is
  complete when `check --full` reports 0 errors and the CI run is green.
- "Weakness report" runs the full check, then the analysis (§8).

## 3. Universal call vocabulary

Calls are the fallback when a run isn't filmed. Every call is logged as its
own shot, including an identical call sent seconds after the last; "undo"
corrects. A bare cue-ball direction word (wide, forward, back, short, long)
is no shape with that word as `fail_detail`; pots are made unless a miss is
called.

| You say | Logged outcome |
|---|---|
| "good" | `success` |
| "miss" / "missed it" / "no pot" / "off" / "bad" / "nope" / "no good" | `miss_pot` (aiming/potting error) |
| "no shape" | `miss_position` (pot made but CB control / target / hide / route failed) |
| "ns" / "sh" (no shape, short) / "w" (no shape, wide) | `miss_position`, direction as fail_detail |
| "foul" / "scratch" / "sc" | `foul` |

A bare "miss" and all its synonyms always mean the **pot failed** — position
failures are only ever called explicitly with "no shape". Any call Claude
can't resolve is clarified **in the moment**, before the next shot;
ambiguous calls are never deferred or batch-resolved later.

Controls: "undo", "status", "pause"/"resume", "abort drill". Trailing words
are logged as `fail_detail` ("no shape, drew short"). Number calls
("left three", "four balls", "a b d") populate the `value` field where a
drill uses it.

Scratch exceptions: **F1** and **S9** explicitly allow scratches — a scratch
on an otherwise-successful shot is still "good" there. **F6** forbids them.

### 3.1 Canonical table frame

All stored geometry uses one fixed frame: **the table as viewed from the
head rail looking toward the foot rail** (standing where you break,
looking at the rack area). In that view the six pockets are:

- `foot-left`, `foot-right` — corner pockets at the foot (rack) end
- `side-left`, `side-right` — the two side pockets
- `head-left`, `head-right` — corner pockets at the head (break) end

### 3.2 Shot-geometry calls (per drill)

Called once at the start of each drill; re-call it if the geometry changes
mid-drill; say **"not relevant"** for drills with no fixed target geometry
(e.g., F6's varied shots) — those rows get no tag.

**How you call it at the table** — name the target pocket **in the
canonical frame of §3.1** ("head-left", "foot-right", "side-left", ...),
optionally with the cue-ball roll direction ("cue ball toward the foot").
Claude logs the call **literally** — no left/right translation of any
kind. If a call comes in anchor-relative ("right corner of the head
spot", "the side pocket on my left"), Claude asks for it in the table
frame before logging rather than converting it.

*History (ruling S007, 2026-09-01; §9):* the original scheme let you call
pockets relative to a spot anchor from your own view and had Claude flip
left/right for head-spot anchors. The flip was applied wrongly at log
time in S006 (30 1B rows stored as head-right, amended to head-left), so
the conversion step was retired. One frame, spoken and stored.

**Storage** — Claude writes structured tokens into the `notes` field of
every shot row in the drill:

- `pocket=<foot-left|foot-right|side-left|side-right|head-left|head-right>`
- `cb=<toward-foot|toward-head>` (optional; CB roll direction where called)

Multiple tokens are separated with `; `. Free-text notes may follow the
tokens. Once enough rows accumulate, the weakness report can split success
rates by pocket/geometry (e.g., comfortable-stance side vs. not, for a
right-handed player).

## 4. Per-exam tracking rules

### Exam I — Fundamentals (F1–F8, max 100)
- **F1–F5 progressives:** start position 4; success +1, miss −1, clamped
  [1,7]; position updates after every shot including the 10th. Bonus =
  successes attempted at 7. Score = min(final position + bonus, 10). If
  `clamp(position − shots_remaining, 1, 7) + bonus ≥ 10` the score is locked
  at 10 — Claude offers an early stop (F1–F4 only; F5's instructions require
  all 10 shots). F2/F4: at position 1 the CB may be placed between 1 and 2.
- **F6:** 10 defined shots, pot only. **F7:** target balls 1–10 × 2 attempts
  (pot + hit the target ball; illegal cushion = foul). **F8:** targets 1–5 ×
  4 attempts (pot + CB on target).
- Placement from the total: 0–49 Bachelors, 50–69 Masters, 70–100 Doctorate.

### Exam II — Skills (S1–S10; level B/M/D; max 54/77/100)
Per-drill maxes (B/M/D): S1 4/7/10 · S2 7/11/15 · S3 10/12/14 ·
S4 10/12/14 · S5 6/10/14 · S6–S9 3/5/7 · S10 5/5/5.
- **S1 line, S2 rail:** two run attempts, best counts; the 2nd is optional
  after a perfect 1st. Call the run result: "four, missed the five" →
  value 4, `miss_pot`; "clean" → perfect. Run-enders: missed pot, disturbed
  ball (`miss_position`, "contact"), scratch (`foul`).
- **S2 contact (Sean, 2026-11-22):** a ball pocketed on a shot that contacts
  another ball does not count; the run ends there (`miss_position`,
  "contact"). The S1 sheet counts it; the S2 sheet is silent.
- **Exam II in an official session made unofficial:** S1/S2 practice is
  stored as scored pairs (`run=2..`, tagged `practice`), as in S024.
- **Uncalled run-enders (S1–S4):** a run reported only as a ball count
  ("2 then 1") is logged `miss_pot`, as for clinic run-outs (S010).
- **Layout practice (S3/S4):** repeated tries at one layout are stored as
  S3/S4 runs `run=2..` after the official instance, one run per round of
  tries at one layout (item = layout, seq = try), every row tagged
  `unscored; blocked`; the round map lives in the session notes.
- **Placement:** a session that completes a full Exam II stores the
  combined BU rating (§7) with the latest official Exam I in `placement`.
- **S3 9-ball, S4 8-ball:** three layouts; call balls made per layout
  (layout max 5/6/7 by level). Score = lowest + 2nd lowest. Doctorate S3:
  failing the 3-or-4-rail route to the 7/9 ends the run (`miss_position`,
  "route") but the 6/8 still counts if pocketed.
- **S5 safety:** CB positions (3/5/7) × 2 tries; "hidden"/"not hidden".
  Pocketing the 1 or knocking a cluster ball off the target = fail.
- **S6 kick, S7 bank, S8 elevated, S9 jump/massé:** 3/5/7 attempts each;
  good/miss. Higher-level S6 shots add 2- and 3-rail requirements; S7 is
  cross-side (B/M) or cross-corner (D). S9: scratch allowed.
- **S10 break:** three breaks; call the criteria letters met — a) no
  scratch, b) + CB not to a cushion, c) + CB stays in the centre
  4-diamond zone, d) + 1+ balls pocketed, e) + 3+ OBs pocketed/past the
  head string. Points = letters count (0–5); value stores it. Score =
  **median** of the three breaks.

### Exam III — Advanced Shots (A1–A25, max 100)
Shots in order, no practice between. Up to 3 attempts each; stop on
success. Points 4/2/1 by attempt number, 0 if all three fail. A5 and A17
offer a choice of shot — either may be used on any attempt. Claude tracks
the attempt number; call good/miss/foul.

### Exam IV — Runout Drill System ("RDS", ending level 1–16)
Declare the starting level (first time: one where 2-of-3 feels likely;
otherwise where you left off). Per rack: "ran it" or "missed, left N"
(N → value) or "foul". Ladder: 2 of 3 racks run → up a level (Claude
offers the move after two straight runs; the third rack is moot but legal);
1 of 3 → stay; 0 of 3 → down. Levels clamp to [1,16]. Ending level applies
a decided pending transition and maps to a rating (1 lower novice … 4 D− …
7 C− … 10 B− … 14 A … 16 A++/AAA). Rack rules per level are in the RDS
PDF (call-pocket for 8-ball/straight racks; slop counts in rotation;
early 9 in level 14 wins).

### Exam V — Placement Pool Challenge ("PPC", max 100)
The 18 Exam II run layouts in official order: B91–B93, B81–B83, M91–M93,
M81–M83, D91–D93, D81–D83 (5/6/7 balls per layout by tier; 108 total).
Per layout call "clean" or "left N" (deduction → value). Balls pocketed on
a run-ending foul don't count. In 9-ball layouts a legal early 9 wins the
layout with full credit. Score = 100 − total deductions.

### Exam VI — Safety Challenge ("SC", max 100)
20 safeties × 2 tries. "Hidden" (`success`) or "not hidden"
(`miss_position`); a foul is a miss. Score = 2.5 × hides.

### Exam VII — Draw Matrix ("DMX", max 100)
4 CB–OB distances × 4 draw distances × 3 shots = 48. Claude announces the
cell ("two diamonds out, draw three"); call good / no pot / no shape (add
"short"/"long"/"wide" as detail — CB centre must finish within ½ diamond
of the draw target and within 1 diamond of the side rail). Cell code =
10·CB-distance + draw-distance (e.g., 23). Score = successes × 25/12.

### Exam VIII — Follow Matrix ("FMX", max 100)
Official (optional) BU exam as of 2026: 5 CB–OB distances × 5 follow
distances × 3 shots = 75, CB starting on the head string, balls placed
along the diamond lines within one diamond of the side rail. Claude
announces the cell; success = pot + CB centre finishing within ½ diamond
of the target follow distance **and within one diamond of the side rail**
(the CB may touch the side rail; drifting wide of the one-diamond lane is
`miss_position`, detail "wide"). Cell code = 10·CB-distance +
follow-distance (11–55). Score = successes × 4/3 (75 → 100). Like Exams
III–VII it does not feed the BU rating.
`follow_matrix_drill.xlsx` is the official BU score sheet.

### Supplemental — SFBA Progressive Practice (exam code X, drills 1A–5D)
The 20 ladder drills from `progressive_practice.pdf` (SF Billiard Academy):
sets 1–5 × A stop / B follow / C draw / D cut. Pure ±1 ladders — success
moves a level harder, a miss a level easier; **no bonus** and no fixed shot
count (default 10; say how many). Declare the drill code and starting
level; call pattern is identical to F1–F5. Levels run 1–7 (5B: 1–8; if a
diagram disagrees with these bounds, say so and we'll correct the
registry). Score = **final level**, which sits near your 50% frontier for
that skill — the whole point of the method. Only the standard whole-step
form is tracked; quarter-diamond or 2-down/1-up refinements go in notes.
The geometry call (§3.2) applies — run a drill on both sides under
different `pocket=` tags to quantify the weak side, as the SFBA doc
recommends. Not part of any BU rating.

### Supplemental — SFBA Nine Ball Clinic run-outs (exam X, drills 101A–103D)
Station 4 of `nineball.pdf`: twelve 5-ball run-out diagrams (three sheets
× A–D). Ball in hand, balls shot in order, up to **five tries per diagram
per session**. Per try, call the balls pocketed — "four, missed the nine"
→ value 4, fail_detail names the missed ball; "ran it" → value 5,
`success` (success iff all five). item = try number (1–5, sequential).
Score = total balls over the tries logged, max 25 per diagram (a
completed sheet of four diagrams totals to 100 on the clinic score
sheet); fewer than five tries is INCOMPLETE and legal. Geometry call
optional — the layouts are diagram-fixed. A slopped ball counts (pocketed after a legal
hit on the lowest ball, even if not the intended pocket), as in RDS
rotation racks (ruling S014).

## 5. Data dictionary (v2 schema)

**BU_shots** — one row per attempt, schema unchanged:
`session_id, date, exam, level, drill, seq, item, sub_attempt, outcome,
value, fail_detail, notes`. Stored as **one immutable file per session**
(`data/BU_shots_S001.csv`, `data/BU_shots_S002.csv`, ...), each with the
full header; concatenating them in session order gives the full log.
Loaders read the directory via `bu_scoring.load_shots()` (or the analysis
scripts' `--shots <dir>`), which uses `bu_scoring.list_shards()`: it
matches only `BU_shots_Snnn.csv` (and the older numbered-part form
`BU_shots_Snnn_pK.csv`, still accepted), orders the files, and refuses a
session stored both whole and in parts.

| field | semantics |
|---|---|
| exam | I–VIII, or X (SFBA supplemental ladders); `level` B/M/D for Exam II only |
| drill | F1–F8 · S1–S10 · A1–A25 · RDS · PPC · SC · DMX · FMX · SFBA 1A–5D · clinic 101A–103D |
| seq | 1-based order within the drill |
| item | F1–F5 attempted position · F6 shot 1–10 · F7 ball 1–10 · F8 target 1–5 · S1/S2 attempt 1–2 · S3/S4 layout 1–3 · S5–S9 position/shot # · S10 break 1–3 · A-shots 1 · RDS level · PPC layout 1–18 · SC safety 1–20 · DMX/FMX cell code · SFBA 1A–5D attempted level · clinic try 1–5 |
| sub_attempt | F7 1–2 · F8 1–4 · S5 1–2 · A-shots attempt 1–3 · SC try 1–2 · DMX/FMX try 1–3 · else 1 |
| outcome | success \| miss_pot \| miss_position \| foul |
| value | S1–S4 balls made · S10 break points · RDS balls left (optional) · clinic 101A–103D balls pocketed (0–5) · PPC deduction · else blank |
| notes | free text; may carry structured tokens (`; `-separated, tokens first): `pocket=<foot-left\|foot-right\|side-left\|side-right\|head-left\|head-right>` and optional `cb=<toward-foot\|toward-head>` — shot geometry in the canonical head-view frame (§3.1–3.2) |

**One source of truth.** The shot shards are the only hand-entered data.
The drill-scores master is a *derived* file — a pure function of the shards —
and the sessions master holds only what the shards cannot: where, how you
felt, what was ruled, what you noticed. Anything that restates a shard
fact (a score, a final level, a scratch count, a run count) is a second
copy that can drift, and the 2026-09-02 audit found exactly that class of
drift and nothing else. `python bu_scoring.py check <dir>` (§6 step 5)
compares the three files and fails the save on any contradiction.

**Drill-scores master** (`data/BU_drill_scores.csv`): `session_id, date, exam, level,
drill, score, max, final_position, bonus, n_shots, notes` — derived from
the shards by `bu_scoring.derive_drill_scores` (the engine validates
position logs, layout counts, criteria/value consistency, and RDS level
transitions) and written only by `rebuild-scores`, never appended to or
edited by hand. Its `notes` column is engine text only (`run=N`,
`INCOMPLETE ...`, `start N`); context such as "paused after 3 shots"
belongs in the shot rows' notes or the session row. It is one file,
rewritten whole by `rebuild-scores data 0` (the `0` turns off the
size-based part layout the engine still supports). The loader
`bu_scoring.load_drill_score_rows(dir)` accepts the single file or
numbered parts, never both.

**Sessions master** (`data/BU_sessions.csv`):
`session_id, date, start_time, exam, level, mode,
drills_run, table, warmup_min, fatigue_1to5, total_score, placement, notes`.
It is one file, appended to only by `add-session data row.csv 0`. The
loader `bu_scoring.load_sessions(dir)` accepts the single file or numbered
parts, never both. `exam`, `level` and
`drills_run` are derived from the shard (`exam` = exams present in §4
order joined by `;`; `drills_run` = drill instances in shard order,
`F5;F5-r2;...`) and are checked against it. `placement` holds Exam I
placement, the RDS rating, or the combined BU rating/diploma as
applicable. `notes` is for **non-derivable context only**: venue/table,
warm-up and fatigue circumstances, rulings adopted, deviations and why an
instance is unscored, match play, subjective observations. Never type
finals, scores, scratch or run counts into it — the check flags
"N scratches in M shots" and "(a/b/c)" patterns as drift risks. Ask for a
session summary instead (`python bu_scoring.py replay <shard>`), which is
always current.

Convention — `total_score` and `placement` are populated **only when the
session completes the unit they describe**: a full Exam I (all F1–F8), a
full Exam II at one level (all S1–S10), a full Exam III (A1–A25), a full
PPC/SC/DMX/FMX run, or an RDS session (ending level + rating). For
partial or mixed practice sessions both stay blank — partial sums are
derivable from the drill-scores master and must never be stored here, so
the column always means the same thing.

## 6. Persistence ("save session")

The data lives in a private git repository (`data/` for the CSVs,
`engine/` for the scoring engine and its tests, `docs/` for this
protocol). A CI workflow runs on every push: the engine tests,
`check data --full`, a guard that refuses edits to closed shards, and the
digest selftest. Video files never go in the repository. (In this public
repository the engine is in `src/` and a scrubbed snapshot of the data is
in `data/`; the commands below use the private repository's layout.)

**New session `S<nnn>`:**
1. Clone the repository and run the engine tests. All pass, or stop.
2. **Shots.** Write `data/BU_shots_S<nnn>.csv` with only this session's
   rows and the header. If the file already exists, the session is already
   saved: stop and reconcile. A shard is immutable once its session is
   closed.
3. **Drill scores, generated.** `python engine/bu_scoring.py
   rebuild-scores data 0` re-derives this session's rows by replay (run=N
   handling and the `unscored` skip live in the engine) and leaves every
   other row unchanged. The file is never edited by hand.
4. **Sessions, appended by the engine.** `python engine/bu_scoring.py
   fields data/BU_shots_S<nnn>.csv` prints `exam`, `level` and
   `drills_run`. Write a one-row `row.csv` (header + row) with those, the
   human fields (mode, warm-up, fatigue, total_score/placement per §5) and
   a `notes` value that holds context only, with no scores, finals or
   counts. Then `python engine/bu_scoring.py add-session data row.csv 0`
   verifies the derived fields against the shard, refuses a duplicate
   `session_id`, and appends the row.
5. **Check, commit, push.** `python engine/bu_scoring.py check data
   --full` must report **0 errors**. Then make one commit, `Save S<nnn>:
   ...`, push it, and confirm the CI run is green. The save is not
   complete until it is.

**Amending a past session** (a geometry re-tag or a row correction): fix
the shard in an `Amend S<nnn>` commit, the only way a closed shard may
change. Then rerun steps 3–5, and add one clause to the session's `notes`
saying what was amended. A fact that lives in the shard (a scratch count,
a final level) is corrected **in the shard**, never in prose elsewhere.

**Rule changes** (a new ruling, a scorer change, a schema change) go into
this document and the engine in the same commit, with a line in the
rulings log (§9). If an engine change re-scores history, `check --full`
shows every changed row before the regenerated file is written, and
changed historical scores are reported, never silently overwritten.

## 7. Official conditions & BU ratings

Official-exam sessions get no mid-drill technique coaching. The combined
total **Exam I + Exam II** maps to the official bands (taken verbatim from
the BU spreadsheet formulas):

- **BU rating:** <20 beg-0 · 20–29 beg-1 · 30–39 beg-2 · 40–54 beg-3 ·
  55–69 int-1 · 70–94 int-2 · 95–109 int-3 · 110–124 adv-1 · 125–139 adv-2 ·
  140–159 adv-3 · 160–179 semi pro · 180+ pro.
- **BU diploma:** 55–84 Bachelors · 85–99 Bachelors w/ Honors · 100–124
  Masters · 125–139 Masters w/ Honors · 140–179 Doctorate · 180+ Doctorate
  w/ Honors.

Exams III–VII are standalone challenges (max 100, except RDS which reports
ending level + rating); FMX is supplemental and outside BU entirely. BU's
own submission process for official ratings has extra requirements (e.g.,
video) — check their site if you go that route.

Table-size rules (BU_Exam_Instructions.pdf): a Doctorate diploma
requires **both** exams on a 9-ft (or larger) table. If Exam I is taken
on a 7- or 8-ft table and scores 70+, take the **Masters** Exam II, not
Doctorate; small tables cap the achievable diploma at Masters w/ Honors.
Official runs need video (fixed camera, full table in frame, unedited)
or a BU instructor.

Historical logs: the workbook `BU_scoresheets_and_logs_spreadsheet.xlsx`
now carries log sheets for every exam — the official Log 1 / Log II(B/M/D)
plus added sheets Log III, Log IV (RDS), Log V (PPC), Log VI (SC),
Log VII (DMX), and Log FMX (each row computes its own TOTAL/SCORE; the
RDS sheet looks up the rating). The CSVs in the data repository remain the source of
truth — the workbook is the human-readable record and can be regenerated
from the CSVs on request.

## 7.5 Reference library

Already in: exam instructions/score sheets/logs for I–VII, RDS handout,
table setup, the scoresheet workbook, Exam VIII's official score sheet
(`follow_matrix_drill.xlsx`), and SFBA `progressive_practice.pdf`.

Recommended additions (all free):
- **BU_Exam_Instructions.pdf** — master exam procedure + the
  drill→skill→resource mapping tables (the curriculum index):
  billiarduniversity.org/documents/BU_Exam_Instructions.pdf
- **BU_Exam-VIII_Follow_Matrix_Drill.pdf** — official Exam VIII
  instructions: billiarduniversity.org/documents/BU_Exam-VIII_Follow_Matrix_Drill.pdf
- **Exam VII score sheet** (we track via CSV, but for the record):
  drdavepoolinfo.com/resource_files/draw_matrix_drill.xlsx (or .pdf)
- **BU_Rating_Comparisons.pdf** — BU score vs Fargo/APA/etc.:
  billiarduniversity.org/documents/BU_Rating_Comparisons.pdf
- **BU_Exam-I_score-sheet_instructions.pdf** (procedure reminders),
  **BU_Rectangular_Target.pdf**, and drdavepoolinfo.com's
  diamond_ruler.pdf — small setup aids.

VEPP companion resources (drdavebilliards.com/videos/vepp/resources/ —
the practice-video ecosystem the mapping tables index into):
- **how_to_use_VEPP.pdf** — workout routines + drill-log concept; the
  routines are an alternative session structure to exam-drill workouts
  (BU's own suggestion): drdavebilliards.com/documents/vepp/how_to_use_VEPP.pdf
- **speed_control_drill.pdf** — 6-speed lag drill: CB from the head
  string, stop within 1–3" of each numbered target, two consecutive
  makes to advance, cycle after speed 6. Trackable on request:
  drdavepoolinfo.com/resource_files/speed_control_drill.pdf
- **nineball.pdf / eightball.pdf** — Bob Jewett's 9-ball and 8-ball
  clinic handouts; pattern-play drills that feed S3/S4, PPC, and RDS
  practice: drdavepoolinfo.com/resource_files/nineball.pdf and
  .../eightball.pdf
- Aiming and setup aids: ghost_ball_template.pdf, Cranfield_arrow.pdf,
  target.pdf (ring position target), ghost-ball_target_discs.pdf — all
  under drdavepoolinfo.com/resource_files/
- Already covered: progpract.pdf is the same SFBA handout as
  `progressive_practice.pdf`; drill_log_sheet.pdf is superseded by the
  CSV masters.
- Future trackable challenge drills (web pages; a scorer gets added the
  day you want to run one): Equal Offense
  (drdavepoolinfo.com/FAQ/drill/Equal-Offense/), the Fargo rating drill
  (drdavepoolinfo.com/FAQ/drill/Fargo/), Hopkins Q Skills
  (drdavepoolinfo.com/faq/rating/hopkins-q-skills/), and the 10-ball
  playing-the-ghost rating drill (drdavepoolinfo.com/faq/game/10-ball/).
  No 10-ball clinic handout exists; the 9-ball clinic transfers (10-ball
  adds call-shot, a triangle rack, and the 10 spotting if pocketed
  early); VENT is the 10-ball video resource.

Useful web references (no upload; Claude can fetch): assessment
philosophy and ratings pages, the RDS resource page (incl. the RDS 100
scored variant), the PPC resource page, exam learning resources, and the
video demos page — all under billiarduniversity.org.

Coaching sources (fetch on demand during debriefs — do not bulk-upload;
the archives are huge and would pollute project search):
- Dr. Dave's complete Billiards Digest article archive, indexed by topic:
  drdavepoolinfo.com/instructional-articles/ (PDFs at
  drdavepoolinfo.com/bd_articles/YYYY/monYY.pdf). Pull the article
  matching the weakness under discussion.
- Bob Jewett's BD article archive:
  sfbilliards.com/articles/BD_articles.html (see esp. 2010-01
  "Competitive Practice – Testing yourself").
- Video: Dr. Dave's YouTube channel; drdavebilliards.com/videos/stream/youtube/
  lists old free streams of all VEPS I–V and VEPP I–V volumes — check
  whether links are live before assuming the paid tier is needed. VEPP I
  (fundamentals, speed, stop/follow/draw) is the volume matching the
  current F4/F5 floor if purchase is ever warranted.
- Physics layer: drdavepoolinfo.com/physics/ — the Technical Proofs (TP)
  collection and the Coriolis compilation; article reference numbers
  (NV/HSV/TP) resolve on drdavepoolinfo.com.
- Video references: `drdave_video_index.md` (kept with the project files, not in this repository) lists
  all ~611 Dr. Dave YouTube videos with URLs — cite from it whenever a
  visual resource would help, with timestamped deep links
  (`https://youtu.be/<id>?t=<seconds>`). Transcripts: a few
  weakness-matched study copies live in knowledge as
  `drdave_transcript_*.md`; pull more on demand in the sandbox with
  `yt-dlp --no-check-certificate --js-runtimes node --skip-download
  --write-auto-subs --sub-format json3 --sub-langs en <url>` and parse
  events→segs to timestamped lines. YouTube throttles datacenter IPs
  after a few pulls ("confirm you're not a bot") — pull in small
  batches and retry later rather than hammering. Etiquette: transcripts
  are personal study copies of freely published content; coaching
  paraphrases and keeps any quote short, and the index should be
  refreshed occasionally as new videos land.
- Table Difficulty Factor (TDF): Dr. Dave's system for quantifying table
  difficulty — if sessions ever span multiple tables, record TDF in the
  sessions `table`/`notes` fields so cross-table comparisons can be
  normalized. Variant worth
knowing: Exam I "pro version" keeps all bonus points (per-drill max 14,
exam max 120; not diploma-eligible) — say "pro version" if you ever want
it tracked and we'll add it.

## 8. Scoring engine & analysis (run by Claude)

`bu_scoring.py`, `bu_skill_model.py`, `bu_weakness_report.py` and their
tests live with the data. Claude executes them, so no local setup is
required.

**Self-check contract.** Before deriving any score or running any
analysis, run the test suite: `pytest`, or `python test_bu_scoring.py`
(a zero-dependency runner for minimal sandboxes). Both run the same
tests. A failure means the engine is broken: stop and flag it, and never
fall back to scoring by prose rules. `bu_scoring.py` is stdlib-only. The
weakness report needs pandas and matplotlib.

**Weakness report.** Run the full audit first: `python bu_scoring.py
check data --full`. Errors are fixed before any analysis is reported (a
stale drill-scores file is regenerated with `rebuild-scores`; a
contradiction in a shard is an amendment per §6). Then `python
bu_weakness_report.py --shots data --out report/` gives the tables and
plots, and `python bu_skill_model.py data` gives the cross-instrument
model. Geometry tokens (`pocket=`, `cb=`) are parsed into per-pocket
success splits. At the end, `bu_analysis_export.py` writes the analysis
sidecar that the weekly digest reads.

**Weekly digest.** `bu_weekly_digest.py` reads only the two derived files
(`--sessions`, `--scores`), plus the analysis sidecar (`--analysis`) and
the skill plan (`--plan`) when given. It renders the week as a
self-contained HTML page plus a short text digest: stat tiles, the week's
sessions, ladder small multiples (start → final per run), lifetime drill
means, cadence and hygiene findings, frontier trends, and the skill plan
(the stroke-video finding, one cue and its test per drill). It never
re-derives a score and never reads numbers from prose. Per-session
frontier trends are tested last-vs-first at 95%, and "no detectable trend"
is the expected verdict at this sample size.

## 9. Rulings log

Rules adopted at the table or during a save, in the order adopted. A
ruling is not in force until it is written here **and** reflected in the
section it changes (and in the engine when it scores); a ruling that
lives only in a session's notes is a drift waiting to happen.

| date | session | ruling | where it lives |
|---|---|---|---|
| 2026-08-30 | S005 | SFBA cut ladders 1D/2D score pot = success regardless of scratch (the sheet lists only the pot criterion; scratch logged in notes) | §4 SFBA; engine `_score_exam_x` outcome as logged |
| 2026-08-30 | S005 | V156 (VEPP 6-point break) is a separate instrument from BU S10; golden break = 6, scratch caps at 1 | §4; engine `_score_v156` |
| 2026-08-31 | S006 | V162 combination/carom scored as points per shot, runs logged as totals | §4; engine `_score_v162` |
| 2026-09-01 | S007 | Pocket calls are spoken and stored in the canonical table frame; the head-spot left/right flip is retired (S006 1B rows amended head-right → head-left) | §3.2 |
| 2026-09-01 | S007 | A drill instance whose logged positions the tracker got wrong is kept as shots and ruled `unscored` (token on every row of the instance); it yields no drill score but counts in shot-level statistics | §5 notes; engine `derive_drill_scores` |
| 2026-09-01 | S007 | S3B (SFBA clinic Station 3 break) and GH9 (handicapped 9-ball ghost) added as supplemental scored drills | §4; engine `_score_s3b`, `_score_gh9` |
| 2026-09-02 | — | Shots master sharded one file per session, with numbered parts above the 8 KB write ceiling; masters located by title only | §5, §6; engine `list_shards`, `split_shard_parts` |
| 2026-09-02 | — | `BU_drill_scores.csv` is generated (`rebuild-scores`), never appended by hand; `BU_sessions.csv` notes hold non-derivable context only; every save ends with `check` at 0 errors; every weakness report starts with `check --full` | §5, §6, §8; engine `merge_drill_scores`, `check_consistency` |
| 2026-09-02 | S007 | S007 2B scratch count corrected in the sessions row from 8 to 11 (the shot rows always held 11; the 8 was a transcription miscount) | `BU_sessions.csv` S007 notes |
| 2026-09-03 | — | Weekly digest is generated by `bu_weekly_digest.py` from the two masters and published as one fixed-URL artifact page (tables + figures); the scheduled task replies with the script's text verbatim | §8; task prompt |
| 2026-09-03 | S001 | S001 (2026-08-26, full Exam I, 19 → Bachelors) is the **baseline official exam**: `mode` amended practice → `official_exam` in `BU_sessions.csv`; cadence counts practice sessions from this date | `BU_sessions.csv` S001 |
| 2026-09-04 | — | Weekly page gains skill-frontier/trend and weakness sections fed by the analysis sidecar (`claude/bu_analysis_latest.json`, written by `claude/bu_analysis_export.py` after a weakness report with `check --full` at 0 errors); `bu_weekly_digest.py` takes `--analysis`; task prompt updated to fetch the sidecar | §8; claude/bu_weekly_digest.py; task prompt |
| 2026-09-04 | S009 | V156 accepts any number of breaks (items 1..N in order); score = median of all logged breaks (even count: floor of the mean of the two middle values, same `int(median)` as S10); INCOMPLETE only below 3 breaks; the "look at first ball" criterion (`l`) requires a clear, pottable look at the lowest ball, not merely a hittable one | §4 supplemental; engine `_score_v156` (`V156_MIN_BREAKS`) |
| 2026-09-05 | S010 | A BU counting drill may be practised **blocked** (each shot attempted k times consecutively) and is stored as k runs where run r = the r-th attempt at every shot, every row tagged `blocked` in notes, so the engine scores it unchanged; the block order lives in the session notes | §5 notes; engine unchanged (run=N grouping) |
| 2026-09-05 | S010 | Runout-drill run-enders (GH9, clinic 101A–103D) are logged `miss_pot` unless a foul is called; "no shape" is inapplicable to runouts | §4 supplemental |
| 2026-09-08 | S012 | Sessions master sharded into numbered parts `BU_sessions_p1.csv`, `_p2.csv`, ... by the 8 KB write ceiling (p1 = S001–S011, p2 from S012); no bare `BU_sessions.csv` remains live. Engine support was not written back to the project at the time and was rebuilt 2026-10-16: `list_session_files` / `load_sessions` / `append_session_row`, CLI `add-session`, `check` warns at 85% of the ceiling, digest takes several `--sessions` files | §5, §6 step 4, §8; engine `SESSIONS_RE`, `load_sessions`, `append_session_row`; `claude/bu_weekly_digest.py`; task prompt |
| 2026-10-16 | — | Engine or protocol files edited in a session are written back to project knowledge in the same session; a fix that lives only in a conversation is not in force | §6 rule changes |
| 2026-11-05 | S014 | Clinic run-outs (101A–103D): a slopped ball counts toward balls pocketed (legal hit on the lowest ball first), matching rotation-rack slop in the RDS; the clinic sheet is silent on it. Optional `notes` text on the try marks the slop. First applied 101B try 2 (the 8) | §4 supplemental; engine unchanged (value = balls pocketed) |
| 2026-11-07 | S015 | Drill-scores master sharded into numbered parts `BU_drill_scores_p1.csv`, `_p2.csv`, ... (the monolith hit 7.2 KB, 90% of the 8 KB `SHARD_PART_MAX_BYTES` ceiling, at the S014 save). First split at the S015 save: the unchanged monolith is renamed to `_p1` and S015 opens `_p2`. A part above 85% of the ceiling is closed to new sessions; amended sessions are re-derived in the part that holds them; overflow pushes trailing sessions to the next part. `rebuild-scores` now rewrites the files in its directory and prints the Drive call per file instead of printing CSV; `check` reads all parts and warns only on the last drill-scores part; the digest takes several `--scores` files | §5, §6 step 3/5, §8; engine `DRILL_SCORES_RE`, `list_drill_score_files`, `load_drill_score_rows`, `plan_drill_scores`, `apply_drill_score_plan`, CLI `rebuild-scores`; `claude/bu_weekly_digest.py`; weekly task prompt |
| 2026-11-12 | S018 | Exam I F6 (and any fixed-pocket pot drill): a slopped ball (pocketed in a pocket other than the diagram/called one) is `miss_pot` with fail_detail `slop`. The S014 slop-counts ruling stays limited to clinic run-outs and rotation racks. First applied F6 shot 10 try 4 (practice) | §4 Exam I; engine unchanged |
| 2026-11-14 | S020 | Voice shorthand "sh" = no shape, short (`miss_position`, fail_detail `short`); a scratch must be called in full ("scratch") so it cannot be confused with "sh". In draw/follow ladders a no-shape call should carry its direction (short/long) as fail_detail. First applied F4 run 2 shot 8 (practice) | §3 vocabulary; engine unchanged |
| 2026-11-18 | S021 | Voice shorthand "sc" = scratch (`foul`), amending the S020 rule that a scratch must be called in full; "sh" stays no shape, short. Exam II S1–S4 run-enders reported only as a ball count are logged `miss_pot` (extends the S010 run-out rule). S3/S4 layout practice is stored as `run=2..` instances, one per round of tries at one layout, every row `unscored; blocked`. A session completing a full Exam II stores the combined BU rating with the latest official Exam I as `placement` (S021: with S019). First applied S021 | §3 vocabulary; §4 Exam II; engine unchanged |
| 2026-11-27 | S025 | Drill readbacks auto-lock: Claude posts the sequence and score as locked without asking for confirmation, and Sean corrects with "undo" (Sean: "you dont have to ask me"); amends the confirm-before-locking step. Claude attaches the drill's diagram from the project's `drill-diagrams/` folder at every drill start. A bare shot code sent after a clarifying question is a new shot, not the answer, unless it plainly answers it (S025 F5 shot 6). First applied S025 | §2 session lifecycle; engine unchanged |
| 2026-11-29 | S023 | Exam II S2: a ball pocketed on a shot that contacts another ball does not count (Sean, 2026-11-22: "made contact so 0"); the S1 sheet counts it, the S2 sheet is silent. An Exam I drill voided by a setup error (S023 F7: object ball in the wrong spot, Sean restarted) is stored as an unscored first instance (`unscored` on every row) and the official drill carries `run=2`. An Exam II started official and made unofficial mid-session stores S1/S2 as scored practice pairs tagged `practice` and S3 layout practice as `unscored; blocked`; session total_score/placement cover the completed official unit only (Exam I). First applied S023 | §4 Exam II; engine unchanged |
| 2026-11-30 | S029 | A bare cue-ball direction word ("wide", "forward", "back"/"backward") is no shape (`miss_position`, the word as fail_detail); every pot is made unless Sean says "miss" (Sean: "wide is cueball direction. ill say if i miss"). Ladder runs filmed without calls are logged from the video: setup position per shot, outcome from the next setup, last shot from Sean's thumbs up/down to the camera; rows carry notes `filmed; video-inferred; no direction called`. First applied F2 r3-r7, F4 r1-r2 (practice) | §3 vocabulary; engine unchanged |
| 2026-12-01 | S029 | Filmed runs are the default record: one video per run, no calls while shooting; results are read from the video (each ladder shot from the next set-up, the last shot from a thumbs up or down to the camera), and the player is never asked for a result the video shows. Typed or spoken calls are the fallback | §1, §2, §3 |
| 2026-12-03 | — | Data moved to a private git repository: one shard per session plus single `BU_drill_scores.csv` and `BU_sessions.csv` (engine run with max_bytes 0, no parts), one commit per save, CI runs the tests, `check data --full` and a shard-immutability guard on every push. The earlier cloud-drive store is a frozen archive and is never written | §5, §6, §8 |
