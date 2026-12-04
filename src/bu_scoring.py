"""Billiard University scoring engine — Exams I through VII.

Implements the exact scoring rules from the official BU documents
(BilliardUniversity.org). Sources: exam instruction PDFs, score sheets, and
the official scoresheet spreadsheet (whose formulas define the combined
BU rating and diploma bands).

Exam overview
-------------
I    Fundamentals   F1-F8; progressives (F1-F5) + counting (F6-F8); max 100.
II   Skills         S1-S10 at Bachelors/Masters/Doctorate level;
                    max 54 / 77 / 100.
III  Advanced Shots A1-A25; up to 3 attempts each; 4/2/1 points by attempt;
                    max 100.
IV   Runout Drill   "RDS": 16-level break-and-run ladder; metric = ending
     System         level (1-16) with an associated letter rating.
V    Placement Pool "PPC": the 18 Exam-II 9-/8-ball layouts run consecutively;
     Challenge      score = 100 - total balls left; max 100 (108 balls total).
VI   Safety         "SC": 20 safeties x 2 tries; score = 2.5 x hides; max 100.
     Challenge
VII  Draw Matrix    "DMX": 4x4 (CB-OB distance x draw distance) x 3 shots;
                    score = successes x 25/12; max 100.
VIII Follow Matrix  "FMX": 5x5 (CB-OB distance x follow distance) x 3
                    shots = 75; score = successes x 4/3; max 100. Optional
                    (like III-VII); not part of the BU rating.
X    Supplemental   SFBA Progressive Practice ladders "1A"-"5D"
                    (progressive_practice.pdf); score = final level.

Combined rating: Exam I total + Exam II total feeds the BU rating
(beg-0 ... pro) and BU diploma (Bachelors ... Doctorate w/ Honors) bands.

Shot-level outcome vocabulary
-----------------------------
    success        full success per the drill's definition
    miss_pot       shot missed (ball not pocketed / kick or bank missed)
    miss_position  pot or contact made but a position/target/route/hide
                   requirement failed (disturbed ball, not hidden, drew
                   short, Doctorate rail-route fail, ...)
    foul           scratch or foul that invalidates the shot
                   (F1 and S9 explicitly allow scratches: a scratch on an
                   otherwise-successful shot is still `success` there)

The `value` field carries drill-specific numbers:
    Exam II S1/S2       balls pocketed in that run attempt
    Exam II S3/S4       balls pocketed in that layout
    Exam II S10         points (0-5) for that break; fail_detail may list
                        the criteria letters met, e.g. "a,b,d"
    Exam IV (RDS)       optional: balls left when a rack ends in a miss
    Exam V (PPC)        deduction = balls not pocketed legally in the layout

Storage (Drive folder "BU Billiards Training")
----------------------------------------------
    BU_shots_Snnn.csv / BU_shots_Snnn_pK.csv   hand-entered shot shards
    BU_drill_scores_pK.csv (or legacy BU_drill_scores.csv)
                                               derived by `rebuild-scores`,
                                               numbered parts by size
    BU_sessions_pK.csv (or legacy BU_sessions.csv)
                                               one row per session, in
                                               numbered parts appended by
                                               `add-session`
"""

from __future__ import annotations

import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from statistics import median

# ---------------------------------------------------------------------------
# Exam / drill registry
# ---------------------------------------------------------------------------

EXAMS = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "X")
EXAM_II_LEVELS = ("B", "M", "D")

PROGRESSIVE_DRILLS = ("F1", "F2", "F3", "F4", "F5")
COUNTING_DRILLS = ("F6", "F7", "F8")
EXAM_I_DRILLS = PROGRESSIVE_DRILLS + COUNTING_DRILLS
EXAM_II_DRILLS = tuple(f"S{i}" for i in range(1, 11))
EXAM_III_DRILLS = tuple(f"A{i}" for i in range(1, 26))

DRILL_TOPICS = {
    "F1": "cut", "F2": "stop", "F3": "follow", "F4": "draw", "F5": "stun",
    "F6": "potting", "F7": "wagon", "F8": "targets",
    "S1": "line", "S2": "rail", "S3": "9-ball", "S4": "8-ball", "S5": "safe",
    "S6": "kick", "S7": "bank", "S8": "elevated", "S9": "jump/masse",
    "S10": "break",
    "RDS": "runout ladder", "PPC": "placement pool", "SC": "safety challenge",
    "DMX": "draw matrix", "FMX": "follow matrix",
}
_SFBA_TOPICS = {"A": "SFBA stop", "B": "SFBA follow", "C": "SFBA draw",
                "D": "SFBA cut"}
DRILL_TOPICS.update({code: _SFBA_TOPICS[code[1]] for code in
                     (f"{s}{d}" for s in (1, 2, 3, 4, 5) for d in "ABCD")})
DRILL_TOPICS.update({f"10{s}{d}": "SFBA clinic runout"
                     for s in (1, 2, 3) for d in "ABCD"})
DRILL_TOPICS["V156"] = "VEPP break (6-pt)"
DRILL_TOPICS["V162"] = "VEPP combination/carom"
DRILL_TOPICS["S3B"] = "SFBA clinic break (Station 3)"
DRILL_TOPICS["GH9"] = "9-ball ghost, handicapped"

EXAM_I_DRILL_MAX = {
    "F1": 10, "F2": 10, "F3": 10, "F4": 10, "F5": 10,
    "F6": 10, "F7": 20, "F8": 20,
}

# Exam II: {drill: {level: (drill_max, per_unit_max, n_units)}}
#   S1/S2: units = run attempts (2, best counts), per-unit max = balls in drill
#   S3/S4: units = layouts (3), per-unit max = balls per layout
#   S5:    units = CB positions (x2 tries each), per-unit max = 1
#   S6-S9: units = shots/attempts, per-unit max = 1
#   S10:   units = breaks (3), per-unit max = 5 points
EXAM_II_STRUCTURE: dict[str, dict[str, tuple[int, int, int]]] = {
    "S1": {"B": (4, 4, 2), "M": (7, 7, 2), "D": (10, 10, 2)},
    "S2": {"B": (7, 7, 2), "M": (11, 11, 2), "D": (15, 15, 2)},
    "S3": {"B": (10, 5, 3), "M": (12, 6, 3), "D": (14, 7, 3)},
    "S4": {"B": (10, 5, 3), "M": (12, 6, 3), "D": (14, 7, 3)},
    "S5": {"B": (6, 1, 3), "M": (10, 1, 5), "D": (14, 1, 7)},
    "S6": {"B": (3, 1, 3), "M": (5, 1, 5), "D": (7, 1, 7)},
    "S7": {"B": (3, 1, 3), "M": (5, 1, 5), "D": (7, 1, 7)},
    "S8": {"B": (3, 1, 3), "M": (5, 1, 5), "D": (7, 1, 7)},
    "S9": {"B": (3, 1, 3), "M": (5, 1, 5), "D": (7, 1, 7)},
    "S10": {"B": (5, 5, 3), "M": (5, 5, 3), "D": (5, 5, 3)},
}

EXAM_II_TOTAL_MAX = {"B": 54, "M": 77, "D": 100}

ADVANCED_SHOT_POINTS = {1: 4, 2: 2, 3: 1}  # attempt number -> points

RDS_RATINGS = {
    1: "lower novice", 2: "mid novice", 3: "upper novice",
    4: "D-", 5: "D", 6: "D+", 7: "C-", 8: "C", 9: "C+",
    10: "B-", 11: "B", 12: "B+", 13: "A-", 14: "A",
    15: "A+/AA", 16: "A++/AAA",
}
RDS_MIN_LEVEL, RDS_MAX_LEVEL = 1, 16

# PPC layouts in official order: index (1-18) -> (code, balls in layout)
PPC_LAYOUTS: list[tuple[str, int]] = (
    [(f"B9{i}", 5) for i in (1, 2, 3)] + [(f"B8{i}", 5) for i in (1, 2, 3)]
    + [(f"M9{i}", 6) for i in (1, 2, 3)] + [(f"M8{i}", 6) for i in (1, 2, 3)]
    + [(f"D9{i}", 7) for i in (1, 2, 3)] + [(f"D8{i}", 7) for i in (1, 2, 3)]
)
assert sum(b for _, b in PPC_LAYOUTS) == 108  # "108 straight shots"

SC_N_SAFETIES, SC_TRIES = 20, 2               # Exam VI
DMX_DISTANCES, DMX_TRIES = (1, 2, 3, 4), 3    # Exam VII: 4x4 cells x 3
FMX_DISTANCES = (1, 2, 3, 4, 5)               # supplemental: 5x5 cells x 3

# SFBA Progressive Practice (progressive_practice.pdf): sets 1-5 x
# A stop / B follow / C draw / D cut. Pure +-1 ladders; the metric is the
# final level (~ the 50% frontier). Levels 1-7 except 5B (1-8 per the
# diagram labels).
SFBA_DRILLS: dict[str, int] = {
    f"{s}{d}": (8 if f"{s}{d}" == "5B" else 7)
    for s in (1, 2, 3, 4, 5) for d in "ABCD"
}

# SFBA Nine Ball Clinic custom drills (nineball.pdf, Station 4): diagrams
# 101A-103D. Five balls placed per diagram, ball in hand, shot in order;
# up to CLINIC_TRIES tries per diagram, value = balls pocketed (0-5),
# score = total balls over all tries (max 25 per diagram). Fewer than
# CLINIC_TRIES tries scores the tries logged and is flagged INCOMPLETE.
CLINIC_BALLS, CLINIC_TRIES = 5, 5
SFBA_CLINIC_DRILLS = tuple(
    f"10{s}{d}" for s in (1, 2, 3) for d in "ABCD"
)

# Dr. Dave VEPP Vol. V drill 156 — 6-point break score (supplemental, exam X,
# drill code "V156"). Distinct from BU Exam II S10 (5 criteria, median of 3).
# One row per break (item = break 1..N in order); value = points 0-6;
# fail_detail may carry the criteria letters met, which must agree with
# value unless an override applies:
#   r  checking rack            c  no cushion contact
#   s  negligible sidespin      z  CB in center zone
#   p  pocket ball(s)           l  have "look" at 1st ball
# Overrides (per the drill's audio, logged S005 2026-08-30):
#   "golden" in fail_detail/notes (9 on the break) -> break scores 6.
#   scratch (outcome foul, or "scratch" in fail_detail) -> break caps at 1
#   (only "checking rack" can survive).
# Score = median of all logged breaks (ruling S009 2026-09-04: any number of
# breaks is accepted; the median is the same statistic as S10 so the two stay
# comparable; an even count floors the mean of the two middle values). Fewer than
# V156_MIN_BREAKS breaks scores the median of what was logged and is flagged
# INCOMPLETE.
V156_MIN_BREAKS, V156_MAX = 3, 6
V156_LETTERS = frozenset("rcszpl")
# Dr. Dave VEPP Vol. V drill 162 — combination and carom drill (supplemental,
# exam X, drill code "V162"). Run the rack scoring only legal combination or
# carom shots; count shots taken and points made. One row per run:
# item = run number (1..N, ascending, no gaps), value = points made in that
# run, fail_detail carries "shots=<n>" for that run. Score = total points over
# the runs logged; max = total shots, so pct = points per shot, the drill's
# efficiency statistic. Unlike V156 there is no fixed number of runs, so no
# run count is INCOMPLETE; the shot total is reported in the note.
V162_MIN_SHOTS = 1

# SFBA Nine Ball Clinic Station 3 break drill (nineball.pdf p.7-8; exam X,
# drill code "S3B"). Ten breaks per log sheet, max 6 points each (60 total):
#   CR checked the rack        CZ CB finishes in the center zone (between
#   BP ball(s) pocketed           the two spots)
#   AS available shot on the   SP not much side spin on the CB
#      lowest ball             NR the CB hits no rail
#   9B nine pocketed on the break = 6 regardless of the other items
# A foul (scratch) scores zero. One row per break: item = break 1..N in
# order; value = points 0-6; fail_detail carries the uppercase codes met
# ("CR CZ BP AS"), or "9B". Codes, when present, must agree with value
# (unless 9B); outcome is success iff the break scored (value > 0). Score =
# sum over the ten breaks; fewer than ten scores what was logged and is
# flagged INCOMPLETE (same convention as the clinic run-outs).
S3B_CODES = ("CR", "CZ", "BP", "AS", "SP", "NR")
S3B_NINE_ON_BREAK, S3B_BREAKS, S3B_MAX_PER_BREAK = "9B", 10, 6

# Dr. Dave 9-ball ghost, handicapped (exam X, drill code "GH9"). After the
# break the k lowest balls are removed (balls dropped on the break count
# toward k; a 9 made on the break respots) and the rest are run in order
# against the ghost. One row per rack: item = rack 1..N in order;
# fail_detail carries "remove=<k>" (0 <= k <= 8); value = balls pocketed
# plus 1 for pocketing the 9, so a run-out scores rack max = (9 - k) + 1;
# outcome is success iff value == rack max. Score = sum of values; max =
# sum of rack maxes (k may change between racks as the handicap moves).
# No fixed rack count: the score is per rack logged, as with V162.
GH9_BALLS, GH9_MAX_REMOVE = 9, 8
GH9_REMOVE_RE = re.compile(r"remove=(\d+)")

SFBA_EXTRA_DRILLS = ("V156", "V162", "S3B", "GH9")

VALID_OUTCOMES = frozenset({"success", "miss_pot", "miss_position", "foul"})

# Exam I progressive constants
START_POSITION, MIN_POSITION, MAX_POSITION = 4, 1, 7
SHOTS_PER_PROGRESSIVE, SCORE_CAP = 10, 10
EARLY_STOP_ALLOWED = {"F1": True, "F2": True, "F3": True, "F4": True,
                      "F5": False}


def _criteria_letters(text: str, allowed: frozenset[str] | str) -> set[str]:
    """Single-letter criteria tokens in a fail_detail string.

    Tokens are split on commas, semicolons, and whitespace; only one-character
    tokens count, so free text such as "scratch" never contributes letters.
    """
    allowed = frozenset(allowed)
    return {tok for tok in re.split(r"[,;\s]+", text.lower())
            if len(tok) == 1 and tok in allowed}


def clamp(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, value))


def exam_max(exam: str, level: str = "") -> int:
    """Maximum total score for an exam (RDS: max level)."""
    if exam == "II":
        return EXAM_II_TOTAL_MAX[level]
    return {"I": 100, "III": 100, "IV": RDS_MAX_LEVEL, "V": 100,
            "VI": 100, "VII": 100, "VIII": 100, "X": 100}[exam]


# ---------------------------------------------------------------------------
# Shot records
# ---------------------------------------------------------------------------

@dataclass
class ShotRecord:
    """One row of BU_shots.csv."""

    session_id: str
    date: str
    exam: str             # I..VII
    level: str            # Exam II: B/M/D; otherwise ""
    drill: str            # F1-F8, S1-S10, A1-A25, RDS, PPC, SC, DMX
    seq: int              # 1-based order within the drill
    item: int             # see data dictionary (position / shot id / target /
                          # layout / RDS level / matrix cell code / ...)
    sub_attempt: int = 1
    outcome: str = "success"
    value: float | None = None
    fail_detail: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        if self.exam not in EXAMS:
            raise ValueError(f"Unknown exam {self.exam!r}")
        if self.outcome not in VALID_OUTCOMES:
            raise ValueError(
                f"Outcome {self.outcome!r} not in {sorted(VALID_OUTCOMES)}"
            )
        expected = {
            "I": EXAM_I_DRILLS, "II": EXAM_II_DRILLS, "III": EXAM_III_DRILLS,
            "IV": ("RDS",), "V": ("PPC",), "VI": ("SC",), "VII": ("DMX",),
            "VIII": ("FMX",),
            "X": tuple(SFBA_DRILLS) + SFBA_CLINIC_DRILLS + SFBA_EXTRA_DRILLS,
        }[self.exam]
        if self.drill not in expected:
            raise ValueError(f"Drill {self.drill!r} invalid for exam {self.exam}")
        if self.exam == "II":
            if self.level not in EXAM_II_LEVELS:
                raise ValueError(f"Exam II needs level B/M/D, got {self.level!r}")
        elif self.level:
            raise ValueError(f"Exam {self.exam} takes no level (got {self.level!r})")

    @property
    def success(self) -> bool:
        return self.outcome == "success"


@dataclass
class DrillScore:
    session_id: str
    date: str
    exam: str
    level: str
    drill: str
    score: float          # int-valued except SC (x2.5) and DMX (x25/12)
    max: float
    final_position: int | None = None   # Exam I progressives only
    bonus: int | None = None            # Exam I progressives only
    n_shots: int = 0
    notes: str = ""


# ---------------------------------------------------------------------------
# Exam I — progressives (F1-F5) and counting (F6-F8)
# ---------------------------------------------------------------------------

@dataclass
class ProgressiveResult:
    outcomes: list[bool]
    attempted_positions: list[int]
    positions_after: list[int]        # the score sheet's row
    final_position: int
    bonus: int
    score: int
    guaranteed_after_shot: int | None
    complete: bool

    def sheet_row(self) -> str:
        return " ".join(str(p) for p in self.positions_after)


def simulate_progressive(
    outcomes: Sequence[bool],
    *,
    allow_early_stop: bool = True,
    total_shots: int = SHOTS_PER_PROGRESSIVE,
    start: int = START_POSITION,
) -> ProgressiveResult:
    """Replay an Exam I progressive drill from shot outcomes."""
    if len(outcomes) > total_shots:
        raise ValueError(f"More than {total_shots} outcomes: {len(outcomes)}")

    pos, bonus, guaranteed = start, 0, None
    attempted: list[int] = []
    after: list[int] = []
    for i, ok in enumerate(outcomes, start=1):
        attempted.append(pos)
        if ok and pos == MAX_POSITION:
            bonus += 1
        pos = clamp(pos + (1 if ok else -1), MIN_POSITION, MAX_POSITION)
        after.append(pos)
        if guaranteed is None:
            worst = clamp(pos - (total_shots - i), MIN_POSITION, MAX_POSITION)
            if worst + bonus >= SCORE_CAP:
                guaranteed = i

    n = len(outcomes)
    complete = n == total_shots or (
        allow_early_stop and guaranteed is not None and n >= guaranteed
    )
    return ProgressiveResult(
        outcomes=list(outcomes), attempted_positions=attempted,
        positions_after=after, final_position=pos, bonus=bonus,
        score=min(pos + bonus, SCORE_CAP),
        guaranteed_after_shot=guaranteed, complete=complete,
    )


def _score_exam_i(shots: list[ShotRecord]) -> DrillScore:
    drill = shots[0].drill
    outcomes = [s.success for s in shots]
    base = {"session_id": shots[0].session_id, "date": shots[0].date,
            "exam": "I", "level": "", "drill": drill}
    if drill in PROGRESSIVE_DRILLS:
        res = simulate_progressive(
            outcomes, allow_early_stop=EARLY_STOP_ALLOWED[drill]
        )
        logged = [s.item for s in shots]
        if logged != res.attempted_positions:
            raise ValueError(
                f"{drill}: logged positions {logged} disagree with replay "
                f"{res.attempted_positions} — check the shot log"
            )
        return DrillScore(
            **base, score=res.score, max=EXAM_I_DRILL_MAX[drill],
            final_position=res.final_position, bonus=res.bonus,
            n_shots=len(shots), notes="" if res.complete else "INCOMPLETE",
        )
    return DrillScore(
        **base,
        score=min(sum(outcomes), EXAM_I_DRILL_MAX[drill]),
        max=EXAM_I_DRILL_MAX[drill], n_shots=len(shots),
    )


# ---------------------------------------------------------------------------
# Exam II — skills
# ---------------------------------------------------------------------------

def _score_exam_ii(shots: list[ShotRecord]) -> DrillScore:
    drill, level = shots[0].drill, shots[0].level
    drill_max, unit_max, n_units = EXAM_II_STRUCTURE[drill][level]
    base = {"session_id": shots[0].session_id, "date": shots[0].date,
            "exam": "II", "level": level, "drill": drill}

    if drill in ("S1", "S2"):
        # One row per run attempt; value = balls pocketed. Best of two;
        # the 2nd attempt is optional after a perfect 1st.
        if not 1 <= len(shots) <= n_units:
            raise ValueError(f"{drill}: expected 1-{n_units} attempts")
        vals = []
        for s in shots:
            if s.value is None or not 0 <= s.value <= unit_max:
                raise ValueError(f"{drill}: value must be 0-{unit_max} balls")
            vals.append(int(s.value))
        if len(shots) == 1 and vals[0] != unit_max:
            note = "INCOMPLETE (2nd attempt required unless 1st is perfect)"
        else:
            note = ""
        return DrillScore(**base, score=max(vals), max=drill_max,
                          n_shots=len(shots), notes=note)

    if drill in ("S3", "S4"):
        # One row per layout (item 1-3); value = balls pocketed.
        if len(shots) != n_units or sorted(s.item for s in shots) != [1, 2, 3]:
            raise ValueError(f"{drill}: need exactly layouts 1, 2, 3")
        vals = []
        for s in shots:
            if s.value is None or not 0 <= s.value <= unit_max:
                raise ValueError(f"{drill}: value must be 0-{unit_max} balls")
            vals.append(int(s.value))
        return DrillScore(**base, score=sum(sorted(vals)[:2]), max=drill_max,
                          n_shots=len(shots),
                          notes="lowest + 2nd lowest of three layouts")

    if drill == "S10":
        # One row per break (item 1-3); value = points 0-5; fail_detail may
        # list criteria letters (a-e) met, which must agree with value.
        if len(shots) != 3 or sorted(s.item for s in shots) != [1, 2, 3]:
            raise ValueError("S10: need exactly breaks 1, 2, 3")
        vals = []
        for s in shots:
            if s.value is None or not 0 <= s.value <= 5:
                raise ValueError("S10: value must be 0-5 points per break")
            letters = _criteria_letters(s.fail_detail, "abcde")
            if letters and len(letters) != int(s.value):
                raise ValueError(
                    f"S10 break {s.item}: criteria {sorted(letters)} "
                    f"disagree with value {s.value}"
                )
            vals.append(int(s.value))
        return DrillScore(**base, score=int(median(vals)), max=5,
                          n_shots=3, notes="median of three breaks")

    # S5-S9: one row per attempt; score = number of successes.
    expected = n_units * (2 if drill == "S5" else 1)
    if len(shots) != expected:
        raise ValueError(f"{drill} ({level}): expected {expected} attempts, "
                         f"got {len(shots)}")
    return DrillScore(**base, score=sum(s.success for s in shots),
                      max=drill_max, n_shots=len(shots))


def exam_ii_total(scores: dict[str, float], level: str) -> float:
    missing = [d for d in EXAM_II_DRILLS if d not in scores]
    if missing:
        raise ValueError(f"Missing Exam II drills: {missing}")
    return sum(scores[d] for d in EXAM_II_DRILLS)


# ---------------------------------------------------------------------------
# Exam III — advanced shots (A1-A25)
# ---------------------------------------------------------------------------

def _score_exam_iii(shots: list[ShotRecord]) -> DrillScore:
    """One A-shot: rows are attempts 1..k (stop after the first success)."""
    drill = shots[0].drill
    if len(shots) > 3:
        raise ValueError(f"{drill}: at most 3 attempts")
    for i, s in enumerate(shots, 1):
        if s.sub_attempt != i:
            raise ValueError(f"{drill}: attempts must be sequential from 1")
        if s.success and i < len(shots):
            raise ValueError(f"{drill}: attempts logged after a success")
    score = 0
    if shots and shots[-1].success:
        score = ADVANCED_SHOT_POINTS[len(shots)]
    note = ""
    if not shots[-1].success and len(shots) < 3:
        note = "INCOMPLETE (3 attempts allowed)"
    return DrillScore(
        session_id=shots[0].session_id, date=shots[0].date, exam="III",
        level="", drill=drill, score=score, max=4, n_shots=len(shots),
        notes=note,
    )


# ---------------------------------------------------------------------------
# Exam IV — Runout Drill System
# ---------------------------------------------------------------------------

@dataclass
class RDSResult:
    racks: list[tuple[int, bool]]     # (level, ran) in order
    ending_level: int
    rating: str
    block_state: str                  # "resolved" or "incomplete"


def replay_rds(racks: Sequence[tuple[int, bool]]) -> RDSResult:
    """Validate a rack sequence against the RDS ladder and find ending level.

    Ladder rules: 2 of 3 racks run -> advance; 1 of 3 -> stay; 0 of 3 ->
    drop a level. A block may legally end after two straight runs (the
    third rack is moot), but playing the third at the same level is also
    accepted. Levels clamp to [1, 16]. The ending level applies a decided
    pending transition (e.g., finishing on 2 straight runs at level L ends
    the session at L+1).
    """
    if not racks:
        raise ValueError("No racks")
    current = racks[0][0]
    if not RDS_MIN_LEVEL <= current <= RDS_MAX_LEVEL:
        raise ValueError(f"RDS level {current} outside 1-16")
    wins = n = 0

    def legal_next() -> set[int]:
        s: set[int] = set()
        if n < 3:
            s.add(current)                                   # continue block
        if wins >= 2:
            s.add(clamp(current + 1, RDS_MIN_LEVEL, RDS_MAX_LEVEL))  # advance
        if n == 3 and wins == 1:
            s.add(current)                                   # stay, new block
        if n == 3 and wins == 0:
            s.add(clamp(current - 1, RDS_MIN_LEVEL, RDS_MAX_LEVEL))  # drop
        return s

    for idx, (lvl, ran) in enumerate(racks):
        if idx > 0:
            allowed = legal_next()
            if lvl not in allowed:
                raise ValueError(
                    f"Rack {idx + 1} at level {lvl} is illegal; block state "
                    f"(level {current}, {wins}/{n}) allows {sorted(allowed)}"
                )
            if lvl != current or n == 3:
                current, wins, n = lvl, 0, 0
        n += 1
        wins += bool(ran)

    if wins >= 2:
        ending, state = clamp(current + 1, RDS_MIN_LEVEL, RDS_MAX_LEVEL), "resolved"
    elif n == 3 and wins == 0:
        ending, state = clamp(current - 1, RDS_MIN_LEVEL, RDS_MAX_LEVEL), "resolved"
    elif n == 3 and wins == 1:
        ending, state = current, "resolved"
    else:
        ending, state = current, "incomplete"
    return RDSResult(list(racks), ending, RDS_RATINGS[ending], state)


def _score_exam_iv(shots: list[ShotRecord]) -> DrillScore:
    racks = [(s.item, s.success) for s in shots]
    res = replay_rds(racks)
    note = f"rating {res.rating}"
    if res.block_state == "incomplete":
        note += "; final block incomplete"
    return DrillScore(
        session_id=shots[0].session_id, date=shots[0].date, exam="IV",
        level="", drill="RDS", score=res.ending_level, max=RDS_MAX_LEVEL,
        n_shots=len(shots), notes=note,
    )


# ---------------------------------------------------------------------------
# Exam V — Placement Pool Challenge
# ---------------------------------------------------------------------------

def _score_exam_v(shots: list[ShotRecord]) -> DrillScore:
    """One row per layout (item = 1-18, official order); value = deduction."""
    if len(shots) != 18 or sorted(s.item for s in shots) != list(range(1, 19)):
        raise ValueError("PPC: need exactly layouts 1-18")
    total_ded = 0
    for s in sorted(shots, key=lambda r: r.item):
        code, balls = PPC_LAYOUTS[s.item - 1]
        if s.value is None or not 0 <= s.value <= balls:
            raise ValueError(
                f"PPC layout {s.item} ({code}): deduction must be 0-{balls}"
            )
        if s.success != (s.value == 0):
            raise ValueError(
                f"PPC layout {s.item} ({code}): outcome/deduction mismatch"
            )
        total_ded += int(s.value)
    return DrillScore(
        session_id=shots[0].session_id, date=shots[0].date, exam="V",
        level="", drill="PPC", score=100 - total_ded, max=100,
        n_shots=18, notes=f"total deduction {total_ded} of 108",
    )


# ---------------------------------------------------------------------------
# Exam VI — Safety Challenge
# ---------------------------------------------------------------------------

def _score_exam_vi(shots: list[ShotRecord]) -> DrillScore:
    if len(shots) > SC_N_SAFETIES * SC_TRIES:
        raise ValueError("SC: at most 40 attempts (20 safeties x 2)")
    for s in shots:
        if not (1 <= s.item <= SC_N_SAFETIES and 1 <= s.sub_attempt <= SC_TRIES):
            raise ValueError(f"SC: bad safety/try ({s.item}, {s.sub_attempt})")
    hides = sum(s.success for s in shots)
    note = "" if len(shots) == 40 else f"INCOMPLETE ({len(shots)}/40)"
    return DrillScore(
        session_id=shots[0].session_id, date=shots[0].date, exam="VI",
        level="", drill="SC", score=2.5 * hides, max=100,
        n_shots=len(shots), notes=note or f"{hides}/40 hides",
    )


# ---------------------------------------------------------------------------
# Exam VII — Draw Matrix
# ---------------------------------------------------------------------------

def _matrix_cell(a: int, b: int, distances: tuple[int, ...],
                 name: str) -> int:
    if a not in distances or b not in distances:
        raise ValueError(f"{name} distances must be in {distances} diamonds")
    return 10 * a + b


def dmx_cell(cb_dist: int, draw_dist: int) -> int:
    """DMX cell code: tens = CB-OB distance, ones = draw distance."""
    return _matrix_cell(cb_dist, draw_dist, DMX_DISTANCES, "DMX")


def fmx_cell(cb_dist: int, follow_dist: int) -> int:
    """FMX cell code: tens = CB-OB distance, ones = follow distance."""
    return _matrix_cell(cb_dist, follow_dist, FMX_DISTANCES, "FMX")


def _score_matrix(shots: list[ShotRecord], *, exam: str, drill: str,
                  distances: tuple[int, ...], num: int, den: int) -> DrillScore:
    """Shared scorer for matrix drills: score = successes x num/den."""
    valid = {_matrix_cell(a, b, distances, drill)
             for a in distances for b in distances}
    total = len(distances) ** 2 * DMX_TRIES
    if len(shots) > total:
        raise ValueError(f"{drill}: at most {total} shots")
    for s in shots:
        if s.item not in valid or not 1 <= s.sub_attempt <= DMX_TRIES:
            raise ValueError(f"{drill}: bad cell/try ({s.item}, {s.sub_attempt})")
    successes = sum(s.success for s in shots)
    score = round(successes * num / den, 1)
    note = "" if len(shots) == total else f"INCOMPLETE ({len(shots)}/{total})"
    return DrillScore(
        session_id=shots[0].session_id, date=shots[0].date, exam=exam,
        level="", drill=drill, score=score, max=100,
        n_shots=len(shots), notes=note or f"{successes}/{total} successes",
    )


def _score_exam_vii(shots: list[ShotRecord]) -> DrillScore:
    return _score_matrix(shots, exam="VII", drill="DMX",
                         distances=DMX_DISTANCES, num=25, den=12)


def _score_exam_viii(shots: list[ShotRecord]) -> DrillScore:
    """Exam VIII: Follow Matrix (5x5 x 3 = 75 shots, x 4/3)."""
    return _score_matrix(shots, exam="VIII", drill="FMX",
                         distances=FMX_DISTANCES, num=4, den=3)


def _score_sfba_clinic(shots: list[ShotRecord]) -> DrillScore:
    """SFBA Nine Ball Clinic runout diagram (101A-103D).

    One row per try: item = try number (1..CLINIC_TRIES, ascending, no
    gaps from 1), value = balls pocketed (0..CLINIC_BALLS). Outcome must
    agree with value: success iff all CLINIC_BALLS were pocketed.
    Score = sum of balls over the tries logged; max = CLINIC_BALLS *
    CLINIC_TRIES. Partial sets score what was logged, flagged INCOMPLETE.
    """
    drill = shots[0].drill
    items = [s.item for s in shots]
    if items != list(range(1, len(shots) + 1)) or len(shots) > CLINIC_TRIES:
        raise ValueError(
            f"{drill}: tries must be items 1..{CLINIC_TRIES} in order, "
            f"got {items}"
        )
    total = 0
    for s in shots:
        if s.value is None or not 0 <= s.value <= CLINIC_BALLS:
            raise ValueError(
                f"{drill}: try {s.item} value must be 0-{CLINIC_BALLS} balls"
            )
        v = int(s.value)
        if (v == CLINIC_BALLS) != s.success:
            raise ValueError(
                f"{drill}: try {s.item} outcome {s.outcome!r} disagrees "
                f"with value {v} (success iff {CLINIC_BALLS} balls)"
            )
        total += v
    note = ("SFBA clinic runout"
            if len(shots) == CLINIC_TRIES
            else f"SFBA clinic runout; INCOMPLETE ({len(shots)} of "
                 f"{CLINIC_TRIES} tries)")
    return DrillScore(
        session_id=shots[0].session_id, date=shots[0].date, exam="X",
        level="", drill=drill, score=total,
        max=CLINIC_BALLS * CLINIC_TRIES, final_position=None,
        n_shots=len(shots), notes=note,
    )


def _score_v156(shots: list[ShotRecord]) -> DrillScore:
    """VEPP Vol. V drill 156 six-point break score (see V156_* constants)."""
    items = [s.item for s in shots]
    if items != list(range(1, len(shots) + 1)):
        raise ValueError(
            f"V156: breaks must be items 1..N in order, got {items}"
        )
    vals: list[int] = []
    for s in shots:
        if s.value is None or not 0 <= s.value <= V156_MAX:
            raise ValueError(f"V156 break {s.item}: value must be 0-{V156_MAX}")
        v = int(s.value)
        text = f"{s.fail_detail} {s.notes}".lower()
        golden = "golden" in text
        scratch = s.outcome == "foul" or "scratch" in text
        if golden and scratch:
            raise ValueError(f"V156 break {s.item}: golden break cannot scratch")
        if golden and v != V156_MAX:
            raise ValueError(
                f"V156 break {s.item}: golden break scores {V156_MAX}, got {v}"
            )
        if scratch and v > 1:
            raise ValueError(
                f"V156 break {s.item}: scratch caps the break at 1, got {v}"
            )
        letters = _criteria_letters(s.fail_detail, V156_LETTERS)
        if letters and not golden and len(letters) != v:
            raise ValueError(
                f"V156 break {s.item}: criteria {sorted(letters)} disagree "
                f"with value {v}"
            )
        vals.append(v)
    n = len(shots)
    note = (f"VEPP 156 break, median of {n}"
            if n >= V156_MIN_BREAKS
            else f"VEPP 156 break; INCOMPLETE ({n} of {V156_MIN_BREAKS} "
                 f"breaks)")
    return DrillScore(
        session_id=shots[0].session_id, date=shots[0].date, exam="X",
        level="", drill="V156", score=int(median(vals)), max=V156_MAX,
        final_position=None, n_shots=len(shots), notes=note,
    )


def _score_v162(shots: list[ShotRecord]) -> DrillScore:
    """VEPP Vol. V drill 162 combination/carom drill (see V162_* constants)."""
    items = [s.item for s in shots]
    if items != list(range(1, len(shots) + 1)):
        raise ValueError(
            f"V162: runs must be items 1..{len(shots)} in order, got {items}"
        )
    points = shots_taken = 0
    for s in shots:
        if s.value is None or s.value < 0:
            raise ValueError(f"V162 run {s.item}: value must be points >= 0")
        m = re.search(r"shots=(\d+)", f"{s.fail_detail} {s.notes}")
        if not m:
            raise ValueError(
                f"V162 run {s.item}: fail_detail must carry shots=<n>"
            )
        n = int(m.group(1))
        if n < V162_MIN_SHOTS:
            raise ValueError(f"V162 run {s.item}: shots={n} must be >= "
                             f"{V162_MIN_SHOTS}")
        v = int(s.value)
        if v > n:
            raise ValueError(
                f"V162 run {s.item}: {v} points on {n} shots is impossible"
            )
        if (v > 0) != s.success:
            raise ValueError(
                f"V162 run {s.item}: outcome {s.outcome!r} disagrees with "
                f"value {v} (success iff the run scored)"
            )
        points += v
        shots_taken += n
    return DrillScore(
        session_id=shots[0].session_id, date=shots[0].date, exam="X",
        level="", drill="V162", score=points, max=shots_taken,
        final_position=None, n_shots=len(shots),
        notes=(f"VEPP 162 combo/carom; {len(shots)} run(s), {points} points "
               f"on {shots_taken} shots ({points / shots_taken:.2f}/shot)"),
    )


def _s3b_codes(text: str) -> set[str]:
    """Uppercase Station 3 codes in a fail_detail string (case-sensitive so
    free text such as "as it rolled" never counts as a criterion)."""
    return {tok for tok in re.split(r"[,;\s]+", text)
            if tok in S3B_CODES or tok == S3B_NINE_ON_BREAK}


def _score_s3b(shots: list[ShotRecord]) -> DrillScore:
    """SFBA clinic Station 3 break drill (see S3B_* constants)."""
    items = [s.item for s in shots]
    if items != list(range(1, len(shots) + 1)) or len(shots) > S3B_BREAKS:
        raise ValueError(
            f"S3B: breaks must be items 1..{S3B_BREAKS} in order, got {items}"
        )
    total = 0
    for s in shots:
        if s.value is None or not 0 <= s.value <= S3B_MAX_PER_BREAK:
            raise ValueError(
                f"S3B break {s.item}: value must be 0-{S3B_MAX_PER_BREAK}"
            )
        v = int(s.value)
        codes = _s3b_codes(s.fail_detail)
        if s.outcome == "foul":
            if v != 0:
                raise ValueError(f"S3B break {s.item}: a foul scores 0, got {v}")
        elif S3B_NINE_ON_BREAK in codes:
            if v != S3B_MAX_PER_BREAK:
                raise ValueError(
                    f"S3B break {s.item}: 9 on the break scores "
                    f"{S3B_MAX_PER_BREAK}, got {v}"
                )
        elif codes and len(codes) != v:
            raise ValueError(
                f"S3B break {s.item}: codes {sorted(codes)} disagree with "
                f"value {v}"
            )
        if (v > 0) != s.success:
            raise ValueError(
                f"S3B break {s.item}: outcome {s.outcome!r} disagrees with "
                f"value {v} (success iff the break scored)"
            )
        total += v
    note = f"SFBA clinic Station 3 break; {len(shots)} breaks"
    if len(shots) < S3B_BREAKS:
        note += f"; INCOMPLETE ({len(shots)} of {S3B_BREAKS} breaks)"
    return DrillScore(
        session_id=shots[0].session_id, date=shots[0].date, exam="X",
        level="", drill="S3B", score=total,
        max=S3B_MAX_PER_BREAK * S3B_BREAKS, final_position=None,
        n_shots=len(shots), notes=note,
    )


def gh9_rack_max(remove: int) -> int:
    """Run-out value of a handicapped ghost rack: balls left + 1 for the 9."""
    if not 0 <= remove <= GH9_MAX_REMOVE:
        raise ValueError(f"GH9: remove={remove} outside 0-{GH9_MAX_REMOVE}")
    return (GH9_BALLS - remove) + 1


def _score_gh9(shots: list[ShotRecord]) -> DrillScore:
    """Dr. Dave 9-ball ghost, handicapped (see GH9_* constants)."""
    items = [s.item for s in shots]
    if items != list(range(1, len(shots) + 1)):
        raise ValueError(
            f"GH9: racks must be items 1..{len(shots)} in order, got {items}"
        )
    total = total_max = 0
    for s in shots:
        m = GH9_REMOVE_RE.search(f"{s.fail_detail} {s.notes}")
        if not m:
            raise ValueError(
                f"GH9 rack {s.item}: fail_detail must carry remove=<k>"
            )
        rack_max = gh9_rack_max(int(m.group(1)))
        if s.value is None or not 0 <= s.value <= rack_max:
            raise ValueError(
                f"GH9 rack {s.item}: value must be 0-{rack_max} "
                f"(remove={m.group(1)})"
            )
        v = int(s.value)
        if (v == rack_max) != s.success:
            raise ValueError(
                f"GH9 rack {s.item}: outcome {s.outcome!r} disagrees with "
                f"value {v} (success iff run-out = {rack_max})"
            )
        total += v
        total_max += rack_max
    return DrillScore(
        session_id=shots[0].session_id, date=shots[0].date, exam="X",
        level="", drill="GH9", score=total, max=total_max,
        final_position=None, n_shots=len(shots),
        notes=f"9-ball ghost, handicapped; {len(shots)} racks",
    )


def _score_exam_x(shots: list[ShotRecord]) -> DrillScore:
    """Supplemental SFBA progressive ladder or clinic runout diagram."""
    drill = shots[0].drill
    if drill in SFBA_CLINIC_DRILLS:
        return _score_sfba_clinic(shots)
    if drill == "V156":
        return _score_v156(shots)
    if drill == "V162":
        return _score_v162(shots)
    if drill == "S3B":
        return _score_s3b(shots)
    if drill == "GH9":
        return _score_gh9(shots)
    # SFBA ladder: +-1 walk from the declared start (= first logged item);
    # no bonus, no fixed shot count; score = final level (the ~50% frontier).
    top = SFBA_DRILLS[drill]
    start = shots[0].item
    if not 1 <= start <= top:
        raise ValueError(f"{drill}: start level {start} outside 1-{top}")
    pos = start
    for s in shots:
        if s.item != pos:
            raise ValueError(
                f"{drill}: logged level {s.item} at seq {s.seq} disagrees "
                f"with replay position {pos} — check the shot log"
            )
        pos = clamp(pos + (1 if s.success else -1), 1, top)
    return DrillScore(
        session_id=shots[0].session_id, date=shots[0].date, exam="X",
        level="", drill=drill, score=pos, max=top, final_position=pos,
        n_shots=len(shots), notes=f"SFBA ladder, start {start}",
    )


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

def score_drill(shots: Sequence[ShotRecord]) -> DrillScore:
    """Compute the official score for one (exam, drill) group of a session."""
    if not shots:
        raise ValueError("No shots supplied")
    exam, level, drill = shots[0].exam, shots[0].level, shots[0].drill
    if any((s.exam, s.level, s.drill) != (exam, level, drill) for s in shots):
        raise ValueError("Mixed exam/level/drill passed to score_drill")
    ordered = sorted(shots, key=lambda s: s.seq)
    return {
        "I": _score_exam_i, "II": _score_exam_ii, "III": _score_exam_iii,
        "IV": _score_exam_iv, "V": _score_exam_v, "VI": _score_exam_vi,
        "VII": _score_exam_vii, "VIII": _score_exam_viii,
        "X": _score_exam_x,
    }[exam](ordered)


# ---------------------------------------------------------------------------
# Exam-level aggregation & ratings
# ---------------------------------------------------------------------------

def placement(exam_i_total: int) -> str:
    """Exam II placement from the Exam I score sheet."""
    if not 0 <= exam_i_total <= 100:
        raise ValueError(f"Total {exam_i_total} outside [0, 100]")
    if exam_i_total <= 49:
        return "Bachelors"
    if exam_i_total <= 69:
        return "Masters"
    return "Doctorate"


def bu_rating(combined: float) -> str:
    """BU playing rating from Exam I + Exam II combined total.

    Bands taken verbatim from the official BU scoresheet spreadsheet formula.
    """
    bands = [(20, "beg-0"), (30, "beg-1"), (40, "beg-2"), (55, "beg-3"),
             (70, "int-1"), (95, "int-2"), (110, "int-3"), (125, "adv-1"),
             (140, "adv-2"), (160, "adv-3"), (180, "semi pro")]
    for cutoff, label in bands:
        if combined < cutoff:
            return label
    return "pro"


def bu_diploma(combined: float) -> str:
    """BU diploma from Exam I + Exam II combined total (spreadsheet formula)."""
    bands = [(55, ""), (85, "Bachelors"), (100, "Bachelors w/ Honors"),
             (125, "Masters"), (140, "Masters w/ Honors"), (180, "Doctorate")]
    for cutoff, label in bands:
        if combined < cutoff:
            return label
    return "Doctorate w/ Honors"


def official_log_row(scores: dict[str, float], date: str,
                     exam: str = "I") -> list:
    """Row matching the official historical logs (Date, drills..., TOTAL)."""
    drills = {"I": EXAM_I_DRILLS, "II": EXAM_II_DRILLS}[exam]
    missing = [d for d in drills if d not in scores]
    if missing:
        raise ValueError(f"Missing drill scores: {missing}")
    total = sum(scores[d] for d in drills)
    return [date, *(scores[d] for d in drills), total]


# ---------------------------------------------------------------------------
# CSV serialization (BU_shots_*.csv / BU_drill_scores.csv / BU_sessions_p*.csv)
# ---------------------------------------------------------------------------

SHOTS_HEADER = ("session_id,date,exam,level,drill,seq,item,sub_attempt,"
                "outcome,value,fail_detail,notes")
DRILL_SCORES_HEADER = ("session_id,date,exam,level,drill,score,max,"
                       "final_position,bonus,n_shots,notes")
SESSIONS_HEADER = ("session_id,date,start_time,exam,level,mode,drills_run,"
                   "table,warmup_min,fatigue_1to5,total_score,placement,notes")


def _esc(text: str) -> str:
    if any(c in text for c in ',"\n'):
        return '"' + text.replace('"', '""') + '"'
    return text


def _num(x: float | None) -> str:
    if x is None:
        return ""
    return str(int(x)) if float(x).is_integer() else str(x)


def csv_rows_for_shots(shots: Iterable[ShotRecord]) -> list[str]:
    return [
        ",".join([
            _esc(s.session_id), _esc(s.date), s.exam, s.level, s.drill,
            str(s.seq), str(s.item), str(s.sub_attempt), s.outcome,
            _num(s.value), _esc(s.fail_detail), _esc(s.notes),
        ])
        for s in shots
    ]


def csv_row_for_drill_score(d: DrillScore) -> str:
    return ",".join([
        d.session_id, d.date, d.exam, d.level, d.drill, _num(d.score),
        _num(d.max), _num(d.final_position), _num(d.bonus), str(d.n_shots),
        _esc(d.notes),
    ])


# ---------------------------------------------------------------------------
# Shot-log replay: BU_shots*.csv -> BU_drill_scores.csv rows
# ---------------------------------------------------------------------------
#
# The shot log is stored as one immutable shard per session in Drive
# (`BU_shots_S001.csv`, `BU_shots_S002.csv`, ...; see BU_Voice_Protocol.md
# section 6). Every shard carries the full header, so the loaders below take
# any mix of files and concatenate them. Rows tagged `run=N` (N >= 2) in
# notes are separate repeats of a drill and score separately; rows tagged
# `unscored` (a ruling that the log is not a valid instance of the drill,
# e.g. tracker position-call errors) are kept as shots but skipped here.

RUN_RE = re.compile(r"run=(\d+)")
UNSCORED_TOKEN = "unscored"
# Live shard titles: a whole session (`BU_shots_S007.csv`) or, when one
# file would be too large for the Drive connector to carry from a phone,
# numbered parts (`BU_shots_S008_p1.csv`, `_p2.csv`, ...). A session is
# stored one way or the other, never both. Archives (`_archive_` infix) and
# the retired monolithic `BU_shots.csv` never match.
SHARD_RE = re.compile(r"^BU_shots_(S\d{3})(?:_p(\d+))?\.csv$")
# Largest per-file payload the save procedure should send in one
# `create_file` call. 4.5 KB creates succeeded from a phone in the S007
# incident and 13 KB succeeded from a desktop; 45 KB failed. Sessions whose
# shard exceeds this are saved as parts (see split_shard_parts and
# BU_Voice_Protocol.md section 6).
SHARD_PART_MAX_BYTES = 8_000

GroupKey = tuple[str, str, str, str, int]   # session, exam, level, drill, run


def run_of(notes: str) -> int:
    """Repeat number carried in a notes field (1 when untagged)."""
    m = RUN_RE.search(notes or "")
    return int(m.group(1)) if m else 1


def is_unscored(notes: str) -> bool:
    return UNSCORED_TOKEN in (notes or "").lower()


def _to_int(text: str, field: str, line: int) -> int:
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(f"line {line}: {field}={text!r} is not an integer") from exc


def parse_shots_csv(text: str) -> list[ShotRecord]:
    """Parse the text of a v2 BU_shots CSV (header required)."""
    import csv
    import io

    reader = csv.DictReader(io.StringIO(text))
    expected = SHOTS_HEADER.split(",")
    if reader.fieldnames != expected:
        raise ValueError(
            f"shots header {reader.fieldnames} != expected {expected}"
        )
    shots: list[ShotRecord] = []
    for line, row in enumerate(reader, start=2):
        value = (row.get("value") or "").strip()
        shots.append(ShotRecord(
            session_id=row["session_id"], date=row["date"], exam=row["exam"],
            level=row.get("level") or "", drill=row["drill"],
            seq=_to_int(row["seq"], "seq", line),
            item=_to_int(row["item"], "item", line),
            sub_attempt=_to_int(row["sub_attempt"] or "1", "sub_attempt",
                                line),
            outcome=row["outcome"], value=float(value) if value else None,
            fail_detail=row.get("fail_detail") or "",
            notes=row.get("notes") or "",
        ))
    return shots


def shard_sort_key(name: str) -> tuple[str, int]:
    """(session_id, part) for a live shard title; part 0 = whole session."""
    m = SHARD_RE.match(name)
    if not m:
        raise ValueError(f"{name!r} is not a live shard title")
    return m.group(1), int(m.group(2) or 0)


def list_shards(directory: str) -> list[str]:
    """Live shard file names in a directory, in (session, part) order.

    Validates the layout the loaders rely on: a session is stored either
    as one whole shard or as parts numbered 1..k with no gaps — never both,
    because the same rows would then load twice. Archives and the old
    monolithic master are ignored by SHARD_RE.
    """
    import os

    names = [n for n in os.listdir(directory) if SHARD_RE.match(n)]
    if not names:
        raise ValueError(f"no BU_shots_Snnn.csv shards in {directory}")
    parts: dict[str, list[int]] = {}
    for n in names:
        sid, part = shard_sort_key(n)
        parts.setdefault(sid, []).append(part)
    for sid, found in sorted(parts.items()):
        found.sort()
        if found == [0]:
            continue
        if 0 in found:
            raise ValueError(f"{sid}: both a whole shard and parts are "
                             f"present in {directory} — keep one")
        if found != list(range(1, len(found) + 1)):
            raise ValueError(f"{sid}: parts must be numbered 1..k with no "
                             f"gaps, found {found}")
    return sorted(names, key=shard_sort_key)


def load_shots(*paths: str) -> list[ShotRecord]:
    """Load and concatenate one or more shot files (each with a header).

    Directories expand to the live shards they contain (whole sessions or
    numbered parts, see SHARD_RE / list_shards; archived shards and the old
    monolithic master are ignored), in session order.
    """
    import os

    files: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            files.extend(os.path.join(p, n) for n in list_shards(p))
        else:
            files.append(p)
    shots: list[ShotRecord] = []
    for f in files:
        with open(f, newline="", encoding="utf-8") as fh:
            shots.extend(parse_shots_csv(fh.read()))
    return shots


def group_shots(shots: Iterable[ShotRecord]) -> dict[GroupKey, list[ShotRecord]]:
    """Group rows into scoreable drill instances, in first-seen order."""
    groups: dict[GroupKey, list[ShotRecord]] = {}
    for s in shots:
        key = (s.session_id, s.exam, s.level, s.drill, run_of(s.notes))
        groups.setdefault(key, []).append(s)
    return groups


def derive_drill_scores(
    shots: Iterable[ShotRecord],
) -> tuple[list[DrillScore], list[GroupKey]]:
    """Replay every drill instance through score_drill.

    Returns (scores, skipped): `skipped` lists the groups whose rows all
    carry the `unscored` ruling. A group with only some rows tagged is an
    error — a ruling applies to a whole drill instance.
    """
    scores: list[DrillScore] = []
    skipped: list[GroupKey] = []
    for key, rows in group_shots(shots).items():
        flags = {is_unscored(r.notes) for r in rows}
        if flags == {True}:
            skipped.append(key)
            continue
        if len(flags) > 1:
            raise ValueError(f"{key}: 'unscored' must tag every row of the "
                             "drill instance or none")
        d = score_drill(rows)
        run = key[4]
        if run > 1:
            d.notes = "; ".join(t for t in (d.notes, f"run={run}") if t)
        scores.append(d)
    return scores, skipped


def drill_scores_csv(scores: Iterable[DrillScore], header: bool = True) -> str:
    lines = [DRILL_SCORES_HEADER] if header else []
    lines.extend(csv_row_for_drill_score(d) for d in scores)
    return "\n".join(lines) + "\n"


def split_shots_csv(text: str) -> dict[str, str]:
    """Split a monolithic shots CSV into per-session shard texts.

    Lines are kept byte-for-byte (the header is repeated per shard), so
    concatenating the shards in session order — header once — reproduces
    the input exactly. Used once for the migration and by the verifier.
    """
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].rstrip("\r\n") != SHOTS_HEADER:
        raise ValueError("first line is not the v2 shots header")
    header = lines[0] if lines[0].endswith("\n") else lines[0] + "\n"
    n_records = len(parse_shots_csv(text))
    if n_records != len(lines) - 1:
        raise ValueError("a quoted field spans lines; refusing to split "
                         "line-wise")
    shards: dict[str, list[str]] = {}
    for ln in lines[1:]:
        sid = ln.split(",", 1)[0]
        if not re.fullmatch(r"S\d{3}", sid):
            raise ValueError(f"bad session_id {sid!r}")
        shards.setdefault(sid, []).append(ln)
    return {sid: header + "".join(rows) for sid, rows in shards.items()}


def split_shard_parts(text: str,
                      max_bytes: int = SHARD_PART_MAX_BYTES) -> list[str]:
    """Split one session's shard text into parts of at most `max_bytes`.

    Returns `[text]` unchanged when it already fits. Otherwise rows are
    packed in order into parts, each carrying the header, breaking
    preferentially between drill instances (consecutive rows sharing
    session/exam/level/drill/run) so a part is a meaningful unit on its
    own; an instance larger than a part is split between rows. Lines are
    kept byte-for-byte, so concatenating the parts (header once)
    reproduces the input exactly — the same lossless contract as
    split_shots_csv. A single row longer than `max_bytes` cannot be split
    and becomes an oversize part of its own.
    """
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].rstrip("\r\n") != SHOTS_HEADER:
        raise ValueError("first line is not the v2 shots header")
    header = lines[0] if lines[0].endswith("\n") else lines[0] + "\n"
    records = parse_shots_csv(text)
    if len(records) != len(lines) - 1:
        raise ValueError("a quoted field spans lines; refusing to split "
                         "line-wise")
    if len({r.session_id for r in records}) > 1:
        raise ValueError("split_shard_parts takes one session's shard; use "
                         "split_shots_csv for a monolith")
    if len(text.encode("utf-8")) <= max_bytes:
        return [text]
    header_bytes = len(header.encode("utf-8"))
    if header_bytes >= max_bytes:
        raise ValueError(f"max_bytes={max_bytes} leaves no room for rows")

    instances: list[list[str]] = []
    prev_key: GroupKey | None = None
    for rec, ln in zip(records, lines[1:]):
        key = (rec.session_id, rec.exam, rec.level, rec.drill,
               run_of(rec.notes))
        if key != prev_key:
            instances.append([])
            prev_key = key
        instances[-1].append(ln)

    parts: list[list[str]] = []
    cur: list[str] = []
    cur_bytes = header_bytes

    def flush() -> None:
        nonlocal cur, cur_bytes
        if cur:
            parts.append(cur)
        cur, cur_bytes = [], header_bytes

    for inst in instances:
        inst_bytes = sum(len(ln.encode("utf-8")) for ln in inst)
        if cur and cur_bytes + inst_bytes > max_bytes:
            flush()
        if header_bytes + inst_bytes > max_bytes:      # too big for a part
            for ln in inst:                              # fall back to rows
                ln_bytes = len(ln.encode("utf-8"))
                if cur and cur_bytes + ln_bytes > max_bytes:
                    flush()
                cur.append(ln)
                cur_bytes += ln_bytes
        else:
            cur.extend(inst)
            cur_bytes += inst_bytes
    flush()
    return [header + "".join(p) for p in parts]


def shard_title(session_id: str, part: int | None = None) -> str:
    """Drive title of a session's shard, or of part `part` (1-based)."""
    if part is None:
        return f"BU_shots_{session_id}.csv"
    if part < 1:
        raise ValueError("parts are numbered from 1")
    return f"BU_shots_{session_id}_p{part}.csv"


# ---------------------------------------------------------------------------
# Sessions master: BU_sessions.csv or numbered parts BU_sessions_p1.csv, ...
# ---------------------------------------------------------------------------
#
# The sessions master outgrew the Drive connector's write ceiling the same
# way the shot log did (S012 ruling, 2026-09-07), so it is stored as
# numbered parts `BU_sessions_p1.csv`, `_p2.csv`, ... each carrying the
# full header, in the same pattern as shard parts. The retired monolithic
# `BU_sessions.csv` is still accepted as a layout of its own so old
# snapshots load; a directory holds one layout or the other, never both.
# Only the last live part is ever re-created on a save (`append_session_row`),
# so earlier parts stay immutable once they fill up.

DRILL_SCORES_FILE = "BU_drill_scores.csv"   # monolithic layout; see DRILL_SCORES_RE
DRILL_SCORES_RE = re.compile(r"^BU_drill_scores(?:_p(\d+))?\.csv$")
SESSIONS_FILE = "BU_sessions.csv"   # monolithic layout; see SESSIONS_RE
SESSIONS_RE = re.compile(r"^BU_sessions(?:_p(\d+))?\.csv$")


def _list_master_parts(directory: str, pattern: re.Pattern, mono: str,
                       label: str) -> list[str]:
    """Live file names of a master stored monolithic or in numbered parts.

    Valid layouts are exactly one of: the single `mono` file, or parts
    `_p1` .. `_pk` with no gaps. Both present is an error (the same rows
    would load twice), none present is an error. Archives (`_archive_`
    infix) never match `pattern`.
    """
    import os

    found: dict[int, str] = {}
    for n in os.listdir(directory):
        m = pattern.match(n)
        if m:
            found[int(m.group(1) or 0)] = n
    stem = mono[:-len(".csv")]
    if not found:
        raise ValueError(f"no {mono} or {stem}_pK.csv in {directory}")
    parts = sorted(found)
    if parts == [0]:
        return [found[0]]
    if 0 in parts:
        raise ValueError(f"both {mono} and numbered parts are present "
                         f"in {directory} — keep one layout")
    if parts != list(range(1, len(parts) + 1)):
        raise ValueError(f"{label} parts must be numbered 1..k with no gaps, "
                         f"found {parts}")
    return [found[p] for p in parts]


def sessions_title(part: int | None = None) -> str:
    """Drive title of the monolithic sessions master or of part `part`."""
    if part is None:
        return SESSIONS_FILE
    if part < 1:
        raise ValueError("parts are numbered from 1")
    return f"BU_sessions_p{part}.csv"


def list_session_files(directory: str) -> list[str]:
    """Live sessions-master file names in `directory`, in part order.

    Valid layouts are exactly one of: a single `BU_sessions.csv`, or parts
    `BU_sessions_p1.csv` .. `_pk.csv` with no gaps. Both present is an
    error (the same rows would load twice), none present is an error.
    Archives (`_archive_` infix) never match SESSIONS_RE.
    """
    return _list_master_parts(directory, SESSIONS_RE, SESSIONS_FILE, "sessions")


def _read_master(directory: str, name: str, header: str) -> list[dict]:
    import csv
    import os

    path = os.path.join(directory, name)
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != header.split(","):
            raise ValueError(f"{name}: header {reader.fieldnames} != expected")
        return list(reader)


def load_sessions(directory: str) -> list[dict]:
    """Rows of the sessions master, all live parts concatenated in order.

    Every part must carry exactly SESSIONS_HEADER; a session_id seen in
    two parts (or twice in one) is an error, since a session has one row.
    """
    rows: list[dict] = []
    seen: dict[str, str] = {}
    for name in list_session_files(directory):
        for r in _read_master(directory, name, SESSIONS_HEADER):
            sid = r["session_id"]
            if sid in seen:
                raise ValueError(f"{sid}: duplicate session row in {name} "
                                 f"(first seen in {seen[sid]})")
            seen[sid] = name
            rows.append(r)
    return rows


def sessions_csv(rows: Iterable[dict]) -> str:
    """Sessions master text: header + rows, csv QUOTE_MINIMAL, LF line ends.

    This is the quoting convention of the live parts (verified to
    round-trip BU_sessions_p1/p2.csv byte-identically) and matches `_esc`:
    a field is quoted only when it holds a comma, quote or newline.
    """
    import csv
    import io

    fields = SESSIONS_HEADER.split(",")
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n",
                            quoting=csv.QUOTE_MINIMAL, extrasaction="raise")
    writer.writeheader()
    for r in rows:
        if set(r) != set(fields):
            raise ValueError(f"session row keys {sorted(r)} != header fields")
        writer.writerow(r)
    return buf.getvalue()


def append_session_row(directory: str, row: dict,
                       max_bytes: int = SHARD_PART_MAX_BYTES) -> tuple[str, str]:
    """Add one session's row to the sessions master in `directory`.

    Returns `(file_title, new_full_text)` for the ONE file the save
    procedure re-creates on Drive, and writes that file into `directory`
    so `check` can run on the result. Rules:

    * `row` must have exactly the SESSIONS_HEADER keys and a session_id
      not already present in any live part.
    * The session's shard must be in `directory`, and the row's `date`,
      `exam`, `level` and `drills_run` must equal `session_fields()` of
      that shard — those fields are derived, never typed.
    * The row goes onto the last live part when the resulting text fits
      in `max_bytes`; otherwise a new part k+1 (header + the row) is
      started, so every earlier part stays immutable.
    * A monolithic `BU_sessions.csv` that would overflow is not split
      here: rename it to `BU_sessions_p1.csv` on Drive first, then re-run.
    """
    import os

    fields = SESSIONS_HEADER.split(",")
    if set(row) != set(fields):
        raise ValueError(f"row keys {sorted(row)} != header fields {fields}")
    sid = row["session_id"]
    existing = load_sessions(directory)
    if any(r["session_id"] == sid for r in existing):
        raise ValueError(f"{sid}: already has a row in the sessions master")

    shots = [s for s in load_shots(directory) if s.session_id == sid]
    if not shots:
        raise ValueError(f"{sid}: no shard in {directory} — the row's derived "
                         "fields are checked against the shard")
    derived = session_fields(shots)
    for field in ("date", "exam", "level", "drills_run"):
        if row[field] != derived[field]:
            raise ValueError(f"{sid}: {field} {row[field]!r} disagrees with the "
                             f"shard ({derived[field]!r}) — copy it from "
                             "`fields`, do not type it")

    files = list_session_files(directory)
    last = files[-1]
    last_rows = _read_master(directory, last, SESSIONS_HEADER)
    text = sessions_csv([*last_rows, row])
    if max_bytes <= 0:
        # repo layout (git, 2026-12-03): no write ceiling, never a new part
        max_bytes = sys.maxsize
    if len(text.encode("utf-8")) > max_bytes:
        m = SESSIONS_RE.match(last)
        if m is None or m.group(1) is None:
            raise ValueError(
                f"{SESSIONS_FILE} would exceed {max_bytes} B; rename it to "
                f"{sessions_title(1)} on Drive first, then re-run add-session"
            )
        last = sessions_title(int(m.group(1)) + 1)
        text = sessions_csv([row])
    with open(os.path.join(directory, last), "w", newline="",
              encoding="utf-8") as fh:
        fh.write(text)
    return last, text


# ---------------------------------------------------------------------------
# Drill-scores master: BU_drill_scores.csv or parts BU_drill_scores_p1.csv, ...
# ---------------------------------------------------------------------------
#
# The derived drill-scores master reached 90% of the write ceiling at the
# S014 save (ruling 2026-11-07), so it gets the sessions treatment: numbered
# parts `BU_drill_scores_p1.csv`, `_p2.csv`, ... each with the full header,
# rows in session order, concatenating header-once to exactly what the
# monolithic `merge_drill_scores` would produce. The monolithic file stays a
# valid layout of its own (one or the other, never both). `rebuild-scores`
# re-derives the sessions whose shards are present *inside the part that
# already holds them* (a new session goes to the part whose session range it
# extends, normally the last). A last part already above
# CEILING_WARN_FRACTION of the ceiling is closed to new sessions, which open
# the next part instead. Only when a part would exceed the ceiling itself
# does it move that part's trailing session(s) to the front of the next
# part, opening a new one if needed. So a routine save rewrites the last
# part while it has room, or leaves it untouched and creates the next one;
# earlier parts change only when a session inside them is amended.


def drill_scores_title(part: int | None = None) -> str:
    """Drive title of the monolithic drill-scores master or of part `part`."""
    if part is None:
        return DRILL_SCORES_FILE
    if part < 1:
        raise ValueError("parts are numbered from 1")
    return f"BU_drill_scores_p{part}.csv"


def list_drill_score_files(directory: str) -> list[str]:
    """Live drill-scores file names in `directory`, in part order: a single
    `BU_drill_scores.csv`, or `BU_drill_scores_p1.csv` .. `_pk.csv` with no
    gaps — never both, never none. Archives never match DRILL_SCORES_RE."""
    return _list_master_parts(directory, DRILL_SCORES_RE, DRILL_SCORES_FILE,
                              "drill-scores")


def load_drill_score_rows(directory: str) -> list[dict]:
    """Rows of the drill-scores master, every live part concatenated in
    order; each part must carry exactly DRILL_SCORES_HEADER."""
    rows: list[dict] = []
    for name in list_drill_score_files(directory):
        rows.extend(_read_master(directory, name, DRILL_SCORES_HEADER))
    return rows


def _drill_score_from_row(r: dict) -> DrillScore:
    return DrillScore(
        session_id=r["session_id"], date=r["date"], exam=r["exam"],
        level=r["level"], drill=r["drill"], score=float(r["score"]),
        max=float(r["max"]),
        final_position=int(r["final_position"]) if r["final_position"] else None,
        bonus=int(r["bonus"]) if r["bonus"] else None,
        n_shots=int(r["n_shots"]), notes=r["notes"] or "",
    )


@dataclass(frozen=True)
class MasterWrite:
    """One step of a drill-scores save, in the order the steps are listed.

    action:
      unchanged  the live file already holds `text`; no Drive call.
      create     a new title: `create_file` it with `text`.
      replace    rename the live `source` to `<stem>_archive_YYYYMMDD_HHMM.csv`,
                 then `create_file` `title` with `text` (rename-before-create).
      rename     rename the live `source` to `title` (update_file, title
                 only); its content is already `text`. Used once, when the
                 monolith becomes part 1.
    """
    action: str
    title: str
    text: str
    source: str = ""

    @property
    def rows(self) -> int:
        return self.text.count("\n") - 1

    @property
    def size(self) -> int:
        return len(self.text.encode("utf-8"))


def plan_drill_scores(directory: str, shots: Iterable[ShotRecord],
                      max_bytes: int = SHARD_PART_MAX_BYTES) -> list[MasterWrite]:
    """Rebuild the drill-scores master in `directory` as parts of at most
    `max_bytes`, re-deriving every session present in `shots`.

    Returns one MasterWrite per resulting file (see MasterWrite for the
    Drive call each needs). Concatenating the resulting files header-once
    equals `merge_drill_scores` over the concatenated live files whenever
    the live parts are in session order (as the engine writes them).
    Raises if a single row alone exceeds `max_bytes`.
    """
    import os

    files = list_drill_score_files(directory)
    mono = files == [DRILL_SCORES_FILE]
    if max_bytes <= 0:
        # repo layout (git, 2026-12-03): no write ceiling, never split
        max_bytes = sys.maxsize
    live_text: dict[str, str] = {}
    parts: list[list[DrillScore]] = []
    for name in files:
        parts.append([_drill_score_from_row(r) for r in
                      _read_master(directory, name, DRILL_SCORES_HEADER)])
        with open(os.path.join(directory, name), newline="",
                  encoding="utf-8") as fh:
            live_text[name] = fh.read()

    shots = list(shots)
    replaced = {s.session_id for s in shots}
    derived, _ = derive_drill_scores(shots)
    new_rows: dict[str, list[DrillScore]] = {}
    for d in derived:
        new_rows.setdefault(d.session_id, []).append(d)

    # each replaced session is re-derived in the part that already holds it;
    # a new one joins the last part whose first session precedes it
    home: dict[str, int] = {}
    for i, rows in enumerate(parts):
        for r in rows:
            home.setdefault(r.session_id, i)
    firsts = [rows[0].session_id if rows else None for rows in parts]
    # ... except that a last part already past the fill line is closed to
    # new sessions: they open the next part, so the closed part is never
    # rewritten again and the routine write stays one small new file
    last = len(parts) - 1
    closed = bool(parts[last]) and len(live_text[files[last]].encode(
        "utf-8")) > int(max_bytes * CEILING_WARN_FRACTION)
    for sid in sorted(new_rows):
        if sid not in home:
            before = [i for i, f in enumerate(firsts) if f is not None and f < sid]
            home[sid] = before[-1] if before else 0
            if closed and home[sid] == last:
                home[sid] = last + 1
    new_parts: list[list[DrillScore]] = []
    for i, rows in enumerate([*parts, []] if closed else parts):
        kept = [r for r in rows if r.session_id not in replaced]
        added = [d for sid in sorted(new_rows) if home[sid] == i
                 for d in new_rows[sid]]
        new_parts.append(sorted(kept + added, key=lambda d: d.session_id))
    if closed and not new_parts[-1]:          # nothing new: no empty part
        new_parts.pop()

    def size(rows: list[DrillScore]) -> int:
        return len(drill_scores_csv(rows).encode("utf-8"))

    if len(DRILL_SCORES_HEADER) + 1 >= max_bytes:
        raise ValueError(f"max_bytes={max_bytes} leaves no room for rows")
    j = 0
    while j < len(new_parts):
        while size(new_parts[j]) > max_bytes:
            rows = new_parts[j]
            if len({r.session_id for r in rows}) > 1:     # move whole session
                last = rows[-1].session_id
                k = next(i for i, r in enumerate(rows) if r.session_id == last)
            elif len(rows) > 1:                          # one huge session
                k = len(rows) - 1
            else:
                raise ValueError(f"one drill-score row exceeds {max_bytes} B")
            new_parts[j], moved = rows[:k], rows[k:]
            if j + 1 == len(new_parts):
                new_parts.append([])
            new_parts[j + 1] = moved + new_parts[j + 1]
        j += 1

    if mono and len(new_parts) == 1:
        titles = [DRILL_SCORES_FILE]
    else:
        titles = [drill_scores_title(i + 1) for i in range(len(new_parts))]
    steps: list[MasterWrite] = []
    for title, rows in zip(titles, new_parts):
        text = drill_scores_csv(rows)
        if mono and title == drill_scores_title(1):
            same = text == live_text[DRILL_SCORES_FILE]
            steps.append(MasterWrite("rename" if same else "replace", title,
                                     text, DRILL_SCORES_FILE))
        elif title in live_text:
            same = text == live_text[title]
            steps.append(MasterWrite("unchanged" if same else "replace", title,
                                     text, title))
        else:
            steps.append(MasterWrite("create", title, text))
    return steps


def apply_drill_score_plan(directory: str, steps: Iterable[MasterWrite]) -> None:
    """Mirror a plan in the local `directory` (so `check` runs on the result):
    renames, then writes every file whose content changed. Drive is never
    touched here — the save procedure performs the listed Drive calls."""
    import os

    for st in steps:
        if st.action == "rename":
            os.rename(os.path.join(directory, st.source),
                      os.path.join(directory, st.title))
        elif st.action in ("create", "replace"):
            if st.source and st.source != st.title:
                os.remove(os.path.join(directory, st.source))
            with open(os.path.join(directory, st.title), "w", newline="",
                      encoding="utf-8") as fh:
                fh.write(st.text)


def describe_drill_score_plan(steps: Iterable[MasterWrite]) -> list[str]:
    """One line per step: what to do on Drive, in order."""
    out = []
    for st in steps:
        if st.title == DRILL_SCORES_FILE and st.action in ("unchanged", "replace"):
            # repo layout (git): the file in <dir> is the result; commit it
            what = ("UNCHANGED" if st.action == "unchanged"
                    else "UPDATED    (commit the file)")
            out.append(f"{st.title}: {st.size} B, {st.rows} rows — {what}")
            continue
        what = {
            "unchanged": "UNCHANGED  (no Drive call)",
            "create": "CREATE     create_file with this text",
            "replace": f"REPLACE    rename live {st.source} to "
                       f"{st.source[:-4]}_archive_YYYYMMDD_HHMM.csv, then "
                       "create_file this text",
            "rename": f"RENAME     update_file title {st.source} -> {st.title} "
                      "(content unchanged; no create)",
        }[st.action]
        out.append(f"{st.title}: {st.size} B, {st.rows} rows — {what}")
    return out


# ---------------------------------------------------------------------------
# Cross-file consistency check: shards vs BU_drill_scores.csv vs sessions
# ---------------------------------------------------------------------------
#
# The shot shards are the only hand-entered data; the other two masters
# restate facts that are derivable from them (scores, drill lists, exams,
# dates). Anything restated can drift, and every save is an opportunity.
# `check_consistency` compares the three files and reports every
# disagreement, so drift is caught by the save procedure instead of by a
# human reading CSVs. ERROR lines are contradictions; WARN lines are
# cosmetic drift or prose that restates numbers the check cannot verify.

# Fraction of SHARD_PART_MAX_BYTES at which a master is flagged as
# approaching the Drive write ceiling, so the next part is planned before
# a save fails from a phone.
CEILING_WARN_FRACTION = 0.85
_PROSE_STAT_RE = re.compile(r"\b\d+ (?:scratches|fouls|misses) in \d+ shots\b|"
                            r"\(\d+(?:/\d+){2,}\)")


def instance_labels(shots: Iterable[ShotRecord]) -> list[str]:
    """`drills_run` labels for the drill instances in a session's rows, in
    first-seen order: `F5`, `F5-r2`, ... (the BU_sessions.csv convention)."""
    labels = []
    for (_, _, _, drill, run) in group_shots(shots):
        labels.append(drill if run == 1 else f"{drill}-r{run}")
    return labels


def session_fields(shots: Iterable[ShotRecord]) -> dict[str, str]:
    """The derivable BU_sessions.csv fields for one session's rows:
    session_id, date, exam, level, drills_run (see protocol section 5)."""
    rows = list(shots)
    sids = {s.session_id for s in rows}
    if len(sids) != 1:
        raise ValueError(f"session_fields takes one session's rows, got {sorted(sids)}")
    return {
        "session_id": rows[0].session_id,
        "date": ";".join(sorted({s.date for s in rows})),
        "exam": ";".join(sorted({s.exam for s in rows}, key=EXAMS.index)),
        "level": ";".join(sorted({s.level for s in rows if s.level})),
        "drills_run": ";".join(instance_labels(rows)),
    }


def merge_drill_scores(live_text: str, shots: Iterable[ShotRecord]) -> str:
    """Rebuild BU_drill_scores.csv text: every session present in `shots`
    is replaced by its replayed rows; rows of other sessions are kept (and
    re-emitted through the standard writer, so the output is a
    deterministic function of its inputs). Rows are ordered by session_id,
    kept rows first in their existing order within a session.

    This is the only way the drill-scores master is written: the save
    procedure never appends or edits rows by hand. On Drive the result is
    stored in numbered parts by `plan_drill_scores` (CLI `rebuild-scores`),
    whose concatenated output equals this function's.
    """
    import csv
    import io

    reader = csv.DictReader(io.StringIO(live_text))
    if reader.fieldnames != DRILL_SCORES_HEADER.split(","):
        raise ValueError(f"drill scores header {reader.fieldnames} != expected")
    shots = list(shots)
    replaced = {s.session_id for s in shots}
    kept = [_drill_score_from_row(r) for r in reader
            if r["session_id"] not in replaced]
    derived, _ = derive_drill_scores(shots)
    ordered = sorted(kept + derived, key=lambda d: d.session_id)   # stable
    return drill_scores_csv(ordered)


def check_consistency(directory: str, full: bool = False) -> list[str]:
    """Compare the live shards with the two derived masters in `directory`
    (the drill-scores and sessions masters, each monolithic or in parts).

    Returns finding strings prefixed `ERROR:` or `WARN:`; an empty list
    means the files agree. Checks: session sets and dates; the
    `exam`/`level`/`drills_run` fields against the shard; every
    BU_drill_scores.csv score column against a full replay (plus note and
    order drift); pocket tags consistent within each drill instance; prose
    in sessions notes that restates derivable statistics (which the check
    cannot verify and therefore flags); and a WARN when any live sessions
    part or the last drill-scores file exceeds CEILING_WARN_FRACTION of
    SHARD_PART_MAX_BYTES, so the next part is started before a Drive
    create fails.

    Only sessions whose shard is in `directory` are checked — a routine
    save downloads just the new shard plus the masters. A session row
    or drill-score row with no shard present is a WARN (not checked), or
    an ERROR when `full=True` (an audit with every shard downloaded).
    """
    import io
    import os

    shots = load_shots(directory)
    sessions = load_sessions(directory)
    live_all = load_drill_score_rows(directory)
    out: list[str] = []
    err, warn = (lambda m: out.append("ERROR: " + m)), (lambda m: out.append("WARN: " + m))

    ceiling = int(SHARD_PART_MAX_BYTES * CEILING_WARN_FRACTION)
    # drill-scores parts before the last are closed (plan_drill_scores never
    # adds a session to them), so only the last one can approach the ceiling
    # the single-file repo layout (git) has no ceiling, so only parts count
    for name in [n for n in [*list_session_files(directory),
                             list_drill_score_files(directory)[-1]]
                 if n not in (SESSIONS_FILE, DRILL_SCORES_FILE)]:
        size = os.path.getsize(os.path.join(directory, name))
        if size > ceiling:
            warn(f"{name}: {size} B is approaching the write ceiling "
                 f"({SHARD_PART_MAX_BYTES} B) — start the next part")

    by_sid: dict[str, list[ShotRecord]] = {}
    for s in shots:
        by_sid.setdefault(s.session_id, []).append(s)
    sess_sids = [r["session_id"] for r in sessions]
    if len(set(sess_sids)) != len(sess_sids):
        err("sessions master: duplicate session_id rows")
    for sid in sorted(set(by_sid) - set(sess_sids)):
        err(f"{sid}: shard present but no row in the sessions master")
    unchecked = sorted(set(sess_sids) - set(by_sid))
    if unchecked:
        (err if full else warn)(
            f"no shard in {directory} for {unchecked} — "
            + ("full audit requires every live shard" if full else
               "those sessions were not checked"))
    live = [x for x in live_all if x["session_id"] in by_sid]

    for r in sessions:
        sid, rows = r["session_id"], by_sid.get(r["session_id"], [])
        if not rows:
            continue
        if {s.date for s in rows} != {r["date"]}:
            err(f"{sid}: date {r['date']} vs shard dates "
                f"{sorted({s.date for s in rows})}")
        exams = ";".join(sorted({s.exam for s in rows}, key=EXAMS.index))
        if exams != r["exam"]:
            err(f"{sid}: exam field {r['exam']!r} vs shard exams {exams!r}")
        levels = ";".join(sorted({s.level for s in rows if s.level}))
        if levels != r["level"]:
            err(f"{sid}: level field {r['level']!r} vs shard levels {levels!r}")
        listed = [t for t in r["drills_run"].split(";") if t]
        actual = instance_labels(rows)
        if sorted(listed) != sorted(actual):
            err(f"{sid}: drills_run {listed} vs shard instances {actual}")
        elif listed != actual:
            warn(f"{sid}: drills_run order {listed} differs from shard order "
                 f"{actual}")
        for m in _PROSE_STAT_RE.findall(r["notes"]):
            warn(f"{sid}: notes restate a derivable statistic {m!r} — keep "
                 "derived numbers out of prose (see protocol section 5)")

    derived, _ = derive_drill_scores(shots)
    import csv
    replay = list(csv.DictReader(io.StringIO(drill_scores_csv(derived))))
    key = lambda x: (x["session_id"], x["exam"], x["level"], x["drill"],  # noqa: E731
                     run_of(x["notes"]))
    nums = ("score", "max", "final_position", "bonus", "n_shots")
    live_k = {key(x): x for x in live}
    replay_k = {key(x): x for x in replay}
    if len(live_k) != len(live):
        err(f"{DRILL_SCORES_FILE}: duplicate drill-instance rows")
    for k in replay_k.keys() - live_k.keys():
        err(f"{DRILL_SCORES_FILE}: missing instance {k[0]} {k[3]} run {k[4]} "
            "(present in shards)")
    for k in live_k.keys() - replay_k.keys():
        err(f"{DRILL_SCORES_FILE}: row {k[0]} {k[3]} run {k[4]} has no shots "
            "behind it (or the instance is ruled unscored)")
    for k in live_k.keys() & replay_k.keys():
        a, b = live_k[k], replay_k[k]
        diff = [f"{c}={a[c]!r}->{b[c]!r}" for c in nums if a[c] != b[c]]
        if diff:
            err(f"{DRILL_SCORES_FILE}: {k[0]} {k[3]} run {k[4]}: "
                + ", ".join(diff) + " (live -> replay)")
        elif a["notes"] != b["notes"]:
            warn(f"{DRILL_SCORES_FILE}: {k[0]} {k[3]} run {k[4]} note "
                 f"{a['notes']!r} vs replay {b['notes']!r}")
    if [key(x) for x in live] != [key(x) for x in replay] and not any(
            f.startswith("ERROR: " + DRILL_SCORES_FILE) for f in out):
        warn(f"{DRILL_SCORES_FILE}: row order differs from replay order")

    for (sid, _, _, drill, run), rows in group_shots(shots).items():
        tags = {m.group(1) if (m := re.search(r"pocket=([a-z-]+)", s.notes))
                else None for s in rows}
        if len(tags) > 1:
            err(f"{sid} {drill} run {run}: mixed pocket tags {sorted(map(str, tags))}")
    return out


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 3 and sys.argv[1] == "replay":
        # python bu_scoring.py replay <shots.csv | shard dir> [more files...]
        # Prints BU_drill_scores.csv rows (with header) for every drill
        # instance found, and lists skipped (unscored) instances on stderr.
        derived, skipped = derive_drill_scores(load_shots(*sys.argv[2:]))
        sys.stdout.write(drill_scores_csv(derived))
        for key in skipped:
            print(f"skipped (unscored): {key}", file=sys.stderr)
        sys.exit(0)
    if len(sys.argv) >= 3 and sys.argv[1] == "parts":
        # python bu_scoring.py parts <BU_shots_Snnn.csv> [max_bytes]
        # Writes BU_shots_Snnn_p1.csv, _p2.csv, ... beside the input when it
        # exceeds max_bytes (default SHARD_PART_MAX_BYTES); prints the
        # titles and sizes to upload. Leaves the input untouched.
        import os

        src = sys.argv[2]
        limit = int(sys.argv[3]) if len(sys.argv) > 3 else SHARD_PART_MAX_BYTES
        with open(src, newline="", encoding="utf-8") as fh:
            whole = fh.read()
        pieces = split_shard_parts(whole, limit)
        if len(pieces) == 1:
            print(f"{os.path.basename(src)}: {len(whole.encode())} B fits in "
                  f"{limit} B — upload it whole")
            sys.exit(0)
        sid = parse_shots_csv(whole)[0].session_id
        for k, piece in enumerate(pieces, start=1):
            out = os.path.join(os.path.dirname(src) or ".", shard_title(sid, k))
            with open(out, "w", newline="", encoding="utf-8") as fh:
                fh.write(piece)
            print(f"{os.path.basename(out)}: {len(piece.encode())} B, "
                  f"{piece.count(chr(10)) - 1} rows")
        sys.exit(0)
    if len(sys.argv) == 3 and sys.argv[1] == "fields":
        # python bu_scoring.py fields <BU_shots_Snnn.csv | shard-dir>
        # Prints the derivable BU_sessions.csv fields for the session(s):
        # copy them into the row instead of typing them.
        rows = load_shots(sys.argv[2])
        for sid in sorted({s.session_id for s in rows}):
            f = session_fields([s for s in rows if s.session_id == sid])
            print(",".join(f"{k}={v}" for k, v in f.items()))
        sys.exit(0)
    if len(sys.argv) in (3, 4) and sys.argv[1] == "rebuild-scores":
        # python bu_scoring.py rebuild-scores <dir> [max_bytes]
        # <dir> holds every live drill-scores file (BU_drill_scores.csv or
        # all BU_drill_scores_pK.csv) + the shard(s) to (re)derive. Sessions
        # whose shards are present are replaced by their replay, all others
        # kept; parts are cut at max_bytes (default SHARD_PART_MAX_BYTES).
        # Rewrites the files IN <dir> (so `check <dir>` sees the result) and
        # prints one line per file with the Drive call it needs. Nothing is
        # printed as CSV: upload the files from <dir>.
        limit = int(sys.argv[3]) if len(sys.argv) > 3 else SHARD_PART_MAX_BYTES
        plan = plan_drill_scores(sys.argv[2], load_shots(sys.argv[2]), limit)
        apply_drill_score_plan(sys.argv[2], plan)
        for line in describe_drill_score_plan(plan):
            print(line)
        n = sum(st.action != "unchanged" for st in plan)
        print(f"{n} Drive change(s) for the drill-scores master, in the "
              "order listed")
        sys.exit(0)
    if len(sys.argv) in (4, 5) and sys.argv[1] == "add-session":
        # python bu_scoring.py add-session <dir with shard + sessions parts> <row.csv>
        # row.csv = SESSIONS_HEADER + exactly one row. Appends it to the
        # last live sessions part (or opens the next part when that would
        # exceed SHARD_PART_MAX_BYTES) and prints the one file to upload.
        import csv

        with open(sys.argv[3], newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames != SESSIONS_HEADER.split(","):
                sys.exit(f"{sys.argv[3]}: header {reader.fieldnames} != expected")
            rows = list(reader)
        if len(rows) != 1:
            sys.exit(f"{sys.argv[3]}: expected exactly one row, got {len(rows)}")
        limit = int(sys.argv[4]) if len(sys.argv) > 4 else SHARD_PART_MAX_BYTES
        title, text = append_session_row(sys.argv[2], rows[0], limit)
        print(f"{title}: {len(text.encode())} B, {text.count(chr(10)) - 1} rows")
        sys.exit(0)
    if len(sys.argv) in (3, 4) and sys.argv[1] == "check":
        # python bu_scoring.py check <dir with shards + the two masters> [--full]
        # Exit 0 when the files agree (WARN lines allowed), 1 on any ERROR —
        # the save procedure's verify step (new shard + masters) and, with
        # --full (every live shard downloaded), the on-demand audit.
        findings = check_consistency(sys.argv[2], full="--full" in sys.argv)
        for line in findings:
            print(line)
        n_err = sum(f.startswith("ERROR") for f in findings)
        print(f"{n_err} error(s), {len(findings) - n_err} warning(s)")
        sys.exit(1 if n_err else 0)
    r = simulate_progressive([True] * 8)
    print("First 8 makes:", r.sheet_row(), "score", r.score)
    print("RDS demo:", replay_rds([(7, True), (7, True)]))
    print("Combined 112 ->", bu_rating(112), "/", bu_diploma(112) or "no diploma")
    print("usage: python bu_scoring.py replay <BU_shots_Snnn.csv | shard-dir> ...")
    print("       python bu_scoring.py parts <BU_shots_Snnn.csv> [max_bytes]")
    print("       python bu_scoring.py fields <BU_shots_Snnn.csv | shard-dir>")
    print("       python bu_scoring.py rebuild-scores <dir with drill-scores file(s) + shards> [max_bytes]")
    print("       python bu_scoring.py check <dir with shards + both masters> [--full]")
    print("       python bu_scoring.py add-session <dir> <row.csv> [max_bytes]  (header + one row)")
    print("       max_bytes 0 = repo layout: one file per master, no ceiling, never split")
