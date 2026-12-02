"""BU weekly digest — tables and figures from the two derived masters.

Reads the sessions master (BU_sessions.csv, or its parts
BU_sessions_p1.csv, BU_sessions_p2.csv, ... — pass every live part to
--sessions) and the drill-scores master (BU_drill_scores.csv, or its parts
BU_drill_scores_p1.csv, ... — pass every live part to --scores; never the
shot shards), applies the
digest rules verbatim, and writes:

  * a self-contained HTML page (inline SVG figures, light + dark themes;
    with --media also the drills' set-up diagrams, annotated stills of the
    stroke video and its charts, embedded in the page) that
    the weekly scheduled task republishes to one fixed artifact URL, and
  * the <= 250-word text digest on stdout (the scheduled task's reply).

Every number on the page is copied or aggregated from the masters — nothing is
re-derived from shots, nothing is read from prose. Stdlib only, so it runs in
any sandbox.

    python bu_weekly_digest.py --sessions BU_sessions_p1.csv BU_sessions_p2.csv \\
        --scores BU_drill_scores_p1.csv BU_drill_scores_p2.csv \\
        --out digest.html [--today YYYY-MM-DD] \\
        [--analysis analysis.json] [--plan bu_skill_plan.json] \\
        [--media media/media.json]
    python bu_weekly_digest.py --selftest

Rules implemented (see the scheduled task prompt / protocol section 8):
  WINDOW   past 7 calendar days including today, by the date column.
  REPEATS  run=N in drill_scores notes; drills_run uses -rN suffixes.
  UNSCORED a drills_run entry with no drill_scores row is legitimate when the
           session notes say "unscored"; reported once, never as a mismatch.
  HONESTY  fewer than 3 lifetime sessions, or any single-week change, is
           labelled descriptive, not a trend.
"""
# ruff: noqa: E501  (HTML/SVG template strings run long by nature)
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta

EXAM_ORDER = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "X")
BU_EXAMS = EXAM_ORDER[:8]                       # exam X is supplemental
LADDER_RE = re.compile(r"^(?:[1-5][ABCD]|F[1-5])$")
SFBA_LADDER_RE = re.compile(r"^[1-5][ABCD]$")
RUN_RE = re.compile(r"run=(\d+)")
START_RE = re.compile(r"start (\d+)")
PROSE_STAT_RE = re.compile(r"\b\d+ (?:scratches|fouls|misses) in \d+ shots\b|"
                           r"\(\d+(?:/\d+){2,}\)")
LADDER_TOP = {"5B": 8}
TOPIC = {"F1": "cut", "F2": "stop", "F3": "follow", "F4": "draw", "F5": "stun",
         "F6": "potting", "F7": "wagon wheel", "F8": "targets",
         "S1": "line", "S2": "rail", "S3": "9-ball run", "S4": "8-ball run",
         "S5": "safety", "S6": "kick", "S7": "bank", "S8": "elevated",
         "S9": "jump/massé", "S10": "break", "RDS": "run-out ladder",
         "PPC": "placement pool", "SC": "safety challenge", "DMX": "draw matrix",
         "FMX": "follow matrix", "S3B": "clinic break", "GH9": "ghost (hcp)",
         "V156": "VEPP break", "V162": "combo/carom"}
_SFBA = {"A": "stop", "B": "follow", "C": "draw", "D": "cut"}
TOPIC.update({f"{s}{d}": f"SFBA {_SFBA[d]}" for s in "12345" for d in "ABCD"})
TOPIC.update({f"10{s}{d}": "clinic run-out" for s in "123" for d in "ABCD"})
RATING_BANDS = [(20, "beg-0"), (30, "beg-1"), (40, "beg-2"), (55, "beg-3"),
                (70, "int-1"), (95, "int-2"), (110, "int-3"), (125, "adv-1"),
                (140, "adv-2"), (160, "adv-3"), (180, "semi pro")]


# --------------------------------------------------------------------------
# data model
# --------------------------------------------------------------------------

@dataclass
class Score:
    session_id: str
    date: date
    exam: str
    level: str
    drill: str
    score: float
    max: float
    final_position: int | None
    bonus: int | None
    n_shots: int
    notes: str

    @property
    def run(self) -> int:
        m = RUN_RE.search(self.notes)
        return int(m.group(1)) if m else 1

    @property
    def label(self) -> str:
        return self.drill if self.run == 1 else f"{self.drill}-r{self.run}"

    @property
    def pct(self) -> float:
        return self.score / self.max if self.max else 0.0

    @property
    def start(self) -> int | None:
        m = START_RE.search(self.notes)
        if m:
            return int(m.group(1))
        return 4 if self.exam == "I" and self.drill in ("F1", "F2", "F3", "F4", "F5") else None

    @property
    def is_ladder(self) -> bool:
        return bool(LADDER_RE.match(self.drill)) and self.exam in ("I", "X")

    @property
    def is_bu(self) -> bool:
        return self.exam in BU_EXAMS


@dataclass
class Session:
    session_id: str
    date: date
    start_time: str
    exam: str
    level: str
    mode: str
    drills_run: list[str]
    table: str
    warmup_min: str
    fatigue: str
    total_score: str
    placement: str
    notes: str
    scores: list[Score] = field(default_factory=list)

    @property
    def official(self) -> bool:
        return self.mode.strip().lower().startswith("official")

    @property
    def scored_shots(self) -> int:
        return sum(s.n_shots for s in self.scores)

    @property
    def unscored_labels(self) -> list[str]:
        have = {s.label for s in self.scores}
        return [d for d in self.drills_run if d not in have]


def _num(x: str) -> float:
    return float(x) if x.strip() else 0.0


def merge_part_texts(texts: list[str], what: str = "sessions") -> str:
    """Concatenate a master's parts into one CSV text, header once.

    Every part must carry the identical header line (the parts are one
    master split by size, see protocol section 6); a mismatch is a wrong
    file, not a formatting nuance, so it raises. Used for both the
    sessions and the drill-scores masters.
    """
    if not texts:
        raise ValueError(f"no {what} files supplied")
    header = texts[0].splitlines()[0]
    out = [header + "\n"]
    for i, text in enumerate(texts, 1):
        lines = text.splitlines(keepends=True)
        if not lines or lines[0].rstrip("\r\n") != header:
            raise ValueError(f"{what} file {i}: header differs from file 1")
        out.extend(lines[1:])
    return "".join(out)


def merge_sessions_texts(texts: list[str]) -> str:
    return merge_part_texts(texts, "sessions")


def load(sessions_text: str, scores_text: str) -> list[Session]:
    scores: list[Score] = []
    for r in csv.DictReader(io.StringIO(scores_text)):
        scores.append(Score(
            r["session_id"], date.fromisoformat(r["date"]), r["exam"],
            r["level"], r["drill"], _num(r["score"]), _num(r["max"]),
            int(r["final_position"]) if r["final_position"].strip() else None,
            int(r["bonus"]) if r["bonus"].strip() else None,
            int(r["n_shots"] or 0), r["notes"] or ""))
    by_sid: dict[str, list[Score]] = defaultdict(list)
    for s in scores:
        by_sid[s.session_id].append(s)
    sessions: list[Session] = []
    for r in csv.DictReader(io.StringIO(sessions_text)):
        sessions.append(Session(
            r["session_id"], date.fromisoformat(r["date"]), r["start_time"],
            r["exam"], r["level"], r["mode"],
            [t for t in r["drills_run"].split(";") if t], r["table"],
            r["warmup_min"], r["fatigue_1to5"], r["total_score"],
            r["placement"], r["notes"] or "", by_sid.get(r["session_id"], [])))
    sessions.sort(key=lambda s: (s.date, s.session_id))
    return sessions


# --------------------------------------------------------------------------
# digest computation
# --------------------------------------------------------------------------

def fmt_num(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:.1f}"


def rating(combined: float) -> str:
    for cutoff, label in RATING_BANDS:
        if combined < cutoff:
            return label
    return "pro"


@dataclass
class Digest:
    today: date
    window_start: date
    sessions: list[Session]
    week: list[Session]
    text: str
    hygiene: list[str]
    focus: list[tuple[str, str, float, int]]          # drill, exam, mean pct, n
    movement: list[dict]
    practice_since_official: int
    last_official: Session | None
    descriptive: bool
    sfba_line: bool


def exam_i_complete(s: Session) -> bool:
    return {sc.drill for sc in s.scores if sc.exam == "I" and sc.run == 1} >= {
        "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8"}


def exam_ii_complete(s: Session) -> str | None:
    for lvl in ("B", "M", "D"):
        if {sc.drill for sc in s.scores if sc.exam == "II" and sc.level == lvl
                and sc.run == 1} >= {f"S{i}" for i in range(1, 11)}:
            return lvl
    return None


def compute(sessions: list[Session], today: date) -> Digest:
    start = today - timedelta(days=6)
    week = [s for s in sessions if start <= s.date <= today]
    lifetime_n = len(sessions)
    descriptive = lifetime_n < 3 or True      # a single week is never a trend
    all_scores = [sc for s in sessions for sc in s.scores]
    week_ids = {s.session_id for s in week}
    week_scores = [sc for sc in all_scores if sc.session_id in week_ids]
    hist_scores = [sc for sc in all_scores if sc.session_id not in week_ids
                   and sc.date < start]

    # movement: per drill played this week, runs in order + prior best + lifetime
    movement: list[dict] = []
    def _group(k):
        exam, _, drill = k
        if exam in BU_EXAMS:
            return (0, EXAM_ORDER.index(exam), drill)
        return (1 if SFBA_LADDER_RE.match(drill) else 2, 0, drill)
    drills_week = sorted({(sc.exam, sc.level, sc.drill) for sc in week_scores},
                         key=_group)
    for exam, level, drill in drills_week:
        runs = sorted([sc for sc in week_scores if (sc.exam, sc.level, sc.drill)
                       == (exam, level, drill)], key=lambda sc: (sc.date, sc.run))
        prior = [sc for sc in hist_scores if (sc.exam, sc.level, sc.drill)
                 == (exam, level, drill)]
        life = [sc for sc in all_scores if (sc.exam, sc.level, sc.drill)
                == (exam, level, drill)]
        movement.append({
            "exam": exam, "level": level, "drill": drill,
            "kind": ("bu" if runs[0].is_bu else "ladder" if runs[0].is_ladder
                     else "supplemental"),
            "runs": runs,
            "prior_best": max(prior, key=lambda sc: sc.pct) if prior else None,
            "life_mean_pct": sum(sc.pct for sc in life) / len(life),
            "life_n": len(life),
        })

    # focus: BU drills with lowest lifetime mean score/max
    bu_groups: dict[tuple[str, str, str], list[Score]] = defaultdict(list)
    for sc in all_scores:
        if sc.is_bu:
            bu_groups[(sc.exam, sc.level, sc.drill)].append(sc)
    focus_all = sorted(
        ((d, f"{e}{'-' + lv if lv else ''}", sum(x.pct for x in g) / len(g), len(g))
         for (e, lv, d), g in bu_groups.items()), key=lambda t: (t[2], t[0]))
    focus = focus_all[:3]
    any_3plus = any(len(m["runs"]) >= 3 for m in movement)
    sfba_line = len(week) >= 2 or any_3plus

    # cadence
    officials = [s for s in sessions if s.official]
    last_official = officials[-1] if officials else None
    since = [s for s in sessions if not s.official
             and (last_official is None or s.date > last_official.date)]

    # hygiene
    hyg: list[str] = []
    ids = [s.session_id for s in sessions]
    nums = sorted(int(i[1:]) for i in ids if re.fullmatch(r"S\d{3}", i))
    if len(set(ids)) != len(ids):
        hyg.append("duplicate session_id rows in the sessions master")
    if nums and nums != list(range(nums[0], nums[0] + len(nums))):
        hyg.append(f"gapped session_ids: {', '.join(ids)}")
    for s in sessions:
        missing = s.unscored_labels
        extra = [sc.label for sc in s.scores if sc.label not in s.drills_run]
        if missing and "unscored" not in s.notes.lower():
            hyg.append(f"{s.session_id}: drills_run lists {', '.join(missing)} "
                       "with no drill_scores row and no 'unscored' ruling in notes")
        if extra:
            hyg.append(f"{s.session_id}: drill_scores rows {', '.join(extra)} "
                       "not listed in drills_run")
        if (s.total_score or s.placement) and not (exam_i_complete(s)
                                                   or exam_ii_complete(s)):
            hyg.append(f"{s.session_id}: total_score/placement set on a partial "
                       "session")
        for m in PROSE_STAT_RE.findall(s.notes):
            hyg.append(f"{s.session_id}: notes restate a derivable number "
                       f"({m}) — drill_scores is the record")
    recent = sessions[-3:]
    for col, name in (("warmup_min", "warmup_min"), ("fatigue", "fatigue_1to5")):
        if len(recent) >= 2 and sum(1 for s in recent if not getattr(s, col).strip()) >= 2:
            hyg.append(f"{name} blank in {sum(1 for s in recent if not getattr(s, col).strip())} "
                       f"of the last {len(recent)} sessions")

    text = render_text(today, start, sessions, week, movement, focus, since,
                       last_official, hyg, sfba_line, descriptive)
    return Digest(today, start, sessions, week, text, hyg, focus, movement,
                  len(since), last_official, descriptive, sfba_line)


def ladder_final(sc: Score) -> int:
    """Final level of a ladder run (final_position; F1-F5's score adds bonus)."""
    return sc.final_position if sc.final_position is not None else int(sc.score)


def run_result(sc: Score) -> str:
    """BU drills (exams I-VIII) report score/max; SFBA ladders start->final."""
    if not sc.is_bu and sc.is_ladder and sc.start is not None:
        return f"{sc.start}→{ladder_final(sc)}"
    return f"{fmt_num(sc.score)}/{fmt_num(sc.max)}"


def render_text(today, start, sessions, week, movement, focus, since,
                last_official, hyg, sfba_line, descriptive) -> str:
    if not sessions:
        return "No sessions on record."
    if not week:
        last = sessions[-1]
        return (f"No sessions in the past 7 days. Last: {last.session_id} on "
                f"{last.date.isoformat()} ({(today - last.date).days} days ago).")
    out: list[str] = []
    # 1 WEEK
    parts = []
    for s in week:
        ctx = [f"{s.table}-ft" if s.table else "", f"warm-up {s.warmup_min}m" if s.warmup_min else "",
               f"fatigue {s.fatigue}" if s.fatigue else ""]
        uns = s.unscored_labels
        parts.append(
            f"{s.session_id} {s.date.strftime('%m-%d')} {'official' if s.official else 'practice'}"
            f" ({', '.join(c for c in ctx if c)}): {len(s.drills_run)} instances, "
            f"{s.scored_shots} shots" + (f", {', '.join(uns)} unscored" if uns else ""))
    out.append("WEEK - " + "; ".join(parts) + ".")
    # 2 OFFICIAL
    off_week = [s for s in week if s.official]
    lines = []
    for s in off_week:
        if exam_i_complete(s):
            tot = sum(sc.score for sc in s.scores if sc.exam == "I" and sc.run == 1)
            prior = [p for p in sessions if p.official and p.date < s.date and exam_i_complete(p)]
            ptxt = (f"prior {sum(sc.score for sc in prior[-1].scores if sc.exam == 'I' and sc.run == 1):g} "
                    f"on {prior[-1].date}" if prior else "no prior official")
            lines.append(f"Exam I {tot:g}/100 (Masters 50, Doctorate 70; {ptxt})")
        lvl = exam_ii_complete(s)
        if lvl:
            tot2 = sum(sc.score for sc in s.scores if sc.exam == "II" and sc.run == 1)
            lines.append(f"Exam II-{lvl} {tot2:g}")
    if lines:
        out.append("OFFICIAL - " + "; ".join(lines) + ".")
    # 3 MOVEMENT (compact: runs comma-separated, arrows for ladders)
    bu, lad, sup = [], [], []
    for m in movement:
        runs = ", ".join(run_result(sc) for sc in m["runs"])
        if m["kind"] == "ladder":
            lad.append(f"{m['drill']} {TOPIC.get(m['drill'], '').replace('SFBA ', '')} {runs}")
        else:
            pb = (f" (prior best {fmt_num(m['prior_best'].score)}/{fmt_num(m['prior_best'].max)})"
                  if m["prior_best"] else "")
            (bu if m["kind"] == "bu" else sup).append(f"{m['drill']} {runs}{pb}")
    seg = []
    if bu:
        seg.append("BU: " + "; ".join(bu))
    if lad:
        seg.append("SFBA ladders start→final: " + "; ".join(lad))
    if sup:
        seg.append("Supplemental: " + "; ".join(sup))
    out.append("MOVEMENT (descriptive, not a trend) - " + " | ".join(seg) + ".")
    # 4 FOCUS
    if focus:
        out.append("FOCUS - lowest lifetime mean score/max, BU drills: "
                   + ", ".join(f"{d} {p * 100:.0f}% (n={n})" for d, e, p, n in focus)
                   + ("." if not sfba_line else
                      ". SFBA focus comes from the frontier fits - run the full "
                      "weakness report in the BU project chat."))
    # 5 CADENCE
    lo = (f"since the last official exam ({last_official.session_id}, "
          f"{last_official.date})" if last_official else "with no official exam on record")
    out.append(f"CADENCE - {len(since)} practice sessions {lo}"
               + ("; schedule an assessment." if len(since) >= 5 else "."))
    # 6 HYGIENE (prose-number findings collapsed to one line)
    prose = sorted({h.split(":")[0] for h in hyg if "restate a derivable number" in h})
    other = [h for h in hyg if "restate a derivable number" not in h]
    if prose:
        other.append(f"notes in {', '.join(prose)} restate derivable numbers - drill_scores is the record")
    if other:
        out.append("HYGIENE - " + " | ".join(other) + ".")
    return "\n".join(out)


# --------------------------------------------------------------------------
# HTML / SVG rendering
# --------------------------------------------------------------------------

def esc(x) -> str:
    return html.escape(str(x), quote=True)


def svg_ladder_panel(drill: str, scores: list[Score], sessions: list[Session],
                     week_ids: set[str]) -> str:
    """Small multiple: start->final dumbbell per run, x = session, y = level."""
    top = LADDER_TOP.get(drill, 7)
    W, H, L, R, T, B = 300, 190, 28, 10, 26, 34
    pw, ph = W - L - R, H - T - B
    sids = [s.session_id for s in sessions]
    dates = {s.session_id: s.date for s in sessions}
    n = max(len(sids), 1)
    slot = pw / n

    def y(level):
        return T + ph - (level - 1) / (top - 1) * ph

    out = [f'<svg viewBox="0 0 {W} {H}" class="panel" role="img" '
           f'aria-label="{esc(drill)} ladder finals by session">']
    out.append(f'<text x="{L}" y="15" class="ptitle">{esc(drill)}'
               f'<tspan class="pmuted"> {esc(TOPIC.get(drill, ""))}</tspan></text>')
    for lv in range(1, top + 1):
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(lv):.1f}" y2="{y(lv):.1f}" class="grid"/>')
        out.append(f'<text x="{L - 6}" y="{y(lv) + 3.5:.1f}" class="tick" text-anchor="end">{lv}</text>')
    by_sid: dict[str, list[Score]] = defaultdict(list)
    for sc in scores:
        by_sid[sc.session_id].append(sc)
    for i, sid in enumerate(sids):
        cx0 = L + slot * i + slot / 2
        if i % max(1, math.ceil(n / 4)) == 0 or i == n - 1:
            out.append(f'<text x="{cx0:.1f}" y="{H - 14}" class="tick" text-anchor="middle">'
                       f'{dates[sid].strftime("%m-%d")}</text>')
        runs = sorted(by_sid.get(sid, []), key=lambda sc: sc.run)
        k = len(runs)
        for j, sc in enumerate(runs):
            cx = cx0 + (j - (k - 1) / 2) * min(14, slot / max(k, 1) * 0.8)
            cls = "wk" if sid in week_ids else "hist"
            fin = ladder_final(sc)
            st = sc.start if sc.start is not None else fin
            tip = (f"{sid} {dates[sid]} run {sc.run}: start {st} -> final {fin} "
                   f"({sc.n_shots} shots)")
            if st != fin:
                out.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(st):.1f}" y2="{y(fin):.1f}" class="stem {cls}"/>')
                out.append(f'<circle cx="{cx:.1f}" cy="{y(st):.1f}" r="3.5" class="start {cls}"><title>{esc(tip)}</title></circle>')
            out.append(f'<circle cx="{cx:.1f}" cy="{y(fin):.1f}" r="5" class="dot {cls}"><title>{esc(tip)}</title></circle>')
    out.append("</svg>")
    return "".join(out)


def svg_focus_bars(rows: list[tuple[str, str, float, int]], focus_n: int) -> str:
    """Horizontal emphasis bars: lifetime mean score/max, worst first."""
    if not rows:
        return '<p class="muted">No BU exam drills on record yet.</p>'
    W, L, R, rowh, T = 640, 150, 70, 30, 8
    H = T + rowh * len(rows) + 22
    pw = W - L - R
    out = [f'<svg viewBox="0 0 {W} {H}" class="bars" role="img" aria-label="Lifetime mean score per BU drill">']
    for gx in (0, 25, 50, 75, 100):
        x = L + pw * gx / 100
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{H - 20}" class="grid"/>')
        out.append(f'<text x="{x:.1f}" y="{H - 6}" class="tick" text-anchor="middle">{gx}%</text>')
    for i, (drill, exam, pct, n) in enumerate(rows):
        yy = T + i * rowh + 4
        w = max(pw * pct, 0)
        cls = "focus" if i < focus_n else "hist"
        out.append(f'<text x="{L - 10}" y="{yy + 15}" class="lbl" text-anchor="end">{esc(drill)} '
                   f'<tspan class="pmuted">{esc(TOPIC.get(drill, ""))}</tspan></text>')
        if w >= 6:
            out.append(f'<path d="M{L},{yy} h{w - 4:.1f} a4,4 0 0 1 4,4 v14 a4,4 0 0 1 -4,4 h-{w - 4:.1f} z" class="bar {cls}">'
                       f'<title>{esc(drill)} ({exam}): mean {pct * 100:.0f}% of max over {n} run(s)</title></path>')
        else:
            out.append(f'<rect x="{L}" y="{yy}" width="{max(w, 1.5):.1f}" height="22" class="bar {cls}"/>')
        out.append(f'<text x="{L + w + 8:.1f}" y="{yy + 15}" class="val">{pct * 100:.0f}% <tspan class="pmuted">n={n}</tspan></text>')
    out.append("</svg>")
    return "".join(out)


def svg_cadence(sessions: list[Session], week_ids: set[str]) -> str:
    if not sessions:
        return ""
    W, H, L, R, T, B = 640, 150, 36, 10, 10, 30
    pw, ph = W - L - R, H - T - B
    n = len(sessions)
    slot = pw / n
    bw = min(24, slot * 0.6)
    mx = max(s.scored_shots for s in sessions) or 1
    step = 50 if mx > 100 else 25
    out = [f'<svg viewBox="0 0 {W} {H}" class="bars" role="img" aria-label="Scored shots per session">']
    g = 0
    while g <= mx:
        yy = T + ph - ph * g / mx
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{yy:.1f}" y2="{yy:.1f}" class="grid"/>')
        out.append(f'<text x="{L - 6}" y="{yy + 3.5:.1f}" class="tick" text-anchor="end">{g}</text>')
        g += step
    for i, s in enumerate(sessions):
        x = L + slot * i + slot / 2 - bw / 2
        h = ph * s.scored_shots / mx
        yy = T + ph - h
        cls = "official" if s.official else ("wk" if s.session_id in week_ids else "hist")
        tip = f"{s.session_id} {s.date}: {s.scored_shots} scored shots, {len(s.drills_run)} drill instances ({s.mode})"
        if h >= 6:
            out.append(f'<path d="M{x:.1f},{T + ph} v-{h - 4:.1f} a4,4 0 0 1 4,-4 h{bw - 8:.1f} a4,4 0 0 1 4,4 v{h - 4:.1f} z" class="bar {cls}"><title>{esc(tip)}</title></path>')
        else:
            out.append(f'<rect x="{x:.1f}" y="{yy:.1f}" width="{bw:.1f}" height="{max(h, 1):.1f}" class="bar {cls}"/>')
        out.append(f'<text x="{x + bw / 2:.1f}" y="{H - 12}" class="tick" text-anchor="middle">{s.date.strftime("%m-%d")}</text>')
    out.append("</svg>")
    return "".join(out)


def trend_verdict(sessions: list[dict]) -> str:
    """Last-vs-first per-session frontier test at 95% (two-sided).

    Uses only sessions with a finite SE <= 3 (a per-session refit on 10
    shots can be degenerate). Honest by construction: with this little
    data, "no detectable trend" is the expected verdict.
    """
    pts = [s for s in sessions
           if s.get("theta") is not None and s.get("se") is not None
           and s["se"] <= 3]
    if len(pts) < 2:
        return "insufficient data"
    first, last = pts[0], pts[-1]
    delta = last["theta"] - first["theta"]
    se_d = math.hypot(first["se"], last["se"])
    txt = f"Δ {delta:+.1f} ± {se_d:.1f}"
    if se_d == 0:
        return f"no detectable trend — {txt}"
    z = delta / se_d
    if z > 1.96:
        return f"improved — {txt}"
    if z < -1.96:
        return f"declined — {txt}"
    return f"no detectable trend — {txt}"


def svg_theta_panel(fam: dict) -> str:
    """Per-session frontier theta with +-1 SE whiskers vs the pooled fit."""
    sess = fam.get("sessions", [])
    th_ref, se_ref = fam.get("theta_ref"), fam.get("se")
    good = [s for s in sess if s.get("theta") is not None]
    vals = [s["theta"] for s in good] + ([th_ref] if th_ref is not None else [])
    if not vals:
        return ""
    W, H, L, R, T, B = 300, 190, 30, 10, 26, 34
    pw, ph = W - L - R, H - T - B
    lo = max(math.floor(min(vals) - 1), -4)
    hi = min(max(math.ceil(max(vals) + 1), lo + 4), 10)

    def y(v: float) -> float:
        return T + ph - (v - lo) / (hi - lo) * ph

    step = 1 if hi - lo <= 8 else 2
    out = [f'<svg viewBox="0 0 {W} {H}" class="panel" role="img" '
           f'aria-label="{esc(fam["family"])} frontier by session">']
    out.append(f'<text x="{L}" y="15" class="ptitle">{esc(fam["family"])}'
               f'<tspan class="pmuted"> θ on {esc(fam.get("ref", "?"))} scale'
               '</tspan></text>')
    for g in range(lo, hi + 1, step):
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(g):.1f}" y2="{y(g):.1f}" class="grid"/>')
        out.append(f'<text x="{L - 6}" y="{y(g) + 3.5:.1f}" class="tick" text-anchor="end">{g}</text>')
    if th_ref is not None and se_ref is not None and se_ref <= 3:
        y1 = max(T, y(min(th_ref + se_ref, hi)))
        y2 = min(T + ph, y(max(th_ref - se_ref, lo)))
        out.append(f'<rect x="{L}" y="{y1:.1f}" width="{pw}" height="{y2 - y1:.1f}" class="band">'
                   f'<title>pooled θ = {th_ref} ± {se_ref} (n={fam.get("n")})</title></rect>')
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(th_ref):.1f}" y2="{y(th_ref):.1f}" class="refline"/>')
    n = max(len(sess), 1)
    slot = pw / n
    for i, s in enumerate(sess):
        cx = L + slot * i + slot / 2
        if i % max(1, math.ceil(n / 4)) == 0 or i == n - 1:
            lbl = (s.get("date") or "")[5:].replace("-", "-")
            out.append(f'<text x="{cx:.1f}" y="{H - 14}" class="tick" text-anchor="middle">{esc(lbl)}</text>')
        th, se = s.get("theta"), s.get("se")
        if th is None:
            continue
        tip = (f'{s["sid"]} {s.get("date", "")}: θ = {th}'
               + (f' ± {se}' if se is not None else '')
               + f' (n={s.get("n")})')
        if se is not None and se <= 3:
            w1, w2 = max(T, y(min(th + se, hi))), min(T + ph, y(max(th - se, lo)))
            out.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{w1:.1f}" y2="{w2:.1f}" class="whisker"/>')
            out.append(f'<circle cx="{cx:.1f}" cy="{y(clampf(th, lo, hi)):.1f}" r="4.5" class="dot wk"><title>{esc(tip)}</title></circle>')
        else:
            out.append(f'<circle cx="{cx:.1f}" cy="{y(clampf(th, lo, hi)):.1f}" r="4" class="start hist"><title>{esc(tip + " — unreliable refit (SE > 3 levels)")}</title></circle>')
    out.append("</svg>")
    return "".join(out)


def clampf(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def svg_ci_bars(rows: list[dict], label_of, aria: str) -> str:
    """Horizontal success-rate bars with Wilson 95% CI whiskers.

    Expects dicts carrying success_rate, ci_lo, ci_hi, attempts.
    """
    if not rows:
        return ""
    W, L, R, rowh, T = 640, 170, 84, 26, 8
    H = T + rowh * len(rows) + 22
    pw = W - L - R
    out = [f'<svg viewBox="0 0 {W} {H}" class="bars" role="img" aria-label="{esc(aria)}">']
    for gx in (0, 25, 50, 75, 100):
        x = L + pw * gx / 100
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{H - 20}" class="grid"/>')
        out.append(f'<text x="{x:.1f}" y="{H - 6}" class="tick" text-anchor="middle">{gx}%</text>')
    for i, r in enumerate(rows):
        yy = T + i * rowh + 3
        cy = yy + 10
        w = pw * r["success_rate"]
        x1, x2 = L + pw * r["ci_lo"], L + pw * r["ci_hi"]
        tip = (f'{label_of(r)}: {r["successes"]}/{r["attempts"]} = '
               f'{r["success_rate"] * 100:.0f}% '
               f'[{r["ci_lo"] * 100:.0f}, {r["ci_hi"] * 100:.0f}]% Wilson 95%')
        out.append(f'<text x="{L - 10}" y="{cy + 4}" class="lbl" text-anchor="end">{esc(label_of(r))}</text>')
        out.append(f'<rect x="{L}" y="{yy}" width="{max(w, 1.5):.1f}" height="20" rx="3" class="bar wk" opacity="0.55"><title>{esc(tip)}</title></rect>')
        out.append(f'<line x1="{x1:.1f}" x2="{x2:.1f}" y1="{cy}" y2="{cy}" class="whisker"/>')
        for xc in (x1, x2):
            out.append(f'<line x1="{xc:.1f}" x2="{xc:.1f}" y1="{cy - 4}" y2="{cy + 4}" class="whisker"/>')
        out.append(f'<text x="{max(x2, L + w) + 8:.1f}" y="{cy + 4}" class="val">{r["success_rate"] * 100:.0f}% <tspan class="pmuted">n={r["attempts"]}</tspan></text>')
    out.append("</svg>")
    return "".join(out)


def svg_failure_modes(rows: list[dict]) -> str:
    """Stacked outcome fractions per drill (miss_pot = aiming, miss_position
    = CB control)."""
    keep = [r for r in rows
            if r["success"] + r["miss_pot"] + r["miss_position"] + r["foul"] >= 10]
    if not keep:
        return ""
    keep.sort(key=lambda r: r["success"]
              / (r["success"] + r["miss_pot"] + r["miss_position"] + r["foul"]))
    W, L, R, rowh, T = 640, 110, 10, 24, 8
    H = T + rowh * len(keep) + 40
    pw = W - L - R
    parts = (("success", "fm-s"), ("miss_pot", "fm-p"),
             ("miss_position", "fm-x"), ("foul", "fm-f"))
    out = [f'<svg viewBox="0 0 {W} {H}" class="bars" role="img" aria-label="Failure modes per drill">']
    for i, r in enumerate(keep):
        yy = T + i * rowh + 3
        total = r["success"] + r["miss_pot"] + r["miss_position"] + r["foul"]
        out.append(f'<text x="{L - 8}" y="{yy + 13}" class="lbl" text-anchor="end">{esc(r["key"])}</text>')
        x = float(L)
        for name, cls in parts:
            w = pw * r[name] / total
            if w <= 0:
                continue
            out.append(f'<rect x="{x:.1f}" y="{yy}" width="{w:.1f}" height="18" class="{cls}"><title>{esc(r["key"])}: {name} {r[name]}/{total}</title></rect>')
            x += w
    ly = H - 12
    lx = L
    for name, cls in parts:
        out.append(f'<rect x="{lx}" y="{ly - 10}" width="10" height="10" class="{cls}"/>')
        out.append(f'<text x="{lx + 14}" y="{ly}" class="tick">{name}</text>')
        lx += 130
    out.append("</svg>")
    return "".join(out)


def stat_tile(label: str, value: str, sub: str = "") -> str:
    return (f'<div class="tile"><div class="tlabel">{esc(label)}</div>'
            f'<div class="tvalue">{esc(value)}</div>'
            + (f'<div class="tsub">{esc(sub)}</div>' if sub else "") + "</div>")


def render_analysis(analysis: dict | None) -> str:
    """The two shard-level sections: skill frontiers/trends and weaknesses.

    `analysis` is the sidecar JSON written by bu_analysis_export.py after a
    protocol-clean weakness report (check --full at 0 errors). The weekly
    task reads only the two masters, so this section is refreshed by
    running the weakness report in the BU project chat and carried forward
    via the sidecar; without a sidecar the sections are omitted with a
    note rather than silently dropped.
    """
    if not analysis:
        return ('<h2>Skill frontiers &amp; weakness report</h2>'
                '<p class="muted">No analysis sidecar supplied — run the '
                'weakness report in the BU project chat to add frontier '
                'fits, trends, and pocket splits to this page.</p>')
    fams = [f for f in analysis.get("families", []) if not f.get("unfittable")]
    panels = "".join(svg_theta_panel(f) for f in fams)
    rows = []
    for f in sorted(fams, key=lambda f: -(f.get("leverage") or 0)):
        rel = ("<span class='muted'>unreliable — need data</span>"
               if f.get("unreliable") else esc(trend_verdict(f.get("sessions", []))))
        theta = (f"{f['theta_ref']} ± {f['se']}"
                 if f.get("theta_ref") is not None else "—")
        rows.append(
            f"<tr><td>{esc(f['family'])}</td><td class='mono'>{esc(f['ref'])}</td>"
            f"<td class='num'>{f['n']}</td><td class='num mono'>{esc(theta)}</td>"
            f"<td class='mono'>{esc(f['exam_drill'])}</td>"
            f"<td class='num'>{f.get('expected_score', '—')}/10</td>"
            f"<td class='num'>{f.get('leverage', '—'):+.2f}</td>"
            f"<td>{rel}</td></tr>")
    fam_table = ("<table><thead><tr><th>Skill</th><th>Ref ladder</th>"
                 "<th class='num'>Shots</th><th class='num'>Frontier θ ± SE</th>"
                 "<th>Exam I drill</th><th class='num'>E[score] now</th>"
                 "<th class='num'>Pts per +1 level</th><th>Trend (last vs first, 95%)</th>"
                 "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>")
    res_rows = "".join(
        f"<tr><td>{esc(f['family'])}</td><td>{esc(f['resources'])}</td></tr>"
        for f in sorted(fams, key=lambda f: -(f.get('leverage') or 0))
        if not f.get("unreliable"))

    pooled = [r for r in analysis.get("pooled", []) if r["attempts"] >= 10]
    worst = pooled[:8]
    pooled_svg = svg_ci_bars(
        worst, lambda r: f"{r['drill']} {r['topic']}".strip(),
        "Worst pooled success rates with Wilson 95% CIs")
    pockets_svg = svg_ci_bars(
        analysis.get("pockets", []), lambda r: r["pocket"],
        "Success rate by target pocket with Wilson 95% CIs")
    lad_rows = "".join(
        f"<tr><td class='mono'>{esc(r['drill'])}</td><td>{esc(r['topic'])}</td>"
        f"<td class='num'>{r['n']}</td><td class='num mono'>{esc(r['levels'])}</td>"
        f"<td class='num mono'>{r['frontier_50pct'] if r['frontier_50pct'] is not None else '—'}"
        f"{' ± ' + str(r['se']) if r['se'] is not None else ''}</td>"
        f"<td class='muted'>{esc(r['note'] or '')}</td></tr>"
        for r in analysis.get("ladders", []))
    lad_table = ("<table><thead><tr><th>Drill</th><th>Skill</th>"
                 "<th class='num'>Shots</th><th class='num'>Levels seen</th>"
                 "<th class='num'>50% frontier θ ± SE</th><th>Note</th>"
                 "</tr></thead><tbody>" + lad_rows + "</tbody></table>")
    fm_svg = svg_failure_modes(analysis.get("failure_modes", []))
    prov = (f"Shot-level data through {esc(analysis.get('as_of', '?'))} — "
            f"{analysis.get('n_shots', '?')} shots, "
            f"{analysis.get('n_sessions', '?')} sessions; generated "
            f"{esc(analysis.get('generated', '?'))} after check --full at 0 errors.")

    return f"""
<h2>Skill frontiers &amp; trends</h2>
<p class="note">{prov} Pooled cross-instrument logistic fits P(success | level) = σ(a<sub>i</sub> + b·level); frontier θ = −a<sub>ref</sub>/b on the reference ladder's level scale, SE by the delta method. Dots are per-session refits (±1 SE whiskers, hollow when SE &gt; 3 levels); the shaded band is the pooled θ ± 1 SE. Trend verdicts compare last vs first session at 95% — with this few sessions, "no detectable trend" is the honest default, not a failure.</p>
<div class="grid-panels">{panels}</div>
<div class="scroll" style="margin-top:14px">{fam_table}</div>
<p class="note">Attack the highest pts-per-level skill first — the drill→skill→resource map (BU_Exam_Instructions.pdf):</p>
<div class="scroll"><table><thead><tr><th>Skill</th><th>Resources</th></tr></thead><tbody>{res_rows}</tbody></table></div>

<h2>Weakness report</h2>
<p class="note">Pooled shot-level success rates, worst first (n ≥ 10 attempts), with Wilson 95% intervals — overlapping intervals are not evidence of a difference.</p>
{pooled_svg}
<p class="note" style="margin-top:14px">By target pocket (canonical table frame, from pocket= tokens). Side pockets and head-right are the weak geometries so far.</p>
{pockets_svg}
<p class="note" style="margin-top:14px">Failure modes (n ≥ 10 attempts): miss_pot = aiming/potting, miss_position = CB control.</p>
{fm_svg}
<p class="note" style="margin-top:14px">Per-ladder pooled 50% frontiers (single-instrument logistic fits; the cross-instrument model above pools these with offsets).</p>
<div class="scroll">{lad_table}</div>
"""


def render_html(d: Digest, provenance: str, analysis: dict | None = None,
                plan: dict | None = None, media: dict | None = None) -> str:
    week_ids = {s.session_id for s in d.week}
    all_scores = [sc for s in d.sessions for sc in s.scores]
    ladders: dict[str, list[Score]] = defaultdict(list)
    for sc in all_scores:
        if sc.is_ladder:
            ladders[sc.drill].append(sc)
    ladder_drills = sorted((k for k, v in ladders.items()
                            if len(v) >= 2 or any(sc.session_id in week_ids for sc in v)),
                           key=lambda k: (k[0] != "F", k))
    single = sorted((k for k, v in ladders.items() if k not in ladder_drills),
                    key=lambda k: (k[0] != "F", k))
    single_note = ("Single-run ladders on record (no panel): " + ", ".join(
        f"{k} {ladders[k][0].session_id} {run_result(ladders[k][0]) if not ladders[k][0].is_bu else 'final ' + str(ladder_final(ladders[k][0]))}"
        for k in single) + ".") if single else ""
    bu_groups: dict[tuple[str, str, str], list[Score]] = defaultdict(list)
    for sc in all_scores:
        if sc.is_bu:
            bu_groups[(sc.exam, sc.level, sc.drill)].append(sc)
    focus_rows = sorted(
        ((dr, f"{e}{'-' + lv if lv else ''}", sum(x.pct for x in g) / len(g), len(g))
         for (e, lv, dr), g in bu_groups.items()), key=lambda t: (t[2], t[0]))
    supp = [sc for sc in all_scores if not sc.is_bu and not sc.is_ladder]
    exam_i = [(s, sum(sc.score for sc in s.scores if sc.exam == "I" and sc.run == 1))
              for s in d.sessions if exam_i_complete(s)]

    rng = f"{d.window_start.strftime('%b %-d')} – {d.today.strftime('%b %-d, %Y')}"
    week_shots = sum(s.scored_shots for s in d.week)
    week_inst = sum(len(s.drills_run) for s in d.week)
    since_txt = (f"since {d.last_official.session_id} ({d.last_official.date})"
                 if d.last_official else "no official exam on record")

    # --- sections ---
    if d.week:
        rows = "".join(
            f"<tr><td class='mono'>{esc(s.session_id)}</td><td class='mono'>{s.date}</td>"
            f"<td>{'official' if s.official else 'practice'}</td>"
            f"<td>{esc(s.table + '-ft' if s.table else '—')}</td>"
            f"<td class='num'>{esc(s.warmup_min or '—')}</td><td class='num'>{esc(s.fatigue or '—')}</td>"
            f"<td class='num'>{len(s.drills_run)}</td><td class='num'>{s.scored_shots}</td>"
            f"<td>{esc(', '.join(s.unscored_labels) or '—')}</td></tr>" for s in d.week)
        week_table = ("<table><thead><tr><th>Session</th><th>Date</th><th>Mode</th><th>Table</th>"
                      "<th class='num'>Warm-up (min)</th><th class='num'>Fatigue /5</th>"
                      "<th class='num'>Drill instances</th><th class='num'>Scored shots</th>"
                      "<th>Ruled unscored</th></tr></thead><tbody>" + rows + "</tbody></table>")
        banner = ""
    else:
        last = d.sessions[-1] if d.sessions else None
        week_table = ""
        banner = (f'<p class="banner">No sessions in the past 7 days. Last: {esc(last.session_id)} on '
                  f'{last.date} ({(d.today - last.date).days} days ago).</p>' if last else
                  '<p class="banner">No sessions on record.</p>')

    mv_rows = []
    for m in d.movement:
        runs = ", ".join(f"<span class='mono'>{esc(run_result(sc))}</span>" for sc in m["runs"])
        kind = {"ladder": "ladder", "bu": "BU", "supplemental": "supplemental"}[m["kind"]]
        pb = (f"{fmt_num(m['prior_best'].score)}/{fmt_num(m['prior_best'].max)} "
              f"<span class='muted'>({m['prior_best'].session_id})</span>" if m["prior_best"] else "—")
        mv_rows.append(f"<tr><td class='mono'>{esc(m['drill'])}</td><td>{esc(TOPIC.get(m['drill'], ''))}</td>"
                       f"<td>{kind}</td><td>{runs}</td><td class='num'>{pb}</td>"
                       f"<td class='num'>{m['life_mean_pct'] * 100:.0f}% <span class='muted'>n={m['life_n']}</span></td></tr>")
    movement_table = ("<table><thead><tr><th>Drill</th><th>Skill</th><th>Type</th>"
                      "<th>This week, in run order</th><th class='num'>Prior lifetime best</th>"
                      "<th class='num'>Lifetime mean</th></tr></thead><tbody>"
                      + "".join(mv_rows) + "</tbody></table>") if mv_rows else ""

    panels = "".join(svg_ladder_panel(dr, ladders[dr], d.sessions, week_ids) for dr in ladder_drills)
    focus_svg = svg_focus_bars(focus_rows, 3)
    focus_table = ("<table><thead><tr><th>Drill</th><th>Exam</th><th>Skill</th><th class='num'>Lifetime mean</th>"
                   "<th class='num'>Runs</th></tr></thead><tbody>" + "".join(
                       f"<tr><td class='mono'>{esc(dr)}</td><td>{esc(e)}</td><td>{esc(TOPIC.get(dr, ''))}</td>"
                       f"<td class='num'>{p * 100:.0f}%</td><td class='num'>{n}</td></tr>"
                       for dr, e, p, n in focus_rows) + "</tbody></table>") if focus_rows else ""
    supp_table = ("<table><thead><tr><th>Session</th><th>Drill</th><th>Skill</th><th>Run</th>"
                  "<th class='num'>Score/max</th><th class='num'>%</th></tr></thead><tbody>" + "".join(
                      f"<tr class='{'wkrow' if sc.session_id in week_ids else ''}'><td class='mono'>{esc(sc.session_id)}</td>"
                      f"<td class='mono'>{esc(sc.drill)}</td><td>{esc(TOPIC.get(sc.drill, ''))}</td><td class='num'>{sc.run}</td>"
                      f"<td class='num mono'>{fmt_num(sc.score)}/{fmt_num(sc.max)}</td><td class='num'>{sc.pct * 100:.0f}%</td></tr>"
                      for sc in sorted(supp, key=lambda x: (x.date, x.drill, x.run))) + "</tbody></table>") if supp else ""
    exam_i_tile = (stat_tile("Exam I, latest complete", f"{exam_i[-1][1]:g}/100",
                             f"{exam_i[-1][0].date} · {'official' if exam_i[-1][0].official else 'practice'} · "
                             f"{len(exam_i)} measurement{'s' if len(exam_i) != 1 else ''} on record "
                             f"(Masters 50, Doctorate 70)") if exam_i else
                   stat_tile("Exam I", "—", "no complete Exam I on record"))
    hyg_html = ("<ul class='hyg'>" + "".join(f"<li><span class='flag'>⚠</span> {esc(h)}</li>" for h in d.hygiene) + "</ul>"
                if d.hygiene else "<p class='ok'>No hygiene findings.</p>")
    text_html = "".join(f"<p>{esc(line)}</p>" for line in d.text.split("\n"))

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>BU Weekly</title>
<meta name="description" content="Weekly billiards practice digest from the BU masters">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wght@500;600;700&family=Source+Sans+3:wght@400;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
:root{{color-scheme:light;
 --ground:#f4f3ed;--surface:#fdfcf8;--ink:#171a16;--ink-2:#4f544d;--muted:#868a82;
 --rule:#dedcd2;--grid:#e6e4da;--felt:#1d5c3f;--felt-ink:#f4f3ed;
 --wk:#2a78d6;--hist:#a8aaa2;--official:#eb6834;--focus:#2a78d6;
 --warn:#b26b00;--ok:#1d5c3f;--banner:#eef1ea;}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{color-scheme:dark;
 --ground:#141614;--surface:#1c1f1c;--ink:#f1f0ea;--ink-2:#c4c6bd;--muted:#8d918a;
 --rule:#2e332e;--grid:#262a26;--felt:#215a3f;--felt-ink:#eef1ea;
 --wk:#3987e5;--hist:#5a5f59;--official:#d95926;--focus:#3987e5;
 --warn:#fab219;--ok:#5fbf8a;--banner:#1f2a22;}}}}
:root[data-theme="dark"]{{color-scheme:dark;
 --ground:#141614;--surface:#1c1f1c;--ink:#f1f0ea;--ink-2:#c4c6bd;--muted:#8d918a;
 --rule:#2e332e;--grid:#262a26;--felt:#215a3f;--felt-ink:#eef1ea;
 --wk:#3987e5;--hist:#5a5f59;--official:#d95926;--focus:#3987e5;
 --warn:#fab219;--ok:#5fbf8a;--banner:#1f2a22;}}
body{{margin:0;background:var(--ground);color:var(--ink);font:16px/1.5 "Source Sans 3",system-ui,-apple-system,"Segoe UI",sans-serif}}
.wrap{{max-width:1040px;margin:0 auto;padding:0 20px 56px}}
header{{background:var(--felt);color:var(--felt-ink);padding:26px 0 22px;margin-bottom:24px}}
header .wrap{{padding-bottom:0;display:flex;flex-wrap:wrap;align-items:baseline;gap:8px 24px}}
h1{{font:700 30px/1.1 Archivo,system-ui,sans-serif;margin:0;letter-spacing:-.01em}}
.range{{font:500 15px/1.2 "IBM Plex Mono",ui-monospace,monospace;opacity:.9}}
h2{{font:600 20px/1.2 Archivo,system-ui,sans-serif;margin:34px 0 10px;text-wrap:balance}}
.eyebrow{{font:600 12px/1 Archivo,system-ui,sans-serif;letter-spacing:.08em;text-transform:uppercase;color:var(--felt);margin:0 0 6px}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:0 0 6px}}
.tile{{background:var(--surface);border:1px solid var(--rule);border-radius:6px;padding:12px 14px}}
.tlabel{{font-size:13px;color:var(--ink-2)}}.tvalue{{font:600 30px/1.15 Archivo,system-ui,sans-serif;margin-top:2px}}
.tsub{{font-size:12.5px;color:var(--muted);margin-top:4px}}
.digest{{background:var(--surface);border-left:3px solid var(--felt);padding:10px 16px;margin:16px 0 0}}
.digest p{{margin:6px 0;font-size:15px}}
table{{border-collapse:collapse;width:100%;background:var(--surface);font-size:14.5px}}
th,td{{text-align:left;padding:7px 10px;border-bottom:1px solid var(--rule);vertical-align:top}}
th{{font:600 12px/1.3 Archivo,system-ui,sans-serif;letter-spacing:.04em;text-transform:uppercase;color:var(--ink-2)}}
td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums}}
.mono{{font-family:"IBM Plex Mono",ui-monospace,monospace;font-size:13.5px}}
.muted{{color:var(--muted)}}.wkrow td{{background:color-mix(in srgb,var(--wk) 8%,var(--surface))}}
.scroll{{overflow-x:auto}}
.legend{{display:flex;gap:18px;font-size:13px;color:var(--ink-2);margin:6px 0 10px;flex-wrap:wrap}}
.legend i{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:-1px}}
.grid-panels{{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:10px}}
svg.panel{{width:100%;height:auto;background:var(--surface);border:1px solid var(--rule);border-radius:6px}}
svg.bars{{width:100%;max-width:680px;height:auto;background:var(--surface);border:1px solid var(--rule);border-radius:6px}}
svg text{{font:12px "Source Sans 3",system-ui,sans-serif;fill:var(--ink-2)}}
.ptitle{{font:600 13px Archivo,system-ui,sans-serif;fill:var(--ink)}}.pmuted{{fill:var(--muted);font-weight:400}}
.tick{{fill:var(--muted);font-size:11px;font-variant-numeric:tabular-nums}}.lbl{{fill:var(--ink)}}.val{{fill:var(--ink-2);font-variant-numeric:tabular-nums}}
.grid{{stroke:var(--grid);stroke-width:1}}
.stem{{stroke-width:2;stroke-linecap:round}}.stem.wk{{stroke:var(--wk)}}.stem.hist{{stroke:var(--hist)}}
.dot{{stroke:var(--surface);stroke-width:2}}.dot.wk{{fill:var(--wk)}}.dot.hist{{fill:var(--hist)}}
.start{{fill:var(--surface);stroke-width:2}}.start.wk{{stroke:var(--wk)}}.start.hist{{stroke:var(--hist)}}
.bar.focus,.bar.wk{{fill:var(--wk)}}.bar.hist{{fill:var(--hist)}}.bar.official{{fill:var(--official)}}
.banner{{background:var(--banner);border:1px solid var(--rule);border-radius:6px;padding:12px 16px;font-weight:600}}
.hyg{{margin:0;padding-left:0;list-style:none}}.hyg li{{padding:6px 0;border-bottom:1px solid var(--rule)}}
.flag{{color:var(--warn);margin-right:6px}}.ok{{color:var(--ok);font-weight:600}}
.band{{fill:var(--wk);opacity:.14}}.refline{{stroke:var(--wk);stroke-width:1.5;stroke-dasharray:5 3}}
.whisker{{stroke:var(--wk);stroke-width:1.5}}
.fm-s{{fill:var(--ok)}}.fm-p{{fill:var(--official)}}.fm-x{{fill:var(--warn)}}.fm-f{{fill:var(--hist)}}
.note{{font-size:13px;color:var(--muted);margin:6px 0 0}}
article.plan{{background:var(--surface);border:1px solid var(--rule);border-radius:6px;padding:12px 16px;margin:12px 0}}
article.plan h3{{font:600 17px/1.2 Archivo,system-ui,sans-serif;margin:0 0 4px}}
.res{{margin:0 0 8px;font-size:14.5px}}.plbl,.cuelbl{{font:600 11.5px/1 Archivo,system-ui,sans-serif;letter-spacing:.07em;text-transform:uppercase;color:var(--ok);margin:4px 0 6px}}
.pcols{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:8px 22px}}
ul.vid{{margin:0;padding-left:18px;font-size:14.5px}}ul.vid li{{margin:0 0 8px}}
.thin{{color:var(--warn);font-weight:600}}
.cue{{border-left:3px solid var(--wk);padding:6px 10px;font-weight:600;background:color-mix(in srgb,var(--wk) 8%,var(--surface))}}
.why{{font-size:14px;color:var(--ink-2);margin:6px 0}}
table.tst{{font-size:13.5px;margin-top:4px}}table.tst td{{padding:4px 8px}}
footer{{margin-top:40px;font-size:12.5px;color:var(--muted);border-top:1px solid var(--rule);padding-top:10px}}
{MEDIA_CSS}{(media or dict()).get('css', '')}</style>
</head><body>
<header><div class="wrap"><h1>BU Weekly</h1><div class="range">{esc(rng)}</div></div></header>
<div class="wrap">
{banner}
<div class="tiles">
{stat_tile("Sessions this week", str(len(d.week)), f"{len(d.sessions)} lifetime")}
{stat_tile("Scored shots this week", str(week_shots), "sum of n_shots; unscored instances add none")}
{stat_tile("Drill instances this week", str(week_inst), "repeat runs counted separately")}
{stat_tile("Practice sessions since official", str(d.practice_since_official), since_txt + (" · consider an assessment" if d.practice_since_official >= 5 else ""))}
{exam_i_tile}
</div>
<div class="digest">{text_html}</div>

<h2>Week</h2>
<div class="scroll">{week_table or '<p class="muted">No sessions in the window.</p>'}</div>

<h2>Movement</h2>
<p class="note">Ladder panels show every run on record as start (hollow) → final (filled); this week in blue, earlier in gray. These are single-ladder outcomes, not frontier estimates — the frontier fits live in the weakness report.</p>
<div class="legend"><span><i style="background:var(--wk)"></i>this week</span><span><i style="background:var(--hist)"></i>earlier sessions</span></div>
<div class="grid-panels">{panels or '<p class="muted">No ladder drills on record.</p>'}</div>
{f'<p class="note">{esc(single_note)}</p>' if single_note else ''}
<div class="scroll" style="margin-top:14px">{movement_table or '<p class="muted">No drills played this week.</p>'}</div>
{render_plan(d, plan, analysis, media)}

<h2>Focus</h2>
<p class="note">BU exam drills (Exams I–VIII) by lifetime mean score/max, worst first; the three lowest are highlighted. {'SFBA focus comes from the frontier fits — run the full weakness report in the BU project chat.' if d.sfba_line else ''}</p>
{focus_svg}
<div class="scroll" style="margin-top:12px">{focus_table}</div>
{render_analysis(analysis)}
<h2>Supplemental drills</h2>
<p class="note">Clinic run-outs, S3B, GH9, V156, V162 — outside the BU rating. Max can differ between runs (GH9's handicap); each run shows its own max. This week's rows are tinted.</p>
<div class="scroll">{supp_table or '<p class="muted">None on record.</p>'}</div>

<h2>Cadence</h2>
<p class="note">Scored shots per session; official sessions in orange when present.</p>
<div class="legend"><span><i style="background:var(--wk)"></i>this week</span><span><i style="background:var(--hist)"></i>earlier</span><span><i style="background:var(--official)"></i>official exam</span></div>
{svg_cadence(d.sessions, week_ids)}

<h2>Hygiene</h2>
{hyg_html}

<footer>{esc(provenance)} · Read-only digest: every figure is copied or aggregated from the two masters; nothing is re-derived from shots or read from prose. Pictures and chart values in the skill plan come from the media feed of the stroke video analysis. Movement and focus are descriptive — {len(d.sessions)} lifetime sessions is too few for trends.</footer>
</div>
</body></html>
"""


# --------------------------------------------------------------------------
# media: set-up diagrams, annotated stills and chart data per drill
# --------------------------------------------------------------------------
#
# The media feed (media.json, weekly-report/media/, written
# by weekly-report/build_media.py) names pictures that lie beside it and holds
# the values behind each chart. This script embeds the pictures in the page as
# data URIs, so the page stays one self-contained file, and draws the charts as
# inline SVG. It computes nothing from them: every value drawn is in the feed.

_MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
         ".webp": "image/webp", ".gif": "image/gif"}


def load_media(path: str) -> dict:
    """Read the media feed and embed every picture it names."""
    import base64
    import json
    import os
    with open(path, encoding="utf-8") as fh:
        media = json.load(fh)
    base = os.path.dirname(os.path.abspath(path))
    problems: list[str] = []
    if media.get("schema") != 1:
        problems.append(f"media feed schema {media.get('schema')!r} is not 1")

    def embed(im: dict | None) -> None:
        if not im or "file" not in im:
            return
        ext = os.path.splitext(im["file"])[1].lower()
        try:
            with open(os.path.join(base, im["file"]), "rb") as fh:
                raw = fh.read()
        except OSError:
            problems.append(f"media feed: picture {im['file']} is missing")
            return
        if ext not in _MIME:
            problems.append(f"media feed: picture {im['file']} has an unknown type")
            return
        im["src"] = f"data:{_MIME[ext]};base64,{base64.b64encode(raw).decode('ascii')}"

    for entry in media.get("drills", {}).values():
        embed(entry.get("diagram"))
        for b in entry.get("blocks", []):
            for im in b.get("images", []):
                embed(im)
    media["problems"] = problems
    return media


def _img(im: dict, cls: str = "") -> str:
    """One embedded picture as a zoom button; empty when the file was missing."""
    if not im or not im.get("src"):
        return ""
    wh = (f' width="{int(im["w"])}" height="{int(im["h"])}"' if im.get("w") and im.get("h") else "")
    return (f'<button type="button" class="zoom {cls}" data-zoom aria-label="Enlarge: {esc(im.get("alt", ""))}">'
            f'<img src="{im["src"]}" alt="{esc(im.get("alt", ""))}"{wh} loading="lazy" decoding="async"></button>')


def _tip_text(mm: float, tip_mm: float) -> str:
    """A length as tip widths: two decimals under a quarter tip, one above."""
    t = mm / tip_mm
    return f"{t:.2f}" if abs(t) < 0.245 else f"{t:.1f}"


def _tip_both(mm: float, tip_mm: float | None) -> str:
    return f"{_tip_text(mm, tip_mm)} tip ({mm:.1f} mm)" if tip_mm else f"{mm:g} mm"


_HALVES = {0.5: "½", 1.0: "1", 1.5: "1½", 2.0: "2", 2.5: "2½", 3.0: "3"}


def _tick_label(v: float, c: dict, both: bool = False) -> str:
    if abs(v) < 1e-9:
        return c.get("zero", "0")
    word = c.get("pos", "") if v > 0 else c.get("neg", "")
    if both and c.get("tip_mm"):
        return f"{_tip_both(abs(v), c['tip_mm'])} {word}".strip()
    return f"{abs(v):g} {word}".strip()


def svg_ladder_scatter(c: dict) -> str:
    """Height at the hit against ladder position: one dot per shot, the good
    shots' mean per position, the trend, the scatter band and the window."""
    pts = c.get("points", [])
    if not pts:
        return ""
    target = {int(k): float(v) for k, v in c.get("target", {}).items()}
    positions = list(range(min(p["pos"] for p in pts), max(p["pos"] for p in pts) + 1))
    sd, win = float(c.get("sd", 0)), float(c.get("window", 0))
    tip_mm = c.get("tip_mm")
    w, h, ml, mr, mt, mb = 720, 400, 58, 50 if tip_mm else 14, 14, 46
    pw, ph = w - ml - mr, h - mt - mb
    slot = pw / len(positions)
    ymax = 2 * math.ceil((max([p["h"] for p in pts] + [t + win for t in target.values()]) + 0.5) / 2)

    def x(pos: float) -> float:
        return ml + (pos - positions[0] + 0.5) * slot

    def y(v: float) -> float:
        return mt + clampf(v, 0, ymax) / ymax * ph

    out = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="{esc(c.get("title", ""))}">']
    for v in range(0, int(ymax) + 1, 2):
        out.append(f'<line x1="{ml}" x2="{w - mr}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>'
                   f'<text x="{ml - 8}" y="{y(v) + 4:.1f}" class="tick" text-anchor="end">'
                   f'{"centre" if v == 0 else v}</text>')
    if tip_mm:
        for k, name in _HALVES.items():
            if k * tip_mm <= ymax:
                yt = y(k * tip_mm)
                out.append(f'<line x1="{w - mr}" x2="{w - mr + 6}" y1="{yt:.1f}" y2="{yt:.1f}" class="tipt"/>'
                           f'<text x="{w - mr + 9}" y="{yt + 4:.1f}" class="tick">{name} tip</text>')
    for p in positions:
        if p in target:
            t, bw = target[p], slot * 0.84
            if sd:
                out.append(f'<rect x="{x(p) - bw / 2:.1f}" y="{y(t - sd):.1f}" width="{bw:.1f}" '
                           f'height="{y(t + sd) - y(t - sd):.1f}" rx="3" class="cband"><title>position {p}: '
                           f'target {_tip_both(t, tip_mm)}, scatter ±{sd:g} mm</title></rect>')
            if win:
                out.append(f'<rect x="{x(p) - bw / 2:.1f}" y="{y(t - win):.1f}" width="{bw:.1f}" '
                           f'height="{y(t + win) - y(t - win):.1f}" rx="3" class="cwin"/>')
            out.append(f'<line x1="{x(p) - bw / 2:.1f}" x2="{x(p) + bw / 2:.1f}" y1="{y(t):.1f}" '
                       f'y2="{y(t):.1f}" class="ctarget"/>')
        out.append(f'<text x="{x(p):.1f}" y="{h - mb + 18}" class="tick cx" text-anchor="middle">{p}</text>')
    fit = c.get("fit")
    if fit:
        a, b = float(fit["from"]), float(fit["to"])
        ya, yb = fit["intercept"] + fit["slope"] * a, fit["intercept"] + fit["slope"] * b
        out.append(f'<line x1="{x(a):.1f}" x2="{x(b):.1f}" y1="{y(ya):.1f}" y2="{y(yb):.1f}" class="cfit"/>')
    by: dict[int, list[dict]] = defaultdict(list)
    for p in pts:
        by[p["pos"]].append(p)
    for pos, group in by.items():
        group.sort(key=lambda q: (q.get("run", 0), q.get("n", 0)))
        step = min(12.0, slot * 0.72 / max(len(group), 1))
        for i, q in enumerate(group):
            px = x(pos) + (i - (len(group) - 1) / 2) * step
            tip = (f'run {q.get("run", "?")} shot {q.get("n", "?")}, position {pos}: {_tip_both(q["h"], tip_mm)} below centre, '
                   f'{"good" if q["good"] else "not good"}{" (" + esc(q["dir"]) + ")" if q.get("dir") else ""}'
                   f'{", " + format(q["v"], "g") + " m/s" if q.get("v") else ""}')
            cls = "pgood" if q["good"] else "pbad"
            py = y(q["h"])
            if q.get("late"):
                out.append(f'<rect x="{px - 4.5:.1f}" y="{py - 4.5:.1f}" width="9" height="9" class="{cls}">'
                           f'<title>{tip}</title></rect>')
            else:
                out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5" class="{cls}"><title>{tip}</title></circle>')
    out.append(f'<text x="{ml + pw / 2:.1f}" y="{h - 8}" class="axl" text-anchor="middle">{esc(c.get("x_label", ""))}</text>'
               f'<text transform="translate(14 {mt + ph / 2:.1f}) rotate(-90)" class="axl" text-anchor="middle">'
               f'{esc(c.get("y_label", ""))}</text></svg>')
    lg = c.get("legend", {})
    legend = ('<div class="legend">'
              + (f'<span><i class="k-good"></i>{esc(lg["good"])}</span>' if lg.get("good") else "")
              + (f'<span><i class="k-bad"></i>{esc(lg["bad"])}</span>' if lg.get("bad") else "")
              + (f'<span><i class="k-late"></i>{esc(lg["late"])}</span>'
                 if lg.get("late") and any(q.get("late") for q in pts) else "")
              + (f'<span><i class="k-target"></i>{esc(lg["target"])}</span>' if lg.get("target") else "")
              + (f'<span><i class="k-fit"></i>{esc(lg["fit"])}</span>' if lg.get("fit") and fit else "")
              + (f'<span><i class="k-win"></i>{esc(lg["window"])}</span>' if lg.get("window") and win else "")
              + (f'<span><i class="k-band"></i>{esc(lg["sd"])}</span>' if lg.get("sd") and sd else "")
              + '</div>')
    return legend + '<div class="scroll">' + "".join(out) + '</div>'


def svg_dumbbell(c: dict) -> str:
    """One row per shot: open marker at the set position, filled marker at
    contact, joined by a line; rows are grouped and coloured by result."""
    groups = [g for g in c.get("groups", []) if g.get("rows")]
    if not groups:
        return ""
    lo, hi = float(c["lo"]), float(c["hi"])
    w, ml, mr, mt, rowh, gh = 720, 150, 22, 30, 21, 26
    n_rows = sum(len(g["rows"]) for g in groups)
    n_heads = sum(1 for g in groups if g.get("label"))
    ph = n_rows * rowh + n_heads * gh + 6
    tip_mm = c.get("tip_mm")
    h = mt + ph + (46 if tip_mm else 30)
    pw = w - ml - mr

    def x(v: float) -> float:
        return ml + (clampf(v, lo, hi) - lo) / (hi - lo) * pw

    step = 2 if hi - lo <= 24 else 5
    out = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="{esc(c.get("title", ""))}">']
    band = c.get("band")
    if band:
        out.append(f'<rect x="{x(band["lo"]):.1f}" y="{mt}" width="{x(band["hi"]) - x(band["lo"]):.1f}" '
                   f'height="{ph}" class="cwin"><title>{esc(band.get("label", ""))}</title></rect>')
    v = math.ceil(lo / step) * step
    while v <= hi + 1e-9:
        out.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{mt}" y2="{mt + ph}" '
                   f'class="{"czero" if abs(v) < 1e-9 else "grid"}"/>'
                   f'<text x="{x(v):.1f}" y="{mt - 9}" class="tick" text-anchor="middle">{esc(_tick_label(v, c))}</text>')
        v += step
    if tip_mm:
        k = math.ceil(lo / tip_mm * 2) / 2
        while k * tip_mm <= hi + 1e-9:
            name = "0" if k == 0 else ("−" if k < 0 else "") + _HALVES.get(abs(k), f"{abs(k):g}")
            out.append(f'<line x1="{x(k * tip_mm):.1f}" x2="{x(k * tip_mm):.1f}" y1="{mt + ph}" y2="{mt + ph + 6}" class="tipt"/>'
                       f'<text x="{x(k * tip_mm):.1f}" y="{mt + ph + 19}" class="tick" text-anchor="middle">'
                       f'{name}{" tip" if abs(k) == 1 else ""}</text>')
            k += 0.5
    yy = mt + 4
    for g in groups:
        if g.get("label"):
            out.append(f'<text x="8" y="{yy + 17}" class="ptitle">{esc(g["label"])}</text>')
            yy += gh
        for r in g["rows"]:
            cy = yy + rowh / 2
            cat = "good" if r.get("cat") == "good" else "bad"
            a, b = r.get("a"), r.get("b")
            tip = (f'{esc(r["label"])}: set {_tick_label(a, c, True) if a is not None else "not measured"}, '
                   f'contact {_tick_label(b, c, True) if b is not None else "not trusted"}')
            out.append(f'<g class="d{cat}"><title>{tip}</title>'
                       f'<text x="{ml - 12}" y="{cy + 4:.1f}" class="rlbl" text-anchor="end">{esc(r["label"])}</text>')
            if a is not None and b is not None:
                out.append(f'<line x1="{x(a):.1f}" x2="{x(b):.1f}" y1="{cy:.1f}" y2="{cy:.1f}" class="dline"/>')
            if a is not None:
                out.append(f'<circle cx="{x(a):.1f}" cy="{cy:.1f}" r="4.5" class="dset"/>')
            if b is not None:
                out.append(f'<circle cx="{x(b):.1f}" cy="{cy:.1f}" r="5" class="dhit"/>')
            out.append('</g>')
            yy += rowh
    out.append(f'<text x="{ml + pw / 2:.1f}" y="{h - 8}" class="axl" text-anchor="middle">{esc(c.get("x_label", ""))}</text></svg>')
    lg = c.get("legend", {})
    legend = ('<div class="legend">'
              + (f'<span><i class="k-set"></i>{esc(lg["a"])}</span>' if lg.get("a") else "")
              + (f'<span><i class="k-hit"></i>{esc(lg["b"])}</span>' if lg.get("b") else "")
              + (f'<span><i class="k-good"></i>{esc(lg["good"])}</span>' if lg.get("good") else "")
              + (f'<span><i class="k-badfill"></i>{esc(lg["bad"])}</span>' if lg.get("bad") else "")
              + (f'<span><i class="k-win"></i>{esc(band["label"])}</span>' if band and band.get("label") else "")
              + '</div>')
    return legend + '<div class="scroll">' + "".join(out) + '</div>'


CHARTS = {"ladder_scatter": svg_ladder_scatter, "dumbbell": svg_dumbbell}


def render_block(b: dict) -> str:
    """One media block of a drill card: a chart or a set of stills."""
    cap = f'<figcaption>{esc(b["caption"])}</figcaption>' if b.get("caption") else ""
    if b.get("kind") == "html":  # ready-made markup from the feed's builder (cue-ball face diagrams)
        return f'<figure class="blk faces">{b.get("html", "")}{cap}</figure>' if b.get("html") else ""
    if b.get("kind") == "chart":
        c = b.get("chart", {})
        body = CHARTS.get(c.get("type"), lambda _c: "")(c)
        if not body:
            return ""
        return (f'<figure class="blk chartblk"><div class="ctitle">{esc(c.get("title", ""))}</div>'
                f'{body}{cap}</figure>')
    shots = []
    for im in b.get("images", []):
        pic = _img(im)
        if not pic:
            continue
        tone = im.get("tone") if im.get("tone") in ("good", "bad") else ""
        chip = (f'<span class="chip {tone}">{"✓ " if tone == "good" else "✗ " if tone == "bad" else ""}'
                f'{esc(im["label"])}</span>' if im.get("label") else "")
        shots.append(f'<div class="shot {tone}">{pic}{chip}</div>')
    if not shots:
        return ""
    layout = b.get("layout") if b.get("layout") in ("pair", "row", "strip", "wide") else "row"
    return f'<figure class="blk imgs {layout}"><div class="imgrow">{"".join(shots)}</div>{cap}</figure>'


MEDIA_CSS = """
.tipt{stroke:var(--muted);stroke-width:1}
.jump{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0 0;font-size:14px}
.jump a{color:var(--ink);text-decoration:none;border:1px solid var(--rule);border-radius:999px;padding:3px 12px;background:var(--surface)}
.jump a:hover{border-color:var(--felt)}
article.plan{padding:16px 18px 18px;margin:16px 0;scroll-margin-top:12px}
article.plan h3{font-size:20px}
.ptop{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,6fr);gap:14px 24px;align-items:start;margin:10px 0 6px}
.ptop.nodgm{grid-template-columns:1fr}
figure{margin:0}
figcaption{font-size:13.5px;line-height:1.45;color:var(--ink-2);margin-top:8px;max-width:105ch;text-wrap:pretty}
.dgm figcaption{color:var(--muted);font-size:12.5px;margin-top:4px}
button.zoom{all:unset;display:block;cursor:zoom-in;width:100%;border-radius:5px;overflow:hidden;line-height:0;background:var(--grid)}
button.zoom:focus-visible{outline:2px solid var(--wk);outline-offset:2px}
button.zoom img{display:block;width:100%;height:auto}
.dgm button.zoom{border:1px solid var(--rule);background:#fff}
.vhead{margin-top:16px;padding-top:12px;border-top:1px solid var(--rule)}
.vsec{margin:0 0 20px}.vsec+.vsec{padding-top:14px;border-top:1px dashed var(--rule)}
.vmeta{font-size:13px;color:var(--ink-2);margin:0 0 4px}
.vfind{font-size:15px;margin:0 0 12px;max-width:100ch;text-wrap:pretty}
.pend{font-size:14px;margin:0}
.blk{margin:0 0 18px}
.ctitle{font:600 14.5px/1.3 Archivo,system-ui,sans-serif;margin:0 0 4px}
svg.chart{display:block;width:100%;min-width:560px;height:auto;background:var(--surface);border:1px solid var(--rule);border-radius:6px}
.chartblk .legend{margin:2px 0 8px;gap:6px 16px}
.axl{fill:var(--ink-2);font-size:12px}.rlbl{fill:var(--ink-2);font-size:12px}.cx{font-size:13px;fill:var(--ink)}
.cband{fill:var(--wk);opacity:.12}.cwin{fill:var(--wk);opacity:.26}
.ctarget{stroke:var(--ink);stroke-width:2.5;stroke-linecap:round}
.cfit{stroke:var(--ink-2);stroke-width:1.5;stroke-dasharray:6 4}
.czero{stroke:var(--muted);stroke-width:1.2}
.pgood{fill:var(--wk);stroke:var(--surface);stroke-width:1.5}
.pbad{fill:var(--surface);stroke:var(--official);stroke-width:2.2}
.dgood .dline{stroke:var(--wk)}.dbad .dline{stroke:var(--official)}.dline{stroke-width:2.2;stroke-linecap:round;opacity:.75}
.dgood .dhit{fill:var(--wk)}.dbad .dhit{fill:var(--official)}.dhit{stroke:var(--surface);stroke-width:1.2}
.dset{fill:var(--surface);stroke-width:2}.dgood .dset{stroke:var(--wk)}.dbad .dset{stroke:var(--official)}
.dgood .rlbl{fill:var(--ink);font-weight:600}
.legend i.k-good{background:var(--wk)}.legend i.k-badfill{background:var(--official)}
.legend i.k-bad{background:var(--surface);box-shadow:inset 0 0 0 2px var(--official)}
.legend i.k-set{background:var(--surface);box-shadow:inset 0 0 0 2px var(--ink-2)}.legend i.k-hit{background:var(--ink-2)}
.legend i.k-late{border-radius:1px;background:var(--ink-2)}
.legend i.k-target{width:16px;height:3px;border-radius:2px;background:var(--ink);vertical-align:3px}
.legend i.k-fit{width:16px;height:0;border-radius:0;border-top:2px dashed var(--ink-2);vertical-align:3px}
.legend i.k-win{width:14px;border-radius:2px;background:color-mix(in srgb,var(--wk) 38%,var(--surface))}
.legend i.k-band{width:14px;border-radius:2px;background:color-mix(in srgb,var(--wk) 14%,var(--surface))}
.imgrow{display:grid;gap:10px}
.imgs.pair .imgrow{grid-template-columns:repeat(2,minmax(0,1fr))}
.imgs.row .imgrow{grid-template-columns:repeat(3,minmax(0,1fr))}
.imgs.strip .imgrow,.imgs.wide .imgrow{display:flex;overflow-x:auto;scroll-snap-type:x mandatory;padding-bottom:6px}
.imgs.strip .shot{flex:0 0 min(78%,440px);scroll-snap-align:start;min-width:0}
.imgs.wide .shot{flex:0 0 auto;width:max(100%,900px);min-width:0}
.shot{position:relative;min-width:0}
.shot.good button.zoom{box-shadow:0 0 0 2px var(--wk)}.shot.bad button.zoom{box-shadow:0 0 0 2px var(--official)}
.chip{display:inline-block;margin-top:6px;font:600 12.5px/1.2 Archivo,system-ui,sans-serif;color:var(--ink-2)}
.chip.good{color:var(--wk)}.chip.bad{color:var(--official)}
.minis{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:12px;margin-top:8px}
.mini{background:var(--surface);border:1px solid var(--rule);border-radius:6px;padding:10px}
.mini button.zoom{background:#fff;border:1px solid var(--rule);aspect-ratio:16/10}
.mini button.zoom img{width:100%;height:100%;object-fit:contain}
.mini h4{font:600 14.5px/1.25 Archivo,system-ui,sans-serif;margin:8px 0 2px}.mini p{margin:0}
dialog#lb{border:0;padding:12px;border-radius:8px;background:var(--surface);color:var(--ink);max-width:min(96vw,1500px);max-height:94vh;overflow:auto}
dialog#lb::backdrop{background:rgba(0,0,0,.78)}
dialog#lb img{display:block;max-width:100%;height:auto;margin:0 auto;cursor:zoom-out}
dialog#lb p{font-size:13.5px;color:var(--ink-2);margin:8px 0}
dialog#lb button{font:600 14px Archivo,system-ui,sans-serif;padding:6px 16px;border-radius:5px;border:1px solid var(--rule);background:var(--ground);color:var(--ink);cursor:pointer}
@media (max-width:640px){.ptop{grid-template-columns:1fr}
 .imgs.row .imgrow{display:flex;overflow-x:auto;scroll-snap-type:x mandatory;padding-bottom:6px}
 .imgs.row .shot{flex:0 0 82%;scroll-snap-align:start}
 .imgs.pair .imgrow{grid-template-columns:1fr}}
"""

LIGHTBOX = """<dialog id="lb" aria-label="Enlarged picture"><img alt=""><p></p><button type="button">Close</button></dialog>
<script>
(function(){var lb=document.getElementById('lb');if(!lb||!lb.showModal)return;
var im=lb.querySelector('img'),tx=lb.querySelector('p');
document.addEventListener('click',function(e){var b=e.target.closest&&e.target.closest('[data-zoom]');
if(b){var s=b.querySelector('img');im.src=s.src;im.alt=s.alt;tx.textContent=s.alt;lb.showModal();return;}
if(lb.open&&(e.target===lb||e.target.tagName==='BUTTON'&&lb.contains(e.target)||e.target===im))lb.close();});})();
</script>"""


# --------------------------------------------------------------------------
# skill plan: stroke video findings + one cue + its test, per drill
# --------------------------------------------------------------------------
#
# The plan feed (bu_skill_plan.json, skill-plan/) is
# written by the threads that read the stroke video and coach the drills.
# This script copies its prose; the only numbers it adds come from the
# masters: this week's runs, and the cue's test (runs from cue_from_session
# on against the runs before it). Nothing is read from session notes.

PLAN_THIN_SHOTS = 30        # video findings on fewer shots are read as leads
PLAN_TEXT_WORDS = 250       # the whole stdout digest stays within this


def _sid_num(sid: str) -> int | None:
    m = re.fullmatch(r"S(\d+)", (sid or "").strip())
    return int(m.group(1)) if m else None


def plan_index(plan: dict | None) -> tuple[dict[str, dict], list[str]]:
    """Validate the feed; return entries by drill code and any problems."""
    if not plan:
        return {}, []
    out: dict[str, dict] = {}
    problems: list[str] = []
    if plan.get("schema") != 1:
        problems.append(f"plan feed schema {plan.get('schema')!r} is not 1")
    for i, e in enumerate(plan.get("drills", []), 1):
        code = str(e.get("drill", "")).strip()
        if not code:
            problems.append(f"plan feed entry {i} has no drill code")
            continue
        if code in out:
            problems.append(f"plan feed lists {code} twice; the first entry is used")
            continue
        if e.get("cue") and not e.get("test"):
            problems.append(f"plan feed {code}: a cue with no test")
        if e.get("cue") and _sid_num(e.get("cue_from_session", "")) is None:
            problems.append(f"plan feed {code}: cue_from_session missing or not S<nnn>")
        for v in e.get("video", []):
            if not isinstance(v.get("shots"), int) or not v.get("finding"):
                problems.append(f"plan feed {code}: a video finding without shots or text")
        out[code] = e
    return out, problems


def plan_test_status(entry: dict, scores: list[Score]) -> dict | None:
    """Runs of the drill before and from the cue's first session (masters only)."""
    start = _sid_num(entry.get("cue_from_session", ""))
    if not entry.get("cue") or start is None:
        return None
    runs = [sc for sc in scores if sc.drill == entry["drill"]
            and _sid_num(sc.session_id) is not None]
    before = [sc for sc in runs if _sid_num(sc.session_id) < start]
    after = [sc for sc in runs if _sid_num(sc.session_id) >= start]

    def agg(rs: list[Score]) -> dict:
        return {"runs": len(rs), "shots": sum(r.n_shots for r in rs),
                "mean_pct": (sum(r.pct for r in rs) / len(rs)) if rs else None}
    need = int(entry.get("judge_after_shots") or 0)
    a = agg(after)
    state = ("not run yet" if not after else
             "too few shots to judge" if a["shots"] < need else "ready to judge")
    return {"before": agg(before), "after": a, "need": need, "state": state}


def _drill_name(code: str, entry: dict | None) -> str:
    skill = (entry or {}).get("skill") or TOPIC.get(code, "")
    return f"{code}, {skill}" if skill else code


def plan_text_line(d: Digest, plan_by: dict[str, dict], scores: list[Score],
                   budget: int) -> str:
    """One PLAN line for stdout, trimmed to the word budget (may be empty)."""
    if not plan_by or budget <= 3:
        return ""
    week_drills = [m["drill"] for m in d.movement]
    order = ([c for c in week_drills if c in plan_by]
             + [c for c in plan_by if c not in week_drills])
    items: list[str] = []
    for code in order:
        e = plan_by[code]
        if e.get("cue"):
            st = plan_test_status(e, scores)
            tail = (f"test from {e['cue_from_session']}, {st['state']}" if st else "")
            items.append(f"{_drill_name(code, e)}: {e['cue'].rstrip('.')} ({tail})")
        elif e.get("video_pending"):
            items.append(f"{_drill_name(code, e)}: no cue yet, new video unread")
    line = "PLAN - "
    used = len(line.split())
    kept: list[str] = []
    for it in items:
        n = len(it.split())
        if used + n > budget:
            break
        kept.append(it)
        used += n
    if not kept:
        short = "PLAN - see the page."
        return short if len(short.split()) <= budget else ""
    return line + "; ".join(kept) + "."


_MM_NUM = r"\d+(?:\.\d+)?"
_MM_RE = re.compile(rf"(?<![\d.])(?<!tip \()({_MM_NUM}(?:(?:, | to | and | then | ± ){_MM_NUM})*) mm\b")
TIP_ADDRESS_MAX_MM = 15.5  # lengths under this are tip address on the ball; travel and bridge are longer


def tipify_text(text: str, tip_mm: float) -> str:
    """'8.7 mm' -> '0.7 tip (8.7 mm)' for tip-address lengths; longer lengths stay in mm."""
    def sub(m: re.Match) -> str:
        if max(float(n) for n in re.findall(_MM_NUM, m.group(1))) >= TIP_ADDRESS_MAX_MM:
            return m.group(0)
        tips = re.sub(_MM_NUM, lambda n: _tip_text(float(n.group()), tip_mm), m.group(1))
        if m.start() and m.string[m.start() - 1] == "(":  # already inside brackets
            return f"{tips} tip, {m.group(1)} mm"
        return f"{tips} tip ({m.group(1)} mm)"
    return _MM_RE.sub(sub, text)


def _tipify_deep(x, tip_mm: float):
    if isinstance(x, str):
        return tipify_text(x, tip_mm)
    if isinstance(x, list):
        return [_tipify_deep(v, tip_mm) for v in x]
    if isinstance(x, dict):
        return {k: _tipify_deep(v, tip_mm) for k, v in x.items()}
    return x


def render_plan(d: Digest, plan: dict | None, analysis: dict | None,
                media: dict | None = None) -> str:
    """Skill plan section: one card per drill with a plan, then the rest.

    With a media feed each card also carries the drill's set-up diagram and,
    under each video finding, the charts and annotated stills filed under
    that finding's date.
    """
    if plan and (media or {}).get("tip_mm"):
        plan = _tipify_deep(plan, float(media["tip_mm"]))
    plan_by, problems = plan_index(plan)
    scores = [sc for s in d.sessions for sc in s.scores]
    resources = {f.get("exam_drill"): f.get("resources")
                 for f in (analysis or {}).get("families", [])
                 if f.get("exam_drill") and not f.get("unreliable")}
    if not plan:
        return ('<h2>Skill plan</h2><p class="muted">No plan feed supplied '
                '(skill-plan/bu_skill_plan.json): stroke video findings and '
                'cues are not on this page.</p>')
    mdrills = (media or {}).get("drills", {})
    problems = problems + list((media or {}).get("problems", []))
    week_runs = {m["drill"]: m["runs"] for m in d.movement}
    life = defaultdict(list)
    for sc in scores:
        life[sc.drill].append(sc)
    order = ([m["drill"] for m in d.movement if m["drill"] in plan_by]
             + [c for c in plan_by if c not in week_runs])
    cards = []
    for code in order:
        e = plan_by[code]
        md = mdrills.get(code, {})
        blocks = list(md.get("blocks", []))
        wk = week_runs.get(code, [])
        lf = life.get(code, [])
        res_line = (f"<span class='mono'>{', '.join(esc(run_result(sc)) for sc in wk)}</span>"
                    if wk else "<span class='muted'>not played this week</span>")
        life_line = (f"lifetime mean {sum(x.pct for x in lf) / len(lf) * 100:.0f}% over "
                     f"{len(lf)} runs" if lf else "no runs on record")
        vids = []
        used: set[int] = set()
        for v in sorted(e.get("video", []), key=lambda v: v.get("date", ""), reverse=True):
            thin = v.get("shots", 0) < PLAN_THIN_SHOTS
            where = (f"inside {esc(code)}, {esc(v['session'])}" if v.get("inside_drill")
                     else "separate filming")
            mine = [i for i, b in enumerate(blocks) if b.get("date") == v.get("date") and i not in used]
            used.update(mine)
            vids.append(
                f"<section class='vsec'><p class='vmeta'><span class='mono'>{esc(v.get('date', ''))}</span> · {where} · "
                f"{v.get('shots', '?')} shots · {esc(v.get('camera', ''))}"
                + (" · <span class='thin'>thin n: a lead, not a result</span>" if thin else "")
                + f"</p><p class='vfind'>{esc(v['finding'])}</p>"
                + "".join(render_block(blocks[i]) for i in mine) + "</section>")
        rest_blocks = "".join(render_block(b) for i, b in enumerate(blocks) if i not in used)
        if rest_blocks:
            vids.append(f"<section class='vsec'>{rest_blocks}</section>")
        if e.get("video_pending"):
            vids.append(f"<p class='muted pend'>Filmed, not read yet: {esc(e['video_pending'])}</p>")
        vid_html = "".join(vids) if vids else "<p class='muted'>Not filmed yet.</p>"
        if e.get("cue"):
            st = plan_test_status(e, scores)
            b, a = st["before"], st["after"]
            bl = (f"{b['runs']} runs, {b['shots']} shots, mean {b['mean_pct'] * 100:.0f}%"
                  if b["runs"] else "no runs")
            al = (f"{a['runs']} runs, {a['shots']} shots, mean {a['mean_pct'] * 100:.0f}%"
                  if a["runs"] else "no runs yet")
            cue_html = (
                f"<div class='cue'><div class='cuelbl'>One cue</div>{esc(e['cue'])}</div>"
                + (f"<p class='why'>{esc(e['cue_basis'])}</p>" if e.get("cue_basis") else "")
                + f"<p><b>Test:</b> {esc(e['test'])}"
                + (f" <span class='muted'>Predicted: {esc(e['predicted'])}</span>" if e.get("predicted") else "")
                + "</p>"
                f"<table class='tst'><tbody><tr><td>Before {esc(e['cue_from_session'])}</td>"
                f"<td class='num'>{bl}</td></tr><tr><td>From {esc(e['cue_from_session'])}</td>"
                f"<td class='num'>{al}</td></tr><tr><td>State</td><td class='num'>"
                f"<b>{esc(st['state'])}</b> <span class='muted'>(judge after {st['need']} shots with the cue)</span>"
                f"</td></tr></tbody></table>")
        else:
            cue_html = ("<p class='muted'>No cue yet: it is set from the video once "
                        "the drill's newest footage is read.</p>")
        res = resources.get(code) or e.get("resource")
        dg = md.get("diagram")
        dg_html = (f"<figure class='dgm'>{_img(dg)}<figcaption>Set-up: {esc(dg.get('caption', code))}</figcaption></figure>"
                   if dg and dg.get("src") else "")
        nxt = (f"<div><div class='plbl'>Next</div>{cue_html}"
               + (f"<p class='note'>Resource: {esc(res)}</p>" if res else "") + "</div>")
        cards.append(
            f"<article class='plan' id='plan-{esc(code)}'><h3>{esc(_drill_name(code, e))}</h3>"
            f"<p class='res'>This week: {res_line} · <span class='muted'>{life_line}</span></p>"
            f"<div class='ptop{'' if dg_html else ' nodgm'}'>{dg_html}{nxt}</div>"
            f"<div class='plbl vhead'>What the video shows</div>{vid_html}</article>")
    rest = [m for m in d.movement if m["drill"] not in plan_by]
    rest_html = ""
    if rest:
        minis = []
        for m in rest:
            dg = mdrills.get(m["drill"], {}).get("diagram")
            r = resources.get(m["drill"])
            minis.append(
                f"<article class='mini'>{_img(dg) if dg else ''}"
                f"<h4>{esc(_drill_name(m['drill'], None))}</h4>"
                f"<p class='mono'>{esc(', '.join(run_result(sc) for sc in m['runs']))}</p>"
                + (f"<p class='note'>{esc(r)}</p>" if r else "") + "</article>")
        rest_html = ("<p class='note' style='margin-top:18px'>Played this week with no video "
                     "and no cue on file yet:</p><div class='minis'>" + "".join(minis) + "</div>")
    prob_html = ("<ul class='hyg'>" + "".join(
        f"<li><span class='flag'>⚠</span> {esc(p)}</li>" for p in problems) + "</ul>"
        if problems else "")
    nav = ("<p class='jump'>" + " ".join(
        f"<a href='#plan-{esc(c)}'>{esc(_drill_name(c, plan_by[c]))}</a>" for c in order) + "</p>"
        if len(order) > 1 else "")
    media_note = (" Pictures are frames of his own clips with the measured lines drawn on; "
                  "tap one to enlarge it." if mdrills else "")
    return (f"<h2>Skill plan</h2><p class='note'>Per drill: the set-up, the one cue for the "
            f"next runs and its test, then what the stroke video shows. Results and the "
            f"test's before/after come from the masters; video findings are copied "
            f"from the plan feed (updated {esc(plan.get('updated', '?'))}). Fewer "
            f"than {PLAN_THIN_SHOTS} filmed shots is marked thin.{media_note}</p>"
            + nav + "".join(cards) + rest_html + prob_html
            + (LIGHTBOX if mdrills else ""))


# --------------------------------------------------------------------------
# CLI and self-test
# --------------------------------------------------------------------------

def _md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:8]


def build(sessions_text: str, scores_text: str, today: date,
          analysis: dict | None = None,
          plan: dict | None = None,
          media: dict | None = None,
          sessions_files: str = "BU_sessions.csv",
          scores_files: str = "BU_drill_scores.csv") -> tuple[str, str]:
    sessions = load(sessions_text, scores_text)
    d = compute(sessions, today)
    prov = (f"Generated {today.isoformat()} from {sessions_files} "
            f"({len(sessions)} rows, md5 {_md5(sessions_text)}) and {scores_files} "
            f"({sum(len(s.scores) for s in sessions)} rows, md5 {_md5(scores_text)})")
    if analysis:
        prov += (f"; frontier/weakness sections from shot-level analysis "
                 f"through {analysis.get('as_of', '?')}")
    if plan:
        prov += f"; skill plan feed updated {plan.get('updated', '?')}"
    if media:
        prov += f"; media feed updated {media.get('updated', '?')}"
    text = d.text
    if plan and d.week:
        plan_by, _ = plan_index(plan)
        line = plan_text_line(d, plan_by, [sc for s in sessions for sc in s.scores],
                              PLAN_TEXT_WORDS - len(text.split()))
        if line:
            text = text + "\n" + line
            d.text = text
    return text, render_html(d, prov, analysis, plan, media)


def selftest() -> None:
    sessions = ("session_id,date,start_time,exam,level,mode,drills_run,table,warmup_min,"
                "fatigue_1to5,total_score,placement,notes\n"
                "S001,2026-08-26,,I,,practice,F1;F2;F3;F4;F5;F6;F7;F8,9,15,1,19,Bachelors,x\n"
                "S002,2026-08-27,,X,,practice,1B;1B-r2,9,10,1,,,ladders\n"
                "S003,2026-09-01,,I;X,,practice,F5;F5-r2;1B,9,5,2,,,\"F5 run 1 ruled unscored; "
                "(2/2/4/4) typed by mistake\"\n")
    scores = ("session_id,date,exam,level,drill,score,max,final_position,bonus,n_shots,notes\n"
              + "".join(f"S001,2026-08-26,I,,F{i},{v},{10 if i < 7 else 20},{v if i < 6 else ''},"
                        f"{0 if i < 6 else ''},{10 if i < 7 else 20},\n"
                        for i, v in zip(range(1, 9), (4, 2, 4, 1, 1, 5, 2, 0), strict=False))
              + "S002,2026-08-27,X,,1B,2,7,2,,10,\"SFBA ladder, start 4\"\n"
              + "S002,2026-08-27,X,,1B,4,7,4,,10,\"SFBA ladder, start 2; run=2\"\n"
              + "S003,2026-09-01,I,,F5,2,10,2,0,10,run=2\n"
              + "S003,2026-09-01,X,,1B,5,7,5,,10,\"SFBA ladder, start 3\"\n")
    text, page = build(sessions, scores, date(2026, 9, 4))
    assert text.startswith("WEEK - S003 09-01 practice"), text
    assert "F5 unscored" in text and "1B follow 3→5" in text, text
    assert "F5 2/10 (prior best 1/10)" in text, text
    assert "FOCUS" in text and "F8 0% (n=1)" in text, text
    assert "3 practice sessions with no official exam" in text, text
    assert "HYGIENE" in text and "restate derivable numbers" in text, text
    assert "drills_run lists" not in text                      # unscored is legitimate
    assert len(text.split()) <= 250, len(text.split())
    assert "<svg" in page and "BU Weekly" in page and "S003" in page
    text2, _ = build(sessions, scores, date(2026, 9, 20))
    assert text2 == ("No sessions in the past 7 days. Last: S003 on 2026-09-01 "
                     "(19 days ago)."), text2
    # sharded sessions master: parts merge to the same text, header once
    lines = sessions.splitlines(keepends=True)
    p1, p2 = lines[0] + lines[1] + lines[2], lines[0] + lines[3]
    merged = merge_sessions_texts([p1, p2])
    assert merged == sessions, merged
    assert build(merged, scores, date(2026, 9, 4))[0] == text
    try:
        merge_sessions_texts([p1, "a,b\n1,2\n"])
    except ValueError as e:
        assert "header" in str(e)
    else:
        raise AssertionError("header mismatch must raise")
    # drill-scores master in parts: same merge, same digest
    sl = scores.splitlines(keepends=True)
    s_parts = [sl[0] + "".join(sl[1:3]), sl[0] + "".join(sl[3:])]
    merged_sc = merge_part_texts(s_parts, "drill-scores")
    assert merged_sc == scores, merged_sc
    assert build(sessions, merged_sc, date(2026, 9, 4))[0] == text
    _, pg = build(sessions, merged_sc, date(2026, 9, 4),
                  scores_files="BU_drill_scores_p1.csv, BU_drill_scores_p2.csv")
    assert "BU_drill_scores_p1.csv, BU_drill_scores_p2.csv" in pg
    try:
        merge_part_texts([s_parts[0], "a,b\n1,2\n"], "drill-scores")
    except ValueError as e:
        assert "drill-scores file 2" in str(e)
    else:
        raise AssertionError("header mismatch must raise")
    # a real mismatch (no 'unscored' in notes) is flagged
    bad = sessions.replace("F5 run 1 ruled unscored; ", "")
    t3, _ = build(bad, scores, date(2026, 9, 4))
    assert "drills_run lists F5 with no drill_scores row" in t3, t3
    # analysis sidecar: sections render with it, note without it
    analysis = {
        "generated": "2026-09-04", "as_of": "2026-09-01",
        "n_shots": 50, "n_sessions": 3,
        "families": [{
            "family": "follow", "ref": "1B", "n": 30, "theta_ref": 4.3,
            "se": 0.3, "slope": -0.85, "offsets": {"1B": 0.0},
            "counts": {"1B": 30}, "exam_drill": "F3", "expected_score": 3.9,
            "leverage": 0.97, "unreliable": False,
            "resources": "follow control — VEPP I-5",
            "sessions": [
                {"sid": "S001", "date": "2026-08-26", "theta": 4.0, "se": 0.5, "n": 10},
                {"sid": "S002", "date": "2026-08-27", "theta": 4.1, "se": 9.9, "n": 10},
                {"sid": "S003", "date": "2026-09-01", "theta": 6.0, "se": 0.4, "n": 10}]}],
        "ladders": [{"exam": "X", "drill": "1B", "topic": "SFBA follow",
                     "n": 30, "levels": "1-7", "frontier_50pct": 4.3,
                     "se": 0.3, "note": ""}],
        "pooled": [{"exam": "I", "level": "", "drill": "F8", "topic": "targets",
                    "attempts": 40, "successes": 3, "success_rate": 0.075,
                    "ci_lo": 0.026, "ci_hi": 0.198, "mean_score_pct": 0.075,
                    "small_n": ""}],
        "pockets": [{"pocket": "side-left", "attempts": 20, "successes": 2,
                     "success_rate": 0.1, "ci_lo": 0.028, "ci_hi": 0.301,
                     "small_n": ""}],
        "drill_pockets": [],
        "failure_modes": [{"key": "I F8", "success": 3, "miss_pot": 30,
                           "miss_position": 7, "foul": 0}],
    }
    _, page_a = build(sessions, scores, date(2026, 9, 4), analysis)
    assert "Skill frontiers" in page_a and "Weakness report" in page_a
    assert "improved — Δ +2.0 ± 0.6" in page_a, "trend verdict missing"
    assert "unreliable refit" in page_a          # SE > 3 session drawn hollow
    assert "side-left" in page_a and "I F8" in page_a
    v = trend_verdict([{"theta": 4.0, "se": 0.5}, {"theta": 4.2, "se": 0.5}])
    assert v.startswith("no detectable trend"), v
    _, page_b = build(sessions, scores, date(2026, 9, 4))
    assert "No analysis sidecar supplied" in page_b
    assert "Skill frontiers &amp; trends" not in page_b
    # skill plan feed: cards, the cue's test from the masters, thin n, budget
    plan = {"schema": 1, "updated": "2026-09-04", "drills": [
        {"drill": "F5", "skill": "stun shot", "cue": "Bridge closer.",
         "cue_basis": "his scatter", "cue_from_session": "S003",
         "test": "F5 runs with the cue.", "predicted": "fewer high hits",
         "judge_after_shots": 20,
         "video": [{"session": "S003", "date": "2026-09-01", "shots": 12,
                    "inside_drill": True, "camera": "side",
                    "finding": "Hits 2 mm high on misses."}]},
        {"drill": "F8", "skill": "targets", "video": [],
         "video_pending": "Filmed in S003; not read yet."},
        {"drill": "F8"}, {"skill": "no code"}]}
    pb, probs = plan_index(plan)
    assert set(pb) == {"F5", "F8"}, pb
    assert any("F8 twice" in p for p in probs) and any("no drill code" in p for p in probs)
    st = plan_test_status(pb["F5"], [sc for s in load(sessions, scores)
                                     for sc in s.scores])
    assert st["before"]["runs"] == 1 and st["after"]["runs"] == 1, st
    assert st["after"]["shots"] == 10 and st["state"] == "too few shots to judge", st
    t4, pg4 = build(sessions, scores, date(2026, 9, 4), plan=plan)
    assert "Skill plan" in pg4 and "Bridge closer." in pg4
    assert "thin n" in pg4 and "Filmed in S003; not read yet." in pg4
    assert "too few shots to judge" in pg4 and "Before S003" in pg4
    assert "F5, stun shot: Bridge closer (test from S003, too few shots to judge)" in t4, t4
    assert t4.startswith(text) and len(t4.split()) <= PLAN_TEXT_WORDS
    assert "No plan feed supplied" in page_b
    # a full digest leaves no room: the PLAN line shrinks or drops, never overflows
    from types import SimpleNamespace
    dd = SimpleNamespace(movement=[{"drill": "F5"}])
    assert plan_text_line(dd, pb, [], 5) == "PLAN - see the page."
    assert plan_text_line(dd, pb, [], 3) == ""
    t5, _ = build(sessions, scores, date(2026, 9, 20), plan=plan)
    assert t5 == text2                                        # no week, no PLAN line
    # media feed: pictures are embedded, charts are drawn, a missing file is reported
    import base64 as _b64
    import json as _json
    import os as _os
    import tempfile
    png = _b64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")
    with tempfile.TemporaryDirectory() as td:
        with open(_os.path.join(td, "dot.png"), "wb") as fh:
            fh.write(png)
        feed = {"schema": 1, "updated": "2026-09-04", "drills": {
            "F5": {"diagram": {"file": "dot.png", "alt": "F5 set-up", "caption": "F5, the stun shot drill", "w": 1, "h": 1},
                   "blocks": [
                       {"date": "2026-09-01", "kind": "images", "layout": "pair", "caption": "Best and worst.",
                        "images": [{"file": "dot.png", "label": "Stopped", "tone": "good", "alt": "good shot"},
                                   {"file": "gone.png", "label": "Rolled", "tone": "bad", "alt": "bad shot"}]},
                       {"date": "2026-09-01", "kind": "chart", "caption": "Heights.", "chart": {
                           "type": "ladder_scatter", "title": "Height by position", "sd": 2.0, "window": 1.5,
                           "points": [{"pos": 2, "h": 4.0, "good": True, "run": 1, "n": 1, "dir": ""},
                                      {"pos": 3, "h": 9.0, "good": False, "run": 1, "n": 2, "dir": "wide"}],
                           "target": {"2": 4.0, "3": 6.0}, "fit": {"slope": 2.0, "intercept": 0.0, "from": 2, "to": 3},
                           "legend": {"good": "good", "bad": "not good"}}},
                       {"date": "1999-01-01", "kind": "chart", "caption": "Set and hit.", "chart": {
                           "type": "dumbbell", "title": "Set against contact", "lo": -2, "hi": 12,
                           "pos": "low", "neg": "high", "zero": "centre",
                           "groups": [{"label": "Block", "rows": [
                               {"label": "1 · dead", "a": 9.0, "b": 3.5, "cat": "good"},
                               {"label": "2 · forward", "a": 8.0, "b": None, "cat": "bad"}]}],
                           "legend": {"a": "set", "b": "contact"}}}]},
            "F8": {"diagram": {"file": "dot.png", "alt": "F8 set-up", "caption": "F8"}, "blocks": []}}}
        mp = _os.path.join(td, "media.json")
        with open(mp, "w", encoding="utf-8") as fh:
            _json.dump(feed, fh)
        media = load_media(mp)
    assert media["problems"] == ["media feed: picture gone.png is missing"], media["problems"]
    t6, pg6 = build(sessions, scores, date(2026, 9, 4), plan=plan, media=media)
    assert t6 == t4                                           # the text digest does not change
    assert pg6.startswith("<!DOCTYPE html>") and pg6.rstrip().endswith("</html>")
    assert pg6.count("data:image/png;base64,") == 3, pg6.count("data:image/png;base64,")
    assert "Set-up: F5, the stun shot drill" in pg6 and "✓ Stopped" in pg6 and "Rolled" not in pg6
    assert pg6.count('<svg viewBox="0 0 720') == 2 and 'class="pgood"' in pg6 and 'class="dhit"' in pg6
    assert "run 1 shot 2, position 3: 9 mm below centre, not good (wide)" in pg6
    assert "1 · dead: set 9 low, contact 3.5 low" in pg6 and "contact not trusted" in pg6
    assert pg6.index("Hits 2 mm high on misses.") < pg6.index("Best and worst.") < pg6.index("Set and hit.")
    assert "picture gone.png is missing" in pg6 and 'id="lb"' in pg6
    assert 'id="lb"' not in pg4 and "data:image" not in pg4   # no feed, no pictures
    print("selftest ok")


def main() -> None:
    p = argparse.ArgumentParser(description="BU weekly digest (tables + figures)")
    p.add_argument("--sessions", nargs="+", default=["BU_sessions.csv"],
                   help="the sessions master: BU_sessions.csv, or every live "
                        "part BU_sessions_p1.csv BU_sessions_p2.csv ... in order")
    p.add_argument("--scores", nargs="+", default=["BU_drill_scores.csv"],
                   help="the drill-scores master: BU_drill_scores.csv, or "
                        "every live part BU_drill_scores_p1.csv ... in order")
    p.add_argument("--out", default="digest.html")
    p.add_argument("--today", default=None, help="YYYY-MM-DD (default: today)")
    p.add_argument("--analysis", default=None,
                   help="analysis.json sidecar from bu_analysis_export.py "
                        "(adds the frontier/trends and weakness sections)")
    p.add_argument("--plan", default=None,
                   help="bu_skill_plan.json feed (adds the skill plan section: "
                        "stroke video findings, one cue and its test per drill)")
    p.add_argument("--media", default=None,
                   help="media.json feed from weekly-report/build_media.py (adds "
                        "set-up diagrams, annotated stills and charts to the "
                        "skill plan cards; pictures are read from its folder)")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.selftest:
        selftest()
        return
    today = date.fromisoformat(a.today) if a.today else date.today()
    texts = []
    for path in a.sessions:
        with open(path, newline="", encoding="utf-8") as fh:
            texts.append(fh.read())
    st = merge_sessions_texts(texts)
    sc_texts = []
    for path in a.scores:
        with open(path, newline="", encoding="utf-8") as fh:
            sc_texts.append(fh.read())
    sc = merge_part_texts(sc_texts, "drill-scores")
    analysis = None
    if a.analysis:
        import json
        with open(a.analysis, encoding="utf-8") as fh:
            analysis = json.load(fh)
    plan = None
    if a.plan:
        import json
        with open(a.plan, encoding="utf-8") as fh:
            plan = json.load(fh)
    import os
    names = ", ".join(os.path.basename(x) for x in a.sessions)
    sc_names = ", ".join(os.path.basename(x) for x in a.scores)
    media = load_media(a.media) if a.media else None
    text, page = build(st, sc, today, analysis, plan, media, sessions_files=names,
                       scores_files=sc_names)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(page)
    sys.stdout.write(text + "\n")
    print(f"[page written to {a.out}, {len(page.encode())} bytes]", file=sys.stderr)


if __name__ == "__main__":
    main()
