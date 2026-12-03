"""Scene runner: narration cues, the film's standing graphics (header, speed chip, progress bar), per-scene render."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import fx

HERE = Path(__file__).resolve().parent
OUT, TMP = HERE / "out", HERE / "out" / "tmp"
PARTS = ["Opening", "How it was measured", "What you do correctly", "What to improve", "Inside the drills", "What to do next"]
ACCENT = [fx.MUTED, fx.SKY, fx.GOOD, fx.BAD, fx.GOLD, fx.FG]
PART_NO = {2: 1, 3: 2, 4: 3, 5: 4}     # the number shown for a part (the film has no part of index 1)
LEAD, TAIL = 0.35, 0.55          # silence before and after each scene's narration (s)
WPS = 2.55                       # words per second, for drafts without a voice
MARK = re.compile(r"\{(\w+)(?:/([\d.]+))?\}")
SENT_END = ".?!:"


def _weight(s: str) -> float:
    """Rough speaking time of a piece of text, in letters: figures and stops take longer than their characters."""
    w = 0.0
    for ch in s:
        w += 4.2 if ch.isdigit() else 1.0 if ch.isalpha() else 3.0 if ch in ",;" else 5.0 if ch in ".:?!" else 0.5
    return w


def segments(say: str) -> list[dict]:
    """Narration -> spoken segments, each sent to the voice on its own.

    A {marker} placed after the end of a sentence starts a new segment, so its cue is exact (the segment's first
    sound). {marker/1.5} also asks for 1.5 s of extra silence before it. A marker inside a sentence is placed by its
    share of the segment's speaking weight."""
    segs = [dict(text="", gap=0.0, marks={})]
    pos = 0
    for m in MARK.finditer(say):
        segs[-1]["text"] += say[pos:m.start()]
        pos = m.end()
        name, gap = m.group(1), m.group(2)
        before = segs[-1]["text"].rstrip()
        if not before:
            segs[-1]["gap"] += float(gap or 0)
            segs[-1]["marks"][name] = 0
        elif gap is not None or before[-1] in SENT_END:
            segs.append(dict(text="", gap=float(gap or 0), marks={name: 0}))
        else:
            segs[-1]["marks"][name] = len(re.sub(r"\s+", " ", segs[-1]["text"]).lstrip())
    segs[-1]["text"] += say[pos:]
    out = []
    for s in segs:
        text = re.sub(r"\s+", " ", s["text"]).strip()
        if not text:
            if out:
                continue
        tot = max(_weight(text), 1e-6)
        out.append(dict(text=text, gap=s["gap"], marks={k: min(1.0, _weight(text[:v]) / tot) for k, v in s["marks"].items()}))
    return out


def narration(say: str) -> str:
    """The spoken text of a scene without its markers."""
    return " ".join(s["text"] for s in segments(say))


def timeline(say: str, fetch: bool = False) -> tuple[list[tuple[float, float, str]], dict[str, float], float]:
    """(segments as (start s, length s, text) from the first sound, cue times from the first sound, total span).
    Lengths come from the voice files when they exist, otherwise from the word count."""
    import voice
    t, segs, cues = 0.0, [], {}
    for i, s in enumerate(segments(say)):
        d = (len(voice.samples(s["text"], True)) / voice.SR) if fetch else voice.seconds(s["text"])
        if d is None:
            d = max(0.5, len(s["text"].split()) / WPS)
        if i:
            t += voice.PAUSE + s["gap"]
        else:
            t += s["gap"]
        for k, f in s["marks"].items():
            cues[k] = t + f * d
        segs.append((t, d, s["text"]))
        t += d
    return segs, cues, t


@dataclass
class Ctx:
    sid: str
    dur: float                       # scene length (s)
    voice: float                     # narration span (s)
    cues: dict[str, float]           # marker -> scene time (s)
    film0: float = 0.0               # where the scene starts in the film (s)
    total: float = 1.0               # film length (s)
    bounds: list[float] = field(default_factory=list)   # part boundaries as fractions of the film
    checks: list[dict] = field(default_factory=list)
    segs: list = field(default_factory=list)            # (scene time, length, text) of each spoken segment

    def cue(self, name: str, shift: float = 0.0) -> float:
        """Scene time at which the narration reaches {name}."""
        return self.cues[name] + shift

    def check(self, what: str, **vals) -> None:
        self.checks.append(dict(scene=self.sid, what=what, **vals))


def make_ctx(scene: dict, film0: float = 0.0, total: float = 600.0, bounds=None, fetch: bool = False) -> Ctx:
    segs, cues, span = timeline(scene["say"], fetch)
    dur = max(scene.get("min", 0), LEAD + span + TAIL + scene.get("pad", 0))
    dur = math.ceil(dur * fx.FPS) / fx.FPS
    return Ctx(scene["id"], dur, span, {k: LEAD + v for k, v in cues.items()}, film0, total,
               list(bounds) if bounds is not None else [0.16, 0.37, 0.66, 0.93], [],
               [(LEAD + a, d, txt) for a, d, txt in segs])


def header(img: np.ndarray, part: int, title: str, alpha: float = 1.0, sub: str | None = None) -> None:
    if alpha <= 0.003:
        return
    w = max(fx.text_w(title, 38, "SemiBold"), fx.text_w(PARTS[part].upper(), 21, "SemiBold"),
            fx.text_w(sub, 25, "Regular") if sub else 0) + 64
    h = 100 if not sub else 138
    fx.panel(img, 40, 34, w, h, fx.BLACK, 0.6 * alpha, 14)
    fx.rect(img, 40 + 14, 34 + 16, 5, h - 32, ACCENT[part], alpha)
    fx.text(img, PARTS[part].upper(), 40 + 34, 34 + 18, 21, "SemiBold", ACCENT[part], "lt", alpha)
    fx.text(img, title, 40 + 34, 34 + 46, 38, "SemiBold", fx.FG, "lt", alpha)
    if sub:
        fx.text(img, sub, 40 + 34, 34 + 96, 25, "Regular", fx.MUTED, "lt", alpha)


def speed_chip(img: np.ndarray, label: str, alpha: float = 1.0, x: float = fx.W - 44, y: float = 40) -> None:
    fx.chip(img, label, x, y, 26, "SemiBold", fx.FG, fx.BLACK, 0.6, "rt", alpha)


def progress(img: np.ndarray, c: Ctx, t: float) -> None:
    frac = (c.film0 + t) / max(c.total, 1e-6)
    y, h = fx.H - 7, 4
    edges = [0.0] + list(c.bounds) + [1.0]
    for a, b in zip(edges[:-1], edges[1:]):
        x0, x1 = 24 + a * (fx.W - 48) + 3, 24 + b * (fx.W - 48) - 3
        if x1 <= x0:
            continue
        fx.rect(img, x0, y, x1 - x0, h, fx.WHITE, 0.2)
        f = fx.clamp((frac - a) / max(b - a, 1e-9))
        if f > 0:
            fx.rect(img, x0, y, (x1 - x0) * f, h, fx.WHITE, 0.85)


def render(scene: dict, c: Ctx, out: Path, crf: int = 18, every: int = 1, on_frame=None) -> None:
    """Render one scene to a silent mp4. scene['fn'](c) returns frame(t) -> BGR image (it may reuse a buffer)."""
    frame = scene["fn"](c)
    n = int(round(c.dur * fx.FPS))
    enc = fx.Encoder(out, crf=crf)
    fin, fout = scene.get("fade_in", 0.3), scene.get("fade_out", 0.25)
    try:
        for i in range(0, n, every):
            t = i / fx.FPS
            img = frame(t)
            if not scene.get("no_progress"):
                progress(img, c, t)
            a = min(fx.ramp(t, 0, fin) if fin else 1.0, 1 - fx.ramp(t, c.dur - fout, fout) if fout else 1.0)
            fx.fade(img, a)
            for _ in range(every):
                enc.write(img)
            if on_frame:
                on_frame(i, img)
    finally:
        enc.close()
    if hasattr(frame, "finish"):         # checks that are only known once every frame is drawn
        frame.finish()
    (out.with_suffix(".checks.json")).write_text(json.dumps(c.checks, indent=1))


def draft_ctx(scene: dict) -> Ctx:
    return make_ctx(scene)
