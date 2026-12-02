"""Cue-ball face diagrams: where the tip pointed, drawn the way it looks from behind the cue.

Each face is the cue ball seen along the shot line. A disc the size of the tip (11.75 mm shaft) is drawn
for every shot at the height the cue's line pointed at, on the ball's vertical centre line: the side camera
does not see left or right. Good shots and not-good shots get one face each, side by side, and the
not-good face carries the good shots' mean as a dashed ring.

    from tip_faces import TIP_MM, tips, position_card
"""

from __future__ import annotations

from collections.abc import Sequence

TIP_MM = 11.75  # shaft diameter of the cue in every video
BALL_R_MM = 28.575
PX = 2.0  # drawing scale, px per mm
W, H = 164, 136
CX, CY = 76.0, 66.0


def tips(mm: float) -> float:
    return mm / TIP_MM


def tip_text(mm: float) -> str:
    """A height as tip widths: two decimals under a quarter tip, one above."""
    value = tips(mm)
    return f"{value:.2f}" if abs(value) < 0.245 else f"{value:.1f}"


def both(mm: float) -> str:
    return f"{tip_text(mm)} tip ({mm:.1f} mm)"


def face(heights: Sequence[float], colour: str, label: str, ghost_mm: float | None = None) -> str:
    """One ball face with a tip disc per shot at `heights` (mm below centre)."""
    r = BALL_R_MM * PX
    tr = TIP_MM / 2 * PX
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{label}">']
    out.append(
        f'<circle cx="{CX}" cy="{CY}" r="{r:.1f}" fill="var(--surface)" stroke="var(--muted)" stroke-width="1.2"/>'
    )
    out.append(f'<line x1="{CX - r:.1f}" y1="{CY}" x2="{CX + r:.1f}" y2="{CY}" stroke="var(--rule)" stroke-width="1"/>')
    out.append(f'<line x1="{CX}" y1="{CY - r:.1f}" x2="{CX}" y2="{CY + r:.1f}" stroke="var(--rule)" stroke-width="1"/>')
    for step, name in ((0.5, "½"), (1.0, "1"), (1.5, "1½")):
        y = CY + step * TIP_MM * PX
        out.append(
            f'<line x1="{CX + r + 2:.1f}" y1="{y:.1f}" x2="{CX + r + 8:.1f}" y2="{y:.1f}" stroke="var(--muted)" stroke-width="1"/>'
        )
        out.append(f'<text x="{CX + r + 11:.1f}" y="{y + 3.2:.1f}">{name}</text>')
    out.append(f'<text x="{CX + r + 11:.1f}" y="{CY + 3.2:.1f}">0</text>')
    for h in sorted(heights):
        y = CY + h * PX
        out.append(
            f'<line x1="{CX - r - 14:.1f}" y1="{y:.1f}" x2="{CX - r - 4:.1f}" y2="{y:.1f}" stroke="{colour}" stroke-width="1.2"/>'
        )
        out.append(
            f'<circle cx="{CX}" cy="{y:.1f}" r="{tr:.1f}" fill="{colour}" fill-opacity="0.16" stroke="{colour}" '
            f'stroke-opacity="0.75" stroke-width="1"><title>{both(h)} below centre</title></circle>'
        )
    if ghost_mm is not None:
        out.append(
            f'<circle cx="{CX}" cy="{CY + ghost_mm * PX:.1f}" r="{tr:.1f}" fill="none" stroke="var(--c3)" '
            f'stroke-width="1.8" stroke-dasharray="4 3"><title>good shots to compare with, mean: {both(ghost_mm)}</title></circle>'
        )
    if heights:
        mean = sum(heights) / len(heights)
        y = CY + mean * PX
        out.append(
            f'<line x1="{CX - tr - 5:.1f}" y1="{y:.1f}" x2="{CX + tr + 5:.1f}" y2="{y:.1f}" stroke="var(--ink)" stroke-width="1.6"/>'
        )
    out.append("</svg>")
    return "".join(out)


def summary(heights: Sequence[float]) -> str:
    if not heights:
        return "none"
    mean = sum(heights) / len(heights)
    if len(heights) == 1:
        return both(mean)
    return f"mean {both(mean)}<br>from {tip_text(min(heights))} to {tip_text(max(heights))} tip"


def position_card(title: str, good: Sequence[float], not_good: Sequence[float], ghost: float | None = None) -> str:
    """Good and not-good faces side by side for one drill position.

    The dashed ring on the not-good face is the good shots' mean, or `ghost` when the position has no
    good shot to compare with.
    """
    if ghost is None and good:
        ghost = sum(good) / len(good)
    return (
        f'<div class="facecard"><h4>{title}</h4><div class="facepair">'
        f"<figure>{face(good, 'var(--c3)', f'{title}: good shots')}"
        f"<figcaption><b>Good, {len(good)}</b><br>{summary(good)}</figcaption></figure>"
        f"<figure>{face(not_good, 'var(--c2)', f'{title}: not-good shots', ghost)}"
        f"<figcaption><b>Not good, {len(not_good)}</b><br>{summary(not_good)}</figcaption></figure>"
        "</div></div>"
    )


CSS = """
.facegrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,400px),1fr));gap:12px}
.facecard{background:var(--surface);border:1px solid var(--rule);border-radius:6px;padding:12px 12px 10px;min-width:0}
.facecard h4{padding:0 2px 6px}
.facepair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px}
.facepair figure{gap:2px;align-items:stretch}
.facepair svg{width:100%;height:auto;display:block}
.facepair svg text{font:500 7.5px var(--mono);fill:var(--muted)}
.facepair figcaption{font-size:12.5px;line-height:1.45}
.facekey{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;color:var(--muted)}
.facekey svg{vertical-align:-3px;margin-right:6px}
"""

KEY = (
    '<div class="facekey">'
    '<span><svg width="16" height="16"><circle cx="8" cy="8" r="6.5" fill="var(--c3)" fill-opacity=".16" stroke="var(--c3)"/></svg>'
    "tip on a good shot</span>"
    '<span><svg width="16" height="16"><circle cx="8" cy="8" r="6.5" fill="var(--c2)" fill-opacity=".16" stroke="var(--c2)"/></svg>'
    "tip on a not-good shot</span>"
    '<span><svg width="16" height="16"><circle cx="8" cy="8" r="6.5" fill="none" stroke="var(--c3)" stroke-width="1.8" '
    'stroke-dasharray="4 3"/></svg>mean of the good shots, copied onto the not-good face</span>'
    '<span><svg width="18" height="16"><line x1="1" y1="8" x2="17" y2="8" stroke="var(--ink)" stroke-width="1.6"/></svg>'
    "mean of that face</span>"
    "<span>ticks at the left: one per shot</span><span>scale at the right: tips below centre</span></div>"
)
