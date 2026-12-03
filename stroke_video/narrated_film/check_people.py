"""Look for anyone but the player kept sharp by the background softening (a bystander joined to his mask).

    python check_people.py <scene id> [seconds between frames, default 0.25]
    NOGUARD=1 python check_people.py rise        # the control: the head guard off

Runs the scene's frame function with kit.Soften instrumented. On every softened picture at least 600 px wide it takes
the kept (sharp) region above the table line and looks at the band 7 to 37 px under its upper edge. Pixels there that
are neither the shirt's colour nor skin are counted in a sliding window of 24 columns; a place is reported when a
window holds 150 or more. Places are grouped in cells of 90 px and compared over time: an "event" stands out from its
cell's median by 120 or more, a "steady" place is there all the time. One crop per reported place is written to
chk/audit/audit_<scene>.jpg and the list to chk/audit/audit_<scene>.json.

LOOK AT EVERY CROP. The rule also fires on the player's own arm, neck, shorts and cue, so a crop is a place to look,
not a finding. With the head guard off, the man behind the player's head in long stop 3 (scene "rise") must be among
the crops; with it on he must not be.

The colour classes are for this footage (pink shirt: Lab a > 28 and b < 12; skin: 3 < a <= 34, b > 1, L > 24). The
small tiles of the speed wall (under 500 px wide) are not searched: look at those at three times their size.
"""

from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

import core
import kit
import preview

BAND = (7, 37)          # px under the kept region's upper edge (below the feathered rim)
WIN, NEED = 24, 150     # columns in the sliding window; pixels of another colour that report a place
CELL = 90               # px: places closer than this are one place
EVENT = 120             # a place stands out from its cell's median by this much
MIN_W = 500             # narrower pictures (the tiles of the speed wall) are not searched


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def places(img: np.ndarray, bg: np.ndarray, y_cut: float | None, ramp: float) -> list[tuple[int, int, float]]:
    """(x, y, count) of every window along the kept region's upper edge with too much that is neither shirt nor skin."""
    h, _ = bg.shape
    kept = bg < 0.5
    if y_cut is not None:
        kept[int(max(0, y_cut - ramp)):] = False
    anyc = kept.any(axis=0)
    if int(anyc.sum()) < 50:
        return []
    top = np.where(anyc, kept.argmax(axis=0), h).astype(np.float32)
    lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    yy = np.arange(h, dtype=np.float32)[:, None]
    band = kept & (yy >= top[None, :] + BAND[0]) & (yy < top[None, :] + BAND[1])
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    shirt = (A > 28) & (B < 12)
    skin = (A > 3) & (A <= 34) & (B > 1) & (L > 24) & ~shirt
    other = band & ~shirt & ~skin
    cnt = np.convolve(other.sum(axis=0).astype(np.float32), np.ones(WIN, np.float32), "same")
    out = []
    for a, b in runs(cnt >= NEED):
        j = a + int(np.argmax(cnt[a:b]))
        out.append((int(j), int(top[j]), float(cnt[j])))
    return out


def main() -> None:
    sid = sys.argv[1]
    step = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
    outd = core.HERE / "chk" / "audit"
    outd.mkdir(parents=True, exist_ok=True)
    found: dict[tuple[int, int, int], list[dict]] = {}
    seen: set = set()
    inst: dict[int, int] = {}
    state = dict(t=0.0, calls=0, n={})
    orig = kit.Soften.__call__

    def wrapped(self, fr, key=None, line=None, mkey=None, ramp=24.0):
        out = orig(self, fr, key, line, mkey, ramp)
        if fr.shape[1] < MIN_W:
            return out
        i = inst.setdefault(id(self), len(inst))
        if key is not None and (i, key) in seen:      # a frozen picture is looked at once
            return out
        seen.add((i, key))
        state["calls"] += 1
        n = state["n"].setdefault(i, 0)
        state["n"][i] = n + 1
        for x, y, mag in places(out, self._bg.copy(), self.y_cut, ramp):
            y0, x0 = max(0, min(fr.shape[0] - 220, y - 90)), max(0, min(fr.shape[1] - 260, x - 130))
            found.setdefault((i, x // CELL, y // CELL), []).append(
                dict(j=n, mag=mag, t=state["t"], crop=out[y0:y0 + 220, x0:x0 + 260].copy(), x=x, y=y))
        return out

    kit.Soften.__call__ = wrapped
    tag = ""
    if os.environ.get("NOGUARD"):
        init = kit.Soften.__init__

        def noguard(self, *a, **k):
            k["head_guard"] = False
            init(self, *a, **k)

        kit.Soften.__init__ = noguard
        tag = "_noguard"
    sc = {s["id"]: s for s in preview.all_scenes()}[sid]
    c = core.draft_ctx(sc)
    frame = sc["fn"](c)
    for t in np.arange(0.0, c.dur, step):
        state["t"] = float(t)
        frame(float(t))

    def label(e: dict, txt: str) -> np.ndarray:
        tile = e["crop"].copy()
        cv2.putText(tile, txt, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(tile, f"({e['x']},{e['y']}) m={e['mag']:.0f} t={e['t']:.1f}", (4, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1,
                    cv2.LINE_AA)
        return tile

    tiles, rows = [], []
    for (i, cx, cy), ev in sorted(found.items()):
        total = state["n"][i]
        series = np.zeros(total)
        for e in ev:
            series[e["j"]] = max(series[e["j"]], e["mag"])
        base = float(np.median(series))
        best = max(ev, key=lambda e: e["mag"])
        kind = "event" if best["mag"] - base >= EVENT else "steady"
        rows.append(dict(inst=int(i), cell=[int(cx), int(cy)], frames=int(len(ev)), of=int(total), base=round(base), peak=round(best["mag"]),
                         kind=kind))
        if kind == "event":
            tiles.append(label(best, f"EVENT i{i} n={len(ev)}/{total} base={base:.0f}"))
        if base >= NEED or kind == "steady":
            pick = [ev[0], ev[len(ev) // 2], ev[-1]] if base >= 600 else [ev[len(ev) // 2]]
            for e in pick:
                tiles.append(label(e, f"steady i{i} n={len(ev)}/{total} base={base:.0f}"))
    print(sid, "softened pictures looked at:", state["calls"], "places:", len(rows), "events:", sum(r["kind"] == "event" for r in rows),
          "crops:", len(tiles))
    if tiles:
        tiles = tiles[:56]
        while len(tiles) % 7:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[k:k + 7]) for k in range(0, len(tiles), 7)])
        cv2.imwrite(str(outd / f"audit_{sid}{tag}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    (outd / f"audit_{sid}{tag}.json").write_text(json.dumps(dict(scene=sid, frames=state["calls"], flags=rows), indent=1))


if __name__ == "__main__":
    main()
