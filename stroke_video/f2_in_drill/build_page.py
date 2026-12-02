"""Build the follow-up report page (F2 and F4 runs filmed 2026-11-30) into page/.

    python annotate.py && python build_page.py

Writes page/index.html, page/data.json and copies the annotated stills it uses. The style block is the
first report's (page_head.html, copied from code/page_before_hit/head.html up to </style>).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from report_numbers import LATE_RUNS, RECTANGLE_MM, equivalent_error_mm, load, numbers, with_residual
from tip_faces import CSS as FACE_CSS
from tip_faces import KEY as FACE_KEY
from tip_faces import both as T
from tip_faces import position_card, tip_text

HERE = Path(__file__).parent
OUT = HERE / "page"
TITLE = "Stroke Report: Stop and Draw Drills on Video"


def img(name: str, alt: str) -> str:
    shutil.copy(HERE / "annotated" / f"{name}.jpg", OUT / "img" / f"{name}.jpg")
    return f'<img src="img/{name}.jpg" width="1000" height="404" loading="lazy" alt="{alt}">'


def rate_table(rows: list[dict]) -> str:
    cells = "".join(
        f"<tr><td>{r['position']}</td><td>{r['good']} of {r['shots']}</td><td>{r['rate']:.0%}</td>"
        f"<td>{r['low']:.0%} to {r['high']:.0%}</td></tr>"
        for r in rows
    )
    return (
        '<div class="tablewrap"><table><thead><tr><th>Ladder position</th><th>Good</th><th>Rate</th>'
        f"<th>90% interval</th></tr></thead><tbody>{cells}</tbody></table></div>"
    )


def faces(shots: pd.DataFrame, column: str, positions: tuple[int, ...], ghosts: dict[int, float] | None = None) -> str:
    """A grid of good against not-good cue-ball faces, one card per ladder position."""
    cards = []
    for position in positions:
        here = shots[(shots.position == position) & shots[column].notna()]
        good, bad = here[here.good][column].tolist(), here[~here.good][column].tolist()
        cards.append(position_card(f"Position {position}", good, bad, (ghosts or {}).get(position)))
    return f'{FACE_KEY}<div class="facegrid">{"".join(cards)}</div>'


def data_json() -> dict:
    shots = load()
    f2 = with_residual(shots[shots.drill == "F2"])
    f4 = shots[shots.drill == "F4"].copy()
    f2["eq"] = [
        equivalent_error_mm(s, v) if s == s else None
        for s, v in zip(f2.stop_from_contact_mm, f2.speed_m_s, strict=True)
    ]
    keep = [
        "run",
        "n",
        "position",
        "height_mm",
        "speed_m_s",
        "good",
        "bridge_mm",
        "set_height_mm",
        "stop_from_contact_mm",
    ]
    rec2 = json.loads(f2[[*keep, "res", "late", "eq"]].round(2).to_json(orient="records"))
    f4["back"] = -f4.stop_from_contact_mm
    f4["spin"] = (f4.height_mm * f4.speed_m_s).round(1)
    rec4 = json.loads(f4[[*keep, "back", "spin"]].round(2).to_json(orient="records"))
    return {"f2": rec2, "f4": rec4, "late_runs": list(LATE_RUNS), "rectangle_mm": list(RECTANGLE_MM)}


def body(n: dict) -> str:
    b = n["bridge"]
    shots = load()
    f2, f4 = shots[shots.drill == "F2"], shots[shots.drill == "F4"]
    f4_p2 = float(f4[(f4.position == 2) & f4.good].height_mm.mean())
    rho, rho_p = n["stop_spearman"]
    return f"""
<header>
  <div class="meta">STROKE VIDEO INSIDE THE DRILLS · FILMED 2026-11-30 · 9 FT TABLE · SIDE VIEW, 4K AT 120 FRAMES PER SECOND</div>
  <h1>Stop and <em>draw</em> on video</h1>
  <p class="lede">Nine ladder runs filmed inside the drills: seven of F2, the stop shot drill, and two of F4, the draw shot drill. 90 shots, each with the cue's line on the ball at the hit, the cue ball's speed, the bridge length, the tip's set height at address and where the cue ball came to rest.</p>
  <div class="tiles">
    <div class="tile"><b>{n["f2_good"]} of {n["f2_shots"]}</b><span>stops in F2 ({n["f2_good"] / n["f2_shots"]:.0%}). Every run made 4 or 5 of 10.</span></div>
    <div class="tile"><b>6 of 22</b><span>stops from position 4, where every run starts and most runs stall.</span></div>
    <div class="tile"><b>0 of 10</b><span>stops from position 4 when the tip was set outside 0.6 to 0.8 tip (7 to 9.5 mm) below centre. Inside that band: 6 of 12.</span></div>
    <div class="tile"><b>0 of 7</b><span>good draws from position 3 in F4. Five of the six read came back short of the rectangle.</span></div>
  </div>
</header>

<section id="verdict">
  <h2><span class="num">00</span>What the video says</h2>
  <div class="verdict">
    <div class="vcard yes"><h3>Holds up</h3><ol>
      <li>The stop shot is close. The not-good stops that rolled more than a ball away were off by the equivalent of 0.11 to 0.31 tip (1.3 to 3.6 mm) of height, half of them by less than {T(n["eq_outside_median"])}, against a window of about an eighth of a tip (1.4 mm) either way. <a href="#stops">03</a></li>
      <li>Good stops follow one line: about a fifth of a tip ({n["line_slope"]:.1f} mm) lower on the ball for each position farther back. <a href="#height">02</a></li>
      <li>From positions 1 and 2 both drills work: 10 of 13 stops, 8 of 11 draws.</li>
    </ol></div>
    <div class="vcard todo"><h3>To work on, in this order</h3><ol>
      <li>F2 from position 4: the tip's height at address varies from 0.4 to 1.1 tip below centre (4.4 to 12.7 mm), and the hit follows the set almost exactly (r = 0.90). <a href="#set">04</a></li>
      <li>F4 from position 3: the draws carry the spin of the good draws from position 2, with one diamond more cloth to cross. Four of them came back only 80 to 240 mm. <a href="#draw">06</a></li>
      <li>Seven of the 26 not-good stops with a readable stopping point stopped within one ball along the line. Those were off to the side, which this camera cannot measure. <a href="#stops">03</a></li>
    </ol></div>
  </div>
</section>

<section id="rates">
  <h2><span class="num">01</span>F2, the stop shot drill: where the runs stall</h2>
  <p>Seven runs of ten shots. The runs ended at positions 2, 4, 4, 2, 4, 2 and 4, and made {", ".join(str(v) for v in n["f2_runs"])} stops. The stop rate falls with distance and breaks between positions 3 and 4.</p>
  <div class="chart"><h4>Stop rate by ladder position</h4><div class="sub">Bars: share of good stops. Whiskers: 90% Wilson interval. Hover for the counts.</div><div id="c_rate" class="plot short"></div></div>
  {rate_table(n["f2_rates"])}
  <p class="note">A shot counts as good when the next set-up moved one position back, or, for a run's last shot, on the thumb shown to the camera. Runs 1 and 2 use the calls typed at the table.</p>
</section>

<section id="height">
  <h2><span class="num">02</span>The good stops lie on one line</h2>
  <p>The height is where the cue's line meets the cue ball in the last frame before the hit, given in tip widths below the ball's centre with millimetres alongside. One tip is the 11.75 mm shaft; the ball is 4.9 tips across. Good stops average {tip_text(n["line_means"][2])}, {tip_text(n["line_means"][3])}, {tip_text(n["line_means"][4])} and {tip_text(n["line_means"][5])} tip from positions 2 to 5 ({n["line_means"][2]:.1f}, {n["line_means"][3]:.1f}, {n["line_means"][4]:.1f} and {n["line_means"][5]:.1f} mm). All 70 shots scatter {tip_text(n["scatter_sd"])} tip ({n["scatter_sd"]:.1f} mm, standard deviation) around that line.</p>
  <div class="chart"><h4>Height of every F2 shot against the line of the good stops</h4><div class="sub">Each mark is one shot. The band is an eighth of a tip (1.5 mm) either side of the good stops' mean at that position.</div>
    <div class="legend"><span><i style="background:var(--c3);border-radius:50%"></i>good stop</span><span><svg width="12" height="12"><path d="M2 2L10 10M10 2L2 10" stroke="currentColor" stroke-width="2" style="color:var(--c2)"/></svg>not good</span><span><i class="ln" style="background:var(--muted)"></i>mean of the good stops</span></div>
    <div id="c_height" class="plot tall"></div></div>
  <h3>The same shots as they look on the ball</h3>
  <p>Each face is the cue ball seen from behind the cue. Every disc is the tip, drawn to size, at the height the cue pointed at the hit. Good stops are on the left face of a pair and not-good stops on the right, with the good stops' mean copied across as a dashed ring. The side camera does not see left or right, so every disc sits on the vertical centre line.</p>
  {faces(f2, "height_mm", (1, 2, 3, 4, 5, 6))}
  <p>From positions 2 and 3 the two faces nearly coincide: the not-good stops' mean is within 0.1 tip of the good stops'. From position 4 the good stops stack between 0.5 and 0.8 tip, and the not-good discs land on both sides of them, from 0.2 tip down to 1.2 tips. The two means differ by 0.03 tip, so the difference is the spread. Position 5 is the one place where the faces separate: the three good stops were hit at 0.9 to 1.0 tip, and all six not-good stops were hit higher, at 0.3 to 0.8 tip.</p>
  <div class="shots2">
    <figure>{img("F2_r4_s05", "Good stop from position 4: cue line 8.7 mm below centre")}<figcaption><b>Good from position 4.</b> Run 4, shot 5. The cue's line (violet) meets the ball {T(8.7)} below the centre line. The cue ball stopped 7 mm past the hit.</figcaption></figure>
    <figure>{img("F2_r5_s01", "Not good from position 4: cue line 4.3 mm below centre, 172 mm forward")}<figcaption><b>Too high from position 4.</b> Run 5, shot 1. {T(4.3)} below centre at the same speed: the cue ball rolled 172 mm forward.</figcaption></figure>
    <figure>{img("F2_r3_s09", "Not good from position 4: 10.0 mm below centre, 345 mm back")}<figcaption><b>Too low for its speed.</b> Run 3, shot 9. {T(10.0)} low at 4.2 m/s: the cue ball came back 345 mm.</figcaption></figure>
    <figure>{img("F2_r3_s07", "Not good from position 4: 14.4 mm below centre at 3.3 m/s, 245 mm forward")}<figcaption><b>Low and slow.</b> Run 3, shot 7. {T(14.4)} low, the lowest hit of the F2 runs, at 3.3 m/s, the slowest from position 4. The backspin was spent before the hit and the cue ball rolled 245 mm forward.</figcaption></figure>
  </div>
  <p class="note">The reading is good to about a sixth of a tip (2 mm), which is wider than the stop window itself. It shows the pattern over many shots. It cannot judge one shot. The next section uses a finer ruler: the cue ball's own stopping point.</p>
</section>

<section id="stops">
  <h2><span class="num">03</span>The stopping point as a ruler</h2>
  <p>A stop shot that arrives with a little spin left does not stop. Spin of surface speed u becomes rolling at 2u/7, and the ball then rolls (2u/7)² / (2 μ g) with rolling resistance μ of about 0.01. A height error of δ on the ball leaves u = (5/2) v δ / R. Solved for δ, the distance rolled gives the height error of that shot, with no video reading in between. One ball of roll, 57 mm, corresponds to {T(n["window_4"])} of cue-line height at 4 m/s, and the distance grows with the square of the error.</p>
  <div class="tiles">
    <div class="tile"><b>{n["good_stop_median"]:.0f} mm</b><span>median distance from the hit for the good stops ({n["stop_n"] - n["notgood_with_stop"]} read).</span></div>
    <div class="tile"><b>{n["notgood_forward"]} forward, {n["notgood_back"]} back</b><span>not-good stops that rolled more than one ball along the line.</span></div>
    <div class="tile"><b>{tip_text(n["eq_outside_median"])} tip</b><span>median height error those {n["notgood_forward"] + n["notgood_back"]} correspond to ({n["eq_outside_median"]:.1f} mm). Range 0.11 to 0.31 tip (1.3 to 3.6 mm).</span></div>
    <div class="tile"><b>{n["notgood_inside"]} of {n["notgood_with_stop"]}</b><span>not-good stops that stayed within one ball along the line: off to the side.</span></div>
  </div>
  <div class="chart"><h4>Where the cue ball stopped against the height read from the video</h4><div class="sub">Horizontal: height minus the good stops' mean at that position (negative = higher on the ball). Vertical: resting point from the hit, forward positive. The band is one ball either way. The curve is the model above at 4 m/s.</div>
    <div class="legend"><span><i style="background:var(--c3);border-radius:50%"></i>good stop</span><span><svg width="12" height="12"><path d="M2 2L10 10M10 2L2 10" stroke="currentColor" stroke-width="2" style="color:var(--c2)"/></svg>not good</span><span><i class="ln" style="background:var(--muted)"></i>model at 4 m/s</span></div>
    <div id="c_stop" class="plot tall"></div></div>
  <p>The two measurements agree in direction: shots read higher than the line ran forward and shots read lower came back (rank correlation {rho:.2f}, p = {rho_p:.4f}, {n["stop_n"]} shots). The scatter around the curve is the reading error of a sixth of a tip (2 mm). The cue ball's stopping point was not readable on {n["stop_missing"]} of the 70 shots, mostly because the ball left the picture, so the largest errors are missing from these counts.</p>
  <div class="shots2">
    <figure>{img("F2_r3_s04", "Good stop from position 5, stopped on the spot")}<figcaption><b>Dead stop from position 5.</b> Run 3, shot 4. {T(11.0)} low at 4.2 m/s, stopped where it hit.</figcaption></figure>
    <figure>{img("F2_r2_s08", "Not good from position 3, stopped on the spot along the line")}<figcaption><b>Stopped, and not good.</b> Run 2, shot 8, called "backward" at the table. Along the line the ball rests where it hit. What moved it is out of this camera's plane.</figcaption></figure>
  </div>
</section>

<section id="set">
  <h2><span class="num">04</span>Position 4 is decided at address</h2>
  <p>The set height is where the cue's line points during the last pause at the ball, before the final backswing. Across the ladder the set changes little: {tip_text(n["set_by_position"][2])}, {tip_text(n["set_by_position"][3])}, {tip_text(n["set_by_position"][4])} and {tip_text(n["set_by_position"][5])} tip from positions 2 to 5 ({n["set_by_position"][2]:.1f}, {n["set_by_position"][3]:.1f}, {n["set_by_position"][4]:.1f} and {n["set_by_position"][5]:.1f} mm), a slope of {T(n["set_slope"])} per position where the good stops need {T(n["line_slope"])}. From positions 2 and 3 the tip then rises {T(n["rise_by_position"][2])} on the way to the ball and lands where the stop needs it. From position 4 it does not rise ({n["rise_by_position"][4]:.1f} mm), so the hit is the set.</p>
  <div class="chart"><h4>Position 4: set height against height at the hit, 22 shots</h4><div class="sub">The shaded band, 0.6 to 0.8 tip (7 to 9.5 mm), holds every good stop from position 4. Dashed line: hit equals set.</div>
    <div class="legend"><span><i style="background:var(--c3);border-radius:50%"></i>good stop</span><span><svg width="12" height="12"><path d="M2 2L10 10M10 2L2 10" stroke="currentColor" stroke-width="2" style="color:var(--c2)"/></svg>not good</span></div>
    <div id="c_set" class="plot tall"></div></div>
  <h3>Position 4 at address, on the ball</h3>
  <p>The same faces for the set height: where the tip was parked during the last pause, before the final backswing.</p>
  {faces(f2, "set_height_mm", (3, 4, 5))}
  <ul>
    <li>Set and hit move together: r = 0.90 over the 22 shots. The set varies by 0.17 tip (2.0 mm, standard deviation), the hit by 0.26 tip (3.0 mm), and the stroke itself adds 0.13 tip (1.5 mm).</li>
    <li>All six good stops were set between 0.6 and 0.8 tip (7.2 and 9.4 mm). Shots set inside 7 to 9.5 mm: 6 of 12 good. Shots set outside it: 0 of 10.</li>
    <li>The set ranged from 0.4 to 1.1 tip (4.4 to 12.7 mm), a span of 0.7 tip.</li>
  </ul>
  <div class="shots2">
    <figure>{img("F2_r5_s03", "Good stop from position 4, 9.1 mm below centre")}<figcaption><b>Set {T(8.4)}, hit {T(9.1)}, good.</b> Run 5, shot 3.</figcaption></figure>
    <figure>{img("F2_r4_s07", "Not good from position 4, 2.6 mm below centre")}<figcaption><b>Set {T(4.4)}, hit {T(2.6)}, not good.</b> Run 4, shot 7. The tip was already at the centre of the ball at address.</figcaption></figure>
  </div>
  <p class="note">The band was drawn around the good stops after the fact, so 6 of 12 against 0 of 10 flatters it; a fresh run is the fair test. Set and hit are read with the same ball outline, so a scale error would move both and raise r slightly.</p>
</section>

<section id="bridge">
  <h2><span class="num">05</span>The shorter bridge: done, and no change in stops</h2>
  <p>After run 4 the one change asked for was a bridge about 4 in closer to the cue ball. The video shows the bridge did shorten: from {b[3][0]} to {b[3][2]} mm at position 3 and from {b[4][0]} to {b[4][2]} mm at position 4, about 60 mm, a bit over half of what was asked.</p>
  <div class="chart"><h4>Bridge length by position, runs 1 to 4 against runs 5 to 7</h4><div class="sub">Each mark is one shot; the short bars are the means. Bridge = the hand's pivot to the ball's near edge in the last frame before the hit, read to about 15 mm.</div>
    <div class="legend"><span><i style="background:var(--c1);border-radius:50%"></i>runs 1 to 4</span><span><i style="background:var(--c4)"></i>runs 5 to 7, after the cue</span></div>
    <div id="c_bridge" class="plot"></div></div>
  <div class="tablewrap"><table><thead><tr><th></th><th>Runs 1 to 4</th><th>Runs 5 to 7</th></tr></thead><tbody>
    <tr><td>Stops</td><td>{n["early_rate"][0]} of {n["early_rate"][1]} ({n["early_rate"][0] / n["early_rate"][1]:.0%})</td><td>{n["late_rate"][0]} of {n["late_rate"][1]} ({n["late_rate"][0] / n["late_rate"][1]:.0%})</td></tr>
    <tr><td>Scatter of the hit about the line</td><td>{T(n["early_scatter"][0])}</td><td>{T(n["late_scatter"][0])}</td></tr>
    <tr><td>Mean against the line (negative = higher)</td><td>{n["early_scatter"][1] / 11.75:+.2f} tip ({n["early_scatter"][1]:+.1f} mm)</td><td>{n["late_scatter"][1] / 11.75:+.2f} tip ({n["late_scatter"][1]:+.1f} mm)</td></tr>
    <tr><td>Set height at position 3</td><td>{T(n["late_set"][3][0])}</td><td>{T(n["late_set"][3][1])}</td></tr>
    <tr><td>Set height at position 4</td><td>{T(n["late_set"][4][0])}</td><td>{T(n["late_set"][4][1])}</td></tr>
  </tbody></table></div>
  <p>The scatter did not shrink and the stop rate did not move. With the shorter bridge the tip was set about a sixth of a tip (2 mm) higher on the ball, and the hits moved up with it. A shorter lever was expected to cut the stroke's own scatter to about 0.6 of its size; at position 4 the stroke adds only 0.13 tip (1.5 mm) to a set that already varies by 0.17 tip (2.0 mm), so the lever was not where the scatter came from.</p>
</section>

<section id="draw">
  <h2><span class="num">06</span>F4, the draw shot drill: short from position 3</h2>
  <p>Two runs, {n["f4_shots"]} shots, {n["f4_good"]} good: 3 of 3 from position 1, 5 of 8 from position 2, 0 of 7 from position 3, 0 of 2 from position 4. Both runs ended at position 2. The target rectangle does not move with the ladder, so every good draw has to come back about 420 to 1,050 mm from the hit, from any position.</p>
  <div class="chart"><h4>How far each draw came back against the spin it was given</h4><div class="sub">Horizontal: height below centre times cue-ball speed, a measure of the backspin at the hit. Vertical: distance back from the object ball. The band is the rectangle's depth along the line. Symbols mark the ladder position.</div>
    <div class="legend"><span><i style="background:var(--c3);border-radius:50%"></i>good</span><span><i style="background:var(--c2);border-radius:50%"></i>not good</span><span>● position 1 &nbsp; ◆ position 2 &nbsp; ■ position 3 &nbsp; ▲ position 4</span></div>
    <div id="c_draw" class="plot tall"></div></div>
  <h3>Tip address on the draws</h3>
  <p>Tip height at the hit, good draws against not good. Positions 3 and 4 have no good draw, so their dashed ring is the mean of the good draws from position 2, {T(f4_p2)} below centre.</p>
  {faces(f4, "height_mm", (1, 2, 3, 4), dict.fromkeys((3, 4), f4_p2))}
  <ul>
    <li>Good draws came back {n["f4_good_back"][0]:.0f} to {n["f4_good_back"][1]:.0f} mm.</li>
    <li>From position 2 the line between short and good sits near spin 32: the two not-good shots at 30 and 32 came back 184 and 229 mm, the goods at 32 to 41 came back 403 to 890 mm.</li>
    <li>From position 3 the shots at spin 30 to 44 came back 79 to 240 mm, and one at 40.5 came back 377 mm. Only the last shot of run 1, at spin 50 ({T(14.2)} low at 3.5 m/s), came back far enough, 499 mm, and it was marked not good, so it ended to the side of the rectangle.</li>
    <li>From position 2 one draw went too far: {T(15.8)} low came back 1,056 mm.</li>
    <li>From position 4 both shots were hit low (1.1 and 1.4 tip, 12.4 and 16.0 mm) and came back 33 and 3 mm. The reading does not explain those two.</li>
  </ul>
  <div class="shots2">
    <figure>{img("F4_r1_s07", "Good draw from position 2, 14.0 mm low, came back 645 mm")}<figcaption><b>Good from position 2.</b> Run 1, shot 7. {T(14.0)} low at 2.9 m/s, back 645 mm.</figcaption></figure>
    <figure>{img("F4_r1_s08", "Not good from position 3, 10.6 mm low, came back 79 mm")}<figcaption><b>Short from position 3.</b> Run 1, shot 8. {T(10.6)} low at 4.1 m/s, back 79 mm.</figcaption></figure>
    <figure>{img("F4_r1_s10", "Position 3, 14.2 mm low, came back 499 mm")}<figcaption><b>Far enough from position 3.</b> Run 1, shot 10. {T(14.2)} low at 3.5 m/s, back 499 mm.</figcaption></figure>
    <figure>{img("F4_r2_s05", "Not good from position 2, 15.8 mm low, came back 1056 mm")}<figcaption><b>Too far from position 2.</b> Run 2, shot 5. {T(15.8)} low, back 1,056 mm.</figcaption></figure>
  </div>
  <p>From position 3 the cue pointed 0.6 to 0.9 tip low (7 to 10.6 mm) on six of the seven shots, higher than the 0.9 to 1.2 tip (10 to 14 mm) of the good draws from position 2, and the extra speed (3.5 to 4.3 m/s against 2.9 to 3.2) only made up the difference. One more diamond of cloth takes the rest. {n["f4_closed"]} of the 20 draws were played with a closed bridge.</p>
</section>

<section id="plan">
  <h2><span class="num">07</span>Next filmed runs: one change each</h2>
  <div class="test"><h3>F2, the stop shot drill, position 4 only</h3>
    <p><b>Cue:</b> at address, park the top edge of the tip a fifth of a tip below the ball's equator, the same spot every time. That puts the cue's line about 0.7 tip (8 mm) below centre, the middle of the band that held every good stop.</p>
    <p><b>Read from the video:</b> spread of the set height at position 4 (0.17 tip, 2.0 mm, on 22 shots), spread of the hit (0.26 tip, 3.0 mm), and stops (6 of 22).</p>
    <p><b>What counts:</b> the set's spread is the sensitive measure. If it halves, 15 shots from position 4 show it with 86% power at the 5% level, 10 shots with 74%. The stop rate is slow to answer: going from 27% to 55% takes about 40 shots from position 4 to show with 68% power.</p></div>
  <div class="test"><h3>F4, the draw shot drill, position 3 only</h3>
    <p><b>Cue:</b> keep the low tip of position 2, 1.0 to 1.2 tip (12 to 14 mm) below centre, which puts the tip's top edge half a tip or more below the equator, and keep position 3's speed.</p>
    <p><b>Read from the video:</b> distance back from the hit. Short so far: 79 to 240 mm on four of six. The rectangle starts near 420 mm.</p></div>
  <p class="note">Both drills keep their usual ladder; nothing changes from positions 1 to 3 in F2 or 1 and 2 in F4.</p>
</section>

<section id="limits">
  <h2><span class="num">08</span>What these numbers can and cannot carry</h2>
  <ul>
    <li><b>Height</b> is the cue's line extended to the ball in the last frame before the hit, good to about a sixth of a tip (2 mm); five shots were read by eye, about a quarter tip (3 mm). One tip is the 11.75 mm shaft used in every video. It is the shaft's aim point, which sits lower than the tip's contact point, so these heights cannot be compared with the contact heights in the first report.</li>
    <li><b>Compare heights within one ladder position.</b> A stun model with sliding friction 0.2 asks for 1.2 to 1.8 times less offset than read, growing with distance. That gap is open.</li>
    <li><b>Speed</b> is the cue ball's, from eight frames after the hit, 5 to 10%, not checked against sound.</li>
    <li><b>Bridge</b> is read by hand from the last frame before the hit, 10 to 15 mm, 25 mm on eleven shots.</li>
    <li><b>Stopping points</b> are along the shot line only. The zoom drifted in both F4 videos and in F2 run 7, so distances there are rough, about 10%.</li>
    <li><b>One evening.</b> 70 and 20 shots. Rates carry the intervals shown; the position 4 band and the F4 spin threshold were found in these shots and have not been tested on new ones.</li>
    <li>The last shots of F2 runs 3 and 4 show no thumb before the video ends; both cue balls rested within 18 mm of the hit and are counted good.</li>
  </ul>
</section>
"""


def main() -> None:
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    n = numbers()
    head = (HERE / "page_head.html").read_text().replace("</style>", FACE_CSS + "</style>")
    nav = (
        '<nav class="toc" aria-label="Sections"><div class="in"><a href="#verdict">Verdict</a><a href="#rates">01 Stop rate</a>'
        '<a href="#height">02 Height</a><a href="#stops">03 Stopping point</a><a href="#set">04 Address</a>'
        '<a href="#bridge">05 Bridge</a><a href="#draw">06 Draw</a><a href="#plan">07 Next runs</a><a href="#limits">08 Limits</a></div></nav>'
    )
    footer = (
        "<footer><p>9 videos · 90 shots · filmed 2026-11-30 on a 9-ft table · 4K at 120 frames per second, side view</p>"
        "<p>Every chart is drawn from data.json, published with this page. The numbers in the text are printed by report_numbers.py "
        "from the same 90 rows.</p></footer>"
    )
    data = data_json()
    (OUT / "data.json").write_text(json.dumps(data))
    js = (HERE / "page_charts.js").read_text().replace("/*__DATA__*/", json.dumps(data))
    html = (
        head.replace("<title>Stroke Analysis Report</title>", f"<title>{TITLE}</title>")
        + f"</head>\n<body>\n{nav}\n<main>\n{body(n)}\n{footer}\n</main>\n"
        + '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>\n<script>\n'
        + js
        + "\n</script>\n</body>\n</html>\n"
    )
    (OUT / "index.html").write_text(html)
    print(f"wrote {OUT / 'index.html'} ({len(html):,} bytes), {len(list((OUT / 'img').glob('*.jpg')))} images")


if __name__ == "__main__":
    main()
