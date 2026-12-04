# Stroke video inside the drills: F2 stop and F4 draw

Nine ladder runs filmed inside the drills: seven of F2 (the stop shot drill) and two of F4 (the draw shot drill), 90 shots in all. The side camera recorded in 4K at 120 fps, one video per run. Each shot carries the cue line's height at the hit, the cue-ball speed, the bridge length, the tip's set height at address and where the cue ball came to rest. The drill's ladder gives each shot's result.

| File | What it is |
|---|---|
| `inputs/shots_2026-11-30.csv` | One row per shot: drill, run, shot, ladder position, cue-line height at the hit (mm below centre), cue-ball speed where read, outcome, direction, and where the outcome comes from |
| `inputs/frames_pass_2026-11-30.csv`, `inputs/frames.json` | Bridge length, set height and stopping point per shot; ball and cue line in every still |
| `f2_session.py` | Prints every number of the stop-shot analysis: the good shots' line, the scatter, the implied stop rate, the window from the drill's rule, shots off in height, the stun-model check, and the held-out test |
| `test_f2_session.py` | Pins the quoted numbers |
| `report_numbers.py`, `report_data.py`, `build_page.py`, `annotate.py`, `tip_faces.py` | Build the report page (`examples/f2_in_drill_report/`), the annotated stills and the cue-ball face diagrams (1 tip = 11.75 mm) |
| `annotated/` | The hit frame of every shot, cropped to the cue and the ball, with the cue line and the ball drawn on |

```bash
python f2_session.py                  # runs 1 to 4 as reference, runs 5 to 7 held out
python -m pytest test_f2_session.py -q
```

## Where the results come from

With one video per run and no calls, each ladder shot's result is read from the next set-up: one position back means good, one position forward means not good. The run's last shot is read from a thumbs up or down to the camera. In the two runs where calls were sent, the calls are used (`calls*.csv`).

**Height** is where the cue's line, extended, meets the cue ball in the last frame before the hit, in mm below centre, to about 2 mm. That's the shaft's aim point. The contact point on the ball sits about 0.74 times as far from centre. **Speed** is the cue ball's, to perhaps 5 to 10%.

## Held-out test

The test was fixed before runs 5 to 7 were read.

- **Reference:** runs 1 to 4. The reference line is the good shots' mean height at each position, and the reference variance is that of all 40 shots about the line.
- **Test:** the mean square of the held-out shots about the reference line, divided by the reference variance. A one-sided F test at 5% asks whether it's smaller.
- **Prediction for a bridge about 4 in shorter:** the stroke's own scatter falls to 0.62 of its value (the lever arm), and the read scatter to 0.69, because the reading error stays. Thirty shots detect that with 68% power.
- **Second reading:** the held-out stop rate against 18 of 40, by Fisher's exact test, one-sided.

## Limits

- Compare heights only **within one ladder position**. Across positions, the stun model with a friction coefficient of 0.2 calls for 1.6 to 1.8 times less offset than was read, and the gap grows with distance. A cue raised over the head rail on the long positions would do that (the reading shifts by R·tan(elevation), 1.5 mm per 3°), and so would a speed read too high. This isn't resolved.
- The ±1.5 mm window was read off the good shots' own spread. From first principles, the drill's rule (the stopped cue ball overlaps the ghost ball) gives ±1.4 mm at 4 m/s and ±1.9 mm at 3 m/s, assuming a rolling resistance of 0.01 that wasn't measured on this table.
- "Wide" is sideways, and the side camera can't see it.
