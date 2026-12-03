# Narrated stroke-analysis film

This code renders a narrated analysis film of about 9 minutes (1080p at 30 fps) straight from the slow-motion footage and the pipeline's measurements. It uses 90 shots filmed at 240 fps from four camera positions, plus 90 shots filmed inside the F2 stop and F4 draw drills at 120 fps. Every number spoken or drawn is computed from the data files, never typed in. Every overlay is measured against the frame it's drawn on, and the build fails if one is off.

The footage, the cuts made from it and the per-shot measurement files are not published. This folder holds the code only.

## Structure

The film has an opening (title over one long stop in slow motion with live readouts, what was filmed, what was found, a map of the parts), then four parts: what the stroke does correctly, what to improve, the shots inside the drills, and what to do next (one cue per ladder position, each stated as a test).

| Module | Role |
|---|---|
| `build.py` | `voices`, `plan`, `render <id>` / `renderall -j N`, `check`, `join`, `sheets` |
| `core.py` | Narration cues and the scene runner |
| `fx.py` | Drawing, views, clips, time maps, the encoder |
| `kit.py` | Softening of the background and other people, charts, cue-ball face diagrams |
| `outline.py` | Ball outlines and cue lines measured from the frame (below) |
| `d28.py`, `d30.py`, `side_ov.py` | Data access for the two filming days and the side-view overlays |
| `scenes_a.py` … `scenes_g.py` | The 30 scenes: picture, overlays and narration text with cue markers |
| `voice.py` | Text-to-speech (Google Cloud TTS, Chirp 3 HD), one request per spoken segment, cached by text |
| `music.py` | A sound bed made in code (numpy/scipy pad, riser and hits), ducked under the voice |
| `check_people.py` | An audit that saves crops along the player's outline to confirm nobody else stays sharp |
| `refit*.py`, `survey30.py`, `reread30.py` | Re-measure published numbers on the measured outlines (below) |
| `make_jobs28.py`, `make_jobs30.py`, `jobs/` | Job lists and scripts that cut the source clips on a local machine |
| `preview.py`, `sheet.py` | Contact sheets of a scene or of the whole film |

## Build

```bash
pip install opencv-python-headless pillow numpy scipy mediapipe   # plus ffmpeg and the Inter fonts
export STROKE_CLIPS=/path/to/clips      # source clips and the cuts made from them
export GOOGLE_TTS_API_KEY=...           # read from the environment only; only narration text is sent

python build.py voices          # one TTS request per spoken segment, cached in voice/ by text
python build.py plan            # scene order, lengths and cue times, all taken from the voice files
python build.py renderall -j 4  # each scene to out/scenes/<id>.mp4, with its overlay checks
python build.py check           # fails if any overlay is over its tolerance
python build.py join            # narration + sound bed, subtitles, chapters -> out/stroke_film.mp4
```

A full render takes about 16 minutes on 4 cores. Each rendered scene carries a signature over the film modules, so `join` refuses scenes rendered from older code. A second render from the same code reproduced all 30 scene files byte for byte on the same machine.

**Narration timing.** A scene's `say` text holds `{marker}` cues. A marker after the end of a sentence starts a new spoken segment, so the cue time is the segment's first sound, exactly. `{marker/0.5}` adds half a second of silence first. Scene lengths come from the voice files, so picture and voice can't drift apart.

## Overlay accuracy

A ball outline that misses the ball's edge makes every number resting on it look untrustworthy. So nothing is drawn on an assumed geometry.

- **Ball outline** (`outline.py`): edge points are taken along rays from the centre. On the upper arc and the flanks, the edge is where the colour is halfway between ball and background in linear light. On the underside, it's the darkest line under the ball. A robust Fourier curve of order 2 is fitted through the points, skipping rays on the cue's side. A glossy ball on blue cloth mirrors the cloth on its flanks and underside, so a circle fitted through the side rims sits too high and too small. Seen off-axis by a perspective camera, a sphere also projects to an ellipse, elongated by 1/cos(angle) toward the image centre.
- **Cue line**: `check_line()` finds the middle of the shaft from colour saturation, using the shaft's real half-width.
- **The gate**: every scene re-measures each overlay on the frame being drawn and writes its checks. `build.py check` fails at more than 0.8 px for ball outlines, or more than 1.5 px for cue lines and cue-ball paths.

| Overlay | Checks | Median | Worst | Tolerance |
|---|---|---|---|---|
| Ball outline | 54 | 0.16 px | 0.41 px | 0.8 px |
| Cue line | 42 | 0.25 px | 1.00 px | 1.5 px |
| Cue-ball path | 3 | 1.14 px | 1.25 px | 1.5 px |

**Effect on the published numbers.** The earlier analyses were re-measured on the measured outlines.

- **Front view**, re-fitted on ten cuts (`refit*.py`): tip offsets move by at most 0.2 mm, cue angles by at most 0.03°, the turn from set to contact by under 0.01°, and cue-ball direction by at most 0.05°.
- **Side views**: outline centres agree with the tracks to 0.2–0.6 mm.
- **In-drill reading** (`survey30.py`, `reread30.py`, 89 shots): heights move by −0.25 mm on average (SD 0.29, largest 1.1 mm). That's inside the stated 2 mm reading error, and no count or comparison changes.

## Privacy by construction

- No name on screen.
- Above the table line, everything except the player is softened (`kit.Soften`): the largest connected region of the person mask stays sharp, and the rest is blurred.
- A head guard (`kit.head_guard`) measures the edge of the player's head in each frame. Nothing outside that edge stays sharp, so a bystander standing right behind the player isn't merged into the player's mask.
- Close-ups of the drill footage start at the far cushion. Above the rail, everything except the ball and the cue is blurred and dimmed, and an assertion caps how far above the ball any crop may start.
- `check_people.py <scene>` saves crops along the player's outline for a human to look at. A contact sheet at reduced size can hide a 40 px face, so wide shots are checked at full size.
