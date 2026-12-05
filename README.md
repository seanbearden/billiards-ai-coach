# billiards-ai-coach

**Stroke analysis for pool from high-speed phone video, tied to drill results through a tested scoring engine and statistical skill models.**

A drill score tells you *whether* a shot worked. Video tells you *why*. This project films my stroke during real [Billiard University](https://billiarduniversity.org/) practice drills. It measures every shot frame by frame (tip height at contact, cue rise through the stroke, cue-ball speed, bridge, grip, routine timing) and joins each measurement to that shot's result in the drill log. That turns coaching into a measurement problem: find the stroke variable that separates good shots from bad ones, change only that variable, and test the change on the next runs.

## Watch the film

[![Stroke analysis film on YouTube](https://img.youtube.com/vi/iRpJBmJluD4/hqdefault.jpg)](https://youtu.be/iRpJBmJluD4)

**[Pool Stroke Analysis from Slow-Motion Phone Video: 180 Shots Measured](https://youtu.be/iRpJBmJluD4)** (9 min 23 s). A narrated walk-through of 180 shots filmed at 120 to 240 fps: what the stroke does well, what costs the most, and what the drill results add. Every overlay is drawn from the pipeline's measurements; the film's code is in [`stroke_video/narrated_film/`](stroke_video/narrated_film/).

The filming and the checklist follow Dr. Dave Alciatore's stroke analysis method: his video [Stroke Video Analysis: How to Find and Fix Technique Flaws](https://youtu.be/JDkmo-OQdEg), the [stroke video analysis procedure (PDF)](https://drdavepoolinfo.com/resource_files/stroke_video_analysis.pdf) and the [Pool Fundamentals Best Practices Check List (PDF)](https://drdavepoolinfo.com/resource_files/fundamentals_check_list.pdf).

![F2 stop shot: tip height from video against ladder position](examples/stroke_video/f2_height_vs_position.png)

*70 stop shots filmed at 120 fps inside the BU Exam I stop-shot ladder (F2). Each mark is one shot. The height comes from the video, and good or not good comes from the drill. The good stops fall on one line, about 2.4 mm (a fifth of a tip) lower on the cue ball for each position farther back. Most failures sit outside a ±1.5 mm window around that line.*

---

## What the video measures

| Quantity | How | What it tells you |
|---|---|---|
| **Tip height at contact** | Cue line fitted from two tape bands on the butt, extended to the tracked cue ball. Read only from frames *before* the hit, because the collision moves the cue's line within about 2 ms. | How much draw, stun or follow the shot actually got, compared with what was intended |
| **Tip rise** | The same line from address to contact | Whether the cue climbs or dips during the final stroke, a hidden cause of stop shots that roll forward |
| **Cue-ball speed** | Ball tracking at 120 to 240 fps, scaled by the known ball diameter | Speed control, measured separately from the outcome |
| **Bridge pivot and lever** | Bridge length per shot | How much a hand error at the grip is magnified at the tip |
| **Routine** | Video and audio | Warm-up stroke count, pause at the back, time over the ball, whether the cue is still accelerating at contact |
| **Body and grip** | MediaPipe pose/face landmarks, grip-hand tracking | Forearm angle at contact, head and shoulder rise, room between the arm and the body, the grip locking at impact |

Everything is reported in **tip widths** (1 tip = the 11.75 mm shaft) with millimetres alongside, and every result carries its sample size and uncertainty.

![Annotated frame: cue line meeting the cue ball just before the hit](examples/stroke_video/annotated_stop_position5.jpg)

*The last frame before the hit, annotated by the pipeline: the cue's line (violet) meets the cue ball 11.0 mm below centre at 4.2 m/s. From ladder position 5 that gave a good stop.*

## How video and drill data connect

```mermaid
flowchart LR
    CAM[Phone on tripod<br/>4K/120 or 1080p/240] --> TRK[Tracking<br/>OpenCV + MediaPipe]
    TRK --> MEAS[Per-shot stroke measurements<br/>height, rise, speed, bridge, routine]
    DRILL[BU drill at the table<br/>ladder position + outcome] --> LOG[(Shot log<br/>per-session CSV shards)]
    LOG --> ENG[Scoring engine<br/>replay + consistency check]
    LOG --> SKILL[Skill model<br/>logistic frontier per drill]
    MEAS --> JOIN{Join per shot}
    LOG --> JOIN
    JOIN --> FIND[Findings<br/>which variable separates good from bad]
    SKILL --> FIND
    FIND --> CUE[One cue per drill<br/>+ a pre-registered test]
    CUE --> DRILL
```

1. **Film inside the drills, not in separate filming sessions.** One video per ladder run, so every measured stroke comes with a score. The ladder supplies the outcome: a good shot moves the next set-up one position back, so each shot's result can be read from the following set-up (and the last shot from a thumbs-up to the camera).
2. **Measure.** The pipeline finds each strike in the run's video and reads the quantities above.
3. **Join and model.** Stroke measurements are joined to the shot log and compared *within one ladder position* (across positions the required tip height changes).
4. **Coach one variable at a time.** The finding becomes a single cue for the next runs, with a test fixed *before* those runs are read. For example: reference runs 1 to 4, held-out runs 5 to 7, a one-sided F test on scatter about the reference line, and a power calculation stating how many shots it needs. See [`stroke_video/f2_in_drill/README.md`](stroke_video/f2_in_drill/README.md).

## The drill data science underneath

The video is only useful because the drill data is trustworthy and modelled properly.

- **Scoring engine** ([`src/bu_scoring.py`](src/bu_scoring.py), standard library only, 90 tests). It replays the shot log and scores BU Exams I–VIII, the SFBA progressive ladders, clinic run-outs and supplemental drills. Drill scores and session totals are *always* rebuilt from the shots and never entered by hand, and `check` validates the whole dataset.
- **Skill model** ([`src/bu_skill_model.py`](src/bu_skill_model.py)). Each Exam I progressive is a ±1 up-down staircase that converges on the level where P(success) = 0.5 (Wetherill & Levitt, 1965). A single final position is one noisy realisation of that threshold. The model pools every shot into P(success | level) = σ(β₀ + β₁·level), fitted by IRLS, and reports the frontier θ = −β₀/β₁ with a delta-method SE:

  ```math
  \mathrm{Var}(\hat\theta) \approx \frac{1}{\beta_1^2}\left[\mathrm{Var}(\beta_0) + \theta^2\mathrm{Var}(\beta_1) + 2\theta\mathrm{Cov}(\beta_0,\beta_1)\right]
  ```

- **Weakness report** ([`src/bu_weakness_report.py`](src/bu_weakness_report.py)). Position-difficulty curves with Wilson intervals, failure modes (missed pot vs. cue-ball position vs. foul), and item-level tables. Its output picks which drill gets filmed next.
- **Weekly digest** ([`src/bu_weekly_digest.py`](src/bu_weekly_digest.py)). A self-contained HTML report: the week's sessions, every ladder run, frontier trends, data-hygiene checks, and the skill plan (the stroke-video finding, the one cue and its test for each drill).

![Exam I: success rate by ladder position, all logged shots](examples/weakness_report/exam1_position_curves.png)

*P(success | position) for the five Exam I progressives, pooled over every logged shot with Wilson 95% intervals. Where each curve crosses 0.5 is the current frontier, and F4 (draw) and F5 (stun) sit lowest.*

## Example outputs

| | |
|---|---|
| ![Stop shot tip height](examples/stroke_video/stop_tip_height.png) | ![Weekly digest](examples/weekly_digest/digest_top.png) |
| **Final 550 ms of the stroke** on 14 stop shots filmed at 240 fps, coloured by what the cue ball did. Tip height is read from the frames before contact. | **Weekly digest** ([HTML](examples/weekly_digest/bu_weekly_example.html)) |
| ![Exam I trend](examples/weakness_report/exam1_total_trend.png) | ![Failure modes](examples/weakness_report/failure_modes.png) |
| **Exam I total over time** against the Masters and Doctorate placement lines | **Failure modes** per drill |

- The full in-drill video report (stop and draw, 90 shots, interactive charts): [`examples/f2_in_drill_report/index.html`](examples/f2_in_drill_report/index.html)
- The skill plan feed (finding → cue → test for each drill): [`examples/skill_plan/bu_skill_plan.json`](examples/skill_plan/bu_skill_plan.json)

## Quick start

```bash
git clone https://github.com/seanbearden/billiards-ai-coach && cd billiards-ai-coach
python -m venv .venv && source .venv/bin/activate
pip install -e ".[analysis,dev]"
pip install -r stroke_video/requirements.txt     # pinned: reproduces the published numbers exactly

pytest                                            # engine, skill model, video pipeline (181 tests)
python stroke_video/f2_in_drill/f2_session.py     # every number in the in-drill stop-shot analysis
python src/bu_scoring.py check data --full        # consistency check of the real dataset
python examples/make_video_drill_figure.py        # the figure at the top of this page

cd src && python bu_weakness_report.py --shots ../data --out ../out/weakness
```

The raw clips (about 12.6 GB) aren't published. The video pipeline's unit tests and the in-drill analysis run from the saved per-shot measurements. To run the whole pipeline on your own clips, see [`stroke_video/README.md`](stroke_video/README.md).

## Repository layout

```
stroke_video/               video pipeline: tracking, contact-height and stop-shot models, figures, reproducibility checks
stroke_video/f2_in_drill/   video filmed inside the F2/F4 ladders: per-shot measurements joined to drill outcomes, held-out test
stroke_video/narrated_film/ renders a narrated analysis film from the footage, with overlays checked against every frame
src/                        scoring engine, skill model, weakness report, analysis export, weekly digest
tests/                      tests for the engine and the skill model
data/                       scrubbed snapshot of the real shot log: 2,796 shots, 29 sessions (see data/README.md)
docs/                       stroke-video procedure; drill protocol and data dictionary
examples/                   figures, the in-drill video report, a weekly digest, the skill plan feed
```

## Engineering notes

- **Reproducible to the byte.** A clean re-run of the full 16-stage video pipeline from the 90 clips reproduced 515 of 516 result files byte for byte (the other was an intended fix). `compare.py` checks a run against a reference, and model files are pinned by SHA-256.
- **Overlays are measured, not assumed.** Ball outlines are fitted to each frame's own edge points (a glossy ball's reflections bias a fitted circle high and small), and the film build fails if an outline is more than 0.8 px off or a cue line more than 1.5 px off. See [`stroke_video/narrated_film/README.md`](stroke_video/narrated_film/README.md).
- **The data has its own repository and CI.** The live shot log sits in a private git repository: one immutable CSV per session, with the drill scores and session records derived by the engine and never typed. Every save is one commit, and CI runs the engine tests, a full consistency check and a guard that refuses edits to closed sessions. `data/` here is a scrubbed snapshot of it.
- **Measurement limits are stated, not hidden.** Heights read to about 2 mm, speeds to 5 to 10%. Left/right can't be seen from the side camera. Findings on fewer than 30 shots are marked thin.
- **Built with an AI pair.** I designed and ran the experiments with Claude (Anthropic), which read each run's results from the video, wrote and tested the pipeline, and ran the analyses under rules that keep the numbers honest: scores only from code with tests, one variable per test, and the test fixed before the data is read. The drill protocol is in [`docs/drill-protocol.md`](docs/drill-protocol.md).

## Sources and credit

The exams, drills and table set-ups belong to their authors and aren't reproduced here:

- **Billiard University exams I–VIII**: [billiarduniversity.org](https://billiarduniversity.org/)
- **Dr. Dave Alciatore**: [drdavepoolinfo.com](https://drdavepoolinfo.com/). The video method starts from his [stroke video analysis procedure](https://drdavepoolinfo.com/resource_files/stroke_video_analysis.pdf) and his [fundamentals checklist](https://drdavepoolinfo.com/resource_files/fundamentals_check_list.pdf).
- **SFBA progressive practice and nine-ball clinic drills** (Bob Jewett, San Francisco Billiard Academy), and **VEPP** drills 156 and 162, which are referenced by code only

This is a personal project and isn't affiliated with any of them.

## Author

Sean Bearden ([seanbearden.com](https://seanbearden.com)). The code is MIT-licensed (see [LICENSE](LICENSE)).
