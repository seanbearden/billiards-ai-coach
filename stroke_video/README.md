# Stroke video analysis

Frame-by-frame measurement of a pool stroke from phone video. The full method (camera positions, settings, what is measured and why, its limits) is in [`docs/stroke-video-procedure.md`](../docs/stroke-video-procedure.md).

## What the pipeline measures

- **Tip height at contact** (vertical tip offset), read only from frames *before* the hit, because the collision moves the cue's line within about 2 ms
- **Tip rise** from the set position to contact, cue-ball speed, cue acceleration at contact
- **Bridge pivot and lever** (how tip error at the cue ball scales from the grip hand), and cue rotation seen from the front camera
- **Routine timing**: warm-up stroke count, pause at the back, time over the ball (video and audio)
- **Body**: forearm angle, head/shoulder rise, arm room (MediaPipe pose), plus grip behaviour at impact
- A **stop-shot model** that predicts the cue ball's behaviour from tip height and speed, checked against what was called at the table (`inputs/2026-11-28_shot_log.csv`)

## Running it

```bash
pip install -r requirements.txt        # pinned versions that reproduce the published numbers exactly
sh models/fetch.sh                     # MediaPipe pose + face models (checked by SHA-256)
export STROKE_CLIPS=/path/to/clips     # clips are matched by file name and checksum from clips.csv
python run_all.py --list               # the 16 stages
python run_all.py check                # clips, models, ffmpeg, shot log
python run_all.py all                  # tracks -> summaries -> data files -> figures -> report page
python compare.py <saved out dir> out  # byte-level comparison against a reference run
```

The raw clips (90 shots, about 12.6 GB at 240 fps) aren't published. The unit tests don't need them: `pytest stroke_video`.

## Reproducibility

A clean re-run in an empty folder, with only the clip list, the shot log and the two model files, reproduced 515 of 516 result files byte for byte. The one that differed was an intended correction. Across machines, video decoding differs slightly (ARM vs. x86, ffmpeg versions), so `compare.py` and `keyed_compare.py` report per-value tolerances rather than requiring identical bytes.

`paths.py` holds every location and `settings.py` every tuned constant, so no script contains an absolute path.
