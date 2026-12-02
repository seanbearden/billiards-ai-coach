# Stroke Video Analysis: Procedure

How we film a pool stroke with phones, measure it frame by frame, and link those measurements to drill results. The camera runs during normal practice drills and exams, so every measured stroke comes with a score. There are no separate filming sessions.

The method started from Dr. Dave Alciatore's stroke video procedure ([stroke_video_analysis.pdf](https://drdavepoolinfo.com/resource_files/stroke_video_analysis.pdf)) and his *Pool Fundamentals Best Practices Check List* ([fundamentals_check_list.pdf](https://drdavepoolinfo.com/resource_files/fundamentals_check_list.pdf), 46 items). It adds computer-vision tracking and simple physics models to put numbers on what those documents describe.

---

## 1. What it measures, and why

A drill score says whether a shot worked. The video shows why it did or didn't. The main quantities:

| Quantity | What it tells you |
|---|---|
| **Tip height at contact** (vertical tip offset) | How much draw, stun or follow the shot actually got, compared with what the player intended |
| **Tip rise**, from the set position to contact | Whether the cue climbs or drops during the final stroke (a common hidden cause of "stopped short" or "rolled forward") |
| **Cue-ball speed** | Speed control, measured independently of the outcome |
| **Bridge pivot and lever** | Whether the bridge works as a fixed pivot, and how far tip errors are magnified from the grip hand |
| **Cue rotation from above** (front camera) | Whether the cue turns between address and contact, giving a left/right error |
| **Routine and timing** | Warm-up stroke count, time over the ball, pause at the back, whether the cue is still accelerating at contact |
| **Body** (arm, head, shoulder) | Forearm angle at contact, head or shoulder rise through the hit, room between the stroking arm and the body |
| **Grip** | Whether the grip hand lets the cue move or locks up at impact |

Every result is reported with its sample size and uncertainty. Coaching changes **one variable at a time** and tests it on the following runs.

---

## 2. Equipment

| Item | Role | Settings |
|---|---|---|
| **iPhone 17 Pro** (main camera, 1x lens) on a tripod | Side view: cue ball, cue and stroking arm | **4K at 120 fps** (Slo-mo). HDR Video **off**. Focus and exposure **locked on the cloth**, exposure lowered a little. **Lock White Balance on.** |
| **iPhone X** on its own small stand *(second camera, being trialled)* | Front view **on the shot line**: left/right tip offset and the cue ball's sideways travel | Landscape, 1x, Slo-mo **1080p at 120 fps**, started by hand |
| **Meta smart glasses** *(optional third camera, being trialled)* | First-person view: head stillness through the hit, routine timing, the player's own view at address | 1080p at 60 fps (stabilization cannot be fully turned off: see §8). Turn off the app's capture enhancements (auto level, media quality). |
| **Two strips of coloured tape** on the cue butt | Tracking marks and a second length scale | Measure the gap between the **inside edges** with a tape measure each session (≈ 44–46 cm) |
| **Cue with a known shaft diameter** | Unit for reporting tip offsets | Here 11.75 mm, so **1 tip width = 11.75 mm** |
| Mac with Photos | Transfer that keeps the frame rate | See §5 |

Earlier sessions used the 17 Pro at **1080p, 240 fps**. The full tracking pipeline (§6) was built for that mode. 4K at 120 fps gives a wider frame and is used inside drills. Halving the frame rate on saved 240 fps tracks moved the contact height by a median of 0.12 mm (under 0.7 mm on 95% of shots), so it costs very little precision.

---

## 3. Camera positions

### Inside drills (ladder drills: stop, follow, draw)

The BU Exam I ladder drills put the cue ball at diamond positions 1–7 along one long rail (12.5 in apart on a 9-ft table), with the object ball near the foot cushion. All three drills share one shot line, so one tripod spot covers them.

- **Side camera (position L):** stands across the table from the player. The frame must reach from the foot rail to the butt of the cue at the top of the backswing. For farthest ladder position *k*, the width needed is W ≈ 12.5·k + 68 in (about 3.0 m for position 4, 4.0 m for position 7). Put the camera level with the middle of the ladder positions in use. Tripod distance d = W / (2 tan(θ/2)), roughly 9–14.5 ft depending on the field of view θ. In 4K this gives about 1 mm per pixel. If the whole ladder doesn't fit, use two marked tripod spots (positions 1–4 and 4–7).
- **Front camera:** on the shot line, 12 in beyond the foot rail, lens about 12 in above the cloth, looking back at the player.

### Dedicated stroke clips (the original Dr. Dave layout)

Cue ball on the head spot, 1 ball on the centre spot, 2 ball frozen to the middle of the foot cushion.

| Position | View | Shots used |
|---|---|---|
| **A** | Side view from the player's stroking-arm side, tripod about 7 ft from the shot line | Long stop, long draw, slow follow |
| **D** | Side view for side-pocket shots, from behind the head rail. Put the cue ball on the **centre spot** so the player can use a normal bridge length. | Stop, follow, draw into the side pocket |
| **B** | Rear view, portrait | Fast follow (arm path, elbow, room for the arm) |
| **C** | Front view along the aiming line from the foot rail, 2 ball removed | Cut shots, 5 to each foot corner (cue rotation, aim, eyes) |

### Framing check (the player can't see the screen from the stance)

1. Use the 1x lens. Put a marker on the shot line about 6.5 ft behind the cue ball. Both the marker and the cue ball must be in frame.
2. Before the first run, record one 10-second test clip, play it back and check: whole stroke in frame, ball sharp, frame rate correct.
3. **Don't start or stop recording with a smartwatch's crown.** Turning it zooms the camera mid-clip, which ruins the scale. Use the on-screen button or a tap.
4. Mark the ball spots so the set-up can be repeated exactly from one session to the next.

---

## 4. Filming inside a drill

- **One video per run**, not one per shot. The player shoots the drill normally and sends no calls between shots.
- **Results come from the video.** On a ladder drill, each shot's result is visible from where the player sets up next (up a position = good, down = not good). The **last shot** of a run has no next set-up, so the player gives a **thumbs up or thumbs down to the camera** after it.
- **Direction words describe the cue ball.** If the player does call something ("wide", "short", "long"), it means where the cue ball went: position failed, pot made. A missed pot is called "miss".
- **Run cue tests inside the drill.** Use runs of ten in the order *usual, cue, cue, usual* with **one** change of technique (for example "tip a sixth of a tip lower at address"). Judge the result after 10 and 20 shots each way, with the significance level fixed before any data is read.
- **Official exams:** film them the same way, but do no stroke coaching during the exam. Stroke numbers are read only after the score is locked.
- **Syncing several cameras:** use the sound of each tip hitting the cue ball, which is in every file. There's no need for a clap. Allow for sound travel time (about 3 ms per metre).

---

## 5. Getting the clips off the phone

Only one route tested so far keeps the slow-motion frame rate:

> **Photos on the Mac → select the clips → File → Export → Export Unmodified Original**, into a folder such as `~/Movies/Stroke Video/<date>/<drill>/attempt-<n>/`.

These routes **destroy** the data and must not be used: sending through a messaging or chat app (slow motion gets flattened to 30 fps), or cloud-drive uploads that re-encode or limit file size. A 240 fps clip of one shot is about 130–180 MB, so transfer over a fast connection.

The analysis needs each file's actual frame rate, which is about 239.9 rather than 240, or 119.95 rather than 120. Check that it survived the export.

---

## 6. Processing pipeline

Python 3.13, OpenCV (video decoding and image work), MediaPipe (body pose and face landmarks), NumPy and SciPy (fits and statistics), FFmpeg (audio), Pillow (annotated figures). The full pipeline runs as 16 stages from one driver script and takes about 1–3 hours per 90 clips, depending on the machine. Nearly all of that time goes into reading frames.

### 6.1 Scale and timing

- **Length scale, clip by clip:** a circle is fitted to the cue ball (radius **28.575 mm**, i.e. a 2¼ in ball) in the frames just before contact. Zoom can change between clips, so a fixed scale is never used. The tape bands on the butt give a second scale.
- **Contact time:** the first frame in which the cue ball's leading edge leaves its resting place. The main rule looks for five rising frames in a row above the rest position. Fallback rules handle a ball near the frame edge (a sharp jump after a still spell, robust to 1–2 px flicker). Sub-frame contact time comes from extrapolating the ball's motion back to its rest position. A few clips where the ball leaves the frame almost at once are read by stepping through frames by eye.
- **Light flicker:** hall lighting flickers at 120 Hz, so brightness-based rules work on frame pairs.

### 6.2 Trackers (one output file per clip)

| Tracker | View | What it follows |
|---|---|---|
| Side tracker | A, D, L | Cue ball, the cue's line over the cloth behind the ball, tip position, rear tape band |
| Front tracker | C | Both balls, the shaft's line, the collision frame on cut shots; camera roll calibrated from the table |
| Rear tracker | B | Forearm line, the grip hand's outline through the follow-through |
| Arm-room tracker | B | Bare arm, shirt and trousers segmented by colour; shortest gap between the stroking hand and hip or thigh |
| Grip tracker | Side | A strip of image cut along the tracked cue: how the grip hand moves relative to the cue |
| Pose / face | All | MediaPipe body landmarks (shoulder, elbow, wrist, head) and face and iris landmarks |

### 6.3 How each measurement is made

**Tip height at contact.** The shaft's line is fitted with a robust (Theil–Sen) line through the **last 8 frames before the contact time only**, then extended to the ball. If fewer than 6 of those frames lie within 1 mm of the line, the shot gets **no reading** and is left out of the statistics rather than guessed. One reading is good to about ±0.35 mm.

Frames after contact are excluded because during the 1–2 ms the tip is on the ball, the spinning ball drags the tip along with its surface. That surface speed at the tip is

$$u = \tfrac{5}{2}\, v\, \frac{b}{R}\sqrt{1 - b^2/R^2},$$

for ball speed *v*, offset *b* and ball radius *R*. It moves the cue's line away from centre by 0.5–3 mm within a frame or two, so any fit that includes those frames overstates the offset.

**Aim point vs contact point.** The line of the shaft points at the "aim point". Because the tip is domed, the actual contact point on the ball lies closer to centre, by a **tip factor** of about 0.72–0.76 (0.72 measured from a side photo of the tip, whose dome radius was 10.9 mm). Reports say which of the two a number refers to.

**Tip rise.** Height at contact minus height at the **set position** (the cue held still at the ball just before the final backstroke).

**Cue-ball speed**, read two independent ways:
1. From the picture: the ball's displacement per frame after contact.
2. From the sound: the time from the tip's click to the ball-on-ball click, over the known travel distance. This needs a fixed allowance of about 7 ms for where the tip click sits on the clip's sound clock. It agrees with the picture reading to about 1–2%.

**Bridge pivot and lever.** The cue's lines from one stroke are intersected. If they pass through one point, the bridge is acting as a fixed pivot. The lever ratio (pivot-to-ball over pivot-to-tape-band) converts movement of the back hand into movement of the tip.

**Routine and timing.** From the tape band's track over the whole clip: number of warm-up strokes, seconds over the ball, length of the pause at the back, backswing length, and whether the cue is still accelerating at contact.

**Body angles.** Forearm angle to the cue at contact, elbow and wrist angles, and head and shoulder rise from address to contact and to +0.25 s. MediaPipe's video mode lags during fast motion, so landmarks **at contact** come from single-image mode only. Pose doesn't work from directly behind, which is why the rear view uses the colour-based trackers.

**Cue rotation and aim** (front view): the angle of the cue's line at set compared with contact, and where the cue ball hits the object ball.

**Tip shape** (from one side photo against a dark card): the dome's outline, a fitted radius, and comparisons with a nickel (10.6 mm) and a dime (9.0 mm) profile, scaled from the ferrule width.

### 6.4 Quick readings for 4K/120 drill clips

The full trackers were tuned on 1080p/240 clips. For 4K/120 drill videos a lighter method is used. In the **last frame before the hit**, extend the cue's line to the cue ball and read its height below centre. This is good to about **±2 mm** and is the aim point, not the contact point. The cue ball's speed is read from frame-to-frame displacement (about 5–10%). The shots are found automatically inside the run's video, and each one is matched to its ladder position and result.

### 6.5 Physics models used to interpret the numbers

- **Stop/stun model:** sliding friction μ ≈ 0.2. The ball still slides when it reaches the object ball if the offset is inside a window around the "stun" height for that speed and distance. The window gives the **target tip height** for a stop shot at each ladder position. For example, about 2.4–3.9 mm below centre at 4.1 m/s over 0.58 m.
- **Cue–ball collision:** cue mass from its weight (19 oz, so a mass ratio of 0.315 to the ball), with coefficient of restitution e ≈ 0.73. That gives a ball speed of about 1.32 × cue speed.

---

## 7. Outputs

- **Tip address in tip widths**, with millimetres alongside, e.g. "0.7 tip (8.7 mm) below centre". 1 tip = shaft diameter = 11.75 mm here. Chart axes are in quarter tips. Ball travel distances and bridge lengths stay in mm.
- **Cue-ball face diagrams.** The ball is drawn as seen from behind the cue, with one tip-sized disc per shot at the height the cue pointed. Good shots and missed shots for the same drill and ladder position appear **side by side**, and the missed-shot face has the good shots' mean drawn as a dashed ring. This shows at a glance whether the misses were too high, too low or just scattered.
- **Per-position results:** success rate at each ladder position with 90% Wilson intervals, and the good shots' mean height at each position (the player's actual working line).
- **Annotated stills.** The last frame before each hit, with the cue's line, the ball's fitted circle and the reading drawn in a high-contrast colour (violet reads well against wood and blue cloth).
- **Report page.** An interactive page that leads with what the player does correctly, then what to improve in order of cost. It has an annotated picture for each claim, includes the checklist as one section, and ends with **one** named next test.
- **Data files.** Per-shot CSV and JSON of every reading, with a script that prints every number quoted in the text, so the text can be checked against the data.

---

## 8. Known measurement limits

| Limit | Size / effect |
|---|---|
| Tip height shot to shot, side view (1080p/240) | ±1 mm (position A), ±1.5 mm (position D) |
| Fixed offset between camera set-ups | Up to 2 mm, so **compare absolute heights only within one session and set-up** |
| Quick readings (4K/120, last frame) | About ±2 mm. This is the aim point; multiply by about 0.74 for contact. |
| Comparing across ladder positions | Not reliable yet. The stun model asks for 1.2–1.8× less offset than is read at long positions (cue elevation or speed overread are candidates), so compare **within a position**. |
| Speed | About 2% (picture); about 1.5% from the sound allowance; 5–10% for quick readings |
| Joint angles | About 3° |
| Full cue tracking | Fails on some clips (12 of 70 side-view shots in one session); those shots get fewer measurements |
| Left/right from a side camera | Not visible. "Wide" misses need the front camera. |
| Frame rate | Clips run at 239.9 or 119.95 fps. Counting with 240/120 overstates speeds by 0.05%. |
| Eyes | A 5° change of gaze moves the iris only about 2 px at normal distance. Eye-pattern items need a dedicated face camera close in on the shot line. |
| Reproducibility | Bit-for-bit on one machine with pinned package versions. Across processors (x86 vs Apple silicon) block medians agree to about 0.1 mm, and about 1 shot in 10 moves by more than 0.5 mm. |
| Glasses camera | Tracks where the **head** points, not the eyes. 60 fps can't resolve contact. Built-in stabilization can partly remove the head motion being measured. Maximum clip length is 3 min, so a long run needs several clips. |
| Small samples | One session of 10–20 shots per position is rarely conclusive. Reports state n, the uncertainty and the test, and say plainly when the data is too thin. |

---

## 9. Checklist for a filmed session

1. Charge the phones and clear plenty of storage (4K at 120 fps files are large). Measure the tape band gap.
2. Set up the side tripod (and the front camera if used). Lock focus, exposure and white balance. Turn HDR off.
3. Record a 10 s test clip, play it back and check framing.
4. Shoot each drill run as **one video**. Thumbs up or down to the camera after the last shot.
5. At home: **Photos → Export Unmodified Original** into dated drill/run folders.
6. Run the analysis, check the frame rate and the number of shots found per run, and read the results.
7. Compare with the last session **at the same ladder position and set-up**. Choose one cue for the next run.
