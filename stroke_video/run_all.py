#!/usr/bin/env python3
"""Runs the stroke-video analysis from the filmed clips to the report page, in the order the results depend on.

  python run_all.py --list                 show the stages, in order
  python run_all.py check                  check the inputs: clips against clips.csv, model files, ffmpeg, packages
  python run_all.py all                    every stage
  python run_all.py stop_track stop_sum    only these stages
  python run_all.py --from side_whole      this stage and every later one
  python run_all.py --dry-run all          print the commands without running them
  python run_all.py --keep all             skip a per-clip tracking command when the file it writes is already there:
                                           resumes an interrupted run, or redoes every summary from saved tracks

Each stage is a list of ordinary commands (python <script> <arguments>), so any of them can be run by hand. A stage
writes its printout to out/logs/<stage>.log and stops the run if a command fails. Per-clip commands of a stage run
side by side (--jobs, default 4); the results do not depend on how many run at once.

Folder locations come from paths.py, values set by hand from settings.py. See README.md for what each stage measures.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, NamedTuple

import paths
import settings

PY = sys.executable
LOGS = paths.OUT + "logs/"
DRY = False
KEEP = False
JOBS = 4


class Cmd(NamedTuple):
    args: list[str]
    env: dict[str, str]                         # extra environment variables
    makes: str | None                           # the file a per-clip tracking command writes (looked at by --keep)


def cmd(*args: object, makes: str | None = None, **env: object) -> Cmd:
    return Cmd([str(a) for a in args], {k: str(v) for k, v in env.items()}, makes)


def run(stage: str, cmds: list[Cmd], workers: int = 1) -> None:
    """Run the commands of a stage, `workers` at a time, appending their printout to the stage's log."""
    os.makedirs(LOGS, exist_ok=True)
    log = f"{LOGS}{stage}.log"
    if KEEP:
        todo = [c for c in cmds if not (c.makes and os.path.exists(os.path.join(paths.HERE, c.makes)))]
        if len(todo) < len(cmds):
            print(f"            kept {len(cmds) - len(todo)} of {len(cmds)} per-clip results that are already there", flush=True)
        cmds = todo

    def one(c: Cmd) -> tuple[Cmd, int, str]:
        args, env, _ = c
        if DRY:
            print("   ", " ".join(f"{k}={v}" for k, v in env.items()), " ".join(a if " " not in a else f'"{a}"' for a in args[1:]))
            return c, 0, ""
        r = subprocess.run(args, cwd=paths.HERE, env={**os.environ, **env}, capture_output=True, text=True, check=False)   # failures are counted below
        return c, r.returncode, r.stdout + r.stderr

    if DRY:
        for c in cmds:
            one(c)
        return
    with ThreadPoolExecutor(max(1, min(workers, JOBS))) as pool:
        results = list(pool.map(one, cmds))
    with open(log, "a") as fh:
        fh.writelines(f"$ {' '.join(f'{k}={v}' for k, v in env.items())} {' '.join(args[1:])}\n{text}\n" for (args, env, _), _code, text in results)
    failed = [(c, code) for c, code, _ in results if code != 0]
    if failed:
        raise SystemExit(f"stage {stage}: {len(failed)} of {len(cmds)} commands failed, first: {' '.join(failed[0][0].args[1:])}\nsee {log}")


def load_json(path: str) -> Any:
    with open(path) as fh:
        return json.load(fh)


def track_file(block: str, n: int) -> str:
    return f"out/stop-{n}.npz" if block == "stop" else f"out/{block}/{n}.npz"


def contacts(block: str) -> dict[int, int]:
    """Contact frame of every shot of a block, from the summaries the block's own stage wrote."""
    if block == "stop":
        return {o["n"]: o["contact_frame"] for o in load_json(paths.OUT + "stop_results.json")}
    return {r["n"]: r["c"] for r in load_json(f"{paths.OUT}{block}.json")}


# ------------------------------------------------------------------------------------------------------------ stages
def check() -> None:
    """Inputs: every clip of clips.csv is on disk with the listed size and SHA-256, the model files match, ffmpeg is there"""
    import hashlib

    for name, want in paths.MODEL_SHA256.items():
        with open(paths.model(name), "rb") as fh:
            got = hashlib.sha256(fh.read()).hexdigest()
        assert got == want, f"{name} is not the model file the published numbers were made with (sha256 {got[:12]}..., expected {want[:12]}...)"
    assert shutil.which("ffmpeg"), "ffmpeg is not on the PATH (the sound of the clips is read with it)"
    assert os.path.exists(paths.SHOT_LOG), paths.SHOT_LOG
    for b in paths.BLOCKS:
        paths.clips(b)
    run("check", [cmd(PY, "make_manifest.py", "--check")])
    if not DRY:
        import cv2
        import matplotlib
        import mediapipe
        import numpy
        import PIL
        import scipy

        print("   python", sys.version.split()[0], "| numpy", numpy.__version__, "| scipy", scipy.__version__, "| opencv", cv2.__version__,
              "| mediapipe", mediapipe.__version__, "| pillow", PIL.__version__, "| matplotlib", matplotlib.__version__)


def _track(stage: str, blocks: tuple[str, ...]) -> None:
    for b in blocks:
        if b != "stop":
            os.makedirs(f"{paths.OUT}{b}", exist_ok=True)
    run(stage, [cmd(PY, "track.py", clip, track_file(b, n), makes=track_file(b, n), **settings.track_env(b, n))
                for b in blocks for n, clip in enumerate(paths.clips(b), 1)], JOBS)


def _pose(stage: str, blocks: tuple[str, ...]) -> None:
    """Per-frame pose over the final stroke (300 frames before contact to 60 after), contact frame handed over."""
    cmds = []
    for b in blocks:
        clips = paths.clips(b)
        for n, c in sorted(contacts(b).items()):
            out = f"out/posei-{n}.npy" if b == "stop" else f"out/{b}/pose{n}.npy"
            cmds.append(cmd(PY, "pose_img.py", clips[n - 1], track_file(b, n), out, 300, 60, makes=out, CFRAME=c))
    run(stage, cmds, JOBS)


def stop_track() -> None:
    """Long stops (camera A, 15 clips): cue ball, cue line, tip and rear tape band in every frame -> out/stop-<n>.npz"""
    _track("stop_track", ("stop",))


def stop_sum() -> None:
    """Long stops: contact, scale, stroke metrics, sound, the per-shot table, and the first keys of report/data.json"""
    clips = paths.clips("stop")
    run("stop_sum", [cmd(PY, "runall.py")])
    run("stop_sum", [cmd(PY, "stop_table.py")])
    c = {} if DRY and not os.path.exists(paths.OUT + "stop_results.json") else contacts("stop")
    run("stop_sum", [cmd(PY, "pose.py", clips[n - 1], track_file("stop", n), f"out/pose-{n}.npy", makes=f"out/pose-{n}.npy", CFRAME=c.get(n, 0))
                     for n in range(1, 16)], JOBS)
    run("stop_sum", [cmd(PY, "export.py")])
    _pose("stop_sum", ("stop",))
    run("stop_sum", [cmd(PY, "angles.py"), cmd(PY, "frames.py"), cmd(PY, "frames2.py", 5)])


def side_d() -> None:
    """Side-pocket stop, follow and draw (camera D, 30 clips): tracks, block summaries, per-frame pose"""
    blocks = ("dstop", "dfollow", "ddraw")
    _track("side_d", blocks)
    run("side_d", [cmd(PY, "block.py", b) for b in blocks])
    _pose("side_d", blocks)
    run("side_d", [cmd(PY, "fig_dstop.py")])


def side_a() -> None:
    """Long draw and slow follow (camera A, 25 clips): tracks, block summaries, per-frame pose"""
    blocks = ("adraw", "afollow")
    _track("side_a", blocks)
    run("side_a", [cmd(PY, "block.py", b) for b in blocks])
    _pose("side_a", blocks)


def rear_first() -> None:
    """Fast follow from behind (camera B, 10 clips), first pass: forearm and hand outline -> out/rear/<n>.npy, out/rear.json"""
    os.makedirs(paths.OUT + "rear", exist_ok=True)
    run("rear_first", [cmd(PY, "rear.py", clip, settings.REAR_TIP_CLICK_S[os.path.basename(clip)], f"out/rear/{n}.npy", f"out/rear/dbg{n}.jpg",
                           makes=f"out/rear/{n}.npy") for n, clip in enumerate(paths.clips("rear"), 1)], JOBS)
    run("rear_first", [cmd(PY, "rear_sum.py")])


def cut_first() -> None:
    """Cut shots from the front (camera C, 10 clips), first pass: balls and cue line -> out/cut/<n>.npz, out/cut.json"""
    os.makedirs(paths.OUT + "cut", exist_ok=True)
    run("cut_first", [cmd(PY, "cut.py", clip, f"out/cut/{n}.npz", f"out/cut/dbg{n}", makes=f"out/cut/{n}.npz")
                      for n, clip in enumerate(paths.clips("cut"), 1)], JOBS)
    run("cut_first", [cmd(PY, "cutsum.py")])


def data1() -> None:
    """Finish report/data.json (all first-pass keys), the first-pass figures, and the list of side-view clips"""
    run("data1", [cmd(PY, "export_blocks.py"), cmd(PY, "frames3.py"), cmd(PY, "make_jobs.py")])


def side_whole() -> None:
    """All 70 side clips over the whole clip: sparse pose, routine timeline, impact, bridge and pivot, posture, lever"""
    os.makedirs(paths.OUT + "sp", exist_ok=True)
    os.makedirs(paths.OUT + "diag", exist_ok=True)
    jobs = [] if DRY and not os.path.exists(paths.OUT + "side_jobs.json") else paths.side_jobs()
    run("side_whole", [cmd(PY, "pose_sparse.py", clip, c, f"out/sp/{b}_{n}.npz", makes=f"out/sp/{b}_{n}.npz") for b, n, clip, c, _ in jobs], max(1, JOBS // 2))
    run("side_whole", [cmd(PY, s) for s in ("routine2.py", "impact.py", "side_extra.py", "pose_side.py", "lever2.py", "pivot_late.py")])


def _front_calibration() -> None:
    """Front view: camera calibration, iris fit and camera roll, which depend on one another.

    The calibration reads the iris fit and the camera roll, and both need a first calibration. So: calibrate without
    them, fit the irises, calibrate again, then alternate roll check and calibration until a roll check returns the
    roll the last calibration was made with, to within 1e-6 degrees. The run stops on that roll check, as the first
    run did: front_cal.json is then one roll check older than front_roll.json (the two rolls differ by 2e-8 degrees
    in this session, and one more calibration would move no value by more than 2e-7).
    """
    for f in ("eyes_direct.json", "front_roll.json"):
        if not DRY and os.path.exists(paths.OUT + f):
            os.remove(paths.OUT + f)
    run("front", [cmd(PY, "front_cal.py"), cmd(PY, "eye_windows.py"), cmd(PY, "eyes_direct.py"), cmd(PY, "front_cal.py")])
    roll = None
    for _ in range(6):
        run("front", [cmd(PY, "roll_check.py")])
        if DRY:
            run("front", [cmd(PY, "front_cal.py")])            # printed once; a real run repeats the pair until the roll settles
            break
        new = load_json(paths.OUT + "front_roll.json")["roll_deg"]
        if roll is not None and abs(new - roll) < 1e-6:
            break
        roll = new
        run("front", [cmd(PY, "front_cal.py")])
    else:
        raise SystemExit("stage front: the camera roll did not settle within 6 rounds of roll check and calibration")


def front() -> None:
    """Cut shots, second pass: face mesh, ball and cue geometry, camera calibration, iris fit, camera roll"""
    for d in ("face", "front", "eyes", "diag", "tmp"):
        os.makedirs(paths.OUT + d, exist_ok=True)
    clips = paths.clips("cut")
    import numpy as np

    c = {n: (0 if DRY and not os.path.exists(f"{paths.OUT}cut/{n}.npz") else int(np.load(f"{paths.OUT}cut/{n}.npz")["c"])) for n in range(1, 11)}
    run("front", [cmd(PY, "face_pass.py", clips[n - 1], c[n], f"out/face/{n}.npz", 2, 11, 3.5, makes=f"out/face/{n}.npz") for n in range(1, 11)], max(1, JOBS - 1))
    for script in ("front2.py", "front_size.py", "front_ob.py", "ballsize.py", "front_ft.py"):     # front_ob rewrites part of front_size's file
        run("front", [cmd(PY, script, n) for n in range(1, 11)], JOBS)
    _front_calibration()
    run("front", [cmd(PY, "pupil_check.py")])


def rear_second() -> None:
    """Fast follow from behind, second pass: clicks from the sound, feet, follow-through; then the room between hand and body

    rear2.py writes out/rear2.json. armroom.py then reads the last five seconds before contact of each clip for the
    room between the hand and the hip and thigh -> out/armroom/<n>.npy, out/armroom.json"""
    run("rear_second", [cmd(PY, "rear2.py")])
    run("rear_second", [cmd(PY, "armroom.py")])


def grip() -> None:
    """Grip hand on all 70 side clips: strips along the cue, summary, statistics, arm readings by one rule, checks"""
    os.makedirs(paths.OUT + "grip", exist_ok=True)
    run("grip", [cmd(PY, "grip.py", "run", b, makes=f"out/grip/{b}_{len(paths.clips(b))}.npz") for b in paths.SIDE], max(1, JOBS // 2))
    run("grip", [cmd(PY, "grip_sum.py"), cmd(PY, "grip_sum.py", "stop", "adraw", "afollow", GRIP_RW=85),
                 cmd(PY, "grip_sum.py", "stop", "adraw", "afollow", GRIP_RW=115)])
    run("grip", [cmd(PY, s) for s in ("grip_stats.py", "pose_contact.py", "grip_pivot.py", "grip_vs_pose.py", "grip_ring.py", "grip_tone.py")])


def data2() -> None:
    """report/data2.json: everything measured after the first pass, then the grip and arm keys"""
    run("data2", [cmd(PY, "export2.py"), cmd(PY, "export_grip.py"), cmd(PY, "grip_sheet.py")])


def figures() -> None:
    """The annotated pictures of the report (the first-pass ones were drawn in stop_sum, side_d and data1)"""
    cmds = [cmd(PY, "fig_side.py", "strip", "stop:8:strip_stop", "adraw:13:strip_draw", "afollow:8:strip_follow", "ddraw:5:strip_sdraw"),
            cmd(PY, "fig_side.py", "ghost"), cmd(PY, "fig_side.py", "bridge"), cmd(PY, "fig_sheets.py", "side"),
            cmd(PY, "fig_front.py", "addr"), cmd(PY, "fig_front.py", "eyes"), cmd(PY, "fig_front.py", "strobe"), cmd(PY, "fig_front.py", "ft"),
            cmd(PY, "fig_front.py", "sheet"), cmd(PY, "fig_rear.py", "stance", "feet", "sheet", "room", "room_sheet"), cmd(PY, "fig_cal.py"),
            cmd(PY, "fig_grip.py"), cmd(PY, "fig_hero.py"), cmd(PY, "tip_shape.py")]
    if settings.CONTACT_READING == "before_hit":
        cmds.append(cmd(PY, "fig_kick.py"))            # the cue's line before and after the hit: only that reading's page shows it
    run("figures", cmds)


def page_folder() -> str:
    """The page parts that go with the run's reading of the tip height at contact: page_before_hit/ is the page as
    published since 2026-11-30, with the reading of contact_height.py; page/ is the page as first published, with the
    first reading (other text, two charts and four pictures fewer). Each folder holds its own build.py."""
    return "page" if settings.CONTACT_READING == "first" else "page_before_hit"


def page() -> None:
    """Build report/index.html from the page parts"""
    run("page", [cmd(PY, f"{page_folder()}/build.py", paths.REPORT)])


def extras() -> None:
    """Side results the report does not use: arm printout per block, first front geometry, gaze from the face mesh"""
    run("extras", [cmd(PY, "armblock.py", "dfollow", "dstop", "ddraw"), cmd(PY, "armblock.py", "adraw", "afollow"),
                   cmd(PY, "front_geo.py", 5350), cmd(PY, "gaze.py")])


STAGES: dict[str, Callable[[], None]] = {f.__name__: f for f in (
    check, stop_track, stop_sum, side_d, side_a, rear_first, cut_first, data1, side_whole, front, rear_second, grip, data2, figures, page, extras)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stages", nargs="*", help="stage names, or 'all'")
    ap.add_argument("--from", dest="start", help="run this stage and every later one")
    ap.add_argument("--list", action="store_true", help="list the stages")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    ap.add_argument("--keep", action="store_true", help="skip a per-clip tracking command when the file it writes is already there")
    ap.add_argument("--jobs", type=int, default=4, help="per-clip commands run side by side (default 4)")
    a = ap.parse_args()
    DRY, KEEP, JOBS = a.dry_run, a.keep, a.jobs
    names = list(STAGES)
    if a.list or not (a.stages or a.start):
        for n in names:
            print(f"{n:12s} {STAGES[n].__doc__.strip().splitlines()[0]}")
        sys.exit(0)
    todo = names[names.index(a.start):] if a.start else (names if a.stages == ["all"] else a.stages)
    unknown = [n for n in todo if n not in STAGES]
    if unknown:
        sys.exit(f"unknown stage {unknown}; --list shows the stages")
    os.makedirs(paths.REPORT, exist_ok=True)
    timing = {}
    for n in todo:
        t0 = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] {n}: {STAGES[n].__doc__.strip().splitlines()[0]}", flush=True)
        STAGES[n]()
        timing[n] = round(time.time() - t0, 1)
        print(f"            done in {timing[n]:.0f} s", flush=True)
        if not DRY:
            os.makedirs(LOGS, exist_ok=True)
            old = load_json(LOGS + "timing.json") if os.path.exists(LOGS + "timing.json") else {}
            with open(LOGS + "timing.json", "w") as fh:
                json.dump({**old, **timing}, fh, indent=1)
