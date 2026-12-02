#!/usr/bin/env python3
"""Redoes, from saved tracks, every summary that reads the tip height at contact or a file made from it.

  python contact_chain.py                                         with the published reading, the one of contact_height.py
  STROKE_CONTACT_READING=first python contact_chain.py            with the reading of the report's first version

Use it in a copy of a finished run's folder, with STROKE_REPORT pointing at a copy of that run's report folder, and
compare the copy with the original afterwards (compare.py): this is how the switch settings.CONTACT_READING was
checked, and it shows what the other reading changes. It takes about 7 minutes on 4 cores and tracks nothing.

The commands are those of run_all.py's stages stop_sum, side_d, side_a, data1, side_whole, grip and data2 that come
after the tracking, in the same order: 20 scripts. They write the long-stop table, the five block summaries, both data
files of the report and the summaries in between.

  python contact_chain.py --report        the same, then every picture that shows a contact height, and the page

With --report it goes on to the report itself: the grip sheet, the four picture scripts of the first pass (frames.py,
frames2.py, fig_dstop.py, frames3.py), the stage `figures` (fig_sheets.py draws the contact height into the every-shot
sheets; with the reading of contact_height.py the stage also draws fig_kick.py's four pictures) and the stage `page`,
which builds the page that goes with the reading (run_all.page_folder). That is the whole way from a finished run to
the report with the other reading, about 12 minutes more. `python run_all.py --keep all` would do the same and redo
every other summary from the saved tracks as well.
"""
from __future__ import annotations

import sys
import time

import paths
import run_all
import settings

BLOCKS = ("dstop", "dfollow", "ddraw", "adraw", "afollow")
AFTER_BLOCKS = ("export_blocks.py", "make_jobs.py", "routine2.py", "impact.py", "side_extra.py", "pose_side.py", "lever2.py",
                "pivot_late.py")
AFTER_GRIP = ("grip_stats.py", "pose_contact.py", "grip_pivot.py", "grip_vs_pose.py", "grip_ring.py", "grip_tone.py", "export2.py",
              "export_grip.py")


def main() -> None:
    py, cmd, stage = run_all.PY, run_all.cmd, "contact_chain"
    steps = [
        [cmd(py, "stop_table.py")],
        [cmd(py, "export.py")],
        [cmd(py, "block.py", b) for b in BLOCKS],                       # side by side: they do not read one another
        *[[cmd(py, s)] for s in AFTER_BLOCKS],
        [cmd(py, "grip_sum.py")],
        [cmd(py, "grip_sum.py", "stop", "adraw", "afollow", GRIP_RW=85)],
        [cmd(py, "grip_sum.py", "stop", "adraw", "afollow", GRIP_RW=115)],
        *[[cmd(py, s)] for s in AFTER_GRIP],
    ]
    print(f"tip height at contact read as: {settings.CONTACT_READING}; results in {paths.OUT}, report data in {paths.REPORT}")
    t0 = time.time()
    for cmds in steps:
        t1 = time.time()
        run_all.run(stage, cmds, len(cmds))
        first = cmds[0]
        what = f"{first.args[1]} x{len(cmds)}" if len(cmds) > 1 else " ".join([*(f"{k}={v}" for k, v in first.env.items()), *first.args[1:]])
        print(f"  {time.time() - t1:5.0f} s  {what}", flush=True)
    print(f"done in {time.time() - t0:.0f} s; printout in {run_all.LOGS}{stage}.log")
    if "--report" in sys.argv[1:]:
        t1 = time.time()
        run_all.run(stage, [cmd(py, "grip_sheet.py")])
        for args in (("frames.py",), ("frames2.py", 5), ("fig_dstop.py",), ("frames3.py",)):
            run_all.run(stage, [cmd(py, *args)])
        run_all.figures()
        run_all.page()
        print(f"pictures and page ({run_all.page_folder()}/) in {time.time() - t1:.0f} s; printout in {run_all.LOGS}figures.log and page.log")


if __name__ == "__main__":
    main()
