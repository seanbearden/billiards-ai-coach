"""Job lists for the 28 Nov clips: full-frame hero cuts, half-size wall cuts and native crops round the cue ball.
Every cut starts 720 frames before the contact frame of the tracks and holds 1200 frames."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SV = HERE.parent / "sv"
clips = json.loads((HERE / "clips28.json").read_text())
side = {(b, n): (c, trk) for b, n, _p, c, trk in json.loads((SV / "out/side_jobs.json").read_text())}
cal = {s["n"]: s for s in json.loads((SV / "out/front_cal.json").read_text())["shots"]}
DONE_WALL = set("adraw_02 adraw_04 adraw_07 adraw_09 adraw_12 adraw_14 afollow_02 afollow_03 afollow_06 afollow_07 afollow_10 "
                "ddraw_01 ddraw_03 ddraw_06 ddraw_08 dfollow_01 dfollow_04 dfollow_06 dfollow_08 dstop_01 dstop_05 dstop_06 "
                "dstop_10 rear_01 stop_01 stop_02 stop_05 stop_06 stop_09 stop_10 stop_13 stop_14".split())
HERO = ["stop_08", "stop_03", "adraw_13", "cut_04", "cut_09", "stop_05", "ddraw_05", "afollow_08", "rear_01", "dstop_06",
        "stop_12", "adraw_05"]
PRE, NF = 720, 1200
LIM = "-frames:v 1200 -vsync 0 -an"
X264W = LIM + " -c:v libx264 -preset veryfast -crf 26 -pix_fmt yuv420p"
X264C = LIM + " -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p"
X264H = LIM + " -c:v libx264 -preset fast -crf 18 -pix_fmt yuv420p"


def crop_box(c: dict) -> tuple[int, int, int, int] | None:
    b, n = c["block"], c["n"]
    if (b, n) in side:
        z = np.load(SV / side[(b, n)][1], allow_pickle=True)
        bx, by = float(z["ball0"][0]), float(z["ball0"][1])
        w, h = 640, 360
        x0 = int(np.clip(round(bx - 480), 0, c["w"] - w)) // 2 * 2
        y0 = int(np.clip(round(by - 200), 0, c["h"] - h)) // 2 * 2
        return w, h, x0, y0
    if b == "cut":
        s = cal[n]
        w, h = 720, 720
        x0 = int(np.clip(round(s["cb_x"] - 360), 0, 1080 - w)) // 2 * 2
        y0 = int(np.clip(round(s["cb_y"] - 440), 0, 1920 - h)) // 2 * 2
        return w, h, x0, y0
    return None


meta, hero, wall = {}, [], []
for c in clips:
    name = f"{c['block']}_{c['n']:02d}"
    ss = (c["c"] - PRE - 0.5) / c["fps"]
    src = f'-nostdin -v error -y -ss {ss:.5f} -i "$SRC/{c["rel"]}"'
    box = crop_box(c)
    meta[name] = dict(block=c["block"], n=c["n"], c=c["c"], k0=c["c"] - PRE, fps=c["fps"], ss=round(ss, 5), crop=box, rel=c["rel"])
    if name in HERO:
        hero.append((HERO.index(name), f'hero28/{name}.mp4\tffmpeg {src} {X264H} "$TMP/h_{name}.mp4" && mv "$TMP/h_{name}.mp4" "$CUTS/hero28/{name}.mp4"'))
    w_out, c_out = f'"$TMP/w_{name}.mp4"', f'"$TMP/c_{name}.mp4"'
    if box is None:
        if name not in DONE_WALL:
            wall.append(f'wall28/{name}.mp4\tffmpeg {src} -vf scale=iw/2:ih/2 {X264W} {w_out} && mv {w_out} "$CUTS/wall28/{name}.mp4"')
        continue
    cw, ch, x0, y0 = box
    if name in DONE_WALL:
        wall.append(f'crop28/{name}.mp4\tffmpeg {src} -vf crop={cw}:{ch}:{x0}:{y0} {X264C} {c_out} && mv {c_out} "$CUTS/crop28/{name}.mp4"')
    else:
        fc = f'-filter_complex "[0:v]split=2[a][b];[a]scale=iw/2:ih/2[w];[b]crop={cw}:{ch}:{x0}:{y0}[c]"'
        wall.append(f'crop28/{name}.mp4\tffmpeg {src} {fc} -map "[w]" {X264W} {w_out} -map "[c]" {X264C} {c_out} '
                    f'&& mkdir -p "$CUTS/wall28" && mv {w_out} "$CUTS/wall28/{name}.mp4" && mv {c_out} "$CUTS/crop28/{name}.mp4"')
refit = []
for c in clips:
    if c["block"] != "cut":
        continue
    t0 = (c["c"] - 420 - 0.5) / c["fps"]
    refit.append(f'refit/med_{c["n"]:02d}.png\tmkdir -p "$TMP/rf{c["n"]}" && ffmpeg -nostdin -v error -y -ss {t0:.5f} -i "$SRC/{c["rel"]}" '
                 f'-vf "select=not(mod(n\\,12))" -frames:v 15 -vsync 0 -an "$TMP/rf{c["n"]}/f_%03d.png" && python3 "$CUTS/jobs/median.py" "$TMP/rf{c["n"]}" '
                 f'"$TMP/med_{c["n"]:02d}.png" && rm -rf "$TMP/rf{c["n"]}" && mv "$TMP/med_{c["n"]:02d}.png" "$CUTS/refit/med_{c["n"]:02d}.png"')
(HERE / "jobs/08_refit.list").write_text("\n".join(refit) + "\n")
(HERE / "jobs/05_pts.list").write_text('pts/pts.tar.gz\tbash "$CUTS/jobs/pts.sh"\n')
(HERE / "jobs/10_hero28.list").write_text("\n".join(x for _, x in sorted(hero)) + "\n")
(HERE / "jobs/20_wall28.list").write_text("\n".join(wall) + "\n")
(HERE / "cuts28.json").write_text(json.dumps(meta, indent=1))
print(len(hero), "hero", len(wall), "wall/crop lines")
print(wall[0][:400]); print(wall[40][:600]); print(sorted(hero)[3][1][:400])
