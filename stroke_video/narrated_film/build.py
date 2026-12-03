"""Build the film.

    python build.py voices            fetch the narration (one request per spoken segment; text only leaves the machine)
    python build.py plan              scene order, lengths and cue times
    python build.py render <id> ...   render scenes to out/scenes/<id>.mp4 (silent) with their overlay checks
    python build.py renderall [-j 4]  render every scene that is not up to date, several at a time
    python build.py join              narration track, joined film, out/stroke_film.mp4
    python build.py check             every overlay check of every scene against its tolerance
    python build.py sheets            contact sheets of the finished film, one frame every 2 s

A scene is rendered again only when its narration, its length, its place in the film or the code changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import core
import fx
import voice

HERE = Path(__file__).resolve().parent
SCENES_DIR = core.OUT / "scenes"
FILM = core.OUT / "stroke_film.mp4"
ORDER = ["title", "filmed", "found", "map",
         "card_correct", "pivot", "arm", "speed", "tempo", "grip", "head", "aim",
         "card_improve", "rise", "risewall", "faces28", "risetypes", "turn", "draw", "routine", "headup",
         "card_drills", "f2run", "f2rates", "f2pos3", "f2faces", "f2pos4", "f4",
         "next", "end"]
TOL = {"ball outline": 0.8, "cue line": 1.5, "cue-ball path": 1.5}     # px, median distance of a drawn overlay from the pixels
MODS = ("scenes_a", "scenes_b", "scenes_c", "scenes_d", "scenes_e", "scenes_f", "scenes_g")


def all_scenes() -> dict[str, dict]:
    import importlib
    out = {}
    for mod in MODS:
        for s in importlib.import_module(mod).SCENES:
            out[s["id"]] = s
    assert sorted(out) == sorted(ORDER), (sorted(set(out) ^ set(ORDER)))
    return out


def plan(scenes: dict[str, dict], fetch: bool = False) -> list[core.Ctx]:
    """Every scene's context, with its place in the film. Lengths come from the voice files."""
    durs = [core.make_ctx(scenes[k], fetch=fetch).dur for k in ORDER]
    total = float(sum(durs))
    bounds, acc = [], 0.0
    for i, k in enumerate(ORDER[:-1]):
        acc += durs[i]
        if scenes[ORDER[i + 1]]["part"] != scenes[k]["part"]:
            bounds.append(acc / total)
    assert len(bounds) == len({scenes[k]['part'] for k in ORDER}) - 1, bounds
    out, t = [], 0.0
    for k, d in zip(ORDER, durs):
        c = core.make_ctx(scenes[k], t, total, bounds)
        assert abs(c.dur - d) < 1e-9
        out.append(c)
        t += d
    return out


def code_sig() -> str:
    h = hashlib.sha1()
    for p in sorted(HERE.glob("*.py")):
        if p.name not in ("build.py", "preview.py", "music.py") and not p.name.startswith(("chk", "survey", "make_jobs", "refit", "check_", "limbs",
                                                                              "side_limbs", "ballshape", "reread")):
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def scene_sig(scene: dict, c: core.Ctx, code: str) -> str:
    return hashlib.sha1(json.dumps([scene["say"], round(c.dur, 4), round(c.film0, 4), round(c.total, 4), c.bounds, code]).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- voices
def cmd_voices(a) -> None:
    scenes = all_scenes()
    texts = []
    for k in (a.ids or ORDER):
        texts += [s["text"] for s in core.segments(scenes[k]["say"]) if s["text"]]
    need = [t for t in dict.fromkeys(texts) if not voice.have(t)]
    print(f"{len(texts)} segments, {len(need)} to fetch, {sum(len(t) for t in need)} characters")

    def one(t: str):
        for attempt in range(4):
            try:
                voice.samples(t, True)
                return None
            except Exception as e:  # noqa: BLE001  (the message never holds the key: it travels in a header)
                err = f"{type(e).__name__}: {getattr(e, 'code', '')} {getattr(e, 'reason', '')}"
                time.sleep(1.5 * (attempt + 1))
        return err

    with ThreadPoolExecutor(4) as ex:
        errs = [e for e in ex.map(one, need) if e]
    print("failed:", len(errs), sorted(set(errs))[:3])
    tot = sum(voice.seconds(t) or 0 for t in texts)
    print(f"voice: {tot:.1f} s over {len(texts)} segments; missing {sum(not voice.have(t) for t in texts)}")
    if errs:
        sys.exit(1)


def cmd_plan(a) -> None:
    scenes = all_scenes()
    P = plan(scenes)
    for c in P:
        est = sum(1 for _, _, t in c.segs if not voice.have(t))
        print(f"{c.film0:7.1f}  {c.sid:13s} {c.dur:6.2f} s  voice {c.voice:5.1f}  cues " +
              " ".join(f"{k}={v:.1f}" for k, v in c.cues.items()) + ("   (no voice yet)" if est else ""))
    print(f"total {P[-1].film0 + P[-1].dur:.1f} s = {(P[-1].film0 + P[-1].dur) / 60:.2f} min; part bounds {[round(b, 3) for b in P[0].bounds]}")


# ---------------------------------------------------------------- render
def cmd_render(a) -> None:
    scenes = all_scenes()
    P = {c.sid: c for c in plan(scenes)}
    code = code_sig()
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    for sid in a.ids:
        c, sc = P[sid], scenes[sid]
        out = SCENES_DIR / f"{sid}.mp4"
        t0 = time.time()
        core.render(sc, c, out, crf=a.crf)
        n = int(round(c.dur * fx.FPS))
        (SCENES_DIR / f"{sid}.done").write_text(json.dumps(dict(sig=scene_sig(sc, c, code), frames=n, dur=c.dur, seconds=round(time.time() - t0, 1))))
        print(f"{sid}: {n} frames in {time.time() - t0:.0f} s ({n / max(time.time() - t0, 1e-6):.1f} fps)", flush=True)


def stale(scenes, P, code) -> list[str]:
    out = []
    for c in P:
        d = SCENES_DIR / f"{c.sid}.done"
        ok = d.exists() and (SCENES_DIR / f"{c.sid}.mp4").exists() and json.loads(d.read_text())["sig"] == scene_sig(scenes[c.sid], c, code)
        if not ok:
            out.append(c.sid)
    return out


def cmd_renderall(a) -> None:
    scenes = all_scenes()
    P = plan(scenes)
    todo = [k for k in stale(scenes, P, code_sig()) if not a.only or k in a.only]
    todo.sort(key=lambda k: -next(c.dur for c in P if c.sid == k))          # longest first
    print("to render:", todo, flush=True)
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    running: list[tuple[str, subprocess.Popen, float]] = []
    failed = []
    while todo or running:
        while todo and len(running) < a.j:
            k = todo.pop(0)
            log = (SCENES_DIR / f"{k}.log").open("w")
            running.append((k, subprocess.Popen([sys.executable, "build.py", "render", k, "--crf", str(a.crf)], cwd=HERE, stdout=log,
                                                stderr=subprocess.STDOUT), time.time()))
        time.sleep(1.0)
        for item in list(running):
            k, p, t0 = item
            if p.poll() is not None:
                running.remove(item)
                ok = p.returncode == 0 and (SCENES_DIR / f"{k}.done").exists()
                print(f"{'ok  ' if ok else 'FAIL'} {k} {time.time() - t0:.0f} s", flush=True)
                if not ok:
                    failed.append(k)
    print("failed:", failed)
    if failed:
        sys.exit(1)


# ---------------------------------------------------------------- subtitles and chapters
def _stamp(t: float) -> str:
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def _split(sent: str, limit: int) -> list[str]:
    import re
    if len(sent) <= limit:
        return [sent]
    cands = [m.end() for m in re.finditer(r"[,;] ", sent)] or [m.end() for m in re.finditer(r" ", sent)]
    cut = min(cands, key=lambda i: abs(i - len(sent) / 2))
    return _split(sent[:cut].strip(), limit) + _split(sent[cut:].strip(), limit)


def _chunks(text: str, limit: int = 84) -> list[str]:
    """A spoken segment as subtitle-sized pieces: sentences, cut at the comma (or word) nearest the middle when long."""
    import re
    out: list[str] = []
    for sent in re.split(r"(?<=[.?!:])\s+", text):
        for piece in _split(sent, limit):
            if out and len(out[-1]) + 1 + len(piece) <= 44:        # very short pieces stay together
                out[-1] += " " + piece
            else:
                out.append(piece)
    return out


def subtitles(P: list[core.Ctx]) -> str:
    rows = []
    for c in P:
        for t0, d, text in c.segs:
            if not text:
                continue
            parts = _chunks(text)
            w = [core._weight(x) for x in parts]
            t = c.film0 + t0
            for x, wi in zip(parts, w):
                dt = d * wi / sum(w)
                rows.append((t, t + dt, x))
                t += dt
    out = []
    for i, (a, b, x) in enumerate(rows):
        b = min(b + 0.25, rows[i + 1][0] - 0.02) if i + 1 < len(rows) else b + 0.25
        two = x if len(x) <= 44 else x[:x.rfind(" ", 0, len(x) // 2 + 6)] + "\n" + x[x.rfind(" ", 0, len(x) // 2 + 6) + 1:]
        out.append(f"{i + 1}\n{_stamp(a)} --> {_stamp(b)}\n{two}\n")
    return "\n".join(out)


def chapters(scenes: dict, P: list[core.Ctx], total: float) -> str:
    out = [";FFMETADATA1", "title=Stroke analysis: 28 and 30 November 2026"]
    starts = []
    for c in P:
        part = scenes[c.sid]["part"]
        if not starts or starts[-1][0] != part:
            starts.append((part, c.film0))
    for i, (part, t0) in enumerate(starts):
        t1 = starts[i + 1][1] if i + 1 < len(starts) else total
        out += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={int(round(t0 * 1000))}", f"END={int(round(t1 * 1000))}", f"title={core.PARTS[part]}"]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- join
# The voice files peak at -3 dBFS but are quiet on average (-24 LUFS). A fixed gain with a look-ahead limiter at
# -1.5 dBFS brings the track to about -16.6 LUFS; the limiter acts on about 0.2 % of the samples.
LOUD = "alimiter=level_in=2.6:limit=0.84:attack=5:release=60:level=0"


# The sound bed (music.py) is made in code and mixed under the narration: down while the narrator speaks, up in the
# pauses, and carrying the film where there is no voice (the title's first seconds, the chapter cards, the closing card).
SOUND = {0: "home", 2: "home", 3: "minor", 4: "steady", 5: "home"}          # the bed's chords, by part
SAFE = "alimiter=level_in=1:limit=0.89:attack=5:release=50:level=0"         # a guard only: the mix stays under -3 dBFS


def sound_plan(scenes: dict, P: list[core.Ctx], total: float) -> tuple[list, list, list]:
    """(sections, events, feature stretches) of the sound bed, in film time, from the scenes. A feature stretch is
    (start, end, the bed's level in its pauses in dB): the title, each chapter card and the closing card."""
    sections, evs, feature = [], [], []
    for c in P:
        name = SOUND[scenes[c.sid]["part"]]
        if not sections or sections[-1][1] != name:
            sections.append((round(c.film0, 3), name))
        fn = scenes[c.sid].get("sfx")
        for e in (fn(c) if fn else []):
            g = float(e[2]) if len(e) > 2 else 1.0
            evs.append((e[0], round(c.film0 + e[1], 3), g if c.sid == "title" else round(0.7 * g, 3)))    # softer under the voice
        if c.sid.startswith("card_"):                     # a soft hit opens each chapter
            evs.append(("hit", round(c.film0 + 0.05, 3), 0.3))
            feature.append((c.film0, c.film0 + c.dur, -4.0))
    feature += [(0.0, P[0].dur, 2.0), (P[-1].film0 - 0.3, total, 0.0)]
    return sections, evs, sorted(feature)


def loudness(path: Path) -> dict:
    """Integrated loudness, loudness range and true peak of a file's sound (EBU R 128, measured by ffmpeg)."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-map", "0:a:0", "-af", "ebur128=peak=true", "-f", "null",
                        "-"], capture_output=True, text=True, check=True).stderr
    tail = r[r.rindex("Summary:"):]
    num = lambda key: float(tail.split(key)[1].split()[0])
    return dict(integrated_lufs=num("I:"), range_lu=num("LRA:"), true_peak_dbfs=num("Peak:"))


def cmd_join(a) -> None:
    scenes = all_scenes()
    P = plan(scenes)
    left = stale(scenes, P, code_sig())
    if left and not a.force:
        sys.exit(f"not up to date: {left}")
    for c in P:        # whatever else changed, every scene file must hold exactly the planned number of frames
        d = json.loads((SCENES_DIR / f"{c.sid}.done").read_text())
        assert d["frames"] == int(round(c.dur * fx.FPS)), (c.sid, d["frames"], c.dur * fx.FPS)
    total = P[-1].film0 + P[-1].dur
    # the narration track of the whole film, placed sample by sample
    x = np.zeros(int(round(total * voice.SR)) + voice.SR // 2, np.float32)
    n_seg = 0
    for c in P:
        for t0, d, text in c.segs:
            if not text:
                continue
            s = voice.samples(text, fetch=False)
            assert s is not None, f"no voice for: {text[:50]}"
            i = int(round((c.film0 + t0) * voice.SR))
            x[i:i + len(s)] += s
            n_seg += 1
    x = x[:int(round(total * voice.SR))]
    print(f"narration: {n_seg} segments, peak {np.abs(x).max():.2f}")
    wav = core.OUT / "narration.wav"
    voice.write_wav(wav, x)
    srt = core.OUT / "stroke_film.srt"
    srt.write_text(subtitles(P))
    meta = core.OUT / "chapters.txt"
    meta.write_text(chapters(scenes, P, total))
    lst = core.OUT / "scenes.txt"
    lst.write_text("".join(f"file '{(SCENES_DIR / (c.sid + '.mp4')).as_posix()}'\n" for c in P))
    silent = core.OUT / "film_silent.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(silent)], check=True)
    if a.no_music:
        film, sound, af, stats = core.OUT / "stroke_film_voice_only.mp4", wav, LOUD, dict(music=False)
    else:
        import music
        loud = core.OUT / "narration_loud.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-af", LOUD, "-ar", str(music.SR), "-ac", "1",
                        "-c:a", "pcm_s16le", str(loud)], check=True)
        sections, evs, feature = sound_plan(scenes, P, total)
        sound = core.OUT / "mix.wav"
        stats = dict(music=True, **music.mix(loud, total, sections, evs, feature, (0.9, 2.0), sound, core.OUT / "music_only.wav"),
                     sections=sections, feature=[(round(x, 2), round(y, 2), z) for x, y, z in feature])
        film, af = FILM, SAFE
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(silent), "-i", str(sound), "-i", str(srt), "-i", str(meta),
                    "-map", "0:v", "-map", "1:a", "-map", "2:s", "-map_metadata", "3", "-map_chapters", "3", "-c:v", "copy",
                    "-af", af, "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-c:s", "mov_text",
                    "-metadata:s:s:0", "language=eng",
                    "-metadata:s:a:0", "language=eng", "-disposition:s:0", "0", "-movflags", "+faststart", str(film)], check=True)
    d = fx.duration(film)
    print(f"{film}: {d:.2f} s ({d / 60:.2f} min), planned {total:.2f} s, {film.stat().st_size / 1e6:.1f} MB")
    assert abs(d - total) < 0.25, (d, total)
    stats["film"] = dict(file=film.name, **loudness(film))
    (core.OUT / ("sound.json" if not a.no_music else "sound_voice_only.json")).write_text(json.dumps(stats, indent=1))
    print("sound:", json.dumps({k: v for k, v in stats.items() if k not in ("sections", "feature", "events")}))
    rows = []
    for c in P:
        rows.append(dict(id=c.sid, part=core.PARTS[scenes[c.sid]["part"]], start=round(c.film0, 2), dur=round(c.dur, 2),
                         say=core.narration(scenes[c.sid]["say"])))
    (core.OUT / "film_scenes.json").write_text(json.dumps(rows, indent=1))


# ---------------------------------------------------------------- checks
def cmd_check(a) -> None:
    rows = []
    for k in ORDER:
        p = SCENES_DIR / f"{k}.checks.json"
        if not p.exists():
            print("no checks file:", k)
            continue
        rows += json.loads(p.read_text())
    (core.OUT / "checks.json").write_text(json.dumps(rows, indent=1))
    bad = []
    for what, tol in TOL.items():
        sel = [r for r in rows if r["what"] == what and r.get("median_px") is not None]
        v = np.array([abs(r["median_px"]) for r in sel], float)
        if len(v):
            print(f"{what:14s} n {len(v):4d}  median {np.nanmedian(v):.2f} px  worst {np.nanmax(v):.2f} px  (tolerance {tol})")
        bad += [r for r in sel if not abs(r["median_px"]) <= tol]
    kinds = {}
    for r in rows:
        kinds[r["what"]] = kinds.get(r["what"], 0) + 1
    for r in rows:
        if r["what"] == "head edge":
            print(f"head edge      {r['scene']}: {r['frames']} frames, measured {r['measured']}, carried over {r['carried']}, none {r['none']}, "
                  f"scatter median {r['rms_px_median']} px, worst {r['rms_px_worst']} px")
            if r["none"]:
                bad.append(r)
    print("checks by kind:", kinds)
    print("over tolerance:", len(bad))
    for r in bad:
        print("  ", r)
    if bad:
        sys.exit(1)


def cmd_sheets(a) -> None:
    import cv2
    src = Path(a.file) if a.file else FILM
    out = core.OUT / "sheets"
    out.mkdir(exist_ok=True)
    for p in out.glob("*.jpg"):
        p.unlink()
    cap = cv2.VideoCapture(str(src))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = int(round(a.every * fx.FPS))
    tiles, idx, sheet = [], 0, 0
    cols, rows, tw = a.cols, a.rows, a.width // a.cols
    th = tw * 9 // 16
    f = step // 2
    while f < n:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        if not ok:
            break
        sm = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        tsec = f / fx.FPS
        cv2.putText(sm, f"{int(tsec // 60)}:{tsec % 60:04.1f}", (tw - 86, th - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(sm)
        if len(tiles) == cols * rows:
            cv2.imwrite(str(out / f"sheet_{sheet:02d}.jpg"), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]),
                        [cv2.IMWRITE_JPEG_QUALITY, 82])
            tiles, sheet = [], sheet + 1
        f += step
    if tiles:
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(out / f"sheet_{sheet:02d}.jpg"), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 82])
        sheet += 1
    print(f"{sheet} sheets in {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("voices")
    v.add_argument("ids", nargs="*")
    sub.add_parser("plan")
    r = sub.add_parser("render")
    r.add_argument("ids", nargs="+")
    r.add_argument("--crf", type=int, default=18)
    ra = sub.add_parser("renderall")
    ra.add_argument("-j", type=int, default=4)
    ra.add_argument("--crf", type=int, default=18)
    ra.add_argument("--only", nargs="*")
    j = sub.add_parser("join")
    j.add_argument("--force", action="store_true")
    j.add_argument("--no-music", action="store_true", help="narration only, written to stroke_film_voice_only.mp4")
    sub.add_parser("check")
    sh = sub.add_parser("sheets")
    sh.add_argument("--file", default="")
    sh.add_argument("--every", type=float, default=2.0)
    sh.add_argument("--cols", type=int, default=4)
    sh.add_argument("--rows", type=int, default=4)
    sh.add_argument("--width", type=int, default=1840)
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
