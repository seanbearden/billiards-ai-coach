"""The film's sound bed, made in code (no recording is used): a quiet pad with slow bell notes under the voice, and a
riser and a low hit where the title's stroke meets the ball.

    bed(total, sections)          the pad for the whole film, stereo float32 at 48 kHz
    events(total, evs)            risers and hits at their film times
    duck(voice, total, feature)   the bed's gain in dB: down under the voice, up in the gaps
    mix(...)                      narration + bed + events -> one stereo wav, with the numbers that describe it

build.py join calls mix(). This file is not part of the scenes' code signature: changing the sound needs a join only.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
from scipy import signal

SR = 48000
BLOCK = 8.0          # seconds per chord
XF = 3.0             # crossfade between two chords (s)
BED_RMS = 0.10       # the bed's level before the gain curve (-20 dBFS RMS)
UNDER_DB, GAP_DB = -13.0, -7.0     # the bed under the voice and in a pause; where it carries the film, the gain is given
HIT_PEAK = 0.40      # peak of a full-strength hit (-8 dBFS)


def hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


# MIDI numbers: D2 38, E2 40, F#2 42, G2 43, A2 45, B2 47, C#3 49, D3 50, E3 52, F#3 54, G3 55, A3 57, B3 59,
# C#4 61, D4 62, E4 64, F#4 66, G4 67, A4 69, B4 71, C#5 73, D5 74, E5 76, F#5 78
# each chord: (bass, pad notes, bell notes); every progression stays in D major
PROG = {
    "home": [(38, (50, 57, 64, 66), (69, 76, 78, 74)),       # D add9
             (47, (59, 62, 66, 69), (78, 74, 69, 71)),       # B minor 7
             (43, (55, 59, 62, 66), (71, 74, 78, 69)),       # G major 7
             (45, (57, 62, 64, 69), (76, 69, 74, 69))],      # A sus4
    "minor": [(47, (59, 62, 66, 69), (74, 78, 71, 69)),      # B minor 7
              (43, (55, 59, 62, 66), (71, 78, 74, 66)),      # G major 7
              (40, (52, 59, 62, 67), (71, 74, 79, 67)),      # E minor 7
              (42, (54, 57, 61, 64), (73, 76, 69, 66))],     # F sharp minor 7
    "steady": [(38, (50, 57, 62, 66), (74, 69, 78, 74)),     # D
               (49, (57, 61, 64, 69), (76, 73, 69, 76)),     # A over C sharp
               (47, (59, 62, 66, 69), (78, 74, 71, 69)),     # B minor 7
               (43, (55, 59, 62, 64), (71, 76, 74, 67))],    # G6
}
BELL_AT = (0.0, 2.5, 4.0, 6.5)       # bell notes inside a chord (s)


def _xfade(n: int, n_in: int, n_out: int) -> np.ndarray:
    """Equal-power fade in and out."""
    e = np.ones(n, np.float32)
    e[:n_in] = np.sin(np.linspace(0, np.pi / 2, n_in, dtype=np.float32))
    e[n - n_out:] = np.cos(np.linspace(0, np.pi / 2, n_out, dtype=np.float32))
    return e


def _pan(v: np.ndarray, pos: float) -> np.ndarray:
    """Mono to stereo; pos 0 is left, 1 is right (constant power)."""
    return np.stack([v * np.cos(pos * np.pi / 2), v * np.sin(pos * np.pi / 2)], axis=1).astype(np.float32)


def pad_note(f: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """One held note: three slightly detuned voices of a few soft harmonics, each moving slowly in level."""
    t = np.arange(n, dtype=np.float64) / SR
    out = np.zeros((n, 2), np.float32)
    for cents, pos in ((-4.0, 0.22), (0.0, 0.5), (4.0, 0.78)):
        fo = f * 2 ** (cents / 1200)
        v = np.zeros(n)
        for k in range(1, 9):
            if fo * k > 3600:
                break
            v += k ** -1.9 * np.sin(2 * np.pi * fo * k * t + rng.uniform(0, 2 * np.pi))
        v *= 1 + 0.10 * np.sin(2 * np.pi * rng.uniform(0.07, 0.19) * t + rng.uniform(0, 2 * np.pi))
        out += _pan(v, pos)
    return out * (250.0 / f) ** 0.3 / 3


def bass_note(f: float, n: int) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / SR
    v = np.sin(2 * np.pi * f * t) + 0.30 * np.sin(2 * np.pi * 2 * f * t + 0.6) + 0.10 * np.sin(2 * np.pi * 3 * f * t + 1.1)
    return _pan(v, 0.5)


def bell(f: float, dur: float = 4.0) -> np.ndarray:
    """A soft struck note that rings out."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    v = (np.sin(2 * np.pi * f * t) * np.exp(-t / 0.85) + 0.25 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t / 0.40)
         + 0.08 * np.sin(2 * np.pi * 3 * f * t) * np.exp(-t / 0.22))
    v *= np.clip(t / 0.008, 0, 1) * np.clip((dur - t) / 0.3, 0, 1)
    return v.astype(np.float32)


def _reverb_ir(seconds: float = 3.0, tau: float = 0.42, seed: int = 7) -> np.ndarray:
    """A hall as decaying noise, different in each ear, without its lowest and highest part."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal((n, 2)) * np.exp(-t / tau)[:, None]
    sos = signal.butter(2, [220, 5200], "bandpass", fs=SR, output="sos")
    ir = signal.sosfilt(sos, ir, axis=0)
    ir = np.concatenate([np.zeros((int(0.02 * SR), 2)), ir])        # 20 ms before the first reflection
    return (ir / np.sqrt((ir ** 2).sum(axis=0))).astype(np.float32)


def reverb(x: np.ndarray, wet: float) -> np.ndarray:
    ir = _reverb_ir()
    w = np.stack([signal.oaconvolve(x[:, i], ir[:, i])[:len(x)] for i in range(2)], axis=1)
    return ((1 - wet) * x + wet * w).astype(np.float32)


def _chord_block(chord: tuple, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(pad with bass, bells) for one chord: BLOCK seconds plus the crossfade into the next."""
    rng = np.random.default_rng(seed)
    n = int((BLOCK + XF) * SR)
    env = _xfade(n, int(XF * SR), int(XF * SR))[:, None]
    bass, notes, bells = chord
    pad = sum(pad_note(hz(m), n, rng) for m in notes) + 0.9 * bass_note(hz(bass), n)
    bl = np.zeros((n + 5 * SR, 2), np.float32)
    for j, (at, m) in enumerate(zip(BELL_AT, bells)):
        b = bell(hz(m))
        i = int((at + XF / 2) * SR)
        bl[i:i + len(b)] += _pan(b, 0.34 if j % 2 == 0 else 0.66) * (0.9 if j else 1.0)
    return (pad * env).astype(np.float32), bl


def bed(total: float, sections: list[tuple[float, str]]) -> np.ndarray:
    """The pad for `total` seconds. sections: (start time, progression name), in order; the last chord is the home chord."""
    n = int(round(total * SR))
    pad = np.zeros((n + int(20 * SR), 2), np.float32)
    bells = np.zeros_like(pad)
    cache: dict = {}
    n_blocks = int(np.ceil(total / BLOCK)) + 1
    counts: dict[str, int] = {}
    for b in range(n_blocks):
        t0 = b * BLOCK - XF / 2
        mid = b * BLOCK + BLOCK / 2
        name = [nm for st, nm in sections if st <= mid][-1] if mid >= sections[0][0] else sections[0][1]
        k = counts.get(name, 0)
        counts[name] = k + 1
        idx = k % 4
        if b * BLOCK >= total - 1.5 * BLOCK:        # the film ends on the home chord
            name, idx = "home", 0
        key = (name, idx, k // 4 % 2)               # two differently phased takes of every chord
        if key not in cache:
            cache[key] = _chord_block(PROG[name][idx], seed=1000 * sorted(PROG).index(name) + 10 * idx + key[2])
        p, bl = cache[key]
        i = int(round(t0 * SR))
        a = max(0, -i)
        pad[max(i, 0):i + len(p)] += p[a:]
        bells[max(i, 0):i + len(bl)] += bl[a:]
    x = reverb(pad, 0.45) + 0.30 * reverb(bells, 0.60)
    x = x[:n]
    sos = signal.butter(2, 55, "highpass", fs=SR, output="sos")
    x = signal.sosfilt(sos, x, axis=0).astype(np.float32)
    return x * (BED_RMS / float(np.sqrt((x ** 2).mean())))


def riser(dur: float = 1.5, seed: int = 3) -> np.ndarray:
    """Air that brightens and swells up to the hit."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    noise = rng.standard_normal((n, 2))
    u = np.linspace(0, 1, n)
    out = np.zeros((n, 2))
    cuts = (350, 700, 1400, 2800, 5200)
    for j, fc in enumerate(cuts):
        w = np.clip(1 - np.abs(u * (len(cuts) - 1) - j), 0, 1)[:, None]
        out += w * signal.sosfilt(signal.butter(2, fc, "lowpass", fs=SR, output="sos"), noise, axis=0)
    out *= (u ** 2.2)[:, None] * np.clip((1 - u) / 0.012, 0, 1)[:, None]
    return (out / np.abs(out).max()).astype(np.float32)


def hit(seed: int = 5) -> np.ndarray:
    """A low hit with a short body, so that small speakers carry it too."""
    n = int(2.6 * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    f_low = 46 + 60 * np.exp(-t / 0.06)
    low = np.sin(2 * np.pi * np.cumsum(f_low) / SR) * np.exp(-t / 0.55)
    f_mid = 118 + 70 * np.exp(-t / 0.05)
    mid = 0.42 * np.sin(2 * np.pi * np.cumsum(f_mid) / SR) * np.exp(-t / 0.14)
    air = signal.sosfilt(signal.butter(2, 1200, "lowpass", fs=SR, output="sos"), rng.standard_normal(n)) * np.exp(-t / 0.07) * 0.35
    v = (low + mid + air) * np.clip(t / 0.003, 0, 1) * np.clip((2.6 - t) / 0.4, 0, 1)
    x = reverb(_pan(v, 0.5), 0.28)
    return (x / np.abs(x).max()).astype(np.float32)


def events(total: float, evs: list[tuple]) -> np.ndarray:
    """evs: (kind, film time s, gain). "hit" starts at its time; "rise" ends 1.5 s after its time (it leads into a hit)."""
    n = int(round(total * SR))
    x = np.zeros((n + 4 * SR, 2), np.float32)
    made = {}
    for kind, t0, g in evs:
        if kind not in made:
            made[kind] = hit() * HIT_PEAK if kind == "hit" else riser() * 0.22
        s = made[kind]
        i = int(round(t0 * SR))
        x[i:i + len(s)] += s * g
    return x[:n]


def speech(voice: np.ndarray) -> np.ndarray:
    """Where the narrator is speaking, at 100 values a second."""
    hop = SR // 100
    m = len(voice) // hop
    rms = np.sqrt((voice[:m * hop].reshape(m, hop).astype(np.float64) ** 2).mean(axis=1))
    return rms > 10 ** (-45 / 20)


def duck(voice: np.ndarray, total: float, feature: list[tuple[float, float, float]]) -> np.ndarray:
    """The bed's gain in dB at 100 values a second: UNDER_DB while the narrator speaks (from 0.45 s before a phrase to
    0.7 s after it), GAP_DB in the pauses, and in each given stretch (start, end, dB) that stretch's own level for its
    pauses. Moves take about 0.8 s."""
    on = speech(voice)
    m = int(round(total * 100))
    on = np.concatenate([on, np.zeros(max(0, m - len(on)), bool)])[:m]
    k = np.ones(45 + 70 + 1)
    busy = np.convolve(on.astype(float), k, "full")[45:45 + m] > 0          # 45 steps of look-ahead, 70 of hold
    t = np.arange(m) / 100
    gap = np.full(m, GAP_DB)
    for a, b, db in feature:
        gap[(t >= a) & (t < b)] = db
    g = np.where(busy, UNDER_DB, gap)
    w = np.hanning(81)
    g = np.convolve(np.pad(g, 40, mode="edge"), w / w.sum(), "valid")
    return g


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr, ch = w.getframerate(), w.getnchannels()
        assert w.getsampwidth() == 2
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    return x.reshape(-1, ch), sr


def write_wav(path: Path, x: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def _db(x: float) -> float:
    return round(20 * np.log10(max(x, 1e-9)), 1)


def mix(voice_wav: Path, total: float, sections: list[tuple[float, str]], evs: list[tuple], feature: list[tuple[float, float, float]],
        fades: tuple[float, float], out_wav: Path, music_wav: Path | None = None, level: float = 0.7071) -> dict:
    """Narration (mono, 48 kHz, already at its final level) + bed + events -> out_wav (stereo). The narration goes to both
    channels `level` times down (3 dB, which keeps a mono voice at its loudness), and the bed and events with it.
    Returns what was mixed."""
    v, sr = _read_wav(voice_wav)
    assert sr == SR and v.shape[1] == 1, (sr, v.shape)
    n = int(round(total * SR))
    v = np.concatenate([v[:, 0], np.zeros(max(0, n - len(v)), np.float32)])[:n] * level
    b = bed(total, sections)
    g_db = duck(v / level, total, feature)
    g = 10 ** (np.interp(np.arange(n) / SR, np.arange(len(g_db)) / 100, g_db) / 20) * level
    t = np.arange(n) / SR
    edge = np.clip(t / fades[0], 0, 1) ** 2 * np.clip((total - t) / fades[1], 0, 1) ** 2
    music = b * (g * edge)[:, None].astype(np.float32) + events(total, evs) * (level * edge)[:, None].astype(np.float32)
    out = music + v[:, None]
    assert float(np.abs(out).max()) < 0.99, float(np.abs(out).max())
    write_wav(out_wav, out)
    if music_wav is not None:
        write_wav(music_wav, music)
    on = np.repeat(speech(v / level), SR // 100)
    on = np.concatenate([on, np.zeros(n - len(on), bool)])
    m_mono = music.mean(axis=1)
    spec = np.abs(np.fft.rfft(b[:SR * 32].mean(axis=1) * np.hanning(SR * 32))) ** 2
    fr = np.fft.rfftfreq(SR * 32, 1 / SR)
    return dict(
        seconds=round(total, 2), speech_share=round(float(on.mean()), 3),
        voice_rms_while_speaking_db=_db(float(np.sqrt((v[on] ** 2).mean()))),
        music_rms_under_voice_db=_db(float(np.sqrt((m_mono[on] ** 2).mean()))),
        music_rms_in_pauses_db=_db(float(np.sqrt((m_mono[~on] ** 2).mean()))),
        music_peak_db=_db(float(np.abs(music).max())), mix_peak_db=_db(float(np.abs(out).max())),
        bed_left_right_correlation=round(float(np.corrcoef(b[:, 0], b[:, 1])[0, 1]), 2),
        bed_mono_sum_loss_db=round(_db(float(np.sqrt((b.mean(axis=1) ** 2).mean()))) - _db(float(np.sqrt((b ** 2).mean()))), 1),
        bed_energy_share_below_120hz=round(float(spec[fr < 120].sum() / spec.sum()), 3),
        bed_energy_share_200_to_1000hz=round(float(spec[(fr >= 200) & (fr < 1000)].sum() / spec.sum()), 3),
        bed_energy_share_above_2khz=round(float(spec[fr >= 2000].sum() / spec.sum()), 4),
        gain_db=dict(under_voice=UNDER_DB, pause=GAP_DB), events=[(k, round(t0, 2), g0) for k, t0, g0 in evs],
    )


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("music_test.wav")
    x = bed(64.0, [(0.0, "home"), (32.0, "minor")]) + events(64.0, [("rise", 2.1, 1.0), ("hit", 3.6, 1.0)])
    write_wav(out, x)
    print(out, "peak", _db(float(np.abs(x).max())), "rms", _db(float(np.sqrt((x ** 2).mean()))))
