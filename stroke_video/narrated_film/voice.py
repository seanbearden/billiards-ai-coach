"""Narration voice: Google Cloud Text-to-Speech (Chirp 3 HD), one request per spoken segment, cached by text.

Only narration text leaves this machine. The key is read from the environment (GOOGLE_TTS_API_KEY) and is never
printed or written anywhere.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import urllib.request
import wave
from pathlib import Path

import numpy as np

URL = "https://texttospeech.googleapis.com/v1/text:synthesize"
VOICE = os.environ.get("TTS_VOICE", "en-US-Chirp3-HD-Charon")
SR = 24000
DIR = Path(__file__).resolve().parent / "voice"
PAUSE = 0.36            # silence between two separately spoken segments (s)
TARGET_RMS = 0.085      # level every segment is brought to (RMS over its voiced samples)


def _path(text: str) -> Path:
    return DIR / (hashlib.sha1(f"{VOICE}|{text}".encode()).hexdigest()[:16] + ".wav")


def have(text: str) -> bool:
    return _path(text).exists()


def _request(text: str) -> bytes:
    body = {"input": {"text": text}, "voice": {"languageCode": VOICE[:5], "name": VOICE},
            "audioConfig": {"audioEncoding": "LINEAR16", "sampleRateHertz": SR}}
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("GOOGLE_TTS_API_KEY")
    if key:
        headers["x-goog-api-key"] = key
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=90) as r:
        return base64.b64decode(json.load(r)["audioContent"])


def _trim(x: np.ndarray) -> np.ndarray:
    """Cut the silence before the first and after the last sound, leaving 30 ms."""
    env = np.convolve(np.abs(x), np.ones(240) / 240, mode="same")
    on = np.nonzero(env > 0.006)[0]
    if len(on) == 0:
        return x
    m = int(0.03 * SR)
    return x[max(0, on[0] - m):min(len(x), on[-1] + m)]


def samples(text: str, fetch: bool = True) -> np.ndarray | None:
    """The segment's sound, trimmed and levelled: float32, mono, 24 kHz. None if it is not cached and fetch is off."""
    p = _path(text)
    if not p.exists():
        if not fetch:
            return None
        DIR.mkdir(exist_ok=True)
        p.write_bytes(_request(text))
        (DIR / "index.jsonl").open("a").write(json.dumps({"file": p.name, "voice": VOICE, "text": text}) + "\n")
    with wave.open(io.BytesIO(p.read_bytes())) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
    x = _trim(x)
    act = np.abs(x) > 0.02
    if act.sum() > SR // 10:
        g = float(np.clip(TARGET_RMS / (np.sqrt(np.mean(x[act] ** 2)) + 1e-9), 0.6, 1.7))
        x = x * g
    return np.clip(x, -0.98, 0.98)


def seconds(text: str) -> float | None:
    x = samples(text, fetch=False)
    return None if x is None else len(x) / SR


def write_wav(path, x: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
