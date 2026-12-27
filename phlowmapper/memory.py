"""Remembers how a song sounded the first time, so that an mp3, an opus and an m4a of the
same recording give exactly the same map. Different compression changes the sound by about
one percent: nobody hears that, but it can tip a close decision between two notes."""
from __future__ import annotations

import os
import re
import tempfile
import zlib
from pathlib import Path

import numpy as np

from .analysis import Sound

FOLDER = ".heard"
SAME = 0.97          # how alike the sound must be to count as the same recording
VERSION = 1          # raise this when Sound changes


def _file(folder: Path, artist: str, title: str) -> Path:
    name = f"{artist}|{title}".casefold()
    short = re.sub(r"[^\w-]+", "_", title)[:40]
    return folder / FOLDER / f"{short}-{zlib.crc32(name.encode()):08x}.npz"


def _alike(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    a, b = (x[:n].astype(np.float64).ravel() for x in (a, b))
    return float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else 0.0


def _same_recording(a: Sound, b: Sound) -> bool:
    # The hits are only a few hundredths of a second long, so this also proves
    # that both files start at the same moment.
    return (abs(len(a.hits) - len(b.hits)) <= 6 and _alike(a.hits, b.hits) > SAME
            and _alike(a.spectrum, b.spectrum) > SAME)


def _load(file: Path) -> tuple[Sound, float] | None:
    try:
        with np.load(file) as z:
            if int(z["version"]) != VERSION:
                return None
            bands = [z[f"band{i}"] for i in range(int(z["bands"]))]
            return Sound(z["hits"], bands, z["rms"], z["tone"], z["spectrum"]), float(z["duration"])
    except Exception:                     # missing or damaged: listen afresh
        return None


def recall(sound: Sound, duration: float, folder: Path, artist: str, title: str) -> tuple[Sound, float]:
    """The sound remembered for this song if it is the same recording. Otherwise this
    one is remembered from now on."""
    file = _file(Path(folder), artist, title)
    before = _load(file)
    if before and _same_recording(before[0], sound):
        return before
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(suffix=".npz", dir=file.parent)
        with os.fdopen(handle, "wb") as f:
            np.savez_compressed(f, version=VERSION, duration=duration, hits=sound.hits, rms=sound.rms,
                                tone=sound.tone, spectrum=sound.spectrum, bands=len(sound.bands),
                                **{f"band{i}": b for i, b in enumerate(sound.bands)})
        os.replace(name, file)
    except OSError:
        pass                              # a full or read-only disk must not stop the map
    return sound, duration
