"""Reading the song, its tags and cover art, and writing the game's audio file."""
from __future__ import annotations

import base64
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

# Every kind of file the program offers to open. The first ones are read by libsndfile,
# the others by PyAV (FFmpeg); after that all songs are treated the same.
MUSIC = (".mp3", ".opus", ".m4a", ".wav", ".ogg", ".flac",
         ".aac", ".mp4", ".webm", ".mka", ".wma", ".aif", ".aiff")


@dataclass
class Tags:
    title: str
    artist: str
    cover: bytes | None = None
    cover_ext: str = "png"


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    """Return (samples[n, channels] float32, sample_rate); at most 2 channels."""
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except sf.LibsndfileError as exc:
        try:
            data, sr = _read_with_ffmpeg(path)
        except (OSError, ValueError, IndexError):          # PyAV's own errors are among these
            why = "it may be damaged or not really music" if path.is_file() else "the file is gone"
            raise ValueError(f"Could not read this file: {why}.") from exc
    if len(data) == 0 or not np.any(np.abs(data) > 1e-4):
        raise ValueError(f"'{path.name}' contains no sound.")
    return data[:, :2], sr


def _read_with_ffmpeg(path: Path) -> tuple[np.ndarray, int]:
    """For m4a and others. Silence that the encoder put in front is skipped by FFmpeg."""
    import av
    parts, sr = [], 0
    with av.open(str(path)) as f:
        stream = f.streams.audio[0]
        to_float = None
        for frame in f.decode(stream):
            if to_float is None:
                sr = frame.sample_rate
                layout = "mono" if len(frame.layout.channels) == 1 else "stereo"
                to_float = av.AudioResampler(format="fltp", layout=layout, rate=sr)
            parts += [p.to_ndarray() for p in to_float.resample(frame)]
        if to_float is not None:
            parts += [p.to_ndarray() for p in to_float.resample(None)]
    if not parts:
        raise ValueError("no sound")
    return np.concatenate(parts, axis=1).T.astype(np.float32), sr


def write_ogg(path: Path, data: np.ndarray, sr: int) -> None:
    """Write Ogg Vorbis. Done in blocks: libsndfile can crash on one huge write."""
    data = np.clip(data, -1.0, 1.0)
    with sf.SoundFile(str(path), "w", samplerate=sr, channels=data.shape[1],
                      format="OGG", subtype="VORBIS") as f:
        for i in range(0, len(data), 65536):
            f.write(data[i:i + 65536])


def read_tags(path: Path) -> Tags:
    """Title/artist/cover from the file's tags, falling back to 'Artist - Title.mp3'."""
    title = artist = ""
    cover, ext = None, "png"
    try:
        import mutagen
        easy = mutagen.File(str(path), easy=True)
        if easy is not None and easy.tags:
            title = (easy.tags.get("title") or [""])[0].strip()
            artist = (easy.tags.get("artist") or [""])[0].strip()
        full = mutagen.File(str(path))
        if full is not None:
            pics = list(getattr(full, "pictures", []) or [])
            if full.tags is not None and hasattr(full.tags, "getall"):
                pics += full.tags.getall("APIC")
            if full.tags is not None and "metadata_block_picture" in full.tags:     # opus, ogg
                from mutagen.flac import Picture
                pics += [Picture(base64.b64decode(p)) for p in full.tags["metadata_block_picture"]]
            pics = [pic.data for pic in pics]
            if full.tags is not None and "covr" in full.tags:                       # m4a
                pics += [bytes(p) for p in full.tags["covr"]]
            for pic in pics:
                if pic[:8] == b"\x89PNG\r\n\x1a\n":
                    cover, ext = pic, "png"
                    break
                if pic[:3] == b"\xff\xd8\xff":
                    cover, ext = pic, "jpg"
                    break
    except Exception:  # damaged tags must never stop a conversion
        pass
    if not title:
        stem = path.stem.strip()
        if " - " in stem and not artist:
            artist, title = (s.strip() for s in stem.split(" - ", 1))
        else:
            title = stem
    return Tags(title or "Untitled", artist or "Unknown Artist", cover, ext)


def default_cover(seed: int, size: int = 512) -> bytes:
    """A simple red/blue PNG cover for songs that carry no artwork."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / size
    mix = np.clip(x + 0.25 * np.sin(2 * np.pi * (y + rng.random())), 0, 1)[..., None]
    red, blue = np.array([200, 30, 45.0]), np.array([30, 110, 215.0])
    img = (red * (1 - mix) + blue * mix) * (0.35 + 0.35 * (1 - y[..., None]))
    for cx, colour in ((0.3, red), (0.7, blue)):
        inside = (np.abs(x - cx) < 0.14) & (np.abs(y - 0.5) < 0.14)
        img[inside] = np.minimum(colour * 1.15, 255)
        arrow = inside & (np.abs(x - cx) < 0.51 - y) & (y > 0.40)
        img[arrow] = 255
    img = np.clip(img, 0, 255).astype(np.uint8)
    raw = b"".join(b"\x00" + row.tobytes() for row in img)

    def chunk(kind: bytes, body: bytes) -> bytes:
        return (struct.pack(">I", len(body)) + kind + body
                + struct.pack(">I", zlib.crc32(kind + body)))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
