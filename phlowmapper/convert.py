"""The whole job: one song in, one ready-to-play Beat Saber map folder + zip out."""
from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .analysis import analyse
from .audio import Tags, default_cover, load_audio, read_tags, write_ogg
from .check import Report, check_map
from .extras import make_extras
from .mapper import DIFFICULTIES, make_lights, make_notes, plan_rhythm
from .memory import recall
from .structure import find_structure

AUTHOR = "PhlowMapper"
OLD_NAME = "Auto Mapper"      # what this program was called before; its maps are ours too
LEAD_IN = 2.0     # seconds of quiet before the first possible note


@dataclass
class Result:
    folder: Path
    zip_path: Path
    title: str
    bpm: float
    constant_tempo: bool
    report: Report


def safe_name(text: str) -> str:
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", text)
    return re.sub(r"\s+", " ", text)[:90].strip(" .") or "song"


def song_label(tags: Tags) -> str:
    return safe_name(f"{tags.artist} - {tags.title}")


def is_ours(folder: Path) -> bool:
    """Only maps made by this program may ever be replaced."""
    try:
        info = json.loads((folder / "Info.dat").read_text("utf-8"))
        return info.get("_levelAuthorName") in (AUTHOR, OLD_NAME)
    except (OSError, ValueError):
        return False


def convert(song: Path, out_dir: Path, difficulties: list[str] | None = None,
            bpm: float | None = None, seed: int | None = None, walls: bool = True,
            density: float = 1.0, suffix: str = "", bombs: bool = True, chains: bool = True,
            log: Callable[[str], None] = print) -> Result:
    song = Path(song)
    names = [n for n in DIFFICULTIES if difficulties is None or n in difficulties]
    if not names:
        raise ValueError("Pick at least one difficulty.")
    if not 0.4 <= density <= 1.8:
        raise ValueError("Amount of notes must be between 0.4 and 1.8.")
    if bpm is not None and not 40 <= bpm <= 300:
        raise ValueError("BPM must be between 40 and 300.")

    log(f"Reading {song.name} ...")
    samples, sr = load_audio(song)
    tags = read_tags(song)
    if seed is None:
        # From the name, not the sound: an mp3 and an m4a of one song get the same moves.
        seed = zlib.crc32(f"{tags.artist}|{tags.title}".casefold().encode())

    log("Listening for the beat ...")
    a = analyse(samples, sr, bpm, lambda sound, length: recall(sound, length, out_dir, tags.artist, tags.title))
    game_bpm = round(a.bpm, 3)
    kind = "steady" if a.constant_tempo else "changing - notes follow it"
    log(f"  Tempo: {a.bpm:.2f} BPM ({kind}), "
        f"{'triplet/swing' if a.subdiv == 3 else 'straight'} rhythm")

    # Add silence in front so there is time to get ready, sized so that the
    # song's beats land exactly on the game's beat grid.
    spb = 60 / game_bpm
    first_beat = float(a.beat_times[0])
    pad = math.ceil((LEAD_IN + first_beat) / spb) * spb - first_beat
    pad_samples = round(pad * sr)      # within 0.02 ms

    def beat(t: float) -> float:
        return round((t + pad) / spb, 4)

    log("Placing notes ...")
    maps = {}
    shape = find_structure(a)
    starts = [a.slot_times[max(0, shape.first + b * 4 * a.subdiv)]
              for b in np.flatnonzero(np.diff(shape.chorus.astype(int), prepend=0) == 1)]
    if starts:
        log("  Chorus at " + ", ".join(f"{int(t // 60)}:{int(t % 60):02d}" for t in starts))
    rhythm = plan_rhythm(a, density, shape)
    lights = sorted(make_lights(a), key=lambda e: e.t)
    for name in names:
        d = DIFFICULTIES[name]
        notes = make_notes(a, d, seed, rhythm[name], shape)
        if not notes:
            raise ValueError("No clear hits found in this song, so there is nothing to map.")
        extra = make_extras(a, d, notes, seed, shape, chains, walls, bombs)
        maps[name] = {
            "version": "3.3.0", "bpmEvents": [], "rotationEvents": [],
            "colorNotes": [{"b": beat(n.t), "x": n.x, "y": n.y, "c": n.hand, "d": n.d, "a": 0} for n in notes],
            "bombNotes": [{"b": beat(b.t), "x": b.x, "y": b.y} for b in extra.bombs],
            "obstacles": [{"b": beat(w.t), "d": round(w.duration / spb, 4), "x": w.x, "y": w.y,
                           "w": w.width, "h": w.height} for w in extra.walls],
            "sliders": [],
            "burstSliders": [{"b": beat(c.head.t), "x": c.head.x, "y": c.head.y, "c": c.head.hand,
                              "d": c.head.d, "tb": beat(c.end), "tx": c.x, "ty": c.y,
                              "sc": c.slices, "s": c.squish} for c in extra.chains],
            "waypoints": [],
            "basicBeatmapEvents": [{"b": beat(e.t), "et": e.kind, "i": e.value, "f": 1.0} for e in lights],
            "colorBoostBeatmapEvents": [], "lightColorEventBoxGroups": [], "lightRotationEventBoxGroups": [],
            "lightTranslationEventBoxGroups": [], "vfxEventBoxGroups": [],
            "_fxEventsCollection": {"_il": [], "_fl": []}, "basicEventTypesWithKeywords": {"d": []},
            "useNormalEventsAsCompatibleEvents": True,
        }

    label = song_label(tags) + suffix
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    folder, zip_path = out_dir / label, out_dir / f"{label}.zip"
    if folder.exists() and not is_ours(folder):
        raise ValueError(f"'{folder}' was not made by this program; not touching it.")

    # Build in a temporary folder so a failure never leaves a half-written map.
    work = Path(tempfile.mkdtemp(prefix=".making-", dir=out_dir))
    try:
        log("Writing the map ...")
        write_ogg(work / "song.egg",
                  np.concatenate([np.zeros((pad_samples, samples.shape[1]), np.float32), samples]), sr)
        cover = f"cover.{tags.cover_ext}"
        (work / cover).write_bytes(tags.cover or default_cover(seed))
        for name, data in maps.items():
            _dump(work / f"{name}Standard.dat", data)
        _dump(work / "Info.dat", _info(tags, a, game_bpm, pad, cover, names))
        report = check_map(work)
        for stale in (folder.iterdir() if folder.exists() else ()):
            if stale.name == "Info.dat" or re.fullmatch(r"\w+Standard\.dat|song\.egg|cover\.(png|jpg)", stale.name):
                stale.unlink()     # our own files from an earlier run
        folder.mkdir(exist_ok=True)
        files = sorted(work.iterdir())
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(f, f.name)
        for f in files:
            shutil.move(str(f), str(folder / f.name))
    finally:
        shutil.rmtree(work, ignore_errors=True)

    for name, s in report.stats.items():
        log(f"  {DIFFICULTIES[name].label:<8} {s['notes']:>5} notes, "
            f"{s['nps']:.1f} per second (busiest part {s['peak']:.1f}), "
            f"{s['chains']} chains, {s['walls']} walls, {s['bombs']} bombs")
    if report.problems:
        log(f"  Playability check: {len(report.problems)} problem(s)")
        for p in report.problems[:10]:
            log(f"    - {p}")
    else:
        log("  Playability check: passed")
    log(f"Done: {folder}")
    return Result(folder, zip_path, f"{tags.artist} - {tags.title}", game_bpm, a.constant_tempo, report)


def _dump(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), "utf-8")


def _info(tags, a, bpm: float, pad: float, cover: str, names: list[str]) -> dict:
    # Song preview in the menu: start where the song is at its most intense.
    n = max(1, int(np.searchsorted(a.slot_times, a.slot_times[0] + 10)))
    if len(a.slot_energy) > n:
        best = int(np.argmax(np.convolve(a.slot_energy, np.ones(n), "valid")))
    else:
        best = 0
    maps = []
    for name in names:
        d = DIFFICULTIES[name]
        # The game works out a default look-ahead from the speed; shift it so
        # notes appear exactly d.reaction seconds before they must be hit.
        half = 4.0
        while d.njs * 60 / bpm * half > 17.999:
            half /= 2
        half = max(half, 0.25)
        maps.append({
            "_difficulty": name, "_difficultyRank": d.rank,
            "_beatmapFilename": f"{name}Standard.dat",
            "_noteJumpMovementSpeed": d.njs,
            "_noteJumpStartBeatOffset": round(d.reaction * bpm / 60 - half, 3),
        })
    return {
        "_version": "2.0.0",
        "_songName": tags.title, "_songSubName": "", "_songAuthorName": tags.artist,
        "_levelAuthorName": AUTHOR,
        "_beatsPerMinute": bpm, "_songTimeOffset": 0, "_shuffle": 0, "_shufflePeriod": 0.5,
        "_previewStartTime": round(float(a.slot_times[best]) + pad, 2), "_previewDuration": 10,
        "_songFilename": "song.egg", "_coverImageFilename": cover,
        "_environmentName": "DefaultEnvironment",
        "_allDirectionsEnvironmentName": "GlassDesertEnvironment",
        "_difficultyBeatmapSets": [
            {"_beatmapCharacteristicName": "Standard", "_difficultyBeatmaps": maps}],
    }
