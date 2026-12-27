"""Step 1 of learning: read the game's own levels (built-in and DLC).

Only reads the game's files. For every song it keeps, in a work folder, the
notes, bombs, walls and chains of each Standard difficulty and the sound measurements on the official
beat grid - no audio.

    .venv\\Scripts\\python.exe learn\\extract.py <game folder> <work folder>
"""
from __future__ import annotations

import gzip
import io
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from phlowmapper.analysis import SR, _features, on_grid, prepare  # noqa: E402

NAMES = ("Easy", "Normal", "Hard", "Expert", "ExpertPlus")


def _text(obj) -> dict:
    raw = obj.read().m_Script.encode("utf-8", "surrogateescape")
    return json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)


def _notes(data: dict) -> np.ndarray:
    """[n, 5]: beat, hand, x, y, direction (8 = any direction)."""
    out = []
    if "_notes" in data:
        for n in data["_notes"]:
            if n.get("_type", 0) in (0, 1):
                out.append((n.get("_time", 0), n.get("_type", 0), n.get("_lineIndex", 0),
                            n.get("_lineLayer", 0), n.get("_cutDirection", 0)))
    else:
        table = data.get("colorNotesData")
        for n in data.get("colorNotes", []):
            k = table[n.get("i", 0)] if table is not None else n
            out.append((n.get("b", 0), k.get("c", 0), k.get("x", 0), k.get("y", 0), k.get("d", 0)))
    return np.array(sorted(out), float).reshape(-1, 5)


def _table(data: dict, items: str, table: str, *fields: str) -> np.ndarray:
    kinds, out = data.get(table), []
    for n in data.get(items, []):
        k = kinds[n.get("i", 0)] if kinds is not None else n
        out.append((n.get("b", 0), *(k.get(f, 0) for f in fields)))
    return np.array(sorted(out), float).reshape(-1, 1 + len(fields))


def _extras(data: dict, at) -> dict:
    """Bombs (t, x, y), walls (t, seconds, x, width, y, height) and chains
    (t, end, hand, x, y, direction, tail x, tail y, slices, squish); at: beat -> seconds."""
    if "_notes" in data:
        bombs = [(n.get("_time", 0), n.get("_lineIndex", 0), n.get("_lineLayer", 0))
                 for n in data["_notes"] if n.get("_type") == 3]
        walls = [(w.get("_time", 0), w.get("_duration", 0), w.get("_lineIndex", 0), w.get("_width", 1),
                  *((2, 3) if w.get("_type", 0) else (0, 5))) for w in data["_obstacles"]]
        bombs, walls = np.array(sorted(bombs), float).reshape(-1, 3), np.array(sorted(walls), float).reshape(-1, 6)
    else:
        bombs = _table(data, "bombNotes", "bombNotesData", "x", "y")
        walls = _table(data, "obstacles", "obstaclesData", "d", "x", "w", "y", "h")
    heads, tails, chains = data.get("colorNotesData") or [], data.get("chainsData") or [], []
    for c in data.get("chains", []):
        head, tail = heads[c.get("i", 0)], tails[c.get("ci", 0)]
        chains.append((float(at(c.get("hb", 0))), float(at(c.get("tb", 0))), *(head.get(f, 0) for f in "cxyd"),
                       *(tail.get(f, 0) for f in ("tx", "ty", "c", "s"))))
    if len(bombs):
        bombs[:, 0] = at(bombs[:, 0])
    if len(walls):
        walls[:, 1] = at(walls[:, 0] + walls[:, 1]) - at(walls[:, 0])
        walls[:, 0] = at(walls[:, 0])
    return {"bombs": bombs, "walls": walls, "chains": np.array(sorted(chains), float).reshape(-1, 10)}


def read_level(path: Path, work: Path) -> str:
    import soundfile as sf
    import UnityPy
    env = UnityPy.load(str(path))
    objs = {o.path_id: o for o in env.objects}
    level = clip = None
    for o in objs.values():
        if o.type.name == "MonoBehaviour":
            tree = o.read_typetree()
            if "_difficultyBeatmapSets" in tree:
                level = tree
        elif o.type.name == "AudioClip":
            clip = o.read()
    if level is None or clip is None:
        return ""        # the game's own test files, not songs
    timing = _text(objs[level["_audioDataAsset"]["m_PathID"]])
    rate = timing["songFrequency"]
    # (sample, beat) corner points of the official tempo map
    corners = [(0, timing["bpmData"][0].get("sb", 0))]
    corners += [(r["ei"], r["eb"]) for r in timing["bpmData"]]
    sec = np.array([c[0] for c in corners]) / rate
    beat = np.array([c[1] for c in corners], float)
    ok = np.concatenate([[True], (np.diff(sec) > 0) & (np.diff(beat) > 0)])
    sec, beat = sec[ok], beat[ok]

    maps, extras = {}, {}
    for group in level["_difficultyBeatmapSets"]:
        if group["_beatmapCharacteristicSerializedName"] != "Standard":
            continue
        for m in group["_difficultyBeatmaps"]:
            ref = objs.get(m["_beatmapAsset"]["m_PathID"])
            if ref is not None:
                data = _text(ref)
                n = _notes(data)
                if len(n) > 20:
                    maps[NAMES[m["_difficulty"]]] = n
                    extras[NAMES[m["_difficulty"]]] = _extras(data, lambda b: np.interp(b, beat, sec))
    if not maps:
        return "no standard maps"

    audio, sr = sf.read(io.BytesIO(next(iter(clip.samples.values()))), dtype="float32", always_2d=True)
    y = prepare(audio[:, :2], sr)
    duration = len(y) / SR
    # Work in beats of a common size (88-176 BPM), like the program does.
    bpm = 60 * (beat[-1] - beat[0]) / (sec[-1] - sec[0])
    scale = 1.0
    while bpm * scale < 88:
        scale *= 2
    while bpm * scale >= 176:
        scale /= 2
    grid = np.arange(np.ceil(beat[0] * scale), np.floor(beat[-1] * scale) + 1)
    beats = np.interp(grid / scale, beat, sec)
    pos = np.concatenate([m[:, 0] for m in maps.values()]) * scale % 1
    near = lambda *xs: sum(int((np.abs(pos - x) < 0.03).sum()) for x in xs)
    subdiv = 3 if near(1 / 3, 2 / 3) > near(1 / 4, 1 / 2, 3 / 4) else 4
    sound = _features(y)
    a = on_grid(sound, duration, bpm * scale, True, beats, int(-grid[0] % 4), subdiv)

    out = {"song": path.name, "bpm": bpm * scale, "analysis": a,
           "corners": (sec, beat * scale), "first_beat": float(grid[0]),
           "maps": {}, "extras": extras}
    for part in ("hits", "rms", "tone"):     # half precision: small files
        setattr(sound, part, getattr(sound, part).astype(np.float16))
    sound.bands = [b.astype(np.float16) for b in sound.bands]
    out["sound"] = sound                     # for testing the beat finder
    for name, m in maps.items():
        m = m.copy()
        m[:, 0] *= scale
        out["maps"][name] = np.column_stack([np.interp(m[:, 0], beat * scale, sec), m])
    with open(work / f"{path.name}.pkl", "wb") as f:
        pickle.dump(out, f)
    return ""


def main() -> None:
    game, work = Path(sys.argv[1]), Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    files = [p for p in (game / "Beat Saber_Data/StreamingAssets/BeatmapLevelsData").iterdir()]
    files += [p for p in (game / "DLC/Levels").glob("*/*") if p.is_file()]
    files = [p for p in files if p.is_file() and not (work / f"{p.name}.pkl").exists()]
    done = 0
    with ProcessPoolExecutor(9) as pool:
        jobs = {pool.submit(read_level, p, work): p for p in files}
        for job in as_completed(jobs):
            done += 1
            try:
                problem = job.result()
            except Exception as exc:
                problem = repr(exc)[:200]
            if problem:
                print(f"{jobs[job].name}: {problem}", flush=True)
            if done % 50 == 0:
                print(f"{done}/{len(files)}", flush=True)
    print("levels ready:", len(list(work.glob("*.pkl"))))


if __name__ == "__main__":
    main()
