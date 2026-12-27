"""Putting finished maps into Beat Saber and joining them into a playlist."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from .convert import AUTHOR, OLD_NAME, is_ours, safe_name

HOME = Path(__file__).resolve().parent.parent


def is_game(folder: Path) -> bool:
    return (folder / "Beat Saber.exe").is_file() and (folder / "Beat Saber_Data").is_dir()


def find_game() -> Path | None:
    places = [HOME, HOME.parent,
              Path(r"C:\Program Files (x86)\Steam\steamapps\common\Beat Saber"),
              Path(r"C:\Program Files\Oculus\Software\Software\hyperbolic-magnetism-beat-saber")]
    return next((p for p in places if is_game(p)), None)


def install(folder: Path, game: Path) -> Path:
    """Copy a finished map into the game's custom songs."""
    if not is_game(game):
        raise ValueError(f"No Beat Saber found in '{game}'.")
    target = game / "Beat Saber_Data" / "CustomLevels" / f"{folder.name} ({AUTHOR})"
    if target.exists():
        if not is_ours(target):
            raise ValueError(f"'{target}' was not made by this program; not touching it.")
        shutil.rmtree(target)
    shutil.copytree(folder, target)
    before = target.with_name(f"{folder.name} ({OLD_NAME})")
    if before.exists() and is_ours(before):      # else the song would be in the game twice
        shutil.rmtree(before)
    return target


def level_hash(folder: Path) -> str:
    """The id by which the game's song mods recognise a map."""
    raw = (folder / "Info.dat").read_bytes()
    sha = hashlib.sha1(raw)
    for group in json.loads(raw)["_difficultyBeatmapSets"]:
        for m in group["_difficultyBeatmaps"]:
            sha.update((folder / m["_beatmapFilename"]).read_bytes())
    return sha.hexdigest().upper()


def write_playlist(name: str, maps: list[tuple[str, Path]], out_dir: Path) -> Path:
    """maps: (song title, map folder). Replaces only playlists made by this program."""
    path = out_dir / f"{safe_name(name)}.bplist"
    if path.exists():
        try:
            mine = json.loads(path.read_text("utf-8")).get("playlistAuthor") in (AUTHOR, OLD_NAME)
        except (OSError, ValueError):
            mine = False
        if not mine:
            raise ValueError(f"A different playlist called '{name}' already exists.")
    out_dir.mkdir(parents=True, exist_ok=True)
    songs = []
    for title, folder in maps:
        h = level_hash(folder)
        songs.append({"hash": h, "levelid": f"custom_level_{h}", "songName": title})
    path.write_text(json.dumps({"playlistTitle": name, "playlistAuthor": AUTHOR,
                                "playlistDescription": "Made by PhlowMapper",
                                "songs": songs}, ensure_ascii=False, indent=1), "utf-8")
    return path
