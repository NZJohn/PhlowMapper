"""Entry point: opens the window, or works on the command line when songs are given."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .audio import MUSIC
from .batch import DEFAULT_WORKERS, Job, Settings, make_all
from .game import find_game, is_game
from .mapper import DIFFICULTIES

HOME = Path(__file__).resolve().parent.parent


def find_songs(paths: list[Path]) -> list[Path]:
    """Files as given; folders are searched for music."""
    out: list[Path] = []
    for p in paths:
        out += sorted(f for f in p.rglob("*") if f.suffix.lower() in MUSIC) if p.is_dir() else [p]
    return list(dict.fromkeys(out))


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.reconfigure(errors="replace")   # song titles in any alphabet
    p = argparse.ArgumentParser(prog="phlowmapper", description="Turn songs into Beat Saber maps.")
    p.add_argument("songs", nargs="*", type=Path, help="music files or folders with music")
    p.add_argument("--gui", action="store_true", help="open the window with these songs")
    p.add_argument("-o", "--out", type=Path, default=HOME / "maps", help="where maps are saved")
    p.add_argument("-d", "--difficulty", action="append", choices=list(DIFFICULTIES),
                   help="only make this difficulty (repeatable); default: all five")
    p.add_argument("--bpm", type=float, help="tempo, if the automatic detection gets it wrong")
    p.add_argument("--density", type=float, default=1.0, help="0.4 = few notes, 1.8 = many")
    p.add_argument("--seed", type=int, help="any number; a different one gives a different map")
    for part in ("walls", "bombs", "chains"):
        p.add_argument(f"--no-{part}", action="store_true")
    p.add_argument("--install", action="store_true", help="also put the maps into Beat Saber")
    p.add_argument("--game", type=Path, default=find_game(), help="the Beat Saber folder")
    p.add_argument("--playlist", default="", help="join the maps into a playlist with this name")
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="songs at the same time")
    args = p.parse_args()
    songs = find_songs(args.songs)
    if args.gui or not args.songs:
        from .gui import run
        run(args.out, songs)
        return 0
    if args.install and not (args.game and is_game(args.game)):
        p.error("Beat Saber was not found; give its folder with --game")

    def tell(i: int, kind: str, data: object) -> None:
        if kind == "failed":
            print(f"[{songs[i].name}] ERROR: {data}", file=sys.stderr, flush=True)
        elif kind == "log":
            print(f"[{songs[i].name}] {data}", flush=True)

    s = Settings(args.out, args.difficulty, not args.no_walls, not args.no_bombs, not args.no_chains,
                 args.density, args.seed, args.game if args.install else None, args.playlist, args.workers)
    result = make_all([Job(song, args.bpm) for song in songs], s, tell)
    print(f"{len(result.done)} of {len(songs)} songs done.")
    if result.playlist:
        print(f"Playlist: {result.playlist}")
    if result.playlist_problem:
        print(f"Playlist not made: {result.playlist_problem}", file=sys.stderr)
    troubled = any(r.report.problems for _, r in result.done)
    return 1 if result.failed or result.playlist_problem or troubled else 0


if __name__ == "__main__":
    sys.exit(main())
