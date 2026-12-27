"""Making many maps at the same time, one processor core per song."""
from __future__ import annotations

import os
import queue
import threading
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from multiprocessing import Manager
from pathlib import Path
from typing import Callable

from .audio import read_tags
from .convert import Result, convert, song_label
from .game import install, write_playlist

DEFAULT_WORKERS = max(1, min(6, (os.cpu_count() or 2) // 2))
MOST_WORKERS = min(60, 2 * (os.cpu_count() or 2))      # Windows allows 61; each song needs about 0.5 GB


@dataclass
class Job:
    song: Path
    bpm: float | None = None


@dataclass
class Settings:
    out_dir: Path
    difficulties: list[str] | None = None
    walls: bool = True
    bombs: bool = True
    chains: bool = True
    density: float = 1.0
    seed: int | None = None
    game: Path | None = None        # also copy the maps into this Beat Saber
    playlist: str = ""              # join the maps into a playlist with this name
    workers: int = DEFAULT_WORKERS


@dataclass
class Summary:
    done: list[tuple[int, Result]] = field(default_factory=list)
    failed: list[tuple[int, str]] = field(default_factory=list)
    playlist: Path | None = None
    playlist_problem: str = ""


def _work(number: int, job: Job, s: Settings, suffix: str, messages) -> Result:
    result = convert(job.song, s.out_dir, s.difficulties, job.bpm, s.seed, s.walls, s.density,
                     suffix, s.bombs, s.chains, log=lambda text: messages.put((number, text)))
    if s.game:
        install(result.folder, s.game)
    return result


def make_all(jobs: list[Job], s: Settings, tell: Callable[[int, str, object], None],
             stop: threading.Event | None = None) -> Summary:
    """tell(number, kind, data) is called with kind 'log', 'done' or 'failed'."""
    # Two different files can carry the same artist and title: keep both.
    used: dict[str, int] = {}
    suffixes = []
    for job in jobs:
        label = song_label(read_tags(job.song)).lower()
        used[label] = used.get(label, 0) + 1
        suffixes.append("" if used[label] == 1 else f" ({used[label]})")
    # One thread per song: the songs themselves already fill the processor.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    out = Summary()
    with Manager() as manager, ProcessPoolExecutor(max(1, min(s.workers, len(jobs), MOST_WORKERS))) as pool:
        messages = manager.Queue()

        def pump() -> None:
            while True:
                try:
                    number, text = messages.get(timeout=0.1)
                    tell(number, "log", text)
                except queue.Empty:
                    return

        futures = {pool.submit(_work, i, job, s, suffixes[i], messages): i
                   for i, job in enumerate(jobs)}
        waiting = set(futures)
        while waiting:
            if stop is not None and stop.is_set():
                for f in list(waiting):
                    if f.cancel():      # songs already being worked on are finished
                        waiting.discard(f)
                        out.failed.append((futures[f], "Stopped"))
                        tell(futures[f], "failed", "Stopped")
            pump()
            for f in [f for f in waiting if f.done()]:
                waiting.discard(f)
                pump()
                i = futures[f]
                try:
                    result = f.result()
                    out.done.append((i, result))
                    tell(i, "done", result)
                except Exception as exc:
                    text = str(exc) or type(exc).__name__
                    out.failed.append((i, text))
                    tell(i, "failed", text)
        pump()

    if s.playlist and out.done:
        where = s.game / "Playlists" if s.game else s.out_dir
        try:
            maps = [(r.title, r.folder) for _, r in sorted(out.done, key=lambda d: d[0])]
            out.playlist = write_playlist(s.playlist, maps, where)
        except (OSError, ValueError) as exc:
            out.playlist_problem = str(exc)
    return out
