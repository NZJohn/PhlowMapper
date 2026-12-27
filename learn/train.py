"""Step 2 of learning: turn the levels read by extract.py into phlowmapper/style.npz.

    .venv\\Scripts\\python.exe learn\\train.py <work folder>

It learns from all songs. To know how good it is at songs it never heard:

    .venv\\Scripts\\python.exe learn\\train.py <work folder> --check <output folder>

This splits the songs into three groups and makes three versions, each of which never
learns from one group and is judged on that group only. So a good result cannot come
from knowing the song.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from scenery import scenery_counts  # noqa: E402
from swings import state, to_swings  # noqa: E402

from phlowmapper import chorus, style  # noqa: E402
from phlowmapper.analysis import Analysis, on_grid  # noqa: E402
from phlowmapper.structure import _bars, find_structure  # noqa: E402

# Electronic songs count three times.
ELECTRONIC = set("""bangarang butterflies dontgo boundless emojivip feelingstronger rattlesnake stronger
thistime tillitsover wewontbealone therockafellerskank aroundtheworld technologic dafunkdaftendirekt
veridisquo harderbetterfasterstronger aroundtheworldharderbetterfasterstronger
primetimeofyourlifebrainwasherrollinalivelive2007 balearicpumping commercialpumping countryrounds
escape legend lvlinsane turnmeon unlimitedpower elixia ineedyou burningsands""".split())
GROUPS = 3
MIN_SONGS = 3        # a rhythm counts as common property only if this many songs use it


def load(work: Path) -> list[dict]:
    songs = []
    for p in sorted(work.glob("*.pkl")):
        songs.append(load_song(p))
    return songs


def load_song(path: Path) -> dict:
    with open(path, "rb") as f:
        song = pickle.load(f)
    sound = song["sound"]
    for part in ("hits", "rms", "tone"):
        setattr(sound, part, getattr(sound, part).astype(np.float32))
    sound.bands = [b.astype(np.float32) for b in sound.bands]
    a = song["analysis"]
    song["analysis"] = on_grid(sound, a.duration, a.bpm, a.constant_tempo, a.beat_times, a.downbeat, a.subdiv)
    song["shape"] = find_structure(song["analysis"], {})
    return song


def labels(song: dict) -> np.ndarray:
    """[slots, 5]: 1 = block here, 0 = none, -1 = unknown (no such map / before start)."""
    a: Analysis = song["analysis"]
    y = np.full((len(a.slot_times), 5), -1, np.int8)
    for k, name in enumerate(style.NAMES):
        if name in song["maps"]:
            t = song["maps"][name][:, 0]
            i = np.clip(np.searchsorted(a.slot_times, t), 1, len(a.slot_times) - 1)
            i -= np.abs(a.slot_times[i - 1] - t) < np.abs(a.slot_times[i] - t)
            y[i.min():i.max() + 1, k] = 0
            y[i[np.abs(a.slot_times[i] - t) < 0.045], k] = 1
    return y


# --------------------------------- chorus ---------------------------------- #

def chorus_labels(song: dict, spans: list) -> np.ndarray:
    a, shape = song["analysis"], song["shape"]
    bar = 4 * a.subdiv
    middle = shape.first + np.arange(len(shape.source)) * bar + bar // 2
    t = a.slot_times[np.clip(middle, 0, len(a.slot_times) - 1)]
    return np.any([(t >= s) & (t < e) for s, e in spans], axis=0)


def train_chorus(songs: list[dict]) -> dict:
    """chorus_times.json holds, per song, the times (seconds) of sung lines that come back
    together with their neighbours: a good sign of a chorus."""
    times = json.loads((HERE / "chorus_times.json").read_text())["learn"]
    x, y, w = [], [], []
    for s in songs:
        if s["song"] in times:
            lab = chorus_labels(s, times[s["song"]])
            if 0.1 < lab.mean() < 0.7:
                _, _, tone, energy = _bars(s["analysis"])
                x.append(chorus.features(s["analysis"], s["shape"], tone, energy)[0])
                y.append(lab)
                w.append(np.full(len(lab), 100 / len(lab)))
    print(f"chorus: {len(x)} songs with known times", flush=True)
    x, y, w = np.vstack(x), np.concatenate(y).astype(np.float32), np.concatenate(w).astype(np.float32)
    mean, std = x.mean(axis=0), x.std(axis=0) + 0.05
    x = (x - mean) / std
    out = {"chorus_mean": mean, "chorus_std": std}
    for seed in range(chorus.NETS):
        rng = np.random.default_rng(seed)
        net = [rng.normal(0, (2 / x.shape[1]) ** .5, (x.shape[1], 32)), np.zeros(32),
               rng.normal(0, .2, (32, 1)), np.zeros(1)]
        net = [p.astype(np.float32) for p in net]
        m1, m2 = [0 * p for p in net], [0 * p for p in net]
        step, total = 0, 60 * (len(x) // 256)
        for _ in range(60):
            order = rng.permutation(len(x))
            for i in range(0, len(x) - 256, 256):
                pick = order[i:i + 256]
                part = x[pick] * (rng.random((256, x.shape[1])) < .8) / np.float32(.8)
                z = part @ net[0] + net[1]
                h = (np.maximum(z, 0) * (rng.random(z.shape) < .6) / np.float32(.6)).astype(np.float32)
                guess = 1 / (1 + np.exp(-(h @ net[2] + net[3])[:, 0]))
                g = ((guess - y[pick]) * w[pick] / 256)[:, None]
                gh = (g @ net[2].T) * (z > 0)
                step += 1
                rate = 1e-3 * (1 + np.cos(np.pi * step / total))
                for k, dk in enumerate((part.T @ gh, gh.sum(axis=0), h.T @ g, g.sum(axis=0))):
                    m1[k] = .9 * m1[k] + .1 * dk
                    m2[k] = .999 * m2[k] + .001 * dk * dk
                    net[k] = (net[k] - rate * (m1[k] / (1 - .9 ** step) / (np.sqrt(m2[k] / (1 - .999 ** step)) + 1e-8)
                                               + (.03 * net[k] if k % 2 == 0 else 0))).astype(np.float32)
        out |= {f"chorus{seed}_{k}": p for k, p in enumerate(net)}
    return out


# ------------------------------ which sounds ------------------------------- #

def fit_net(get, y: np.ndarray, sizes: tuple, epochs: int, batch: int, chances: bool,
            keep: float, decay: float, seed: int = 0) -> list[np.ndarray]:
    """Teach a small network y from get(rows); y below 0 = unknown. chances: y is
    yes/no. keep: share of connections in use at any time, so that it must learn
    general rules and cannot memorise songs."""
    rng = np.random.default_rng(seed)
    sizes = [get(np.arange(1)).shape[1], *sizes, y.shape[1]]
    net = []
    for a, b in zip(sizes, sizes[1:]):
        net += [rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32), np.zeros(b, np.float32)]
    m1 = [np.zeros_like(p) for p in net]
    m2 = [np.zeros_like(p) for p in net]
    step, total = 0, epochs * (len(y) // batch)
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for i in range(0, len(y) - batch, batch):
            pick = order[i:i + batch]
            t = y[pick]
            layers = [get(pick)]
            for k in range(0, len(net), 2):
                x = layers[-1] @ net[k] + net[k + 1]
                if k + 2 < len(net):
                    x = np.maximum(x, 0) * (rng.random(x.shape, dtype=np.float32) < keep) / keep
                layers.append(x)
            guess = 1 / (1 + np.exp(-layers[-1])) if chances else layers[-1]
            g = np.where(t >= 0, guess - t, 0).astype(np.float32) / batch
            step += 1
            rate = 1.2e-3 * min(1, step / 200) * 0.5 * (1 + np.cos(np.pi * step / total))
            for layer in range(len(net) // 2 - 1, -1, -1):
                grads = (layer * 2, layers[layer].T @ g), (layer * 2 + 1, g.sum(axis=0))
                if layer:
                    g = (g @ net[layer * 2].T) * (layers[layer] > 0)
                for k, dk in grads:
                    m1[k] = 0.9 * m1[k] + 0.1 * dk
                    m2[k] = 0.999 * m2[k] + 0.001 * dk * dk
                    net[k] -= rate * (m1[k] / (1 - 0.9 ** step) / (np.sqrt(m2[k] / (1 - 0.999 ** step)) + 1e-8)
                                      + (decay * net[k] if k % 2 == 0 else 0))
    return net


class NoteLesson:
    """All grid slots of the given songs, ready for learning."""

    def __init__(self, songs: list[dict]):
        gap = np.zeros((12, 40), np.float32)          # silence between songs
        spectrum, x, y, rows, at = [], [], [], [], 0
        for s in songs:
            lab = labels(s)
            keep = np.flatnonzero((lab >= 0).any(axis=1))
            spectrum += [gap, s["analysis"].slot_spectrum]
            x.append(style.rhythm_features(s["analysis"], s["shape"])[keep])
            y.append(lab[keep])
            rows.append(at + 12 + keep)
            at += 12 + len(lab)
        self.spectrum = np.concatenate(spectrum + [gap])
        self.x, self.y, self.rows = np.concatenate(x), np.concatenate(y), np.concatenate(rows)
        self.mean, self.std = self.x.mean(axis=0), self.x.std(axis=0) + 0.05
        self.x = (self.x - self.mean) / self.std

    def __call__(self, pick: np.ndarray) -> np.ndarray:
        return np.hstack([style.heard(self.spectrum, self.rows[pick]), self.x[pick]])

    def learn(self, name: str, sizes: tuple, epochs: int, keep: float, seed: int = 0) -> dict:
        net = fit_net(self, self.y, sizes, epochs, 2048, True, keep, 0.02, seed)
        return {f"{name}{i}": p.astype(np.float16) for i, p in enumerate(net)} | {
            "note_mean": self.mean, "note_std": self.std}


def more_electronic(songs: list[dict]) -> list[dict]:
    """The electronic songs count three times."""
    return songs + [s for s in songs if s["song"] in ELECTRONIC] * 2


def _lesson(job: tuple) -> dict:
    songs, name, sizes, epochs, keep, seed = job
    return NoteLesson(songs).learn(name, sizes, epochs, keep, seed)


def bar_counts(song: dict) -> np.ndarray:
    """[bars, 10]: notes per bar in the official maps for each level, then how many of
    them follow directly on another one (fast runs). -1 where unknown."""
    a, shape, y = song["analysis"], song["shape"], labels(song)
    b = shape.bar_of(np.arange(len(y)), 4 * a.subdiv)
    n = len(shape.source)
    known = np.column_stack([np.bincount(b, c >= 0, n) for c in y.T]) == 4 * a.subdiv
    quick = np.zeros_like(y)
    quick[1:] = (y[1:] == 1) & (y[:-1] == 1)          # directly after another note
    return np.where(np.hstack([known, known]),
                    np.column_stack([np.bincount(b, c == 1, n) for c in np.hstack([y, quick]).T]), -1)


def train_amounts(songs: list[dict], halves: list[dict]) -> dict:
    """How many notes per bar, judged from the shape of the song. halves[k] never saw
    the songs k, k + 2, ... so its judgement is as unsure as it will be for new songs."""
    x, y = [], []
    for k, lib in enumerate(halves):
        lib = {n: v.astype(np.float32) for n, v in lib.items()}
        for s in more_electronic(songs[k::2]):
            a, shape = s["analysis"], s["shape"]
            x.append(style.bar_features(a, shape, style.note_logits(a, shape, lib)))
            y.append(bar_counts(s))
    x, y = np.concatenate(x), np.concatenate(y)
    keep = (y >= 0).any(axis=1)
    x, y = x[keep], np.where(y >= 0, y / 10, -1)[keep]
    mean, std = x.mean(axis=0), x.std(axis=0) + 0.05
    x = (x - mean) / std
    net = fit_net(lambda pick: x[pick], y, (48, 24), 40, 256, False, 0.9, 0.02)
    return {f"amount{i}": p for i, p in enumerate(net)} | {"amount_mean": mean, "amount_std": std}


def bar_patterns(songs: list[dict]) -> dict:
    out = {}
    for sub in (3, 4):
        for k in range(5):
            count, used, places, bars = defaultdict(int), defaultdict(set), np.zeros(4 * sub), 0
            for s in songs:
                # Swing songs are rare, so straight songs teach their on-beat patterns too.
                a, y = s["analysis"], labels(s)[:, k]
                if a.subdiv != sub:
                    continue
                for i in range(a.downbeat * sub, len(y) - 4 * sub + 1, 4 * sub):
                    bar = y[i:i + 4 * sub]
                    if (bar < 0).any():
                        continue
                    key = tuple(int(v) for v in bar)
                    count[key] += 1
                    used[key].add(s["song"])
                    places += bar
                    bars += 1
            keys = [m for m in count if len(used[m]) >= (MIN_SONGS if sub == 4 else 2)]
            keys = sorted(set(keys) | {(0,) * (4 * sub)}, key=lambda m: -count[m])
            c = np.array([count[m] + 0.5 for m in keys])
            p = (places + 1) / (bars + 4)
            out[f"bars{sub}_{k}"] = np.array(keys, np.uint8)
            out[f"bars{sub}_{k}_logp"] = np.log(c / c.sum()).astype(np.float32)
            out[f"bars{sub}_{k}_base"] = np.log(p / (1 - p)).astype(np.float32)
    return out


# --------------------------------- flow ------------------------------------ #

def flow_counts(songs: list[dict]) -> dict:
    n = style.STATES
    move = np.zeros((5, 6, n, n), np.float32)        # gap, previous -> next
    move2 = np.zeros((5, n, n, n), np.float32)       # the two previous -> next
    cross = np.zeros((2, 4, n, n), np.float32)       # other hand's swing -> this one
    hands = np.zeros((5, 3, 3, 3, 5, 5, 3, 3), np.float32)
    both = np.zeros((5, 4, 3, 2), np.float32)        # by strength and place in the beat
    stack = np.zeros((5, n, 9), np.float32)          # second block in the same swing
    stack_n = np.zeros((5, n), np.float32)
    pair = np.zeros((5, n, n), np.float32)           # both hands at once: left's swing, right's
    # In how many songs of each level something happens at all.
    seen = {"seen_move": np.zeros((5, 6, n, n), np.uint16), "seen_pair": np.zeros((5, n, n), np.uint16),
            "seen_stack": np.zeros((5, n, 9), np.uint16)}
    for s in songs:
        a = s["analysis"]
        for k, name in enumerate(style.NAMES):
            if name not in s["maps"]:
                continue
            group = int(k >= 2)
            swings = to_swings(s["maps"][name])
            here = {k: set() for k in seen}
            last: dict[int, list] = {0: [], 1: []}
            events: list[list] = []
            for q in swings:
                if events and q.t - events[-1][0].t < 0.012:
                    events[-1].append(q)
                else:
                    events.append([q])
                if q.d == 8:
                    last[q.hand] = []
                    continue
                st = state(q)
                mine, other = last[q.hand], last[1 - q.hand]
                if mine and q.t - mine[-1][0] < 4:
                    g = int(np.digitize(q.t - mine[-1][0], style.GAPS))
                    move[k, g, mine[-1][1], st] += 1
                    here["seen_move"].add((k, g, mine[-1][1], st))
                    if len(mine) > 1 and q.t - mine[-2][0] < 5:
                        move2[k, mine[-2][1], mine[-1][1], st] += 1
                if other and q.t - other[-1][0] < style.NEAR[-1]:
                    b = int(np.digitize(q.t - other[-1][0], style.NEAR))
                    cross[group, b, other[-1][1], st] += 1
                    if b == 0:
                        cross[group, b, st, other[-1][1]] += 1
                        two = (other[-1][1], st) if q.hand == 1 else (st, other[-1][1])
                        pair[(k, *two)] += 1
                        here["seen_pair"].add((k, *two))
                last[q.hand] = (mine + [(q.t, st)])[-2:]
                stack_n[k, st] += 1
                if len(q.extra) == 1 and q.extra[0][2] < 0.012:
                    dx, dy = q.extra[0][0] - q.x, q.extra[0][1] - q.y
                    dx = dx if q.hand == 1 else -dx
                    if abs(dx) <= 1 and abs(dy) <= 1 and (dx or dy):
                        stack[k, st, (dx + 1) * 3 + dy + 1] += 1
                        here["seen_stack"].add((k, st, (dx + 1) * 3 + dy + 1))
            for part, found in here.items():
                for key in found:
                    seen[part][key] += 1
            kinds = [2 if len(e) > 1 and e[0].hand != e[-1].hand else e[0].hand for e in events]
            times = np.array([e[0].t for e in events])
            gaps = np.digitize(np.diff(times), style.EVENT_GAPS)
            slot = np.clip(np.searchsorted(a.slot_times, times - 0.03), 0, len(a.slot_times) - 1)
            part = place_in_beat(slot, a.subdiv)
            loud = np.digitize(a.slot_strength[slot], style.STRENGTH)
            for i in range(3, len(events) - 1):
                ctx = kinds[i - 3:i]
                g = gaps[i - 1], gaps[i], part[i]
                hands[(k, *ctx, *g, kinds[i])] += 1
                flip = [c if c == 2 else 1 - c for c in ctx + [kinds[i]]]
                hands[(k, *flip[:3], *g, flip[3])] += 1       # nobody is favoured
                both[k, loud[i], part[i], int(kinds[i] == 2)] += 1
    return {"move": move, "move2": move2, "cross": cross, "hands": hands, "both": both,
            "stack": stack, "stack_n": stack_n, "pair": pair} | seen


def place_in_beat(slot: np.ndarray, sub: int) -> np.ndarray:
    pos = slot % sub
    if sub == 3:
        return np.array([0, 2, 1])[pos]
    return np.array([0, 2, 1, 2])[pos]


# ------------------------------- beat phase -------------------------------- #

def profiles(songs: list[dict]) -> np.ndarray:
    out = []
    for s in songs:
        a = s["analysis"]
        if a.subdiv != 4:
            a = on_grid(s["sound"], a.duration, a.bpm, True, a.beat_times, a.downbeat, 4)
        out.append(np.roll(style.bar_profile(a), -4 * a.downbeat, axis=0))
    return np.array(out)


def train_phase(p: np.ndarray, strength: float = 0.02) -> np.ndarray:
    """Learn what a bar sounds like when it is lined up correctly."""
    rolls = np.stack([np.roll(p, -k, axis=1) for k in range(16)], axis=1)   # [songs, 16, 16, 6]
    flat = rolls.reshape(len(p), 16, -1)
    w = np.zeros(flat.shape[2])
    for _ in range(1500):
        q = flat @ w
        q = np.exp(q - q.max(axis=1, keepdims=True))
        q /= q.sum(axis=1, keepdims=True)
        grad = np.einsum("sk,skf->f", q, flat) / len(p) - flat[:, 0].mean(axis=0) + strength * w
        w -= 0.15 * grad
    return w.reshape(16, 6)


# --------------------------------------------------------------------------- #

def fit(songs: list[dict]) -> dict:
    lib = bar_patterns(songs) | flow_counts(songs) | scenery_counts(songs) | train_chorus(songs)
    for s in songs:
        s["shape"] = find_structure(s["analysis"], lib)
    lib["phase"] = train_phase(profiles(songs))
    every = more_electronic(songs)
    jobs = [(every, "noteA", (512, 128), 7, 0.7, 0), (every, "noteB", (256, 96), 6, 0.5, 1),
            (more_electronic(songs[1::2]), "noteA", (256, 96), 6, 0.5, 2),
            (more_electronic(songs[0::2]), "noteA", (256, 96), 6, 0.5, 3)]
    for job in jobs[2:]:
        for s in job[0]:
            s.pop("sound", None)             # not needed any more
    with ProcessPoolExecutor(4) as pool:
        a, b, *halves = pool.map(_lesson, jobs)
    return lib | a | b | train_amounts(songs, halves)


def report(lib: dict, songs: list[dict]) -> None:
    from phlowmapper.mapper import DIFFICULTIES
    gaps = [d.min_gap for d in DIFFICULTIES.values()]
    logits = [style.note_logits(s["analysis"], s["shape"], lib) for s in songs]
    truth = [labels(s) for s in songs]
    print(f"{len(songs)} unseen songs. Share of blocks where program and mapper agree (F1),")
    print("compared with simply taking the loudest hits:")
    for k, name in enumerate(style.NAMES):
        hit = made = real = base = 0
        for s, lg, y in zip(songs, logits, truth):
            known = y[:, k] >= 0
            if not known.any():
                continue
            a = s["analysis"]
            got = np.zeros(len(y), bool)
            amounts = style.bar_amounts(a, s["shape"], lg, lib)
            got[style.pick_slots(a, s["shape"], k, gaps[k], lg, amounts, 1.0, lib)] = True
            yes = y[:, k] == 1
            hit, made, real = hit + (got & yes).sum(), made + (got & known).sum(), real + yes.sum()
            top = np.sort(a.slot_strength[known])[-int(yes.sum())]
            base += (known & yes & (a.slot_strength >= top)).sum()
        print(f"  {name:<11} {2 * hit / (made + real):.2f}  (loudest hits: {base / real:.2f})"
              f"   blocks made / real: {made / real:.2f}")
    p = profiles(songs)
    good = np.mean([style.best_shift(q, lib["phase"])[0] == 0 for q in p])
    print(f"  Bar start found exactly: {good:.0%} of songs")


def group(name: str) -> int:
    return zlib.crc32(name.encode()) // 7 % GROUPS


def main() -> None:
    songs = load(Path(sys.argv[1]))
    check = "--check" in sys.argv
    if check:
        Path(sys.argv[3]).mkdir(parents=True, exist_ok=True)
    for g in range(GROUPS) if check else [None]:
        study = [dict(s) for s in songs if group(s["song"]) != g]
        unseen = [s for s in songs if group(s["song"]) == g]
        print(f"learning from {len(study)} songs, {len(unseen)} kept apart", flush=True)
        lib = fit(study)
        for s in unseen:
            s["shape"] = find_structure(s["analysis"], lib)
        if unseen:
            report(lib, unseen)
        file = Path(sys.argv[3]) / f"check{g}.npz" if check else style.FILE
        np.savez_compressed(file, **_compact(lib))
        print("saved", file, f"{file.stat().st_size / 1e6:.1f} MB", flush=True)


def _compact(lib: dict) -> dict:
    whole = {"move", "move2", "cross", "hands", "both", "stack", "stack_n", "pair"}
    whole |= {"x_wall_next", "x_wall_songs", "x_wall_len", "x_bomb", "x_bomb_songs", "x_bomb_again",
              "x_chain", "x_chain_songs", "x_chain_n"}
    return {k: v.astype(np.uint16) if k in whole else v for k, v in lib.items()}


if __name__ == "__main__":
    main()
