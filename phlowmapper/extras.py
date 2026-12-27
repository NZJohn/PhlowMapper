"""Chains, walls and bombs, placed the way the official maps of each level do it.

How often, when and in which shapes they come is learned (style.npz, "x_" tables,
counted by learn/scenery.py). The limits below are what official maps keep to as well:
a bomb is never where a saber is about to be, and no block sits in or right behind a wall.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import style
from .analysis import Analysis
from .mapper import MIRROR, RIGHT, STEP, Difficulty, Note, _rng
from .structure import Structure

# Every wall in the official maps is one of these: column, width, bottom row, height.
WALL_KINDS = ((0, 1, 0, 5), (3, 1, 0, 5), (0, 1, 2, 3), (3, 1, 2, 3), (0, 2, 0, 5), (2, 2, 0, 5),
              (1, 1, 0, 5), (2, 1, 0, 5), (0, 2, 2, 3), (2, 2, 2, 3), (1, 1, 2, 3), (2, 1, 2, 3),
              (0, 4, 2, 3), (1, 2, 2, 3), (0, 3, 2, 3), (1, 3, 2, 3))
NO_WALL = len(WALL_KINDS)
WALL_MIRROR = tuple(WALL_KINDS.index((4 - x - w, w, y, h)) for x, w, y, h in WALL_KINDS) + (NO_WALL,)
LENGTHS = np.array([.04, .0625, .125, .25, .5, .75, 1, 1.5, 2, 3, 4])       # beats
RECENT = (4, 16)            # quarter beats since the last one: just now, a moment ago
QUIET = np.array([.15, .22, .32, .5, .9])    # seconds without a block around it
LOUD = np.array([.05, .4])                 # strength of the sound
SLICES = (3, 9)
SONGS = 2                   # a shape is allowed once this many songs of that level use it

# Makes up for the places where one is not allowed. By level.
LOW_WALLS = (1.3, 1.8, 3.2, 4.2, 5.0)    # tall walls against ones above your head
CHAINS = (1.0, 1.0, 1.0, 1.0, 1.0)
WALLS = (1.0, 1.0, 1.12, 1.0, 1.0)
BOMBS = (.95, .95, 1.0, 1.1, 1.13)
# Seconds, by level.
LEAN = (.97, .86, .81, .64, .55)        # to get from one side (or a duck) to another
CHAIN_ROOM = (.7, .5, .3, .27, .25)     # until that hand's next block
CELL = (.3, .3, .3, .22, .2)            # a bomb and a block in the same place
PATH = (.3, .3, .3, .3, .2)             # a bomb where a saber comes from or goes to
NEAR = .12                              # a bomb next to a block, but not at the same moment
BEFORE_WALL = (.2, .18, .14, .12, .1)   # a block in a lane that then gets a wall
AFTER_WALL = (.45, .42, .38, .36, .34)  # a block in a lane that had a wall: it hides the block
BEFORE_HIGH = .25                       # the same for walls above your head
SWING_ROOM = .1                         # a swing that starts or ends where a wall is
# How often a chain may come together with a block for the other hand.
CHAIN_PAIRS = (.15, .4, .6, .8, 1.0)


@dataclass
class Chain:
    head: Note
    end: float
    x: int
    y: int
    slices: int
    squish: float


@dataclass
class Wall:
    t: float
    duration: float
    x: int
    width: int
    y: int
    height: int


@dataclass
class Bomb:
    t: float
    x: int
    y: int


@dataclass
class Extras:
    chains: list[Chain] = field(default_factory=list)
    walls: list[Wall] = field(default_factory=list)
    bombs: list[Bomb] = field(default_factory=list)


def recent(gap: float) -> int:
    return 2 if gap <= RECENT[0] else 1 if gap <= RECENT[1] else 0


def quarter(slot: np.ndarray, first: int, sub: int) -> np.ndarray:
    """Place in the bar, 0-15, of slots on a grid with sub steps per beat."""
    return np.round(((np.asarray(slot) - first) % (4 * sub)) * 4 / sub).astype(int)


def slot_kinds(a: Analysis, notes: list[tuple[float, int]]) -> np.ndarray:
    """Per slot: 0 nothing, 1 left, 2 right, 3 both hands."""
    out = np.zeros(len(a.slot_times), int)
    for t, hand in notes:
        i = nearest(a.slot_times, t)
        if abs(a.slot_times[i] - t) < 0.06:
            out[i] |= 1 << int(hand)
    return out


def surroundings(a: Analysis, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per slot, for walls and for bombs: how quiet and how loud it is there, as one number.
    A wall needs room after it, a bomb on both sides."""
    times = np.unique(times)
    t = a.slot_times
    after = np.append(times, 1e9)[np.searchsorted(times, t + .03)] - t
    before = t - np.insert(times, 0, -1e9)[np.searchsorted(times, t - .03)]
    loud = np.digitize(a.slot_strength, LOUD)
    n = len(LOUD) + 1
    return np.digitize(after, QUIET) * n + loud, np.digitize(np.minimum(before, after), QUIET) * n + loud


AROUND = (len(QUIET) + 1) * (len(LOUD) + 1)


def nearest(times: np.ndarray, t: float) -> int:
    i = int(np.clip(np.searchsorted(times, t), 1, len(times) - 1))
    return i - int(t - times[i - 1] < times[i] - t)


def mirror_cells(mask: int) -> int:
    return sum(1 << ((3 - c // 3) * 3 + c % 3) for c in range(12) if mask >> c & 1)


MIRRORED = np.array([mirror_cells(m) for m in range(4096)])


def make_extras(a: Analysis, d: Difficulty, notes: list[Note], seed: int, shape: Structure,
                chains: bool = True, walls: bool = True, bombs: bool = True) -> Extras:
    out = Extras()
    if not notes:
        return out
    lib = style.library()
    if chains:
        out.chains = _chains(a, d, notes, seed, shape, lib)
    if walls:
        out.walls = _walls(a, d, notes, seed, shape, lib, out.chains)
    if bombs:
        out.bombs = _bombs(a, d, notes, seed, shape, lib, out)
    return out


def _place(a: Analysis, shape: Structure) -> np.ndarray:
    """Per slot: the slot it repeats, so that a part that returns gets the same again."""
    slot = np.arange(len(a.slot_times))
    bar = 4 * a.subdiv
    return shape.source[shape.bar_of(slot, bar)] * bar + (slot - shape.first) % bar


def _chains(a, d, notes, seed, shape, lib) -> list[Chain]:
    count = lib["x_chain"][d.level].astype(np.float32) * (lib["x_chain_songs"][d.level] >= SONGS)[..., None]
    usual = lib["x_chain_n"][d.level] + 20.0
    place = _place(a, shape)
    beat = np.diff(a.beat_times, append=2 * a.beat_times[-1] - a.beat_times[-2])
    out: list[Chain] = []
    times = np.array([n.t for n in notes])
    for i, n in enumerate(notes):
        near = [notes[k] for k in range(*np.searchsorted(times, (n.t - .2, n.t + .45))) if k != i]
        ahead = next((m.t - n.t for m in notes[i + 1:] if m.hand == n.hand), 9.0)
        if ahead < CHAIN_ROOM[d.level] or any(m.hand == n.hand and abs(m.t - n.t) < .02 for m in near):
            continue
        x, cut = (n.x, n.d) if n.hand == RIGHT else (3 - n.x, int(MIRROR[n.d]))
        st = (x * 3 + n.y) * 8 + cut
        u = _rng(seed, d.level, place[nearest(a.slot_times, n.t)], n.hand, 71).random()
        u /= CHAINS[d.level]
        for k in np.argsort(-count[st].ravel(), kind="stable")[:12]:
            c = count[st].flat[k]
            u -= c / usual[st]
            if u >= 0:
                continue
            if c == 0:
                break
            step, cuts = divmod(int(k), count.shape[2])
            tx, ty = x + step // 5 - 2, n.y + step % 5 - 2
            real = tx if n.hand == RIGHT else 3 - tx
            spb = float(beat[np.clip(np.searchsorted(a.beat_times, n.t) - 1, 0, len(beat) - 1)])
            length = max(.02, min(float(lib["x_chain_len"][step, cuts]) * spb, .25 * ahead))
            crossed = any(m.hand != n.hand and m.t - n.t < length + .15
                          and (real <= m.x if n.hand == RIGHT else real >= m.x) for m in near)
            paired = any(m.hand != n.hand and abs(m.t - n.t) < .02 for m in near)
            if paired and _rng(seed, d.level, place[nearest(a.slot_times, n.t)], 74).random() >= CHAIN_PAIRS[d.level]:
                break
            if not crossed and not any((m.x, m.y) == (real, ty) for m in near):
                out.append(Chain(n, n.t + length, int(real), int(ty), cuts + SLICES[0],
                                 round(float(lib["x_chain_squish"][step, cuts]), 2)))
            break
    return out


def _cells(notes: list[Note], chains: list[Chain]) -> np.ndarray:
    """[n, 3]: time, column, row of everything a saber must reach."""
    out = [(n.t, n.x, n.y) for n in notes]
    out += [(c.end, x, y) for c in chains
            for x, y in {(c.x, c.y), (round((c.x + c.head.x) / 2), round((c.y + c.head.y) / 2))}]
    return np.array(sorted(out), float)


def _swings(notes: list[Note], chains: list[Chain]) -> np.ndarray:
    """[n, 3]: time, column, row a saber passes just before and just after its block."""
    tails = {id(c.head): c for c in chains}
    out = [(-9.0, -1, -1)]
    for n in notes:
        dx, dy = STEP[n.d]
        c = tails.get(id(n))
        out.append((n.t, n.x - dx, n.y - dy))
        out.append((c.end, c.x + dx, c.y + dy) if c else (n.t, n.x + dx, n.y + dy))
    return np.array(sorted(out), float)


def side_of(kinds: list[tuple]) -> int | None:
    """What a wall makes the player do: 0 nothing, 1 or 2 lean, 3 duck, None impossible."""
    low = {c for x, w, y, _ in kinds if y == 0 for c in range(x, x + w)}
    high = {c for x, w, y, _ in kinds if y > 0 for c in range(x, x + w)} | low
    if {1, 2} <= low:
        return None
    if {1, 2} <= high:
        return 3 if not low & {1, 2} else None
    return 1 if 1 in high else 2 if 2 in high else 0


def _walls(a, d, notes, seed, shape, lib, chains) -> list[Wall]:
    k = d.level
    chance = lib["x_wall_rate"][k]
    following = lib["x_wall_next"][k].astype(np.float32)
    overall = following.sum(axis=0) / max(following.sum(), 1)
    following = (following + 8 * overall) / (following.sum(axis=1, keepdims=True) + 8)
    following = following * (lib["x_wall_songs"][k] >= SONGS)
    length = lib["x_wall_len"][k] + 1e-3
    kinds = slot_kinds(a, [(n.t, n.hand) for n in notes])
    around = surroundings(a, np.array([n.t for n in notes]))[0]
    where, place = quarter(np.arange(len(kinds)), shape.first, a.subdiv), _place(a, shape)
    cells, swings = _cells(notes, chains), _swings(notes, chains)
    first, last = np.searchsorted(a.slot_times, (notes[0].t - .01, notes[-1].t + .01))
    out: list[Wall] = []
    busy = np.zeros((4, 2))               # until when each column has a wall, low and high
    moved = {}                            # until when the player leans or ducks
    before, before_slot = (NO_WALL + 1) ** 2 - 1, -99.0
    for i in range(first, last):
        t = float(a.slot_times[i])
        gap = (i - before_slot) * 4 / a.subdiv
        rng = _rng(seed, k, place[i], 72)
        u, pick, long_ = rng.random(3)
        if u >= WALLS[k] * chance[where[i], kinds[i], recent(gap), around[i]]:
            continue
        p = following[before if gap <= 32 else -1]
        spb = float(np.interp(i / a.subdiv + 1, np.arange(len(a.beat_times)), a.beat_times)
                    - np.interp(i / a.subdiv, np.arange(len(a.beat_times)), a.beat_times)) or 60 / a.bpm
        fits: list[tuple[int, list[tuple], int, float, float]] = []
        for m in np.argsort(-p, kind="stable")[:40]:
            if p[m] <= 0:
                break
            two = [WALL_KINDS[q] for q in divmod(int(m), NO_WALL + 1) if q < NO_WALL]
            side = side_of(two)
            if side is None or not two:
                continue
            if any(t - end < LEAN[k] for s, end in moved.items() if side and s != side):
                continue
            free = 99.0                                    # how long this place stays free
            for x, w, y, _ in two:
                if (busy[x:x + w, 0 if y == 0 else 1] > t - .02).any():
                    free = -1.0
                hit = cells[(cells[:, 1] >= x) & (cells[:, 1] < x + w) & (cells[:, 2] >= y), 0]
                near = hit[hit > t - (BEFORE_HIGH if y else BEFORE_WALL[k])]
                if len(near):
                    free = min(free, near[0] - AFTER_WALL[k] - t)
                cols = set(range(x, x + w))
                hit = swings[(swings[:, 1] >= x) & (swings[:, 1] < x + w) & (swings[:, 2] >= y), 0]
                if y == 0 and cols in ({1}, {2}):          # nothing to reach for behind it
                    hit = np.sort(np.append(hit, cells[cells[:, 1] == (0 if cols == {1} else 3), 0]))
                near = hit[hit > t - SWING_ROOM]
                if len(near):
                    free = min(free, near[0] - SWING_ROOM - t)
            q = length[divmod(int(m), NO_WALL + 1)[0]].copy()
            q[LENGTHS * spb > min(free, 3.0 if side else 99.0)] = 0
            if q.sum() > 0:
                room = float(q.sum() / length[divmod(int(m), NO_WALL + 1)[0]].sum())
                n = int(np.searchsorted(np.cumsum(q) / q.sum(), long_))
                fits.append((int(m), two, side, float(LENGTHS[min(n, len(LENGTHS) - 1)] * spb),
                             p[m] * room * LOW_WALLS[k] ** sum(q[2] == 0 for q in two)))
        if not fits:
            continue
        total = np.cumsum([f[4] for f in fits])
        before, two, side, lasts, _ = fits[int(np.searchsorted(total / total[-1], pick))]
        before_slot = i
        for x, w, y, h in two:
            out.append(Wall(t, lasts, x, w, y, h))
            busy[x:x + w, 1] = np.maximum(busy[x:x + w, 1], t + lasts)
            if y == 0:
                busy[x:x + w, 0] = np.maximum(busy[x:x + w, 0], t + lasts)
        if side:
            moved[side] = max(moved.get(side, 0), t + lasts)
    return out


def _bombs(a, d, notes, seed, shape, lib, made: Extras) -> list[Bomb]:
    k = d.level
    chance = lib["x_bomb_rate"][k]
    many = lib["x_bomb"][k] * (lib["x_bomb_songs"][k] >= SONGS)
    masks = np.argsort(-many.astype(int), kind="stable")[:60]
    masks = masks[many[masks] > 0]
    again = lib["x_bomb_again"][k] + 1.0
    again = again / again.sum()
    kinds = slot_kinds(a, [(n.t, n.hand) for n in notes])
    around = surroundings(a, np.array([n.t for n in notes]))[1]
    where, place = quarter(np.arange(len(kinds)), shape.first, a.subdiv), _place(a, shape)
    first, last = np.searchsorted(a.slot_times, (notes[0].t + .3, notes[-1].t - .3))
    out: list[Bomb] = []
    before, before_slot = 0, -99.0
    danger = _danger(notes, made, k)
    for i in range(first, last):
        t = float(a.slot_times[i])
        gap = (i - before_slot) * 4 / a.subdiv
        u, pick = _rng(seed, k, place[i], 73).random(2)
        if u >= BOMBS[k] * chance[where[i], kinds[i], recent(gap), around[i]]:
            continue
        closed = danger(t)
        open_ = np.array([m for m in masks if not m & closed], int)
        if not len(open_):
            continue
        p = many[open_].astype(float)
        if gap <= 32:                   # the same place again, the mirrored one, or another
            same, turned = open_ == before, open_ == MIRRORED[before]
            for group, share in ((same, again[0]), (turned & ~same, again[1]), (~same & ~turned, again[2])):
                if group.any():
                    p[group] *= share / p[group].sum()
        total = np.cumsum(p)
        before, before_slot = int(open_[np.searchsorted(total / total[-1], pick)]), i
        out += [Bomb(t, c // 3, c % 3) for c in range(12) if before >> c & 1]
    return out


def _danger(notes: list[Note], made: Extras, k: int):
    """danger(t) gives the cells (as bits) where a bomb would be unfair at that moment."""
    def bit(x: float, y: float) -> int:
        return 1 << (int(x) * 3 + int(y)) if 0 <= x <= 3 and 0 <= y <= 2 else 0

    always = bit(1, 1) | bit(2, 1)         # never right in front of the eyes
    spans: list[tuple[float, float, int]] = []
    tails = {id(c.head): c for c in made.chains}
    last: dict[int, tuple] = {}
    for n in notes:
        dx, dy = (int(v) for v in STEP[n.d])
        chain = tails.get(id(n))
        end, ex, ey = (chain.end, chain.x, chain.y) if chain else (n.t, n.x, n.y)
        spans.append((n.t - CELL[k], end + CELL[k], bit(n.x, n.y) | bit(ex, ey)))
        out = bit(ex + dx, ey + dy) | bit(ex + 2 * dx, ey + 2 * dy) | (bit(n.x + dx, n.y + dy) if chain else 0)
        into = bit(n.x - dx, n.y - dy) | bit(n.x - 2 * dx, n.y - 2 * dy)
        spans.append((n.t - .2, end + PATH[k], out))
        spans.append((n.t - PATH[k], n.t + NEAR, into))
        around = 0
        for ax in (-1, 0, 1):
            for ay in (-1, 0, 1):
                around |= bit(n.x + ax, n.y + ay)
        touching = bit(n.x, n.y + 1) | bit(n.x, n.y - 1) | bit(n.x - 1, n.y) | bit(n.x + 1, n.y)
        spans.append((n.t - .02, n.t + .02, touching))
        spans += [(n.t - NEAR, n.t - .012, around), (n.t + .012, end + NEAR, around)]
        if n.hand in last and .02 < n.t - last[n.hand][0] < .7:
            # The way this hand travels from the last swing to this one.
            t0, x0, y0 = last[n.hand]
            way = 0
            for f in np.linspace(0, 1, 9):
                way |= bit(np.clip(round(x0 + f * (n.x - dx - x0)), 0, 3), np.clip(round(y0 + f * (n.y - dy - y0)), 0, 2))
            spans.append((t0, n.t, way))
        last[n.hand] = (end, ex + dx, ey + dy)
    for w in made.walls:
        spans.append((w.t - .1, w.t + w.duration + .1, 4095))      # one thing to dodge at a time
    starts = np.array([s[0] for s in spans])
    ends = np.array([s[1] for s in spans])
    bits = np.array([s[2] for s in spans])

    def danger(t: float) -> int:
        return always | int(np.bitwise_or.reduce(bits[(starts < t) & (ends > t)], initial=0))
    return danger
