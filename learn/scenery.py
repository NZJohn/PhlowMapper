"""Counts how the official maps of each level place chains, walls and bombs."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from phlowmapper import style
from phlowmapper.extras import (AROUND, LENGTHS, MIRRORED, NO_WALL, SLICES, WALL_KINDS, WALL_MIRROR, CHAIN_ROOM,
                               nearest, quarter, recent, slot_kinds,
                               surroundings)

SETS = (NO_WALL + 1) ** 2          # up to two walls at once
FLIP = np.array([0, 1, 3, 2, 5, 4, 7, 6])
KIND_FLIP = (0, 2, 1, 3)


def wall_set(kinds: set[int]) -> int:
    two = sorted(kinds)[:2]
    return (two[0] if two else NO_WALL) * (NO_WALL + 1) + (two[1] if len(two) > 1 else NO_WALL)


def flip_set(m: int) -> int:
    return wall_set({WALL_MIRROR[k] for k in divmod(m, NO_WALL + 1) if k < NO_WALL})


def moments(times: np.ndarray, grid: np.ndarray) -> dict[int, list[int]]:
    """Things by the slot they start at."""
    out = defaultdict(list)
    for i, t in enumerate(times):
        out[nearest(grid, t)].append(i)
    return dict(sorted(out.items()))


def scenery_counts(songs: list[dict]) -> dict:
    z = lambda *shape: np.zeros((5, *shape), np.float32)
    n_cut = SLICES[1] - SLICES[0] + 1
    c = {"x_wall_rate": z(16, 4, 3, AROUND), "x_wall_next": z(SETS, SETS), "x_wall_songs": z(SETS),
         "x_wall_len": z(NO_WALL, len(LENGTHS)), "x_bomb_rate": z(16, 4, 3, AROUND), "x_bomb": z(4096),
         "x_bomb_songs": z(4096), "x_bomb_again": z(3), "x_chain": z(style.STATES, 25, n_cut),
         "x_chain_songs": z(style.STATES, 25), "x_chain_n": z(style.STATES)}
    grids = {"x_wall_rate": z(16, 4, 3, AROUND), "x_bomb_rate": z(16, 4, 3, AROUND)}
    looks = defaultdict(list)
    for s in songs:
        a = s["analysis"]
        beat = float(np.median(np.diff(a.beat_times)))
        first = (a.downbeat * a.subdiv) % (4 * a.subdiv)
        for k, name in enumerate(style.NAMES):
            if name not in s["maps"] or name not in s.get("extras", {}):
                continue
            notes, x = s["maps"][name], s["extras"][name]
            kinds = slot_kinds(a, [(n[0], n[2]) for n in notes])
            where = quarter(np.arange(len(kinds)), first, a.subdiv)
            lo, hi = nearest(a.slot_times, notes[0, 0]), nearest(a.slot_times, notes[-1, 0])
            walls, bombs = moments(x["walls"][:, 0], a.slot_times), moments(x["bombs"][:, 0], a.slot_times)

            sets: dict[int, int] = {}
            for i, them in walls.items():
                start = x["walls"][them, 0].min()
                here = set()
                for w in x["walls"][them]:
                    kind = tuple(int(v) for v in w[2:6])
                    if kind in WALL_KINDS and w[0] - start < .015:
                        q = WALL_KINDS.index(kind)
                        size = int(np.abs(np.log(LENGTHS) - np.log(max(w[1] / beat, .03))).argmin())
                        for v in (q, WALL_MIRROR[q]):
                            c["x_wall_len"][k, v, size] += 1
                        here.add(q)
                if here:
                    sets[i] = wall_set(here)
            masks: dict[int, int] = {}
            for i, them in bombs.items():
                inside = [b for b in x["bombs"][them] if 0 <= b[1] <= 3 and 0 <= b[2] <= 2]
                if inside:
                    masks[i] = sum({1 << int(b[1] * 3 + b[2]) for b in inside})

            quiet = surroundings(a, notes[:, 0])
            for part, found, near in (("x_wall_rate", sets, quiet[0]), ("x_bomb_rate", masks, quiet[1])):
                last = -99
                for i in range(lo, hi + 1):
                    r = recent((i - last) * 4 / a.subdiv)
                    for kind in (kinds[i], KIND_FLIP[kinds[i]]):
                        grids[part][k, where[i], kind, r, near[i]] += 1
                        c[part][k, where[i], kind, r, near[i]] += i in found
                    last = i if i in found else last
            before, at = SETS - 1, -99
            for i, m in sets.items():
                p = before if (i - at) * 4 / a.subdiv <= 32 else SETS - 1
                c["x_wall_next"][k, p, m] += 1
                c["x_wall_next"][k, flip_set(p), flip_set(m)] += 1
                before, at = m, i
            for m in set(sets.values()) | {flip_set(m) for m in sets.values()}:
                c["x_wall_songs"][k, m] += 1
            before, at = 0, -99
            for i, m in masks.items():
                c["x_bomb"][k, m] += 1
                c["x_bomb"][k, MIRRORED[m]] += 1
                if (i - at) * 4 / a.subdiv <= 32:
                    c["x_bomb_again"][k, 0 if m == before else 1 if m == MIRRORED[before] else 2] += 1
                before, at = m, i
            for m in set(masks.values()) | {int(MIRRORED[m]) for m in masks.values()}:
                c["x_bomb_songs"][k, m] += 1

            seen = set()
            for hand in (0, 1):
                mine = notes[(notes[:, 2] == hand) & (notes[:, 5] < 8)]
                room = np.append(np.diff(mine[:, 0]), 9.0)
                for n in mine[room >= CHAIN_ROOM[k]]:
                    c["x_chain_n"][k, _state(hand, n[3], n[4], n[5])] += 1
            for t, end, hand, hx, hy, d, tx, ty, cuts, squish in x["chains"]:
                hand = int(hand)
                step = (tx - hx if hand == 1 else hx - tx), ty - hy
                if d > 7 or max(map(abs, step)) > 2 or not (0 <= hx <= 3 and 0 <= hy <= 2):
                    continue
                key = _state(hand, hx, hy, d), int((step[0] + 2) * 5 + step[1] + 2)
                cut = int(np.clip(cuts, *SLICES)) - SLICES[0]
                c["x_chain"][(k, *key, cut)] += 1
                looks[key[1], cut].append(((end - t) / beat, squish))
                seen.add(key)
            for key in seen:
                c["x_chain_songs"][(k, *key)] += 1
    # Walls and bombs have their own idea of "recent"; store both chances over one grid.
    for part in ("x_wall_rate", "x_bomb_rate"):
        usual = np.zeros((5, 1, 1, 1, 1), np.float32)
        for axes in ((1, 2, 3, 4), (1, 2, 4), (1, 2), (1,), ()):       # from rough to exact
            hits, all_ = c[part].sum(axis=axes, keepdims=True), grids[part].sum(axis=axes, keepdims=True)
            usual = (hits + 30 * usual) / (all_ + 30)
        c[part] = usual
    c["x_chain_len"] = np.full((25, n_cut), .04, np.float32)
    c["x_chain_squish"] = np.full((25, n_cut), .9, np.float32)
    for key, v in looks.items():
        c["x_chain_len"][key], c["x_chain_squish"][key] = np.median(v, axis=0)
    return c


def _state(hand: int, x: float, y: float, d: float) -> int:
    x, d = (int(x), int(d)) if hand == 1 else (3 - int(x), int(FLIP[int(d)]))
    return (int(np.clip(x, 0, 3)) * 3 + int(np.clip(y, 0, 2))) * 8 + d
