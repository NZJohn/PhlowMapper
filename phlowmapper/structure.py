"""The shape of the song: which bars repeat earlier ones, and where the chorus is."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .analysis import Analysis

PHRASE = 4            # bars that belong together
ALIKE = 0.62          # bars at least this similar count as "the same part again"


@dataclass
class Structure:
    first: int                # slot where bar 0 starts (can be negative)
    source: np.ndarray        # per bar: the earlier bar it repeats, or itself
    turn: np.ndarray          # per bar: how many times this part was heard before
    phrase: np.ndarray        # per bar: number of the phrase it belongs to
    section: np.ndarray       # per bar: number of the section it belongs to
    kind: np.ndarray          # per bar: sections that sound alike share a number
    chorus: np.ndarray        # per bar: bool
    alike: np.ndarray         # [bars, bars] similarity

    def bar_of(self, slot, bar_len: int):
        return np.clip((np.asarray(slot) - self.first) // bar_len, 0, len(self.source) - 1)


def _rows(x: np.ndarray) -> np.ndarray:
    x = x.reshape(len(x), -1)
    x = x - x.mean(axis=1, keepdims=True)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)


def _bars(a: Analysis) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    bar = 4 * a.subdiv
    first = (a.downbeat * a.subdiv) % bar
    first -= bar if first else 0
    count = -(-(len(a.slot_times) - first) // bar)

    def cut(x: np.ndarray) -> np.ndarray:
        full = np.zeros((count * bar, x.shape[1]), np.float32)
        full[-first:-first + len(x)] = x
        return full.reshape(count, bar, -1)

    hits = cut(a.slot_sound[:, :5])
    tone = cut(a.slot_tone).reshape(count, 4, a.subdiv, 12).mean(axis=2)
    energy = cut(a.slot_energy[:, None]).mean(axis=(1, 2))
    return first, hits, tone, energy


def _along(s: np.ndarray, n: int) -> np.ndarray:
    """Average over n bars in a row: single look-alike bars mean little,
    whole look-alike phrases mean a repeat. [i, j] looks at i.., j.."""
    out = np.zeros_like(s)
    weight = np.zeros_like(s)
    size = len(s)
    for k in range(min(n, size)):
        out[:size - k, :size - k] += s[k:, k:]
        weight[:size - k, :size - k] += 1
    return out / np.maximum(weight, 1)


def find_structure(a: Analysis, lib: dict | None = None) -> Structure:
    """lib: what was learned (style.npz by default); {} = find the chorus by loudness only."""
    first, hits, tone, energy = _bars(a)
    n = len(energy)
    level = np.abs(energy[:, None] - energy)
    r, t = _rows(hits), _rows(tone - tone.mean(axis=(0, 1)))
    alike = 0.5 * (r @ r.T) + 0.5 * (t @ t.T) - 0.6 * np.maximum(level - 0.08, 0)
    silent = np.linalg.norm(hits.reshape(n, -1), axis=1) < 0.3
    alike[silent] = alike[:, silent] = 0

    # Where does the music change? Compare the four bars before and after.
    look = np.hstack([hits.mean(axis=1), 1.5 * energy[:, None],
                      tone.mean(axis=1) / (np.linalg.norm(tone.mean(axis=1), axis=1, keepdims=True) + 1e-6)])
    look = (look - look.mean(axis=0)) / (look.std(axis=0) + 0.05)
    look *= np.array([1] * 5 + [2.5] + [0.5] * 12)
    change = np.zeros(n)
    for b in range(1, n):
        change[b] = np.linalg.norm(look[b:b + 4].mean(axis=0) - look[max(0, b - 4):b].mean(axis=0))
    start = int(np.argmax([change[o::PHRASE].mean() for o in range(PHRASE)])) if n > 8 else 0

    phrase = (np.arange(n) - start) // PHRASE
    phrase -= phrase[0]
    source, turn = np.arange(n), np.zeros(n, int)
    path = _along(alike, PHRASE)
    for p in range(phrase[-1] + 1):
        idx = np.flatnonzero(phrase == p)
        b, size = idx[0], len(idx)
        if size >= 2 and b >= PHRASE:
            back = path[b, :b - PHRASE + 1].copy()
            back[(b - np.arange(len(back))) % PHRASE != 0] -= 0.05   # repeats keep the 4-bar pace
            q = int(np.argmax(back))
            if back[q] >= ALIKE:
                source[idx] = source[q:q + size]
    for b in range(n):
        if source[b] != b:
            turn[b] = int((source[:b] == source[b]).sum())

    # Sections start at the clearest changes, on phrase starts only.
    starts = np.flatnonzero(np.diff(phrase, prepend=-1))
    marks, limit = [0], np.percentile(change[starts], 55) if len(starts) > 3 else np.inf
    for b in starts[1:]:
        near = change[[s for s in starts if abs(s - b) <= PHRASE]]
        if change[b] >= limit and change[b] == near.max():
            marks.append(int(b))
    section = np.searchsorted(marks, np.arange(n), side="right") - 1

    # Sections are the same kind when most of their bars have a partner there.
    count = len(marks)
    kind = np.arange(count)
    power = np.array([energy[section == s].mean() for s in range(count)])
    far = alike.copy()
    for s in range(count):
        for q in range(s):
            block = far[np.ix_(section == s, section == q)]
            both = min(block.max(axis=1).mean(), block.max(axis=0).mean())
            if both > ALIKE and abs(power[s] - power[q]) < 0.15:
                kind[s] = kind[q]
                break

    # A first idea of the chorus: the strongest kind of section that comes back.
    size = np.bincount(section)
    best, score = -1, -np.inf
    for k in np.unique(kind):
        m = kind == k
        share = size[m].sum() / n
        value = np.average(power[m], weights=size[m]) + 0.12 * (m.sum() > 1) - 0.4 * max(0, share - 0.5) \
            - 0.3 * (share < 0.08)
        if value > score:
            best, score = k, value
    chorus = kind == best
    if n < 16 or power[chorus].mean() < np.median(energy) + 0.02:
        chorus[:] = False                       # equally strong all the way through
    shape = Structure(first, source, turn, phrase, section, kind[section], chorus[section], alike)
    if lib is None:
        from .style import library
        lib = library()
    if n >= 16 and "chorus_mean" in lib:
        from .chorus import find_chorus
        shape.chorus = find_chorus(a, shape, tone, energy, lib)
    return shape
