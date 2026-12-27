"""Finds the chorus (or the drop). A small neural network learned from about 70 songs
how a chorus sounds next to the rest of its song: fuller, and heard several times.
It only gets comparisons within the song, so it knows no song by itself."""
from __future__ import annotations

import numpy as np

from .analysis import Analysis

NETS = 4
LOUD, OLD = 1.0, 0.3      # how much loudness, and the simple rule in structure.py, count
MOST, LEAST = 0.55, 0.12  # share of the song that can be chorus
SHARE = 0.5               # how much bars that sound alike decide together
SWITCH, OFF_BEAT = 1.5, 2.0   # cost of starting or ending, and of doing so within a phrase
PUSH = 0.4


def _scaled(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 0.05 * np.abs(x).mean() + 1e-6)


def _rank(x: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(x, axis=0), axis=0) / max(1, len(x) - 1)


def _around(x: np.ndarray, k: int) -> np.ndarray:
    return x[np.clip(np.arange(len(x)) + k, 0, len(x) - 1)]


def _smooth(x: np.ndarray, reach: int) -> np.ndarray:
    total = np.cumsum(np.vstack([np.zeros(x.shape[1]), x]), axis=0)
    i = np.arange(len(x))
    lo, hi = np.maximum(i - reach, 0), np.minimum(i + reach + 1, len(x))
    return (total[hi] - total[lo]) / (hi - lo)[:, None]


def features(a: Analysis, shape, tone: np.ndarray, energy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One row per bar, and how much each bar sounds like each other one."""
    from .structure import _along, _rows
    n = len(shape.source)
    b = shape.bar_of(np.arange(len(a.slot_times)), 4 * a.subdiv)
    size = np.maximum(np.bincount(b, minlength=n), 1)[:, None]

    def per_bar(x: np.ndarray) -> np.ndarray:
        return np.column_stack([np.bincount(b, c, n) for c in x.T]) / size

    spectrum, sound = per_bar(a.slot_spectrum), per_bar(a.slot_sound)
    level = spectrum[:, 20:]
    base = np.hstack([sound, level.reshape(n, 5, 4).mean(axis=2),
                      spectrum[:, :20].reshape(n, 5, 4).mean(axis=2)])
    t, v = _rows(tone - tone.mean(axis=(0, 1))), _rows(level)
    same = [_along(t @ t.T, 4), _along(v @ v.T, 4), _along(shape.alike, 4)]
    far = np.abs(np.arange(n)[:, None] - np.arange(n)) >= 8
    again = []
    for s in (*same, (same[0] + same[1]) / 2):
        other = np.where(far, s, -1)
        top = np.sort(other, axis=1)[:, ::-1]
        again += [top[:, 0], top[:, min(1, n - 1)], top[:, min(3, n - 1)],
                  (np.maximum(other, 0) ** 4).sum(axis=1) / n ** 0.5]
        w = np.where(far, np.exp(8 * s), 0)
        again.append(w / (w.sum(axis=1, keepdims=True) + 1e-9) @ energy)
    again = np.array(again).T
    main = np.hstack([sound[:, [0, 1, 5, 6, 7]], level.mean(axis=1, keepdims=True),
                      level[:, 16:].mean(axis=1, keepdims=True)])
    soft = _scaled(_smooth(main, 1))
    p = np.arange(n) / n
    x = np.hstack([
        _scaled(base), _rank(base), _rank(_smooth(main, 2)), _rank(_smooth(main, 4)),
        *[soft - _around(soft, k) for k in (-8, -4, -2, 2, 4, 8)],
        again, _rank(again), _around(again, -4), _around(again, 4),
        np.column_stack([p, p ** 2, p < .08, p > .92, np.minimum(np.arange(n), 40) / 40]),
        np.tile([[n / 100, a.bpm / 130]], (n, 1))])
    return x.astype(np.float32), sum(same) / 3


def judge(x: np.ndarray, lib: dict) -> np.ndarray:
    """Log-odds per bar that it belongs to the chorus."""
    x = (x - lib["chorus_mean"]) / lib["chorus_std"]
    return sum((np.maximum(x @ lib[f"chorus{k}_0"] + lib[f"chorus{k}_1"], 0) @ lib[f"chorus{k}_2"]
                + lib[f"chorus{k}_3"])[:, 0] for k in range(NETS)) / NETS


def _path(gain: np.ndarray, new: np.ndarray) -> np.ndarray:
    """The best run of on and off, preferring to switch where a phrase starts."""
    n = len(gain)
    score, back = np.zeros((n, 2)), np.zeros((n, 2), int)
    score[0, 1] = gain[0]
    for i in range(1, n):
        cost = SWITCH + (0 if new[i] else OFF_BEAT)
        for k in (0, 1):
            stay, turn = score[i - 1, k], score[i - 1, 1 - k] - cost
            back[i, k] = k if stay >= turn else 1 - k
            score[i, k] = max(stay, turn) + gain[i] * k
    out, k = np.zeros(n, bool), int(score[-1].argmax())
    for i in range(n - 1, -1, -1):
        out[i] = k
        k = back[i, k]
    return out


def find_chorus(a: Analysis, shape, tone: np.ndarray, energy: np.ndarray, lib: dict) -> np.ndarray:
    """Per bar: is it chorus? shape.chorus holds the answer of the simple rule."""
    x, alike = features(a, shape, tone, energy)
    n = len(x)
    loud = _rank(np.convolve(np.pad(energy, 2, mode="edge"), np.ones(5) / 5, "valid")) - 0.5
    odds = judge(x, lib) + LOUD * loud + OLD * (shape.chorus - shape.chorus.mean())
    w = np.exp(10 * alike)
    w[alike < 0.45] = 0
    w[np.arange(n), np.arange(n)] = np.exp(10)
    odds = (1 - SHARE) * odds + SHARE * (w @ odds) / w.sum(axis=1)
    new = np.diff(shape.phrase, prepend=-1) != 0
    before = None
    for k in range(60):                      # stricter and stricter until it is not too much
        chorus = _path(odds + PUSH - 0.1 * k, new)
        if chorus.mean() <= MOST:
            if chorus.mean() < LEAST and before is not None and before.mean() < 0.75:
                return before
            return chorus
        before = chorus
    return chorus
