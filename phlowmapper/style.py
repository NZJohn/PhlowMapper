"""What was learned from the game's own maps: which sounds get a block, and how
one swing leads to the next. The numbers live in style.npz (made by learn/train.py);
they are statistics over ~300 songs, not copies of any map.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from .analysis import Analysis
from .structure import Structure

FILE = Path(__file__).with_name("style.npz")
NAMES = ("Easy", "Normal", "Hard", "Expert", "ExpertPlus")
STATES = 96                      # 4 columns x 3 rows x 8 directions, right-hand view
GAPS = np.array([.2, .3, .45, .7, 1.2])          # seconds between swings of one hand
NEAR = np.array([.012, .15, .3, .6])             # seconds since the other hand's swing
EVENT_GAPS = np.array([.13, .2, .3, .5])         # seconds between notes of any hand
STRENGTH = np.array([.25, .5, .75])


@lru_cache(1)
def library() -> dict[str, np.ndarray]:
    if not FILE.is_file():
        raise ValueError("style.npz is missing - run learn/extract.py and learn/train.py first.")
    with np.load(FILE) as z:
        return {k: z[k].astype(np.float32) if z[k].dtype == np.float16 else z[k] for k in z.files}


# ------------------------------- which sounds ------------------------------ #

def _around(x: np.ndarray, k: int) -> np.ndarray:
    """The same rows k places later (k > 0) or earlier; edges repeat."""
    return x[np.clip(np.arange(len(x)) + k, 0, len(x) - 1)]


def _smooth(x: np.ndarray, reach: int) -> np.ndarray:
    return sum(_around(x, k) for k in range(-reach, reach + 1)) / (2 * reach + 1)


def rhythm_features(a: Analysis, shape: Structure) -> np.ndarray:
    """One row per grid slot: its sounds, its surroundings, its place in the bar and song."""
    s = a.slot_sound
    n, bar = len(s), 4 * a.subdiv
    hits = s[:, :5]
    pos = (np.arange(n) - shape.first) % bar

    def shifted(k: int) -> np.ndarray:
        out = np.zeros_like(hits)
        if k >= 0:
            out[k:] = hits[:n - k]
        else:
            out[:k] = hits[-k:]
        return out

    place = np.zeros((n, 28), np.float32)
    place[np.arange(n), pos + (16 if a.subdiv == 3 else 0)] = 1
    b = shape.bar_of(np.arange(n), bar)
    count = len(shape.source)
    size = np.maximum(np.bincount(b, minlength=count), 1)
    mean = np.column_stack([np.bincount(b, hits[:, c], count) / size for c in range(5)])
    mean = mean.astype(np.float32)
    power = np.bincount(b, s[:, 6], count) / size
    rank = np.argsort(np.argsort(power)) / count            # quietest bar 0, strongest 1
    # What usually sounds at this place of the bar: in repeats, and in the bars around.
    key = shape.source[b] * bar + pos
    often = np.maximum(np.bincount(key), 1)
    repeat = np.column_stack([np.bincount(key, hits[:, c]) / often for c in range(5)])[key]
    near = (shifted(bar) + shifted(-bar) + shifted(2 * bar) + shifted(-2 * bar)) / 4
    beat = float(np.median(np.diff(a.slot_times))) * a.subdiv
    of4 = np.eye(4, dtype=np.float32)[(np.arange(count) - np.searchsorted(shape.phrase, shape.phrase)) % 4]
    # The same for the full spectrum.
    full = a.slot_spectrum
    full_repeat = np.column_stack([np.bincount(key, c) / often for c in full.T])[key]
    full_near = sum(_around(full, k * bar) for k in (-2, -1, 1, 2)) / 4
    return np.column_stack([
        *[shifted(k) for k in (0, 1, 2, 3, 4, -1, -2, -3, -4, bar, -bar)],
        s[:, 5:], mean[b], hits - mean[b], np.full(n, (beat - 0.5) * 5), place,
        repeat, near, (mean - _smooth(mean, 2))[b], (mean - mean.mean(axis=0))[b],
        rank[b], power[b] - _around(power, -4)[b], _around(power, 4)[b] - power[b],
        shape.chorus[b], np.minimum(shape.turn[b], 4) / 4, of4[b],
        full_repeat, full_near]).astype(np.float32)


def bar_features(a: Analysis, shape: Structure, logits: np.ndarray) -> np.ndarray:
    """One row per bar: how much happens here, compared with the rest of the song."""
    n, bar = len(shape.source), 4 * a.subdiv
    b = shape.bar_of(np.arange(len(logits)), bar)
    size = np.maximum(np.bincount(b, minlength=n), 1)[:, None]

    def per_bar(x: np.ndarray) -> np.ndarray:
        return np.column_stack([np.bincount(b, c, n) for c in x.T]) / size

    likely = per_bar(1 / (1 + np.exp(-logits)))
    s = per_bar(a.slot_sound)
    fine = np.arange(len(logits)) - shape.first
    fine = per_bar(a.slot_sound[:, :5] * (fine % 2 == 1)[:, None])
    silent = per_bar(a.slot_silent[:, None].astype(float))
    main = np.column_stack([likely[:, 2:], s[:, 6:]])
    all_ = np.column_stack([likely, s, fine, silent])
    rank = np.argsort(np.argsort(main, axis=0), axis=0) / n
    since = np.arange(n) - np.searchsorted(shape.section, shape.section)
    left = np.searchsorted(shape.section, shape.section, side="right") - 1 - np.arange(n)
    of4 = np.eye(4)[(np.arange(n) - np.searchsorted(shape.phrase, shape.phrase)) % 4]
    mid = np.tile(all_.mean(axis=0), (n, 1))
    beat = float(np.median(np.diff(a.slot_times))) * a.subdiv
    return np.column_stack([
        all_ - mid, mid, all_.std(axis=0)[None].repeat(n, 0), rank, _smooth(main, 1), _smooth(main, 4),
        *[_around(main, k) - main for k in (-8, -4, -2, -1, 1, 2, 4, 8)],
        np.minimum(since, 16) / 16, np.minimum(left, 16) / 16, since == 0, left == 0,
        shape.chorus, np.minimum(shape.turn, 4) / 4, of4, np.arange(n) / n, np.full(n, (beat - .5) * 5),
        np.full(n, a.subdiv == 3)]).astype(np.float32)


def forward(x: np.ndarray, net: list[np.ndarray]) -> list[np.ndarray]:
    """A small neural network; returns every layer's output, last = log-odds."""
    layers = [x]
    for i in range(0, len(net), 2):
        x = x @ net[i] + net[i + 1]
        if i + 2 < len(net):
            x = np.maximum(x, 0)
        layers.append(x)
    return layers


def network(x: np.ndarray, name: str, lib: dict) -> np.ndarray:
    net = [lib[f"{name}{i}"] for i in range(6)]
    return forward((x - lib[f"{name}_mean"]) / lib[f"{name}_std"], net)[-1]


# Slots before and after each slot whose full spectrum the network hears.
HEAR = np.array([k for k in range(-12, 13) if abs(k) <= 6 or k % 2 == 0])


def heard(spectrum: np.ndarray, which: np.ndarray) -> np.ndarray:
    """The spectrum around the given slots; silence outside the song."""
    i = which[:, None] + HEAR
    inside = (i >= 0) & (i < len(spectrum))
    return (spectrum[np.clip(i, 0, len(spectrum) - 1)] * inside[..., None]).reshape(len(which), -1)


def note_logits(a: Analysis, shape: Structure, lib: dict | None = None) -> np.ndarray:
    """[slots, 5 difficulties]: log-odds that a mapper puts a block here."""
    lib = lib or library()
    x = (rhythm_features(a, shape) - lib["note_mean"]) / lib["note_std"]
    out = np.zeros((len(x), 5), np.float32)
    names = [n for n in ("noteA", "noteB") if f"{n}0" in lib]
    for name in names:                       # two networks agree better than one
        net = [lib[f"{name}{i}"] for i in range(6)]
        for i in range(0, len(x), 1024):
            which = np.arange(i, min(i + 1024, len(x)))
            out[which] += forward(np.hstack([heard(a.slot_spectrum, which), x[which]]), net)[-1]
    return out / len(names)


# How strongly busy bars get busier and calm bars calmer than the cautious
# average prediction, so that songs breathe as much as the official maps do.
SWELL_UP, SWELL_DOWN = 1.6, 1.9
RUNS = 1.3           # amount of fast runs compared with the official maps
FEW_RUNS = 2.5       # per minute
RUN = 3.0            # a bar with a run has at least this many quick follow-ups


def bar_amounts(a: Analysis, shape: Structure, logits: np.ndarray,
                lib: dict | None = None) -> np.ndarray:
    """[bars, 10]: how many notes a mapper would write in this bar, for each level,
    and how many of them as a fast run. Bars that repeat get the same numbers."""
    x = network(bar_features(a, shape, logits), "amount", lib or library()) * 10
    x = np.maximum(x, 0)
    count = np.maximum(np.bincount(shape.source), 1)
    x = np.column_stack([np.bincount(shape.source, c) / count for c in x.T])
    many = np.bincount(shape.source, minlength=len(x))
    out = x.copy()
    mid = np.median(x[shape.source, :5], axis=0)
    away = x[:, :5] - mid
    out[:, :5] = np.maximum(mid + np.where(away > 0, SWELL_UP, SWELL_DOWN) * away, 0)
    # A run is rarely the safest guess for any one bar. So the expected number of
    # quick notes in the whole song is handed to the bars where runs are likeliest.
    for k in range(5, 10):
        budget = RUNS * float((x[:, k] * many).sum())
        if k >= 8:             # Expert and Expert+ always get a few
            budget = max(budget, FEW_RUNS * RUN * a.duration / 60)
        out[:, k] = 0
        for b in np.argsort(-x[:, k], kind="stable"):
            size = max(RUN, x[b, k], min(1.5 * x[b, k], 7))
            if not many[b]:
                continue
            if size * many[b] > budget * 1.3:
                if budget < RUN:
                    break
                continue
            out[b, k] = size
            budget -= size * many[b]
            out[b, k - 5] = max(out[b, k - 5], size + 3)
    return out[shape.source]


# How strictly the notes in a bar follow the planned amounts (all, fast ones).
HOLD, CALM = 0.25, 0.75
HOLD_RUN = (0.2, 0.2, 0.2, 0.2, 0.1)      # by level
# How much common rhythms are preferred over rare ones.
COMMON, USUAL = 0.1, 0.0
PUSH = 0.4


def pick_slots(a: Analysis, shape: Structure, level: int, min_gap: float, logits: np.ndarray,
               amounts: np.ndarray, density: float = 1.0, lib: dict | None = None) -> list[int]:
    """Choose, bar by bar, the human rhythm that best fits what is heard."""
    lib = lib or library()
    logit = logits[:, level]
    sub, bar = a.subdiv, 4 * a.subdiv
    masks = lib[f"bars{sub}_{level}"]                       # [patterns, slots per bar] 0/1
    prior = lib[f"bars{sub}_{level}_logp"]
    base = lib[f"bars{sub}_{level}_base"]
    slot = float(np.median(np.diff(a.slot_times)))
    need = int(np.ceil((min_gap - 0.004) / slot))           # smallest allowed slot distance
    if need > 1:
        close = np.zeros(len(masks), bool)
        for k in range(1, need):
            close |= (masks[:, k:] & masks[:, :-k]).any(axis=1)
        masks, prior = masks[~close], prior[~close]
    first = np.where(masks.any(axis=1), masks.argmax(axis=1), 99)
    fit, many = masks.astype(np.float32), masks.sum(axis=1)
    quick = (masks[:, 1:] & masks[:, :-1]).sum(axis=1)
    out: list[int] = []
    n = len(logit)
    usual_amount = density * float(np.median(amounts[:, level]))
    for b in range(len(amounts)):
        idx = np.arange(bar) + shape.first + b * bar
        inside = (idx >= 0) & (idx < n)
        gain = np.full(bar, -9.0, np.float32)
        gain[inside] = logit[idx[inside]] - USUAL * base[inside] + PUSH + 2.2 * np.log(density)
        gain[inside] = np.where(a.slot_silent[idx[inside]], -9.0, gain[inside])
        score = fit @ gain + COMMON * prior
        planned, fast = density * amounts[b, level], min(density, 1.2) * amounts[b, level + 5]
        if planned < CALM * usual_amount:                  # a break: let it be one
            score -= HOLD * np.maximum(many - planned, 0) ** 2
        elif fast > 0:                                     # a good place for a fast run
            score -= HOLD_RUN[level] * np.maximum(fast - quick, 0) ** 2
        if out:
            score = np.where(idx[0] + first - out[-1] < need, -1e9, score)
        best = masks[int(np.argmax(score))]
        out += [int(i) for i in idx[best.astype(bool) & inside]]
    return out


# ------------------------------- beat phase -------------------------------- #

def bar_profile(a4: Analysis) -> np.ndarray:
    """Average sound at each of the 16 quarter-beat places of a bar, counted from
    the first slot (a4 must have 4 slots per beat)."""
    s = a4.slot_sound[:, :6]
    n = len(s) // 16 * 16
    m = s[:n].reshape(-1, 16, 6).mean(axis=0)
    return (m - m.mean(axis=0)) / (s[:n].std(axis=0) + 1e-6)


def best_shift(profile: np.ndarray, weights: np.ndarray) -> tuple[int, np.ndarray]:
    """How many quarter-beats after the first slot the bar really starts."""
    score = np.array([float((np.roll(profile, -k, axis=0) * weights).sum()) for k in range(16)])
    return int(score.argmax()), score
