"""Turning the analysed song into notes and lights.

Where blocks go and how swings follow each other is learned from the game's own
maps (style.py). On top of that, hard comfort rules always apply:
  * each hand alternates forehand (roughly down) and backhand (roughly up) swings;
  * no sharp wrist twists, and enough time between swings for the difficulty;
  * blocks never hide in the middle of your view and hands never collide.
Parts of the song that come back (structure.py) get the same rhythm and the same
moves again, or their mirror image, so a chorus feels like the chorus.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np

from . import style
from .analysis import Analysis
from .structure import Structure, find_structure

LEFT, RIGHT, BOTH = 0, 1, 2
STEP = np.array([(0, 1), (0, -1), (-1, 0), (1, 0), (-1, 1), (1, 1), (-1, -1), (1, -1)])
_UNIT = STEP / np.linalg.norm(STEP, axis=1, keepdims=True)
MIRROR = np.array([0, 1, 3, 2, 5, 4, 7, 6])
# Up, down, left, right, up-left, up-right, down-left, down-right, for the right
# hand; the left hand is its mirror image. The professional maps confirm it: on
# fast swings they alternate these two groups 97-100% of the time.
RIGHT_FOREHAND = np.array([0, 1, 1, 0, 0, 0, 1, 1], bool)
# Within this time the two groups must alternate; after it the hand may re-set.
RESET_SECONDS = 1.2
BURST = 6             # notes in one very quick burst, both hands together
STREAM = 16           # notes in one fast run before a short breath
RUSH = 3              # swings in one quick burst of a single hand


@dataclass(frozen=True)
class Difficulty:
    name: str          # the game's name
    label: str
    level: int         # 0-4
    rank: int
    min_gap: float     # shortest time between two notes, any hand
    burst_gap: float   # the same inside a short burst of at most BURST notes
    hand_gap: float    # shortest time between two swings of one hand
    rush_gap: float    # swings of one hand closer than this: at most RUSH in a row
    njs: float         # note speed
    reaction: float    # seconds a note is visible before you hit it


DIFFICULTIES = {d.name: d for d in (
    Difficulty("Easy", "Easy", 0, 1, 0.38, 0.38, 0.45, 0.45, 10, 0.95),
    Difficulty("Normal", "Normal", 1, 3, 0.25, 0.25, 0.32, 0.32, 10, 0.85),
    Difficulty("Hard", "Hard", 2, 5, 0.16, 0.16, 0.22, 0.24, 12, 0.72),
    Difficulty("Expert", "Expert", 3, 7, 0.112, 0.083, 0.155, 0.19, 15, 0.60),
    Difficulty("ExpertPlus", "Expert+", 4, 9, 0.085, 0.085, 0.14, 0.16, 18, 0.52),
)}


@dataclass
class Note:
    t: float           # seconds in the original song
    hand: int
    x: int             # 0-3, left to right
    y: int             # 0-2, bottom to top
    d: int


@dataclass
class Light:
    t: float
    kind: int
    value: int


# ----------------------------- comfort rules ------------------------------- #
# A "state" is place + direction of a swing, seen as if made by the right hand.

_S = np.arange(style.STATES)
_X, _Y, _D = _S // 24, _S // 8 % 3, _S % 8


def forehand(hand: int, d: int) -> bool:
    return bool(RIGHT_FOREHAND[d if hand == RIGHT else MIRROR[d]])


def turn_angle(prev: int, new: int) -> float:
    """0 = the new swing exactly retraces the previous one."""
    return 180.0 - float(np.degrees(np.arccos(np.clip(_UNIT[prev] @ _UNIT[new], -1, 1))))


def swing_path(x: int, y: int, d: int) -> set[tuple[int, int]]:
    dx, dy = STEP[d]
    return {(int(x + dx), int(y + dy)), (int(x - dx), int(y - dy))}


def _tables():
    n = style.STATES
    turn = np.array([[turn_angle(a, b) for b in range(8)] for a in range(8)])[_D[:, None], _D]
    swap = RIGHT_FOREHAND[_D[:, None]] != RIGHT_FOREHAND[_D]
    # Blocks in the two middle cells hide everything behind them.
    alone = ~((_Y == 1) & ((_X == 1) | (_X == 2))) & (_X > 0)
    ok = np.empty((3, n, n), bool)
    ok[0] = swap & (turn <= 46)      # under 0.3 s
    ok[1] = swap & (turn <= 91)      # up to the reset time
    ok[2] = True
    # Both hands: first index = other hand's state, second = this hand's state.
    ox, od = 3 - _X, MIRROR[_D]      # where the other hand really is
    apart = np.empty((n, n), bool)
    clash = np.empty((n, n), bool)
    for o in range(n):
        apart[o] = (_X >= ox[o]) & ~((_X == ox[o]) & (_Y == _Y[o]))
        path = swing_path(ox[o], _Y[o], od[o])
        for s in range(n):
            clash[o, s] = ((int(_X[s]), int(_Y[s])) in path
                           or (int(ox[o]), int(_Y[o])) in swing_path(_X[s], _Y[s], _D[s]))
    return alone, ok, apart, apart & ~clash, clash


FORE = RIGHT_FOREHAND[_D].tolist() + [False]       # the extra one: no swing yet (-1)
ALONE, FOLLOWS, APART, TOGETHER, CLASH = _tables()


# -------------------------------- flow ------------------------------------- #

READY = 1.0          # how much two-handed hits wait until both hands are set for a usual pair
PITCH = 0.17         # how much low sounds pull swings down and high sounds up
COMING = 0.3         # how much the swings before decide what two hands do together
SONGS = 2            # a combination is allowed once this many songs of that level use it


class _Flow:
    """Probability of every next swing, blended from detailed to general counts."""

    def __init__(self, level: int):
        lib = style.library()
        move = lib["move"].astype(np.float32)
        mine, pooled = move[level], move[max(0, level - 1):level + 2].sum(axis=0)
        overall = pooled.sum(axis=(0, 1)) + 0.05
        overall /= overall.sum()
        near = pooled.sum(axis=0)
        near = (near + 20 * overall) / (near.sum(axis=1, keepdims=True) + 20)
        gap = (pooled + 30 * near) / (pooled.sum(axis=2, keepdims=True) + 30)
        self.one = (mine + 30 * gap) / (mine.sum(axis=2, keepdims=True) + 30)
        self.start = overall
        self.two = lib["move2"][level].astype(np.float32)
        for k in {max(level - 1, 0), min(level + 1, 4)} - {level}:
            self.two += 0.25 * lib["move2"][k]       # neighbouring levels help a little
        self.two_n = self.two.sum(axis=2)
        cross = lib["cross"][int(level >= 2)].astype(np.float32)
        # How much more or less likely a swing is, given what the other hand just did.
        marg = cross.sum(axis=1, keepdims=True) + 1
        marg /= marg.sum(axis=2, keepdims=True)
        self.cross = np.log((cross + 40 * marg) / (cross.sum(axis=2, keepdims=True) + 40) / marg)
        if "seen_pair" in lib:            # both at once: this level's own habits, hands swapped or not
            pair = lib["pair"][level].astype(np.float32)
            pair = pair + pair.T
            single = pair.sum(axis=0) + 0.5
            self.single = np.log(single / single.sum())
            self.together = np.log((pair + 2 * np.outer(single, single) / single.sum() ** 2)
                                   / (pair.sum() + 2))
            # Only what official maps of this very level do, at this speed or faster.
            self.follows = np.cumsum(lib["seen_move"][level], axis=0) >= SONGS
            self.pairs = lib["seen_pair"][level] >= SONGS
        else:
            raise ValueError("style.npz is from an older version - run learn/train.py again.")
        own = lib["move"][level].sum(axis=(0, 1)) + 0.05 * self.start.sum()
        self.common = np.log(own / own.sum())
        self.known = self.follows[-1].any(axis=0) | self.follows[-1].any(axis=1)
        hands = lib["hands"].astype(np.float32)[level]
        short = hands.sum(axis=0, keepdims=True)
        short = (short + 5) / (short.sum(axis=-1, keepdims=True) + 15)
        self.hands = np.log((hands + 20 * short) / (hands.sum(axis=-1, keepdims=True) + 20))
        both = lib["both"].astype(np.float32)[level] + 1
        rate = both[..., 1] / both.sum(axis=-1)
        mean = both[..., 1].sum(axis=0) / both.sum(axis=(0, 2))
        self.loud = np.log(rate / mean)            # louder hits get two hands more often

    def next(self, before: np.ndarray, last: np.ndarray, gap: np.ndarray) -> np.ndarray:
        """[beams, 96] log-probability; last/before = -1 when there is none."""
        p = np.where((last >= 0)[:, None],
                     self.one[np.digitize(gap, style.GAPS), last], self.start)
        known = (last >= 0) & (before >= 0)
        c = self.two[before, last] * known[:, None]
        n = self.two_n[before, last] * known
        return np.log((c + 25 * p) / (n + 25)[:, None])


def _normal(logp: np.ndarray) -> np.ndarray:
    """Make each row's probabilities add up to one."""
    top = logp.max(axis=1, keepdims=True)
    top = np.where(np.isfinite(top), top, 0)
    with np.errstate(divide="ignore"):
        return logp - top - np.log(np.exp(logp - top).sum(axis=1, keepdims=True) + 1e-30)


# Measured against the real maps: keeps the share of two-handed hits the same.
FEWER_DOUBLES = (0.55, 0.3, 0.65, 0.35, 0.45)
USUAL_DOUBLES = (0.20, 0.16, 0.13, 0.12, 0.13)      # share of hits in the official maps
# Makes up for the places where a second block is not allowed. By level.
STACKS = (.5, 2.8, 1.7, 3.0, 2.9)
STACK_ROOM = (0.45, 0.4, 0.32, 0.28, 0.22)     # seconds that hand needs before and after
BEAMS, WIDTH = 2, 20    # beams kept for each forehand/backhand situation of the two hands
# 0 = always the most common move; higher = more surprising. By level.
TEMPERATURE = (1.0, 1.0, 1.0, 1.0, 1.15)


# Moments with notes per second that 9 out of 10 official maps stay below.
BUSIEST = (1.6, 2.4, 3.7, 5.3, 6.3)
# At most this share of the next harder level's notes (at or a little above what the
# official maps do: 0.64, 0.68, 0.74, 0.87).
SHARE = 0.3
STEP_DOWN = (0.70, 0.74, 0.80, 0.87)
# One-hand combos: share of bars where one hand leads, and how strongly.
# (more so between quick notes, where the official counts lean to alternating).
COMBO_BARS, COMBO_PULL, FAST_PULL = 0.60, 1.4, 1.8
# Plain left-right-left-right is fine for a while; then it should break up.
STREAK, STREAK_COST = 5, 0.35
# How firmly a returning part is held to the moves it had the first time.
COPY_MOVE, COPY_PLACE, COPY_HAND = 6.0, 1.5, 4.0


def plan_rhythm(a: Analysis, density: float = 1.0, shape: Structure | None = None) -> dict[str, list[int]]:
    """Which grid slots get notes, for all levels together, so that every level
    is clearly busier than the one below it."""
    shape = shape or find_structure(a)
    logits = style.note_logits(a, shape)
    amounts = style.bar_amounts(a, shape, logits)
    bar = 4 * a.subdiv
    slot = np.arange(len(logits))
    same = _shared(shape.source[shape.bar_of(slot, bar)] * bar + (slot - shape.first) % bar, logits)
    logits = SHARE * same + (1 - SHARE) * logits
    plan: dict[str, list[int]] = {}
    limit = float("inf")
    for d in reversed(DIFFICULTIES.values()):
        amount = density
        for _ in range(12):
            slots = style.pick_slots(a, shape, d.level, d.burst_gap, logits, amounts, amount)
            kept: list[int] = []         # in songs that speed up, gaps can shrink
            burst = stream = 1
            for i in slots:
                gap = a.slot_times[i] - a.slot_times[kept[-1]] if kept else 9.0
                stream = stream + 1 if gap < 0.15 else 1
                if stream > STREAM:          # take a breath, and maybe change hands
                    stream = 1
                    continue
                if gap >= d.min_gap - 0.005:
                    burst = 1
                elif gap >= d.burst_gap - 0.002 and burst < BURST:
                    burst += 1
                else:
                    continue
                kept.append(i)
            span = a.slot_times[kept[-1]] - a.slot_times[kept[0]] + 1 if kept else 1
            if len(kept) <= min(limit, BUSIEST[d.level] * max(density, 1) * span):
                break
            amount *= 0.87
        plan[d.name] = kept
        limit = STEP_DOWN[d.level - 1] * len(kept) if d.level else limit
    return plan


def _shared(key: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Average the rows with the same key: bars that repeat are judged together,
    so they get the same rhythm."""
    count = np.maximum(np.bincount(key), 1)
    return np.column_stack([np.bincount(key, c) / count for c in x.T])[key]


def _rng(*key: int) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(np.array(key, np.int64).tobytes()))


def _model_bar(shape: Structure, b: int) -> tuple[int, bool, float]:
    """Which earlier bar this one is modelled on (-1: none), mirrored or not, how firmly."""
    if shape.source[b] != b:
        turn = shape.turn[b]
        last = b + 1 >= len(shape.phrase) or shape.phrase[b + 1] != shape.phrase[b]
        if turn % 2 and last:
            return -1, False, 0.0           # every second time a different ending
        return int(shape.source[b]), bool(turn % 2), 1.0
    # Question and answer inside a new phrase: bars 3-4 mirror bars 1-2 if they sound alike.
    if b >= 2 and shape.phrase[b - 2] == shape.phrase[b] and shape.alike[b, b - 2] > 0.5:
        return b - 2, True, 0.6
    return -1, False, 0.0


def make_notes(a: Analysis, d: Difficulty, seed: int, slots: list[int],
               shape: Structure | None = None) -> list[Note]:
    if not slots:
        return []
    shape = shape or find_structure(a)
    flow, heat = _Flow(d.level), TEMPERATURE[d.level]
    slots = np.array(slots)
    times = a.slot_times[slots]
    n = len(slots)
    gap_after = np.append(np.diff(times), 9.0)
    gap_code = np.digitize(np.append(9.0, np.diff(times)), style.EVENT_GAPS)
    next_code = np.digitize(gap_after, style.EVENT_GAPS)
    sub = a.subdiv
    part = np.array([0, 2, 1])[slots % 3] if sub == 3 else np.array([0, 2, 1, 2])[slots % 4]
    loud = np.digitize(a.slot_strength[slots], style.STRENGTH)
    # How high it sounds: from bass to treble, compared with the rest of the song.
    tones = a.slot_sound[slots, 1:5].astype(float)
    height = tones @ np.arange(4) / (tones.sum(axis=1) + 1e-3)
    height = PITCH * np.clip((height - height.mean()) / (height.std() + 1e-6), -2, 2)
    bars = shape.bar_of(slots, 4 * sub)
    in_bar = (slots - shape.first) % (4 * sub)
    where = {(int(b), int(p)): i for i, (b, p) in enumerate(zip(bars, in_bar))}
    # Some bars are led by one hand; the lead changes sides from one to the next.
    leader = np.full(len(shape.source), -1)
    side = seed % 2
    for b in range(len(leader)):
        if d.level and _rng(seed, d.level, shape.source[b], 77).random() < COMBO_BARS:
            leader[b], side = side, 1 - side

    # Several partial maps are carried along side by side; the best ones survive.
    score = np.zeros(1)
    last = np.full((2, 1), -1)
    before = np.full((2, 1), -1)
    when = np.full((2, 1), -99.0)
    earlier = np.full((2, 1), -99.0)     # time of the swing before
    kinds = np.full((3, 1), RIGHT)
    kinds[1] = LEFT
    lead = np.zeros(1)                   # how many more swings the right hand has had
    extra = np.zeros(1)                  # two-handed hits above the usual number
    streak = np.zeros(1)                 # length of the current left-right-left-right run
    rush = np.ones((2, 1), int)          # length of each hand's current quick burst
    dice = heat * _rng(seed, d.level).gumbel(size=(style.STATES, style.STATES))
    history: list = []
    past: list = []                      # moves so far along the best path
    for i in range(n):
        t, b = times[i], len(score)
        bar = int(bars[i])
        if i == 0 or bars[i - 1] != bar:
            model, mirrored, firm = _model_bar(shape, bar)
            if model >= 0:
                past = _trace(history, int(np.argmax(score)))
        rng = _rng(seed, d.level, shape.source[bar], in_bar[i])
        copy = past[where[model, int(in_bar[i])]] if (model, int(in_bar[i])) in where else None
        if copy is not None and min(copy) >= 0 and extra.mean() > 6:
            copy = None                      # far too many two-handed hits: repeat no more of them
        if copy is not None and mirrored:
            copy = copy[::-1]
        wild = heat * rng.gumbel(size=(2, style.STATES))
        turn_l, turn_r = rng.integers(style.STATES, size=2)
        kind = (flow.hands[kinds[0], kinds[1], kinds[2], gap_code[i], next_code[i], part[i]]
                + heat * rng.gumbel(size=3))
        kind[:, BOTH] += flow.loud[loud[i], part[i]] - FEWER_DOUBLES[d.level]

        # Keep both arms equally busy: gently at first, firmly once one is far ahead.
        ahead = np.abs(lead)
        tilt = np.sign(lead) * (np.minimum(0.12 * ahead, 1.5) + np.clip(0.4 * (ahead - 5), 0, 3))
        kind[:, LEFT] += tilt
        kind[:, RIGHT] -= tilt
        if shape.chorus[bar]:
            kind[:, BOTH] += 0.35                   # big moments use both arms
        if copy is not None:
            kind[:, BOTH if min(copy) >= 0 else LEFT if copy[0] >= 0 else RIGHT] += COPY_HAND * firm
        else:
            # A song may have its own taste in two-handed hits, but not run away with it.
            kind[:, BOTH] -= np.clip(0.3 * (np.abs(extra) - 3), 0, 3) * np.sign(extra)
            if leader[bar] >= 0:                    # up to five in a row, then let go
                tired = (kinds == leader[bar]).all(axis=0)
                pull = COMBO_PULL + (FAST_PULL if gap_code[i] < 2 else 0)
                kind[:, leader[bar]] += np.where(tired | (np.where(leader[bar] == RIGHT, lead, -lead) > 6), 0, pull)
            for h in (LEFT, RIGHT):
                kind[:, h] -= np.where(kinds[2] == 1 - h, STREAK_COST * np.clip(streak - STREAK, 0, 8), 0)

        plain, single, liking = [], [], []
        for h in (LEFT, RIGHT):
            gap = t - when[h]
            lp = flow.next(before[h], last[h], gap)
            rule = np.where(gap < 0.3, 0, np.where(gap <= RESET_SECONDS, 1, 2))
            ok = np.where((last[h] >= 0)[:, None], FOLLOWS[rule, last[h]]
                          & (flow.follows[np.digitize(gap, style.GAPS), last[h]] | (gap >= 4)[:, None]), flow.known) & ALONE
            ok &= (gap >= d.hand_gap - 1e-3)[:, None]
            ok &= ((gap >= d.rush_gap - 1e-3) | (rush[h] < RUSH))[:, None]
            lp = np.where(ok, lp, -np.inf)
            o, since = last[1 - h], t - when[1 - h]
            near = np.digitize(since, style.NEAR)
            lean = np.where((near < 4)[:, None], flow.cross[np.minimum(near, 3), o], 0)
            clear = np.where((since < 0.32)[:, None], APART[o], True)
            clear &= np.where((t - earlier[1 - h] < 0.32)[:, None], APART[before[1 - h]], True)
            clear &= np.where((since < 0.15)[:, None], ~CLASH[o], True)
            plain.append(np.where(clear, lp, -np.inf))
            single.append(_normal(np.where(clear, lp + lean, -np.inf)) + wild[h])
            liking.append(height[i] * STEP[_D, 1])
            if copy is not None and copy[h] >= 0:
                s = copy[h]
                liking[h] += firm * COPY_PLACE * ((_X == _X[s]) & (_Y == _Y[s]))
                liking[h][s] += firm * COPY_MOVE
            single[h] += liking[h]

        # Candidates: one hand ...
        cand = [(score + kind[:, h])[:, None] + single[h] for h in (LEFT, RIGHT)]
        flat = np.concatenate([c.ravel() for c in cand])
        # ... or both at once, from each hand's best few.
        plain = [COMING * (p - flow.common) for p in plain]
        tops = [np.argpartition(-(p + flow.single + k), WIDTH, axis=1)[:, :WIDTH] for p, k in zip(plain, liking)]
        lpl, lpr = (np.take_along_axis(p, k, 1) for p, k in zip(plain, tops))
        l, r = tops[0][:, :, None], tops[1][:, None, :]
        pair = np.where((TOGETHER & flow.pairs)[l, r], lpl[:, :, None] + lpr[:, None, :]
                        + flow.together[l, r], -np.inf)
        set_ = np.log(np.exp(pair).sum(axis=(1, 2)) + 1e-9)
        kind[:, BOTH] += READY * np.maximum(set_ + 1, -8)
        pair = _normal(pair.reshape(b, -1)).reshape(pair.shape) + dice[(l + turn_l) % style.STATES, (r + turn_r) % style.STATES]
        pair += liking[0][l] + liking[1][r]
        pair += (score + kind[:, BOTH])[:, None, None]
        flat = np.concatenate([flat, pair.ravel()])

        pool = 60 * BEAMS
        keep = np.argpartition(-flat, pool)[:pool]
        keep = keep[np.isfinite(flat[keep])]
        keep = keep[np.argsort(-flat[keep])].tolist()
        held = last.T.tolist()
        # Keep the best few for every combination of "which way must each hand swing
        # next", so that a returning part can always be entered on the right foot.
        chosen, seen, full = [], set(), {}
        size = b * style.STATES
        for c in keep:
            if c < 2 * size:
                h, rest = divmod(c, size)
                beam, s = divmod(rest, style.STATES)
                new = (s, -1) if h == LEFT else (-1, s)
            else:
                beam, rest = divmod(c - 2 * size, WIDTH * WIDTH)
                p, q = divmod(rest, WIDTH)
                new, h = (int(tops[0][beam, p]), int(tops[1][beam, q])), BOTH
            sign = (new[0] if new[0] >= 0 else held[beam][0], new[1] if new[1] >= 0 else held[beam][1], h)
            if sign in seen:
                continue
            seen.add(sign)
            ready = FORE[sign[0]], FORE[sign[1]]
            if full.get(ready, 0) == BEAMS:
                continue
            full[ready] = full.get(ready, 0) + 1
            chosen.append((float(flat[c]), beam, h, new))
            if len(chosen) == 4 * BEAMS:
                break
        if not chosen:                 # neither hand is ready: leave this one out
            history.append(None)
            continue
        beam = np.array([c[1] for c in chosen])
        score = np.array([c[0] for c in chosen])
        score -= score.max()
        last, before, kinds = last[:, beam], before[:, beam], kinds[:, beam]
        when, earlier = when[:, beam], earlier[:, beam]
        new = np.array([c[3] for c in chosen]).T
        moved = new >= 0
        lead = lead[beam] + moved[RIGHT] - moved[LEFT].astype(float)
        quick = t - when < d.rush_gap - 1e-3
        rush = np.where(moved, np.where(quick, rush[:, beam] + 1, 1), rush[:, beam])
        now = np.array([c[2] for c in chosen])
        extra = extra[beam] + (now == BOTH) - USUAL_DOUBLES[d.level]
        streak = np.where((now != BOTH) & (now == 1 - kinds[2]), streak[beam] + 1, 0)
        before = np.where(moved, last, before)
        last = np.where(moved, new, last)
        earlier = np.where(moved, when, earlier)
        when = np.where(moved, t, when)
        kinds = np.vstack([kinds[1:], now])
        history.append((beam, new))

    out = []
    for t, pair in zip(times, _trace(history, 0)):
        for h in (LEFT, RIGHT):
            s = pair[h] if pair else -1
            if s >= 0:
                x, y, cut = int(_X[s]), int(_Y[s]), int(_D[s])
                out.append(Note(float(t), h, x if h == RIGHT else 3 - x, y,
                                cut if h == RIGHT else int(MIRROR[cut])))
    return _add_stacks(a, d, out, seed, shape, flow)


def _trace(history: list, k: int) -> list:
    """Walk back along one path: the (left, right) swings at every note so far."""
    out: list = [None] * len(history)
    for i in range(len(history) - 1, -1, -1):
        if history[i] is not None:
            beam, new = history[i]
            out[i] = (int(new[0, k]), int(new[1, k]))
            k = int(beam[k])
    return out


def _add_stacks(a: Analysis, d: Difficulty, notes: list[Note], seed: int,
                shape: Structure, flow: _Flow) -> list[Note]:
    """Give some strong, unhurried swings a second block right behind the first."""
    lib = style.library()
    seen = lib["seen_stack"][d.level] >= SONGS if "seen_stack" in lib else np.ones((style.STATES, 9), bool)
    rate, total = seen * lib["stack"][d.level].astype(np.float32), lib["stack_n"][d.level].astype(np.float32)
    bar = 4 * a.subdiv
    slot = np.searchsorted(a.slot_times, [n.t - 0.001 for n in notes])
    place = shape.source[shape.bar_of(slot, bar)] * bar + (slot - shape.first) % bar
    out = []
    strength = np.interp([n.t for n in notes], a.slot_times, a.slot_strength)
    # Every swing as a state; a block put in front of one changes where it starts.
    state = [((n.x if n.hand == RIGHT else 3 - n.x) * 3 + n.y) * 8
             + (n.d if n.hand == RIGHT else int(MIRROR[n.d])) for n in notes]
    before, after, last = [-1] * len(notes), [-1] * len(notes), {}
    for i, n in enumerate(notes):
        if n.hand in last:
            before[i], after[last[n.hand]] = last[n.hand], i
        last[n.hand] = i

    def usual(i: int, new: int) -> bool:
        for k, m in ((before[i], (state[before[i]], new)), (after[i], (new, state[after[i]]))):
            if k >= 0 and abs(notes[k].t - notes[i].t) < 4 and not flow.follows[
                    np.digitize(abs(notes[k].t - notes[i].t), style.GAPS)][m]:
                return False
        for k in (i - 1, i + 1):
            if 0 <= k < len(notes) and abs(notes[k].t - notes[i].t) < 0.012 and not flow.pairs[
                    (new, state[k]) if notes[i].hand == LEFT else (state[k], new)]:
                return False
        return True

    for i, n in enumerate(notes):
        out.append(n)
        same = [m.t for m in notes[max(0, i - 8):i + 9] if m.hand == n.hand and m is not n]
        room = min([abs(m - n.t) for m in same], default=9)
        near = [m for m in notes[max(0, i - 5):i + 6] + out[-5:]
                if m.hand != n.hand and abs(m.t - n.t) < 0.3]
        if room < STACK_ROOM[d.level] or strength[i] < 0.45:
            continue
        x = n.x if n.hand == RIGHT else 3 - n.x
        cut = n.d if n.hand == RIGHT else int(MIRROR[n.d])
        dx, dy = STEP[cut]
        way = (dx + 1) * 3 + dy + 1
        chance = _rng(seed, d.level, place[i]).random() / STACKS[d.level]
        for back in (0, 1):                # the next cell along the swing, or the one before it
            ex, ey = (x - dx, n.y - dy) if back else (x + dx, n.y + dy)
            if not (0 <= ex <= 3 and 0 <= ey <= 2):
                continue
            first = ((ex if back else x) * 3 + (ey if back else n.y)) * 8 + cut
            chance -= rate[first, way] / (total[(x * 3 + n.y) * 8 + cut] + 20)
            if chance >= 0:
                continue
            real = int(ex if n.hand == RIGHT else 3 - ex)
            if any((real < m.x if n.hand == RIGHT else real > m.x) or (real, ey) == (m.x, m.y)
                   or (abs(m.t - n.t) < 0.15 and ((real, ey) in swing_path(m.x, m.y, m.d)
                                                  or (m.x, m.y) in swing_path(real, ey, n.d)))
                   for m in near):
                break
            if back and not usual(i, first):
                break
            state[i] = first
            out.append(Note(n.t, n.hand, real, int(ey), n.d))
            break
    return out


# -------------------------------- lights ----------------------------------- #
def make_lights(a: Analysis) -> list[Light]:
    BACK_L, RINGS, L_LASER, R_LASER, CENTRE, SPIN, ZOOM, L_SPEED, R_SPEED = 0, 1, 2, 3, 4, 8, 9, 12, 13
    blue, red = (1, 2, 3), (5, 6, 7)     # on, flash, fade
    out = [Light(0.0, k, blue[0]) for k in (BACK_L, CENTRE)]
    sub = a.subdiv
    last_fast = None
    for b in range(len(a.beat_times)):
        i = b * sub
        if i >= len(a.slot_times):
            break
        t, energy = float(a.slot_times[i]), float(a.slot_energy[i])
        bar, beat = divmod(b - a.downbeat, 4)
        c1, c2 = (red, blue) if (bar // 4) % 2 == 0 else (blue, red)
        if beat == 0:
            speed = 1 + int(energy * 7)
            if speed != last_fast:
                out += [Light(t, L_SPEED, speed), Light(t, R_SPEED, speed)]
                last_fast = speed
            out.append(Light(t, BACK_L, c2[1] if energy > 0.5 else c2[2]))
            if energy > 0.45:
                out.append(Light(t, SPIN, 0))
            if bar % 4 == 0:
                out.append(Light(t, ZOOM, 0))
        if a.slot_silent[i]:
            out += [Light(t, k, 0) for k in (RINGS, L_LASER, R_LASER)]
            continue
        out.append(Light(t, L_LASER if beat % 2 == 0 else R_LASER, c1[1] if energy > .55 else c1[2]))
        if a.slot_kick[i] > 0.35:
            out.append(Light(t, CENTRE, c1[2]))
        for j in range(i, min(i + sub, len(a.slot_times))):
            if j != i and energy > 0.4 and a.slot_strength[j] > 0.55:
                out.append(Light(float(a.slot_times[j]), RINGS, c2[2]))
        if beat % 2 == 1:
            out.append(Light(t, RINGS, c2[2]))
    return out
