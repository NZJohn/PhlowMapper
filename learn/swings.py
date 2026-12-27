"""Reading a map the way a player feels it: as swings, not as single notes."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DOT = 8
VEC = np.array([(0, 1), (0, -1), (-1, 0), (1, 0), (-.7071, .7071), (.7071, .7071),
                (-.7071, -.7071), (.7071, -.7071)])
MIRROR_DIR = np.array([0, 1, 3, 2, 5, 4, 7, 6, 8])


@dataclass
class Swing:
    t: float
    hand: int
    x: int       # the first block the saber reaches
    y: int
    d: int       # 0-7, or 8 when it cannot be told
    extra: list = field(default_factory=list)   # further blocks in the same swing: (x, y, delay)


def to_swings(notes: np.ndarray) -> list[Swing]:
    """notes: [n, 6] seconds, beat, hand, x, y, direction."""
    out = []
    for hand in (0, 1):
        mine = notes[notes[:, 2] == hand]
        i = 0
        while i < len(mine):
            j = i + 1
            while j < len(mine) and mine[j, 0] - mine[j - 1, 0] < 0.075 and j - i < 6:
                j += 1
            g = mine[i:j]
            dirs = [int(k) for k in g[:, 5] if k < 8]
            d = dirs[0] if dirs else DOT
            if d == DOT and j - i > 1 and g[-1, 0] - g[0, 0] > 0.005:
                step = g[-1, 3:5] - g[0, 3:5]      # a slider of dots shows its direction
                if np.any(step):
                    d = int(np.argmax(VEC @ step))
            if d < 8:   # order the blocks along the swing
                along = g[:, 3:5] @ VEC[d]
                g = g[np.lexsort((along, np.round(g[:, 0], 3)))]
            t = float(g[0, 0])
            out.append(Swing(t, hand, int(g[0, 3]), int(g[0, 4]), d,
                             [(int(n[3]), int(n[4]), float(n[0]) - t) for n in g[1:]]))
            i = j
    out.sort(key=lambda s: (s.t, s.hand))
    return out


def state(s: Swing) -> int:
    """0-95: place and direction, with the left hand mirrored onto the right."""
    x, d = (s.x, s.d) if s.hand == 1 else (3 - s.x, int(MIRROR_DIR[s.d]))
    return (x * 3 + s.y) * 8 + d
