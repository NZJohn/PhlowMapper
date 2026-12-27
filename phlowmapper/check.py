"""Reads a finished map back from disk and looks for anything unfair to a player.

Deliberately works from the written files only, and does not trust the generator.
"""
from __future__ import annotations

import json
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from pathlib import Path

import soundfile as sf

from .mapper import BURST, DIFFICULTIES, RESET_SECONDS, RUSH, STEP, forehand, swing_path, turn_angle


@dataclass
class Report:
    problems: list[str] = field(default_factory=list)
    stats: dict[str, dict] = field(default_factory=dict)


def check_map(folder: Path) -> Report:
    rep = Report()
    info = json.loads((folder / "Info.dat").read_text("utf-8"))
    bpm = info["_beatsPerMinute"]
    for key in ("_songFilename", "_coverImageFilename"):
        if not (folder / info[key]).is_file():
            rep.problems.append(f"missing file {info[key]}")
    audio = sf.info(str(folder / info["_songFilename"]))
    length = audio.frames / audio.samplerate
    for entry in info["_difficultyBeatmapSets"][0]["_difficultyBeatmaps"]:
        name = entry["_difficulty"]
        data = json.loads((folder / entry["_beatmapFilename"]).read_text("utf-8"))
        bad, stats = _check_notes(data, bpm, length, DIFFICULTIES[name])
        rep.problems += [f"{name}: {b}" for b in bad]
        rep.stats[name] = stats
    return rep


def _check_notes(data: dict, bpm: float, length: float, d) -> tuple[list[str], dict]:
    bad: list[str] = []
    sec = 60 / bpm
    notes = [(n["b"] * sec, n["c"], n["x"], n["y"], n["d"]) for n in data["colorNotes"]]
    if not notes:
        return ["has no notes"], {"notes": 0, "nps": 0.0, "peak": 0.0, "left": 0.5,
                                       "walls": 0, "bombs": 0, "chains": 0}
    if notes != sorted(notes, key=lambda n: n[0]):
        bad.append("notes out of order")
    if notes[0][0] < 1.5:
        bad.append(f"first note too early ({notes[0][0]:.2f}s)")
    if notes[-1][0] > length:
        bad.append("note after the song ends")
    last: dict[int, tuple] = {}
    burst = {0: 1, 1: 1}
    together = 1
    for i, n in enumerate(notes):
        t, hand, x, y, cut = n
        at = f"at {t:.2f}s"
        if hand not in (0, 1) or not 0 <= x <= 3 or not 0 <= y <= 2 or not 0 <= cut <= 7:
            bad.append(f"invalid note {at}")
            continue
        # In the middle of the view: only as part of a stack, like in the official maps.
        if y == 1 and x in (1, 2) and not any(m[1] == hand and abs(m[0] - t) < 0.02 and m != n
                                              for m in notes[max(0, i - 3):i + 4]):
            bad.append(f"note blocks the view {at}")
        same_swing = hand in last and t - last[hand][0] < 0.02
        if same_swing:      # two blocks cut in one go must lie along the cut
            _, _, lx, ly, lcut = last[hand]
            if cut != lcut or (x, y) not in swing_path(lx, ly, cut):
                bad.append(f"two blocks for one hand that one swing cannot hit {at}")
        elif hand in last:
            lt, _, _, _, lcut = last[hand]
            gap = t - lt
            if gap < d.hand_gap - 0.01:
                bad.append(f"same hand twice within {gap * 1000:.0f} ms {at}")
            burst[hand] = burst[hand] + 1 if gap < d.rush_gap - 0.01 else 1
            if burst[hand] > RUSH:
                bad.append(f"one hand rushed for too long {at}")
            if gap <= RESET_SECONDS - 0.01:
                if forehand(hand, cut) == forehand(hand, lcut):
                    bad.append(f"awkward double swing in one direction {at}")
                if turn_angle(lcut, cut) > (46 if gap < 0.29 else 91):
                    bad.append(f"wrist twist too sharp {at}")
        for p in notes[max(0, i - 6):i]:
            gap = t - p[0]
            if p[1] == hand or gap > 0.29:
                continue
            lx, rx = (x, p[2]) if hand == 0 else (p[2], x)
            if lx > rx or (x, y) == (p[2], p[3]):
                bad.append(f"hands crossed or notes overlapping {at}")
            if gap < 0.12 and ((x, y) in swing_path(*p[2:]) or (p[2], p[3]) in swing_path(x, y, cut)):
                bad.append(f"hands would collide {at}")
        if i and t - notes[i - 1][0] > 0.02:
            space = t - notes[i - 1][0]
            together = together + 1 if space < d.min_gap - 0.01 else 1
            if space < d.burst_gap - 0.01 or together > BURST:
                bad.append(f"notes too close together {at}")
        last[hand] = n
    bad += _check_extras(data, sec, notes, d.level)
    times = [n[0] for n in notes]
    peak, j = 0, 0
    for i in range(len(times)):
        while times[i] - times[j] > 4:
            j += 1
        peak = max(peak, i - j + 1)
    span = max(times[-1] - times[0], 1)
    left = sum(n[1] == 0 for n in notes)
    return bad, {"notes": len(notes), "nps": len(notes) / span, "peak": peak / 4,
                 "left": left / len(notes), "walls": len(data["obstacles"]),
                 "bombs": len(data["bombNotes"]), "chains": len(data["burstSliders"])}


# Seconds to get from one side to the other, or into a duck. By level.
MOVE = (.9, .8, .75, .6, .5)


def _check_extras(data: dict, sec: float, notes: list[tuple], level: int) -> list[str]:
    bad: list[str] = []
    heads = {(round(t, 3), hand, x, y, cut) for t, hand, x, y, cut in notes}
    targets = [(t, x, y) for t, _, x, y, _ in notes]
    tails = {}
    for c in data["burstSliders"]:
        t, end, x, y = c["b"] * sec, c["tb"] * sec, c["tx"], c["ty"]
        at = f"at {t:.2f}s"
        if (round(t, 3), c["c"], c["x"], c["y"], c["d"]) not in heads:
            bad.append(f"chain without a block {at}")
        if not (0 <= x <= 3 and 0 <= y <= 2) or (x, y) == (c["x"], c["y"]) or c["sc"] < 2 or not 0 < c["s"] <= 2:
            bad.append(f"invalid chain {at}")
        if not 0 < end - t < .4:
            bad.append(f"chain too long {at}")
        if any(n[1] == c["c"] and t + .01 < n[0] < end + .15 for n in notes):
            bad.append(f"no time after a chain {at}")
        if any(n[1] != c["c"] and t - .01 < n[0] < end + .1 and (n[2], n[3]) == (x, y) for n in notes):
            bad.append(f"block at the end of a chain {at}")
        targets.append((end, x, y))
        tails[round(t, 3), c["c"]] = (end, x, y)
    targets.sort()
    times = [t for t, *_ in targets]

    def around(a: float, b: float):
        return targets[bisect_left(times, a):bisect_right(times, b)]

    moves, when = [], [n[0] for n in notes]
    for w in data["obstacles"]:
        a, b, x, width, y, h = w["b"] * sec, (w["b"] + w["d"]) * sec, w["x"], w["w"], w["y"], w["h"]
        at = f"at {a:.2f}s"
        if not (0 <= x and x + width <= 4 and width > 0 and w["d"] > 0 and (y, h) in ((0, 5), (2, 3))):
            bad.append(f"invalid wall {at}")
        if any(x <= n[1] < x + width and n[2] >= y for n in around(a - .08, b + .3)):
            bad.append(f"note inside or hidden behind a wall {at}")
        for t, hand, nx, ny, cut in notes[bisect_left(when, a - .08):bisect_right(when, b + .08)]:
            if any(x <= px < x + width and py >= y for px, py in swing_path(nx, ny, cut)):
                bad.append(f"wall in the way of a swing {at}")
        for col in {1, 2} & set(range(x, x + width)):
            moves.append((a, b, col, y))
    # Heads fit under a high wall or beside a low one, with time to get there.
    moves.sort()
    for i, (a, b, col, y) in enumerate(moves):
        for a2, b2, col2, y2 in moves[max(0, i - 12):i]:
            if col2 == col or (y and y2):          # two high walls: just stay down
                continue
            if a < b2:
                bad.append(f"walls leave no way out at {a:.2f}s")
            elif .001 < a - a2 and a - b2 < MOVE[level]:
                bad.append(f"no time to move between walls at {a:.2f}s")
    after = {}
    for t, hand, x, y, cut in notes:       # where each saber goes right after its block
        end, ex, ey = tails.get((round(t, 3), hand), (t, x, y))
        after.setdefault(round(t, 3), []).append((end, (ex, ey), (x, y), cut))
    ends = sorted(after)
    for b in data["bombNotes"]:
        t, x, y = b["b"] * sec, b["x"], b["y"]
        at = f"at {t:.2f}s"
        if not (0 <= x <= 3 and 0 <= y <= 2):
            bad.append(f"invalid bomb {at}")
        if y == 1 and x in (1, 2):
            bad.append(f"bomb blocks the view {at}")
        if any((n[1], n[2]) == (x, y) for n in around(t - .19, t + .19)):
            bad.append(f"bomb on top of a block {at}")
        for k in ends[bisect_left(ends, t - .6):bisect_right(ends, t + .1)]:
            for end, tail, head, cut in after[k]:
                dx, dy = STEP[cut]
                if (k - .1 < t < end + .19 and (x, y) == (tail[0] + dx, tail[1] + dy)
                        or k - .19 < t < k + .1 and (x, y) == (head[0] - dx, head[1] - dy)):
                    bad.append(f"bomb in the way of a swing {at}")
        if any(w["x"] <= x < w["x"] + w["w"] and w["y"] <= y and w["b"] * sec < t < (w["b"] + w["d"]) * sec
               for w in data["obstacles"]):
            bad.append(f"bomb inside a wall {at}")
    return bad
