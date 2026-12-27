"""Makes small fake songs whose exact beat times are known."""
import numpy as np

SR = 44100


def beat_times(bpm, seconds, offset=0.0, drift=0.0):
    """drift=0.1 -> tempo swings +-10% over the song."""
    out, t = [], offset
    while t < seconds - 0.5:
        out.append(t)
        t += 60 / (bpm * (1 + drift * np.sin(2 * np.pi * t / seconds)))
    return np.array(out)


def song(bpm=128, seconds=60, offset=0.37, drift=0.0, swing=False, seed=0, pad=True):
    rng = np.random.default_rng(seed)
    beats = beat_times(bpm, seconds, offset, drift)
    y = np.zeros(int(SR * seconds), np.float64)

    def add(t, wave, gain):
        i = int(round(t * SR))
        if 0 <= i < len(y):
            wave = wave[:len(y) - i]
            y[i:i + len(wave)] += gain * wave

    tt = np.arange(int(.25 * SR)) / SR
    kick = np.sin(2 * np.pi * (50 * tt + 6 * (1 - np.exp(-tt * 30)))) * np.exp(-tt * 14)
    snare = (rng.normal(size=len(tt)) * .6 + np.sin(2 * np.pi * 190 * tt)) * np.exp(-tt * 22)
    hat = np.diff(rng.normal(size=len(tt) + 1)) * np.exp(-tt * 70)
    roots = [220, 174.6, 261.6, 196]
    for i, b in enumerate(beats):
        nxt = beats[i + 1] if i + 1 < len(beats) else b + 60 / bpm
        span, bar = nxt - b, i // 4
        quiet = (bar // 8) % 3 == 0          # verse / chorus dynamics
        if i % 4 in (0, 2) or not quiet:
            add(b, kick, .8)
        if i % 4 in (1, 3) and not quiet:
            add(b, snare, .35)
        for f in ((0, 2 / 3) if swing else (0, .5)):
            add(b + f * span, hat, .12)
        steps = 3 if swing else 4
        for s in range(steps):               # melody
            if rng.random() < (.25 if quiet else .5) and not (swing and s == 1):
                f0 = roots[bar % 4] * 2 ** (rng.choice([0, 3, 5, 7, 10, 12]) / 12) * 2
                n = np.arange(int(.18 * SR)) / SR
                add(b + s / steps * span, np.sign(np.sin(2 * np.pi * f0 * n)) * np.exp(-n * 12), .12)
        if pad and i % 4 == 0:
            n = np.arange(int(span * 4 * SR)) / SR
            env = np.minimum(1, n / .03) * np.minimum(1, (n[-1] - n) / .05)
            chord = sum(np.sin(2 * np.pi * roots[bar % 4] * r * n) for r in (1, 1.26, 1.5))
            add(b, chord * env, .06)
    y += rng.normal(size=len(y)) * .002
    y = y / np.abs(y).max() * .9
    return np.column_stack([y, y]).astype(np.float32), beats
