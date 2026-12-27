"""Listening to the song: where the hits are, how fast it is, where the beats fall."""
from __future__ import annotations

from dataclasses import dataclass
from math import gcd

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks, resample_poly

SR = 22050
HOP = 128
NFFT = 1024
FPS = SR / HOP
# How far the onset curve's peak sits from the real attack (measured on
# synthetic drums in tests/test_phlowmapper.py).
ONSET_LATENCY = -0.0063
# Real instruments take a moment to reach full strength. The official maps put
# their beat this much before the point where our onset curve peaks.
GRID_LEAD = 0.009


@dataclass
class Analysis:
    duration: float
    bpm: float                # average tempo
    constant_tempo: bool
    beat_times: np.ndarray    # seconds, one per beat, covering the whole song
    downbeat: int             # index (0-3) of the first bar line in beat_times
    subdiv: int               # grid slots per beat: 4 (straight) or 3 (triplet/swing)
    slot_times: np.ndarray    # seconds, one per grid slot
    slot_strength: np.ndarray  # 0..~1, how clearly something is hit there
    slot_kick: np.ndarray     # 0..~1, same for bass drum range only
    slot_energy: np.ndarray   # 0..1, how loud/intense this part of the song is
    slot_silent: np.ndarray   # bool
    slot_sound: np.ndarray    # [slots, SOUND_COLS] what the learned model listens to
    slot_spectrum: np.ndarray | None = None   # [slots, 40] attack and level of 20 pitch ranges
    slot_tone: np.ndarray | None = None   # [slots, 12] how strong each musical note is


SOUND_COLS = 8   # hit strength: all, bass, low-mid, high-mid, treble; chord change; energy; loudness


def prepare(samples: np.ndarray, sr: int) -> np.ndarray:
    """Mono, 22 kHz, peak level 1."""
    y = samples.mean(axis=1)
    if np.sqrt(np.mean(y ** 2)) < 0.05 * np.sqrt(np.mean(samples ** 2)):
        y = samples[:, 0]     # left and right cancel each other out
    g = gcd(sr, SR)
    y = resample_poly(y, SR // g, sr // g).astype(np.float32) if sr != SR else y
    return y / (np.max(np.abs(y)) + 1e-9)


@dataclass
class Sound:
    hits: np.ndarray           # onset strength over time, all frequencies
    bands: list                # the same for bass, low-mid, high-mid, treble
    rms: np.ndarray
    tone: np.ndarray           # 12 pitch classes
    spectrum: np.ndarray       # [every 2nd frame, 40 pitch ranges] loudness, 0-255


def analyse(samples: np.ndarray, sr: int, bpm_hint: float | None = None, recall=None) -> Analysis:
    """recall(sound, duration) may answer with what was heard in another file of this song."""
    y = prepare(samples, sr)
    duration = len(y) / SR
    if duration < 10:
        raise ValueError("The song is shorter than 10 seconds - too short to map.")

    sound = _features(y)
    if recall:
        sound, duration = recall(sound, duration)
    return listen(sound, duration, bpm_hint)


def listen(sound: Sound, duration: float, bpm_hint: float | None = None,
           phase_model: np.ndarray | None = None) -> Analysis:
    """Find tempo, beats and bars, then measure every grid slot."""
    env, low = sound.hits, sound.bands[0]
    pulse = env + 1.0 * low   # bass drum counts extra when looking for the beat
    period = _rough_period(pulse, bpm_hint)
    peaks_t, peaks_w = _peaks(pulse)
    if len(peaks_t) < 8:
        raise ValueError("Could not find any rhythm in this song.")

    bpm, phase = _fit_grid(peaks_t, peaks_w, 60.0 * FPS / period, duration)
    if not bpm_hint:          # one common range, the same as used for learning
        bpm *= 2 if bpm < 88 else 0.5 if bpm >= 176 else 1
    grid = _grid_beats(bpm, phase, duration)
    tracked = _track_beats(pulse, 60.0 * FPS / bpm)
    constant = True
    if len(tracked) > 16:
        near = maximum_filter1d(pulse, int(2 * 0.03 * FPS) | 1)

        def hits(ts: np.ndarray) -> float:
            idx = np.round(ts[(ts >= tracked[0] - .1) & (ts <= tracked[-1] + .1)] * FPS)
            return float(np.minimum(near[np.clip(idx.astype(int), 0, len(near) - 1)],
                                    np.percentile(near, 95)).mean())

        constant = hits(grid) >= 0.80 * hits(tracked)
        if not constant and not bpm_hint:
            # Before believing that the tempo wanders, look for a steady one we missed.
            other = _steady(pulse, peaks_t, peaks_w, duration, _on_grid_share(peaks_t, peaks_w, bpm, phase))
            if other:
                bpm, phase = other
                grid, constant = _grid_beats(bpm, phase, duration), True
    if constant:
        beats = grid
    else:
        beats = _extend(_smooth_beats(tracked), duration)
        bpm = 60.0 / float(np.median(np.diff(beats)))

    # The steady pulse is known now, but not yet which part of it is "one".
    # Compare all 16 possibilities with what correctly aligned bars sound like.
    from . import style
    weights = style.library()["phase"] if phase_model is None else phase_model
    trial = on_grid(sound, duration, bpm, constant, beats, 0, 4)
    shift, _ = style.best_shift(style.bar_profile(trial), weights)
    beats = np.interp(np.arange(len(beats) - 1) + shift % 4 / 4, np.arange(len(beats)), beats)
    downbeat = shift // 4
    subdiv = _subdivision(beats, peaks_t, peaks_w)
    beats = beats - GRID_LEAD
    return on_grid(sound, duration, bpm, constant, beats, downbeat, subdiv)


def on_grid(sound: Sound, duration: float, bpm: float, constant: bool, beats: np.ndarray,
            downbeat: int, subdiv: int) -> Analysis:
    """Measure the song at every grid slot. Also used, with the official beat
    grid, when learning from the game's own maps."""
    env = sound.hits
    n = (len(beats) - 1) * subdiv
    slots = np.interp(np.arange(n) / subdiv, np.arange(len(beats)), beats)
    slots = slots[slots < duration - 0.05]
    idx = np.clip(np.round(slots * FPS).astype(int), 0, len(env) - 1)
    reach = int(2 * 0.03 * FPS) | 1

    def at_slots(curve: np.ndarray) -> np.ndarray:
        # Compare with the loudest hits in the surrounding ~8 s, but never let a
        # near-silent passage be blown up to look like a loud one.
        ref = maximum_filter1d(curve, int(8 * FPS))
        ref = gaussian_filter1d(ref, 2 * FPS)
        ref = np.maximum(ref, 0.25 * np.percentile(ref, 90))
        return np.clip(maximum_filter1d(curve, reach) / (ref + 1e-9), 0, 1)[idx]

    db = 20 * np.log10(uniform_filter1d(sound.rms, int(0.4 * FPS)) + 1e-6)
    top = np.percentile(db, 95)
    # Intensity = loudness and how busy the drums are, averaged over a few beats.
    loud = np.clip((db - (top - 18)) / 18, 0, 1)
    busy = uniform_filter1d(env, int(3 * FPS))
    busy = np.clip(busy / (np.percentile(busy, 90) + 1e-9), 0, 1)
    energy = gaussian_filter1d(0.5 * loud + 0.5 * busy, 1.0 * FPS)
    bands = [at_slots(b) for b in sound.bands]
    strength = at_slots(env)
    # Does the harmony change here? Compare one beat after with one beat before.
    span = max(2, int(FPS * 60 / bpm))
    run = np.vstack([np.zeros(12), np.cumsum(sound.tone, axis=0, dtype=np.float64)])
    end = len(run) - 1
    after = run[np.minimum(idx + span, end)] - run[idx]
    before = run[idx] - run[np.maximum(idx - span, 0)]
    norm = np.linalg.norm(after, axis=1) * np.linalg.norm(before, axis=1)
    step = max(1, int(FPS * 60 / bpm / subdiv))
    tone = np.sqrt(np.maximum(run[np.minimum(idx + step, end)] - run[idx], 0) / step)
    change = np.where(norm > 0, 1 - np.sum(after * before, axis=1) / (norm + 1e-9), 0)
    change = np.clip(change / (np.percentile(change, 95) + 1e-9), 0, 1)
    return Analysis(duration, bpm, constant, beats, downbeat, subdiv, slots,
                    strength, bands[0], energy[idx], (db < top - 38)[idx],
                    np.column_stack([strength, *bands, change, energy[idx], loud[idx]]).astype(np.float32),
                    _slot_spectrum(sound.spectrum, slots), tone.astype(np.float32))


def _slot_spectrum(spectrum: np.ndarray, slots: np.ndarray) -> np.ndarray:
    """What starts, and what sounds, at every grid slot in 20 pitch ranges,
    compared with the usual level of that range in this song."""
    x = (spectrum.astype(np.float32) / 25).reshape(len(spectrum), 20, 2).mean(axis=2)
    rise = np.zeros_like(x)
    rise[2:] = np.maximum(x[2:] - maximum_filter1d(x, 3, axis=1)[:-2], 0)
    i = np.clip(np.round(slots * FPS / 2).astype(int), 0, len(x) - 6)
    attack = np.max([rise[np.maximum(i + k, 0)] for k in range(-2, 4)], axis=0)
    level = np.mean([x[i + k] for k in (1, 2, 3, 4)], axis=0)
    out = np.hstack([attack, level])
    return ((out - out.mean(axis=0)) / (out.std(axis=0) + 0.1)).astype(np.float32)


# --------------------------------------------------------------------------- #

def _features(y: np.ndarray) -> Sound:
    pad = NFFT // 2
    y = np.pad(y, (pad, pad + HOP))
    n = (len(y) - NFFT) // HOP
    win = np.hanning(NFFT).astype(np.float32)
    freqs = np.fft.rfftfreq(NFFT, 1 / SR)
    edges = np.geomspace(40, 10000, 42)
    fb = np.zeros((40, len(freqs)), np.float32)
    for b in range(40):
        lo, mid, hi = edges[b], edges[b + 1], edges[b + 2]
        lo, hi = min(lo, mid - SR / NFFT), max(hi, mid + SR / NFFT)
        fb[b] = np.clip(np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)), 0, 1)
        fb[b] /= fb[b].sum() + 1e-9
    # 12 pitch classes, used to notice chord changes at bar lines
    chroma = np.zeros((12, len(freqs)), np.float32)
    for i, f in enumerate(freqs):
        if 100 < f < 2000:
            chroma[int(round(12 * np.log2(f / 440))) % 12, i] = 1

    bands = np.empty((n, 40), np.float32)
    tone = np.empty((n, 12), np.float32)
    rms = np.empty(n, np.float32)
    view = np.lib.stride_tricks.sliding_window_view(y, NFFT)[::HOP][:n]
    for i in range(0, n, 4096):
        block = view[i:i + 4096]
        rms[i:i + 4096] = np.sqrt(np.mean(block ** 2, axis=1))
        mag = np.abs(np.fft.rfft(block * win, axis=1)).astype(np.float32)
        bands[i:i + 4096] = np.log1p(20 * (mag @ fb.T))
        tone[i:i + 4096] = mag @ chroma.T

    lag = 3
    # Comparing with the loudest neighbouring band ignores vibrato and slides.
    prev = maximum_filter1d(bands, 3, axis=1)
    flux = np.zeros_like(bands)
    flux[lag:] = np.maximum(bands[lag:] - prev[:-lag], 0)
    cuts = [0, *np.searchsorted(edges[1:-1], (160, 1000, 4000)), 40]

    def clean(curve: np.ndarray) -> np.ndarray:
        curve = gaussian_filter1d(curve, 1.0)
        curve = np.maximum(curve - uniform_filter1d(curve, int(0.4 * FPS)), 0)
        shift = int(round(ONSET_LATENCY * FPS))
        curve = np.roll(curve, -shift) if shift else curve
        return curve / (np.percentile(curve, 98) + 1e-9)

    return Sound(clean(flux.mean(axis=1)),
                 [clean(flux[:, a:b].mean(axis=1)) for a, b in zip(cuts, cuts[1:])], rms, tone,
                 np.clip(bands[::2] * 25, 0, 255).astype(np.uint8))


def _peaks(curve: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx, _ = find_peaks(curve, height=0.12, distance=int(0.05 * FPS))
    idx = idx[(idx > 0) & (idx < len(curve) - 1)]
    a, b, c = curve[idx - 1], curve[idx], curve[idx + 1]
    frac = 0.5 * (a - c) / (a - 2 * b + c - 1e-12)
    return (idx + np.clip(frac, -.5, .5)) / FPS, np.minimum(b, 2.0)


def _autocorr(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = x - x.mean()
    size = 1 << int(np.ceil(np.log2(2 * len(x))))
    spec = np.fft.rfft(x, size)
    ac = np.fft.irfft(spec * np.conj(spec), size)[:max_lag]
    return ac / (ac[0] + 1e-9)


def _rough_period(pulse: np.ndarray, hint: float | None) -> float:
    """Beat length in frames."""
    if hint:
        bpms = np.geomspace(hint * 0.97, hint * 1.03, 121)
    else:
        bpms = np.geomspace(65, 200, 1200)
    periods = 60 * FPS / bpms
    x = np.minimum(pulse, 2.0)
    ac = _autocorr(gaussian_filter1d(x, 2.0), int(periods.max() * 8) + 4)
    lags = np.arange(len(ac))
    score = np.zeros(len(bpms))
    for k, w in ((0.5, 0.25), (1, 1.0), (2, 0.7), (3, 0.25), (4, 0.7), (8, 0.35)):
        score += w * np.interp(periods * k, lags, ac)
    if not hint:
        prior = np.exp(-0.5 * (np.log2(bpms / 125) / 0.7) ** 2)
        score = np.maximum(score, 0) * prior
    return float(periods[int(np.argmax(score))])


def _fit_grid(t: np.ndarray, w: np.ndarray, bpm0: float, duration: float) -> tuple[float, float]:
    """Best steady-tempo grid through the hits. Returns (bpm, time of a beat)."""
    bpms = np.arange(bpm0 * 0.98, bpm0 * 1.02, max(0.004, 1.0 / duration))
    phases = np.arange(48) / 48
    harmonics = ((1, 1.0), (2, 0.6), (4, 0.4))
    total = np.zeros((len(bpms), len(phases)))
    for h, hw in harmonics:
        for s in range(0, len(bpms), 256):
            f = bpms[s:s + 256] / 60
            x = np.exp(-2j * np.pi * h * np.outer(f, t)) @ w
            total[s:s + 256] += hw * np.real(np.outer(x, np.exp(2j * np.pi * h * phases)))
    i, j = np.unravel_index(int(np.argmax(total)), total.shape)
    period = 60 / bpms[i]
    offset = phases[j] * period

    # Fine-tune with a line fit through the hits that sit on the grid.
    for tol in (0.030, 0.020, 0.015):
        k = np.round((t - offset) / period * 4) / 4
        res = t - offset - k * period
        ok = np.abs(res) < tol
        if ok.sum() < 8 or np.ptp(k[ok]) < 8:
            break
        slope, inter = np.polyfit(k[ok], t[ok], 1, w=np.sqrt(w[ok]))
        if abs(slope / period - 1) > 0.01:
            break
        period, offset = slope, inter

    bpm = 60 / period
    for step in (1.0, 0.5):   # most produced music has a round BPM
        nice = round(bpm / step) * step
        if abs(nice - bpm) / bpm * duration / 2 < 0.012:
            mid = duration / 2
            k_mid = np.round((mid - offset) / period)
            offset = offset + k_mid * period
            bpm, period = nice, 60 / nice
            break
    return float(bpm), float(offset % period)


def _on_grid_share(t: np.ndarray, w: np.ndarray, bpm: float, phase: float) -> float:
    """How much of all hits falls on quarter-beats of a steady grid (chance: ~0.3-0.4)."""
    off = np.abs(((t - phase) * bpm / 60 * 4 + 0.5) % 1 - 0.5) * 15 / bpm
    return float(w[off < 0.018].sum() / w.sum())


def _steady(pulse: np.ndarray, t: np.ndarray, w: np.ndarray, duration: float,
            now: float) -> tuple[float, float] | None:
    best, share = None, max(0.62, now + 0.15)
    for low in np.arange(88, 176, 4.0):
        bpm, phase = _fit_grid(t, w, 60 * FPS / _rough_period(pulse, low + 2), duration)
        if 88 <= bpm < 176:
            # Faster grids catch more hits by chance alone.
            s = _on_grid_share(t, w, bpm, phase) - 0.0012 * (bpm - 120)
            if s > share:
                best, share = (bpm, phase), s
    return best


def _grid_beats(bpm: float, phase: float, duration: float) -> np.ndarray:
    period = 60 / bpm
    return np.arange(phase % period, duration + period, period)


def _track_beats(pulse: np.ndarray, period: float) -> np.ndarray:
    """Beat tracking that may speed up and slow down (dynamic programming)."""
    x = np.minimum(gaussian_filter1d(pulse, 2.0), 1.5)
    n = len(x)
    # Local beat length every 2 s, within 15% of the average.
    half, centres = int(5 * FPS), np.arange(0, n, int(2 * FPS))
    cands = np.linspace(0.85, 1.15, 61) * period
    local = []
    for c in centres:
        seg = x[max(0, c - half):c + half]
        if len(seg) < 5 * period or seg.std() < 1e-6:
            local.append(period)
            continue
        ac = _autocorr(seg, int(min(len(seg), cands.max() * 4 + 3)))
        lags = np.arange(len(ac))
        sc = sum(np.interp(cands * k, lags, ac, right=0) for k in (1, 2, 4))
        sc -= 0.5 * (np.log2(cands / period) / 0.2) ** 2
        local.append(cands[int(np.argmax(sc))])
    local = np.array(local)
    if len(local) >= 5:
        padded = np.pad(local, 2, mode="edge")
        local = np.median(np.lib.stride_tricks.sliding_window_view(padded, 5), axis=1)
    per = np.interp(np.arange(n), centres, local)

    score, back = x.astype(float).copy(), np.full(n, -1)
    for i in range(n):
        p = per[i]
        lo, hi = i - int(1.6 * p), i - int(0.6 * p)
        if hi <= 0:
            continue
        lo = max(lo, 0)
        gaps = i - np.arange(lo, hi)
        cost = score[lo:hi] - 60 * np.log(gaps / p) ** 2
        b = int(np.argmax(cost))
        if cost[b] > 0:
            score[i] += cost[b]
            back[i] = lo + b
    tail = max(0, n - int(1.5 * period))
    i = tail + int(np.argmax(score[tail:]))
    out = []
    while i >= 0:
        out.append(i)
        i = back[i]
    return np.array(out[::-1]) / FPS


def _smooth_beats(beats: np.ndarray) -> np.ndarray:
    """Average out frame-size jitter while following real tempo changes."""
    out = beats.copy()
    for i in range(len(beats)):
        a, b = max(0, i - 3), min(len(beats), i + 4)
        k = np.arange(a, b)
        out[i] = np.polyval(np.polyfit(k - i, beats[a:b], 1), 0)
    return out


def _extend(beats: np.ndarray, duration: float) -> np.ndarray:
    first, last = np.median(np.diff(beats[:9])), np.median(np.diff(beats[-9:]))
    before = np.arange(beats[0] - first, 0, -first)[::-1]
    after = np.arange(beats[-1] + last, duration + last, last)
    return np.concatenate([before, beats, after])


def _subdivision(beats: np.ndarray, t: np.ndarray, w: np.ndarray) -> int:
    pos = np.interp(t, beats, np.arange(len(beats))) % 1

    def weight(*targets: float) -> float:
        return sum(float(w[np.abs(pos - x) < 0.04].sum()) for x in targets)

    return 3 if weight(1 / 3, 2 / 3) > 1.3 * weight(1 / 4, 1 / 2, 3 / 4) else 4
