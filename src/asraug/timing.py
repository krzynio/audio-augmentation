"""Time-domain perturbations: speed, tempo, pitch, padding, jitter-buffer warping.

All of these keep the spoken content, so the transcript stays valid. Speed (Ko et al. 2015) changes tempo and
pitch together and is pure numpy; tempo and pitch use ffmpeg (``atempo`` WSOLA, or ``rubberband`` when ffmpeg is
built with it).
"""
from __future__ import annotations

import numpy as np

from .codecs import ffmpeg_filter, ffmpeg_has_filter
from .core import Context, Transform
from .dsp import resample


def speed(x: np.ndarray, sr: int, factor: float) -> np.ndarray:
    """Play ``factor`` times faster (pitch goes up with it). Equivalent to sox ``speed`` / ffmpeg asetrate."""
    if factor == 1.0:
        return x
    return resample(x, int(round(sr * factor)), sr)


def tempo(x: np.ndarray, sr: int, factor: float, algorithm: str = "atempo") -> np.ndarray:
    """Change duration by 1/factor at constant pitch."""
    if factor == 1.0:
        return x
    if algorithm == "rubberband" and ffmpeg_has_filter("rubberband"):
        return ffmpeg_filter(x, sr, f"rubberband=tempo={factor:.4f}:pitchq=quality", keep_length=False)
    return ffmpeg_filter(x, sr, _atempo_chain(factor), keep_length=False)


def _atempo_chain(f: float) -> str:
    parts = []  # atempo accepts 0.5-100 per instance
    while f < 0.5:
        parts.append("atempo=0.5")
        f /= 0.5
    parts.append(f"atempo={f:.5f}")
    return ",".join(parts)


def pitch_shift(x: np.ndarray, sr: int, semitones: float, algorithm: str = "atempo") -> np.ndarray:
    """Shift pitch, keeping the duration (speed change followed by the inverse tempo change)."""
    if semitones == 0:
        return x
    f = 2 ** (semitones / 12)
    if algorithm == "rubberband" and ffmpeg_has_filter("rubberband"):
        return ffmpeg_filter(x, sr, f"rubberband=pitch={f:.5f}:pitchq=quality", keep_length=False)
    return tempo(speed(x, sr, f), sr, 1 / f, "atempo")


class Speed(Transform):
    """Kaldi-style speed perturbation."""
    changes_length = True

    def __init__(self, factor=[0.9, 0.95, 1.05, 1.1], p: float = 1.0):
        super().__init__(p)
        self.factor = factor

    def process(self, x, ctx):
        f = ctx.draw(self.factor)
        ctx.log("speed", f)
        return speed(x, ctx.sr, f)


class Tempo(Transform):
    """Tempo change at constant pitch. ``algorithm``: "atempo" (WSOLA), "rubberband", or "mixed" with
    ``p_rubberband`` (rubberband sounds cleaner on speech; WSOLA leaves its own artefacts, which is also useful)."""
    changes_length = True

    def __init__(self, factor=(0.9, 1.12), algorithm: str = "atempo", p_rubberband: float = 0.6, p: float = 1.0):
        super().__init__(p)
        self.factor, self.algorithm, self.p_rubberband = factor, algorithm, p_rubberband

    def process(self, x, ctx):
        f = round(ctx.draw(self.factor), 3)
        alg = self.algorithm
        if alg == "mixed":
            alg = "rubberband" if ctx.chance(self.p_rubberband) else "atempo"
        ctx.log("tempo", {"factor": f, "alg": alg})
        return tempo(x, ctx.sr, f, alg)


class PitchShift(Transform):
    changes_length = True  # off by a few samples

    def __init__(self, semitones=(-2.0, 2.0), algorithm: str = "atempo", p: float = 1.0):
        super().__init__(p)
        self.semitones, self.algorithm = semitones, algorithm

    def process(self, x, ctx):
        st = round(ctx.draw(self.semitones), 2)
        ctx.log("pitch_st", st)
        return pitch_shift(x, ctx.sr, st, self.algorithm)


class Pad(Transform):
    """Leading / trailing silence (seconds). Used instead of a circular shift, which would cut words."""
    changes_length = True

    def __init__(self, lead=(0.05, 0.6), trail=(0.05, 0.6), p: float = 1.0):
        super().__init__(p)
        self.lead, self.trail = lead, trail

    def process(self, x, ctx):
        a, b = int(ctx.draw(self.lead) * ctx.sr), int(ctx.draw(self.trail) * ctx.sr)
        ctx.log("pad_s", [a / ctx.sr, b / ctx.sr])
        return np.concatenate([np.zeros(a, np.float32), x, np.zeros(b, np.float32)])


class JitterWarp(Transform):
    """Adaptive jitter buffer of a VoIP / VoLTE receiver: on late or bunched packets it stretches or squeezes
    short pieces of decoded audio. 1-4 pieces of 120-450 ms, each played at x0.75-1.30 and crossfaded in.
    Nothing is removed."""
    changes_length = True

    def __init__(self, events=(1, 4), length_s=(0.12, 0.45), factor=(0.75, 1.30), p: float = 1.0):
        super().__init__(p)
        self.events, self.length_s, self.factor = events, length_s, factor

    def process(self, x, ctx: Context):
        sr, n = ctx.sr, len(x)
        if n < sr:
            return x
        k = int(ctx.rng.integers(self.events[0], self.events[1] + 1))
        cuts = sorted(int(c) for c in ctx.rng.integers(int(0.2 * sr), n - int(0.5 * sr), size=k))
        out, prev, events = [], 0, []
        for c in cuts:
            if c < prev:
                continue
            L = int(ctx.draw(self.length_s) * sr)
            seg = x[c:c + L]
            if len(seg) < int(0.1 * sr):
                continue
            f = ctx.draw(self.factor)
            w = tempo(seg, sr, f).copy()
            fade = min(int(0.01 * sr), len(w) // 4, len(seg))
            if fade:
                ramp = np.linspace(0, 1, fade, dtype=np.float32)
                w[:fade] = w[:fade] * ramp + seg[:fade] * (1 - ramp)
            out += [x[prev:c], w]
            prev = c + L
            events.append([c / sr, L / sr, f])
        out.append(x[prev:])
        ctx.log("jitter_warp", events)
        return np.concatenate(out).astype(np.float32)
