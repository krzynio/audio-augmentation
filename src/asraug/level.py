"""Level and dynamics: gain, loudness normalisation, AGC / compander, clipping."""
from __future__ import annotations

import numpy as np

from .core import Context, Transform
from .dsp import active_rms, db2lin


class Gain(Transform):
    def __init__(self, db=(-8.0, 8.0), p: float = 1.0):
        super().__init__(p)
        self.db = db

    def process(self, x, ctx):
        g = ctx.draw(self.db)
        ctx.log("gain_db", g)
        return x * db2lin(g)


class Normalize(Transform):
    """Set the speech-active level (see :func:`asraug.dsp.active_rms`) to ``target_dbfs``, then limit peaks."""

    def __init__(self, target_dbfs=(-32.0, -18.0), peak: float = 0.99, p: float = 1.0):
        super().__init__(p)
        self.target_dbfs = target_dbfs
        self.peak = peak

    def process(self, x, ctx):
        t = ctx.draw(self.target_dbfs)
        ctx.log("level_dbfs", t)
        return normalize(x, t, self.peak, ctx.sr)


def normalize(x: np.ndarray, target_dbfs: float, peak: float = 0.99, sr: int = 16000) -> np.ndarray:
    y = x / (active_rms(x, sr) + 1e-9) * db2lin(target_dbfs)
    m = float(np.max(np.abs(y))) if len(y) else 0.0
    return y / m * peak if m > peak else y


class PeakLimit(Transform):
    """Scale down so that the peak is at most ``peak`` (no-op for quieter audio)."""

    def __init__(self, peak: float = 0.99, p: float = 1.0):
        super().__init__(p)
        self.peak = peak

    def process(self, x, ctx):
        m = float(np.max(np.abs(x))) if len(x) else 0.0
        return x / m * self.peak if m > self.peak else x


class HardClip(Transform):
    """Clip a given fraction of the samples (overdriven handset mic or ADC). The signal is first scaled to a 0.9
    peak, so the result does not depend on the input level."""

    def __init__(self, fraction=(0.002, 0.02), p: float = 1.0):
        super().__init__(p)
        self.fraction = fraction

    def process(self, x, ctx):
        frac = ctx.draw(self.fraction)
        ctx.log("clip_frac", frac)
        return hard_clip(x, frac)


def hard_clip(x: np.ndarray, frac: float) -> np.ndarray:
    x = x / (np.max(np.abs(x)) + 1e-9) * 0.9
    thr = float(np.quantile(np.abs(x), 1 - frac))
    return np.clip(x, -thr, thr)


def compand(x: np.ndarray, sr: int, points, attack: float, decay: float, gain_db: float = 0.0,
            initial_db: float = -30.0, delay: float = 0.0, hop_ms: float = 1.0) -> np.ndarray:
    """Feed-forward compander in the style of sox / ffmpeg ``compand``.

    ``points`` is the static transfer curve as (input dB, output dB) pairs. The level detector follows the peak
    amplitude with separate attack and decay time constants (seconds) at ``hop_ms`` resolution; ``delay`` (seconds)
    applies the gain that early, as a look-ahead.
    """
    hop = max(1, int(sr * hop_ms / 1000))
    n = len(x)
    nfr = int(np.ceil(n / hop))
    fr = np.abs(np.pad(x, (0, nfr * hop - n))).reshape(nfr, hop).max(axis=1)
    ka = 1 - np.exp(-hop / (sr * max(attack, 1e-4)))
    kd = 1 - np.exp(-hop / (sr * max(decay, 1e-4)))
    env = np.empty(nfr)
    e = db2lin(initial_db)
    for i, v in enumerate(fr):
        e += (v - e) * (ka if v > e else kd)
        env[i] = e
    pin, pout = np.array(points, dtype=float).T
    lvl = 20 * np.log10(np.maximum(env, 1e-6))
    g_db = np.interp(lvl, pin, pout) - lvl + gain_db
    shift = int(round(delay * sr / hop))
    if shift:
        g_db = np.concatenate([g_db[shift:], np.repeat(g_db[-1:], shift)])
    g = np.interp(np.arange(n), np.arange(nfr) * hop + hop / 2, 10 ** (g_db / 20))
    return (x * g).astype(np.float32)


class Compand(Transform):
    """Handset / network AGC: randomised around torchaudio's "phone recording" compand recipe."""

    def __init__(self, attack=(0.005, 0.03), decay=(0.03, 0.15), knee_db=(-12.0, -6.0), gain_db=(-2.0, 4.0),
                 p: float = 1.0):
        super().__init__(p)
        self.attack, self.decay, self.knee_db, self.gain_db = attack, decay, knee_db, gain_db

    def process(self, x, ctx: Context):
        att, dec = ctx.draw(self.attack), ctx.draw(self.decay)
        knee, gain = ctx.draw(self.knee_db), ctx.draw(self.gain_db)
        pts = [(-80, -80), (-60, -60), (-30, -10 + knee / 4), (-20, -8 + knee / 6), (-5, -8), (-2, -8), (0, -8)]
        ctx.log("agc", {"attack": att, "decay": dec, "knee_db": knee, "gain_db": gain})
        return compand(x, ctx.sr, pts, att, dec, gain, -30.0, att)
