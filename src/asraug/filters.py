"""Spectral shaping: telephone band limits, handset microphone colouration, shaped narrowband channel,
over-aggressive noise suppression."""
from __future__ import annotations

import numpy as np
from scipy import signal

from .core import Context, Transform
from .dsp import butter, fit_len, peaking_eq


def bandlimit(x: np.ndarray, sr: int, rng: np.random.Generator, band: str = "nb", calibrated: bool = False):
    """Telephone band edges. Returns (audio, (low Hz, high Hz)).

    nb: 250-350 / 3200-3500 Hz, 4th-order band-pass. wb: 50-120 / 6500-7200 Hz.
    calibrated nb: a gentle 2nd-order high-pass at 120-250 Hz (sometimes 250-330) and a steep 6th-order low-pass
    at 3200-3600 Hz. Real narrowband calls measured this way keep most of 100-300 Hz; the textbook 300 Hz
    band-pass removes too much low end.
    """
    if band == "nb" and calibrated:
        lo = rng.uniform(120, 250) if rng.random() < 0.7 else rng.uniform(250, 330)
        hi = rng.uniform(3200, 3600)
        y = butter(butter(x, sr, 2, lo, "hp"), sr, 6, hi, "lp")
        return y, (round(lo), round(hi))
    lo, hi = (rng.uniform(50, 120), rng.uniform(6500, 7200)) if band == "wb" else \
        (rng.uniform(250, 350), rng.uniform(3200, 3500))
    return butter(x, sr, 4, (lo, hi), "bandpass"), (round(lo), round(hi))


class BandLimit(Transform):
    def __init__(self, band: str = "nb", calibrated: bool = False, p: float = 1.0):
        super().__init__(p)
        if band not in ("nb", "wb"):
            raise ValueError("band must be 'nb' or 'wb'")
        self.band, self.calibrated = band, calibrated

    def process(self, x, ctx):
        y, edges = bandlimit(x, ctx.sr, ctx.rng, self.band, self.calibrated)
        ctx.log("band_hz", edges)
        return y


def handset_eq(x: np.ndarray, sr: int, rng: np.random.Generator, calibrated: bool = False) -> np.ndarray:
    """Random handset / headset microphone response: high-pass, a presence peak or dip at 1-3.2 kHz and, half of
    the time, a low-mid bump or dip at 300-900 Hz."""
    hp, presence = ((70, 200), (-6, 4)) if calibrated else ((80, 250), (-2, 8))
    y = butter(x, sr, 2, rng.uniform(*hp), "hp")
    y = peaking_eq(y, sr, rng.uniform(1000, 3200), rng.uniform(*presence), rng.uniform(0.7, 2.0))
    if rng.random() < 0.5:
        y = peaking_eq(y, sr, rng.uniform(300, 900), rng.uniform(-6, 4), rng.uniform(0.7, 1.5))
    return y


class HandsetEQ(Transform):
    def __init__(self, calibrated: bool = False, p: float = 1.0):
        super().__init__(p)
        self.calibrated = calibrated

    def process(self, x, ctx):
        ctx.log("handset_eq", True)
        return handset_eq(x, ctx.sr, ctx.rng, self.calibrated)


class ShapedNarrowband(Transform):
    """A dull narrowband line: FIR-shaped response with a soft high-pass at 40-130 Hz, a low-pass at 3.5-3.8 kHz
    and the 0.8-3.4 kHz region pressed down by up to ~10 dB (``severity`` 0 = mild, 1 = strong).

    Fitted to G.711 recordings from a SIP provider in which 1-2 kHz sat ~15 dB and 2-3 kHz ~19-22 dB below
    100-500 Hz. Follow it with ``Codec("g711a")`` or ``Codec("g711u")`` to complete the channel.
    """

    def __init__(self, severity=(0.0, 1.0), p: float = 1.0):
        super().__init__(p)
        self.severity = severity

    def process(self, x, ctx: Context):
        r, sr = ctx.rng, ctx.sr
        sev = ctx.draw(self.severity)
        hp, lp = r.uniform(40, 130), min(r.uniform(3500, 3800), sr / 2 * 0.92)
        a8 = r.uniform(2, 6) + 4 * sev
        a15 = r.uniform(0, 4) + 5 * sev
        a25 = r.uniform(0, 5) + 5 * sev
        a34 = r.uniform(-1, 2) + 3 * sev
        f = np.array([0, hp * .5, hp, 300, 800, 1500, 2500, 3400, lp, min(lp * 1.08, sr / 2 * 0.99), sr / 2])
        g = np.array([-60, -30, -3, 0, -a8, -a15, -a25, -a34, -a34 - 3, -60, -80])
        h = signal.firwin2(511, f, 10 ** (g / 20), fs=sr)
        ctx.log("shaped_nb", {"severity": sev, "hp": hp, "lp": lp})
        return signal.fftconvolve(x, h, mode="same").astype(np.float32)


def noise_suppression_artifacts(x: np.ndarray, sr: int, over: float, floor: float) -> np.ndarray:
    """Spectral subtraction pushed too hard (noise estimate from the quietest 15% of frames). Gives the
    'underwater' musical noise and soft word endings eaten by the gate that phones and networks produce."""
    nper = 512 if sr >= 16000 else 256
    _, _, Z = signal.stft(x, sr, nperseg=nper, noverlap=nper * 3 // 4)
    mag, ph = np.abs(Z), np.angle(Z)
    e = (mag ** 2).mean(axis=0)
    quiet = e <= np.percentile(e, 15)
    noise = np.median(mag[:, quiet], axis=1, keepdims=True) if quiet.any() else 0.0
    gain = np.maximum(1 - over * (noise / (mag + 1e-9)) ** 2, floor)
    _, y = signal.istft(gain * mag * np.exp(1j * ph), sr, nperseg=nper, noverlap=nper * 3 // 4)
    return fit_len(y.astype(np.float32), len(x))


class NoiseSuppression(Transform):
    """Over-aggressive handset / network noise suppression: over-subtraction 1.5-4, spectral floor 0.02-0.12."""

    def __init__(self, over=(1.5, 4.0), floor=(0.02, 0.12), p: float = 1.0):
        super().__init__(p)
        self.over, self.floor = over, floor

    def process(self, x, ctx):
        o, f = ctx.draw(self.over), ctx.draw(self.floor)
        ctx.log("noise_suppression", {"over": o, "floor": f})
        return noise_suppression_artifacts(x, ctx.sr, o, f)
