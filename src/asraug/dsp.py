"""Small numeric helpers shared by the transforms. Everything works on mono float32 numpy arrays."""
from __future__ import annotations

import numpy as np
from scipy import signal


def db2lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def lin2db(x: float) -> float:
    return float(20.0 * np.log10(max(x, 1e-12)))


def rms(x: np.ndarray) -> float:
    if len(x) == 0:
        return 0.0
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-12))


def active_rms(x: np.ndarray, sr: int = 16000, frame_ms: float = 20.0, top: float = 0.5) -> float:
    """RMS over the loudest ``top`` fraction of frames: a cheap estimate of the speech-active level.

    Plain RMS is dominated by pauses, so SNRs set against it drift with the amount of silence in the clip.
    """
    n = int(sr * frame_ms / 1000)
    if len(x) < n or n == 0:
        return rms(x)
    fr = x[: len(x) // n * n].reshape(-1, n).astype(np.float64)
    e = np.sqrt(np.mean(fr ** 2, axis=1) + 1e-12)
    e = np.sort(e)[::-1][: max(1, int(len(e) * top))]
    return float(np.sqrt(np.mean(e ** 2)))


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32, copy=False)
    g = np.gcd(int(sr_in), int(sr_out))
    return signal.resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def fit_len(x: np.ndarray, n: int) -> np.ndarray:
    """Trim or zero-pad to exactly ``n`` samples."""
    if len(x) >= n:
        return x[:n]
    return np.pad(x, (0, n - len(x)))


def peak_normalize(x: np.ndarray, peak: float = 0.95) -> np.ndarray:
    """Scale down (never up) so that max |x| <= peak."""
    m = float(np.max(np.abs(x))) if len(x) else 0.0
    return x / max(1.0, m / peak) if m > 0 else x


def to_mono_f32(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim == 2:  # (samples, channels) or (channels, samples): average the shorter axis
        x = x.mean(axis=0 if x.shape[0] < x.shape[1] else 1)
    if x.dtype.kind in "iu":
        x = x.astype(np.float32) / float(np.iinfo(x.dtype).max)
    return np.ascontiguousarray(x, dtype=np.float32)


def peaking_eq(x: np.ndarray, sr: int, f0: float, gain_db: float, q: float) -> np.ndarray:
    """RBJ cookbook peaking biquad."""
    a = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2 * q)
    b = [1 + alpha * a, -2 * np.cos(w0), 1 - alpha * a]
    den = [1 + alpha / a, -2 * np.cos(w0), 1 - alpha / a]
    return signal.lfilter(b, den, x).astype(np.float32)


def butter(x: np.ndarray, sr: int, order: int, freq, kind: str) -> np.ndarray:
    nyq = sr / 2
    if np.isscalar(freq):
        if freq >= nyq * 0.999:
            return x.astype(np.float32, copy=False)
    else:
        lo, hi = freq
        if hi >= nyq * 0.999:  # band edge above Nyquist: degrade to a high-pass
            return butter(x, sr, order, lo, "hp")
    sos = signal.butter(order, freq, kind, fs=sr, output="sos")
    return signal.sosfilt(sos, x).astype(np.float32)


def crossfade_into(x: np.ndarray, y: np.ndarray, start: int, ramp: int) -> np.ndarray:
    """Return x with x[start:start+len(y)] replaced by y, linear crossfades of ``ramp`` samples at both ends."""
    out = x.copy()
    n = len(y)
    w = np.ones(n, np.float32)
    ramp = min(ramp, n // 2)
    if ramp:
        w[:ramp] = np.linspace(0, 1, ramp)
        w[-ramp:] = np.linspace(1, 0, ramp)
    out[start:start + n] = x[start:start + n] * (1 - w) + y * w
    return out
