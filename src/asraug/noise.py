"""Additive signals: background noise, babble, reverberation, line noise, call-progress tones, crosstalk."""
from __future__ import annotations

import numpy as np
from scipy import signal

from .banks import AudioBank
from .core import Transform
from .dsp import active_rms, butter, db2lin, rms

# ------------------------------------------------------------------------------------------ helpers


def colored_noise(rng: np.random.Generator, n: int, kind: str = "white", sr: int = 16000) -> np.ndarray:
    """Unit-RMS white / pink (1/f) / brown (1/f^2) noise."""
    w = rng.standard_normal(n).astype(np.float32)
    if kind != "white":
        f = np.fft.rfftfreq(n, 1 / sr)
        f[0] = f[1] if n > 1 else 1.0
        spec = np.fft.rfft(w)
        spec /= np.sqrt(f) if kind == "pink" else f
        w = np.fft.irfft(spec, n).astype(np.float32)
    return w / (rms(w) + 1e-9)


def add_at_snr(x: np.ndarray, noise: np.ndarray, snr_db: float, sr: int = 16000) -> np.ndarray:
    """Mix noise so that speech-active level / noise RMS = snr_db."""
    p_n = rms(noise)
    if p_n < 1e-9:
        return x
    return (x + noise * (active_rms(x, sr) / p_n) / db2lin(snr_db)).astype(np.float32)


def babble(rng: np.random.Generator, bank: AudioBank, n: int, k: int) -> np.ndarray | None:
    acc = np.zeros(n, np.float32)
    got = 0
    for _ in range(k):
        y, _ = bank.segment(rng, n)
        if y is not None:
            acc += y / (rms(y) + 1e-9)
            got += 1
    return acc if got else None


def synthetic_rir(rng: np.random.Generator, sr: int, rt60: float, drr_db: float = 3.0) -> np.ndarray:
    """Exponentially decaying noise tail behind a direct-path impulse. Rough, but a fair stand-in when no
    measured or simulated RIRs are at hand."""
    n = int(sr * min(1.2 * rt60, 1.0))
    t = np.arange(n) / sr
    tail = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    tail[: int(0.002 * sr)] = 0
    tail = butter(tail.astype(np.float32), sr, 1, 4000.0, "lp")  # air and walls absorb highs
    rir = np.zeros(n, np.float32)
    rir[0] = 1.0
    return rir + tail / (np.linalg.norm(tail) + 1e-9) * db2lin(-drr_db)


def apply_rir(x: np.ndarray, rir: np.ndarray, sr: int = 16000, late_atten_db: float = 0.0) -> np.ndarray:
    """Convolve, keeping alignment and the speech-active level.

    The RIR is cut from 1 ms before its direct-path peak and to 600 ms. ``late_atten_db`` attenuates everything
    more than 5 ms after the direct path: a phone held to the mouth has a much higher direct-to-reverberant ratio
    than the far-field positions simulated RIRs are usually made for.
    """
    peak = int(np.argmax(np.abs(rir)))
    rir = rir[max(0, peak - int(0.001 * sr)):][: int(0.6 * sr)].astype(np.float32).copy()
    rir[int(0.006 * sr):] *= db2lin(-late_atten_db)
    rir /= np.linalg.norm(rir) + 1e-9
    y = signal.fftconvolve(x, rir)[: len(x)]
    return (y * (active_rms(x, sr) / (active_rms(y, sr) + 1e-9))).astype(np.float32)


def mains_hum(n: int, rng: np.random.Generator, sr: int = 16000, f0: float = 50.0) -> np.ndarray:
    t = np.arange(n) / sr
    y = sum(rng.uniform(0.2, 1.0) / h * np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 2 * np.pi))
            for h in (1, 2, 3, 5, 7))
    return (y / (rms(y) + 1e-9)).astype(np.float32)


def gsm_buzz(n: int, sr: int = 16000) -> np.ndarray:
    """TDMA burst interference at 217 Hz picked up by nearby audio circuits ("GSM buzz")."""
    t = np.arange(n) / sr
    burst = (np.mod(t * 217, 1.0) < 0.125).astype(np.float32)
    y = butter(burst, sr, 2, (200.0, 3000.0), "bandpass")
    return (y / (rms(y) + 1e-9)).astype(np.float32)


def crackle(n: int, rng: np.random.Generator, density: float, sr: int = 16000) -> np.ndarray:
    """Clicks and short noise bursts (``density`` per second): a bad connector or cable."""
    y = np.zeros(n, np.float32)
    for pos in rng.integers(0, n, size=rng.poisson(density * n / sr)):
        L = int(rng.integers(max(1, sr // 2000), max(2, sr // 200)))
        m = min(L, n - pos)
        y[pos:pos + m] += (rng.standard_normal(m) * rng.uniform(0.3, 1.0)).astype(np.float32)
    return y


def call_tone(n: int, rng: np.random.Generator, kind: str = "ringback", sr: int = 16000, freq: float = 425.0):
    """Call-progress tone (ETSI / CEPT 425 Hz). ringback: 1 s on / 4 s off, busy: 0.5 / 0.5 s. Random cadence
    phase, 20 ms soft edges."""
    on, off = (1.0, 4.0) if kind == "ringback" else (0.5, 0.5)
    t = np.arange(n) / sr + rng.uniform(0, on + off)
    gate = ((t % (on + off)) < on).astype(np.float32)
    ramp = signal.windows.hann(int(0.02 * sr))
    gate = np.convolve(gate, ramp / ramp.sum(), mode="same")
    return (np.sin(2 * np.pi * freq * t) * gate).astype(np.float32)


# --------------------------------------------------------------------------------------- transforms


class AddNoise(Transform):
    """Background noise at a random SNR (relative to the speech-active level).

    With a bank, a random stretch of a random file is used; ``p_synthetic`` of the time (or always, when the bank
    is empty) white / pink / brown noise is used instead.
    """

    def __init__(self, bank: AudioBank | None = None, snr_db=(5.0, 30.0), p_synthetic: float = 0.15,
                 colors=["white", "pink", "brown"], p: float = 1.0):
        super().__init__(p)
        self.bank, self.snr_db, self.p_synthetic, self.colors = bank, snr_db, p_synthetic, colors

    def process(self, x, ctx):
        snr = ctx.draw(self.snr_db)
        noise = None
        if self.bank and not ctx.chance(self.p_synthetic):
            noise, name = self.bank.segment(ctx.rng, len(x))
        if noise is None:
            name = ctx.draw(self.colors)
            noise = colored_noise(ctx.rng, len(x), name, ctx.sr)
        ctx.log("noise", {"src": name, "snr_db": snr})
        return add_at_snr(x, noise, snr, ctx.sr)


class AddBabble(Transform):
    """Several talkers summed into unintelligible babble. The SNR floor keeps it below the target talker, so no
    competing words that are missing from the transcript become audible."""

    def __init__(self, bank: AudioBank, talkers=(4, 8), snr_db=(10.0, 30.0), p: float = 1.0):
        super().__init__(p)
        self.bank, self.talkers, self.snr_db = bank, talkers, snr_db

    def process(self, x, ctx):
        if not self.bank:
            return x
        k = int(ctx.rng.integers(self.talkers[0], self.talkers[1] + 1))
        noise = babble(ctx.rng, self.bank, len(x), k)
        if noise is None:
            return x
        snr = ctx.draw(self.snr_db)
        ctx.log("noise", {"src": f"babble{k}", "snr_db": snr})
        return add_at_snr(x, noise, snr, ctx.sr)


class Reverb(Transform):
    """Room reverberation (speakerphone / hands-free). Uses the RIR bank, or a synthetic RIR when it is empty."""

    def __init__(self, bank: AudioBank | None = None, late_atten_db=(0.0, 12.0), rt60=(0.15, 0.6),
                 p: float = 1.0):
        super().__init__(p)
        self.bank, self.late_atten_db, self.rt60 = bank, late_atten_db, rt60

    def process(self, x, ctx):
        late = ctx.draw(self.late_atten_db)
        if self.bank:
            rir, name = self.bank.file(ctx.rng)
        else:
            rt = ctx.draw(self.rt60)
            rir, name = synthetic_rir(ctx.rng, ctx.sr, rt), f"synthetic_rt60={rt:.2f}"
        ctx.log("reverb", {"rir": name, "late_atten_db": late})
        return apply_rir(x, rir, ctx.sr, late)


class LineNoise(Transform):
    """Analogue line impairments: hiss, mains hum (50 Hz + harmonics), GSM 217 Hz buzz. Levels in dBFS RMS."""

    LEVELS = {"hiss": (-60.0, -42.0), "hum": (-55.0, -40.0), "gsm_buzz": (-52.0, -38.0)}

    def __init__(self, kinds=("hiss", "hum", "gsm_buzz"), weights=(0.6, 0.25, 0.15), levels: dict | None = None,
                 mains_hz: float = 50.0, p: float = 1.0):
        super().__init__(p)
        self.kinds, self.weights, self.mains_hz = tuple(kinds), tuple(weights), mains_hz
        self.levels = {**self.LEVELS, **(levels or {})}

    def process(self, x, ctx):
        from .core import Choice
        kind = Choice(self.kinds, self.weights).sample(ctx.rng)
        n = len(x)
        ln = {"hiss": lambda: colored_noise(ctx.rng, n, "white", ctx.sr),
              "hum": lambda: mains_hum(n, ctx.rng, ctx.sr, self.mains_hz),
              "gsm_buzz": lambda: gsm_buzz(n, ctx.sr)}[kind]()
        lvl = ctx.draw(self.levels[kind])
        ctx.log("line", {"kind": kind, "dbfs": lvl})
        return x + ln * db2lin(lvl)


class Crackle(Transform):
    def __init__(self, density=(20.0, 100.0), level_db=(-12.0, -3.0), p: float = 1.0):
        super().__init__(p)
        self.density, self.level_db = density, level_db

    def process(self, x, ctx):
        d, lvl = ctx.draw(self.density), ctx.draw(self.level_db)
        ctx.log("crackle", {"per_s": d, "rel_db": lvl})
        return x + crackle(len(x), ctx.rng, d, ctx.sr) * rms(x) * db2lin(lvl)


class RingbackLeadIn(Transform):
    """Prepend 1.5-5 s of ringback tone: outbound-call recordings often start while the line is still ringing,
    and the model must learn to output nothing for it."""
    changes_length = True

    def __init__(self, duration_s=(1.5, 5.0), rel_db=(-15.0, -3.0), gap_s=(0.05, 0.6), p: float = 1.0):
        super().__init__(p)
        self.duration_s, self.rel_db, self.gap_s = duration_s, rel_db, gap_s

    def process(self, x, ctx):
        n = int(ctx.draw(self.duration_s) * ctx.sr)
        tone = call_tone(n, ctx.rng, "ringback", ctx.sr) * db2lin(-26 + ctx.draw(self.rel_db))
        gap = np.zeros(int(ctx.draw(self.gap_s) * ctx.sr), np.float32)
        ctx.log("ringback_s", n / ctx.sr)
        return np.concatenate([tone, gap, x])


class Crosstalk(Transform):
    """A quiet second voice that is not in the transcript (echo of the far end, a TV, a colleague), 20-40 dB
    below the talker and phone-band limited; ``p_after`` of the time appended after the last word, otherwise laid
    over a random spot.

    Use with care: in our experiments a 20% rate taught the model to drop quiet *real* speech as well (more
    deletions on long-form audio). Keep ``p`` low and evaluate on long recordings.
    """
    changes_length = True

    def __init__(self, bank: AudioBank, rel_db=(-40.0, -20.0), length_s=(0.8, 2.5), p_after: float = 0.6,
                 p: float = 1.0):
        super().__init__(p)
        self.bank, self.rel_db, self.length_s, self.p_after = bank, rel_db, length_s, p_after

    def process(self, x, ctx):
        if not self.bank:
            return x
        c, name = self.bank.segment(ctx.rng, int(ctx.draw(self.length_s) * ctx.sr))
        if c is None:
            return x
        rel = ctx.draw(self.rel_db)
        c = c - c.mean()
        c = c / (active_rms(c, ctx.sr) + 1e-9) * active_rms(x, ctx.sr) * db2lin(rel)
        c = butter(c, ctx.sr, 2, (300.0, 3400.0), "bandpass")
        if ctx.chance(self.p_after):
            ctx.log("crosstalk", {"where": "after", "src": name, "rel_db": rel})
            gap = np.zeros(int(ctx.rng.uniform(0.1, 0.6) * ctx.sr), np.float32)
            return np.concatenate([x, gap, c, np.zeros(int(0.2 * ctx.sr), np.float32)])
        if len(c) >= len(x):
            return x
        pos = int(ctx.rng.integers(0, len(x) - len(c)))
        y = x.copy()
        y[pos:pos + len(c)] += c
        ctx.log("crosstalk", {"where": "overlay", "src": name, "rel_db": rel})
        return y
