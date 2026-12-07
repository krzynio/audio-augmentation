"""Network path: codec hops, frame loss with concealment, short quality dips."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .codecs import codec_label, codec_roundtrip
from .core import Choice, Context, Dist, Transform
from .dsp import crossfade_into, db2lin, rms
from .noise import crackle

FRAME_MS = 20


def _draw_opt(opt, ctx):
    """Codec options can be tuples themselves (Opus: (rate, kbit/s)), so only lists and Dists are sampled."""
    return ctx.draw(opt) if isinstance(opt, (list, Dist)) else opt


class Codec(Transform):
    """One codec round-trip. ``opt`` may be a value, a list (uniform choice) or a :class:`~asraug.core.Dist`."""

    def __init__(self, codec: str, opt=None, p: float = 1.0):
        super().__init__(p)
        self.codec, self.opt = codec, opt

    def process(self, x, ctx):
        opt = _draw_opt(self.opt, ctx)
        ctx.log("codec", codec_label(self.codec, opt))
        return codec_roundtrip(x, ctx.sr, self.codec, opt)


class CodecChain(Transform):
    """Tandem transcoding: several codecs in a row, e.g. AMR-NB on the radio leg, then A-law in the core."""

    def __init__(self, chain: Sequence[tuple], p: float = 1.0):
        super().__init__(p)
        self.chain = list(chain)

    def process(self, x, ctx):
        labels = []
        for codec, opt in self.chain:
            opt = _draw_opt(opt, ctx)
            x = codec_roundtrip(x, ctx.sr, codec, opt)
            labels.append(codec_label(codec, opt))
        ctx.log("codecs", labels)
        return x


# ------------------------------------------------------------------------------------- frame loss


def gilbert_elliott_mask(rng: np.random.Generator, n_frames: int, loss_rate: float, mean_burst: float,
                         max_burst: int) -> np.ndarray:
    """True = frame lost. Two-state Markov model with the given stationary loss rate and mean burst length;
    bursts are capped at ``max_burst`` frames so that whole words are never deleted."""
    if loss_rate <= 0 or n_frames <= 0:
        return np.zeros(max(n_frames, 0), bool)
    r = 1.0 / max(mean_burst, 1.0)                    # P(bad -> good)
    p = loss_rate * r / max(1e-6, 1 - loss_rate)      # P(good -> bad)
    u = rng.random(n_frames)
    lost = np.zeros(n_frames, bool)
    bad, run = False, 0
    for i in range(n_frames):
        bad = (u[i] > r and run < max_burst) if bad else (u[i] < p)
        run = run + 1 if bad else 0
        lost[i] = bad
    return lost


def conceal(x: np.ndarray, sr: int, lost: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    """Apply frame losses with a simple packet-loss concealment.

    repeat: waveform substitution with progressive attenuation (G.711 Appendix I-like), noise: comfort noise at
    -20 dB of the last good frame, zero: silence. 2 ms crossfades at the frame edges.
    """
    n = int(sr * FRAME_MS / 1000)
    y = x.copy()
    last = np.zeros(n, np.float32)
    k = 0
    for i, is_lost in enumerate(lost):
        s, e = i * n, min(len(x), (i + 1) * n)
        if e <= s:
            break
        if not is_lost:
            if e - s == n:
                last = x[s:e]
            k = 0
            continue
        k += 1
        if mode == "zero":
            y[s:e] = 0
        elif mode == "noise":
            y[s:e] = rng.standard_normal(e - s).astype(np.float32) * rms(last) * 0.1
        else:
            y[s:e] = last[: e - s] * max(0.0, 1.0 - 0.25 * (k - 1))
        fade = min(int(0.002 * sr), e - s)
        if mode != "zero":
            ramp = np.linspace(0, 1, fade, dtype=np.float32)
            y[s:s + fade] = y[s:s + fade] * ramp + x[s:s + fade] * (1 - ramp)
    return y


def frames(n_samples: int, sr: int) -> int:
    return int(np.ceil(n_samples / (sr * FRAME_MS / 1000)))


class PacketLoss(Transform):
    """Bursty frame loss (Gilbert-Elliott) with concealment. Default rates: 60% light (0.5-2%), 30% moderate
    (2-6%), 10% heavy (6-12%)."""

    def __init__(self, loss_rate=Choice([(0.005, 0.02), (0.02, 0.06), (0.06, 0.12)], [0.6, 0.3, 0.1]),
                 mean_burst=(1.0, 3.0), max_burst: int = 8, plc=Choice(["repeat", "zero", "noise"], [0.6, 0.25, 0.15]),
                 p: float = 1.0):
        super().__init__(p)
        self.loss_rate, self.mean_burst, self.max_burst, self.plc = loss_rate, mean_burst, max_burst, plc

    def process(self, x, ctx):
        rate = ctx.draw(ctx.draw(self.loss_rate))  # a Choice of ranges -> a range -> a value
        lost = gilbert_elliott_mask(ctx.rng, frames(len(x), ctx.sr), rate, ctx.draw(self.mean_burst), self.max_burst)
        if not lost.any():
            return x
        mode = ctx.draw(self.plc)
        ctx.log("loss", {"rate": float(lost.mean()), "plc": mode})
        return conceal(x, ctx.sr, lost, mode, ctx.rng)


# ------------------------------------------------------------------------------------ quality dips

LOWRATE = [("amr_nb", 0), ("gsm_fr", None), ("opus", (8000, 6)), ("g723_1", None), ("speex", 2)]


def quality_dips(x: np.ndarray, ctx: Context, lost: np.ndarray | None, count=(1, 2), length_s=(0.3, 1.5),
                 kinds=("burst_loss", "lowrate", "fade", "crackle"), weights=(0.3, 0.35, 0.2, 0.15),
                 max_burst: int = 8):
    """Short stretches of a worse connection. ``lost`` (frame-loss mask) is extended in place for burst_loss;
    pass None to get a fresh mask back. Returns (audio, mask)."""
    sr, n = ctx.sr, len(x)
    x = x.copy()
    lost = np.zeros(frames(n, sr), bool) if lost is None else lost
    fs = sr * FRAME_MS // 1000
    dips = []
    for _ in range(int(ctx.rng.integers(count[0], count[1] + 1))):
        L = min(int(ctx.draw(length_s) * sr), n - 1)
        s = int(ctx.rng.integers(0, max(1, n - L)))
        kind = Choice(kinds, weights).sample(ctx.rng)
        if kind == "burst_loss":
            f0, f1 = s // fs, (s + L) // fs
            lost[f0:f1] |= gilbert_elliott_mask(ctx.rng, f1 - f0, ctx.rng.uniform(0.15, 0.35), 2.0, max_burst)
        elif kind == "lowrate":
            c, opt = LOWRATE[int(ctx.rng.integers(len(LOWRATE)))]
            pad = int(0.05 * sr)
            a, b = max(0, s - pad), min(n, s + L + pad)
            x = crossfade_into(x, codec_roundtrip(x[a:b], sr, c, opt), a, pad)
            kind = f"lowrate:{codec_label(c, opt)}"
        elif kind == "fade":
            g = db2lin(-ctx.rng.uniform(6, 18))
            env = np.full(L, g, np.float32)
            ramp = min(int(0.1 * sr), L // 2)
            env[:ramp] = np.linspace(1, g, ramp)
            env[L - ramp:] = np.linspace(g, 1, ramp)
            x[s:s + L] *= env
        else:
            x[s:s + L] += crackle(L, ctx.rng, 60, sr) * rms(x) * 0.5
        dips.append([kind, s / sr, L / sr])
    ctx.log("dips", dips)
    return x, lost


class QualityDips(Transform):
    """1-2 stretches of 0.3-1.5 s with burst loss, a low-bitrate codec, a fade or crackle."""

    def __init__(self, count=(1, 2), length_s=(0.3, 1.5), max_burst: int = 8, p: float = 1.0):
        super().__init__(p)
        self.count, self.length_s, self.max_burst = count, length_s, max_burst

    def process(self, x, ctx):
        if len(x) <= ctx.sr:
            return x
        y, lost = quality_dips(x, ctx, None, self.count, self.length_s, max_burst=self.max_burst)
        return conceal(y, ctx.sr, lost, "repeat", ctx.rng) if lost.any() else y
