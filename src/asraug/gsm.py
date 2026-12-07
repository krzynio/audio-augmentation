"""A measured GSM voice path: a mobile phone talking to a GSM modem through a real network.

The frequency response, the level curve of the network's expander / noise gate and the idle-noise spectrum were
measured in a closed loop (test signals played through phone -> network -> modem and back), then the simulation
was calibrated until ASR error rates on simulated and real loop recordings matched. Only those curves ship with the
package (``asraug/data/gsm_*.json``), no recordings.

Directions:
  p2m  phone -> network -> modem: the caller's voice as a GSM-modem based call recorder or voice bot hears it
  m2p  modem -> network -> phone: what the person on the mobile hears

Stages, each randomised around the measurement:
  frequency response    measured per direction, smoothed, plus a random +-2 dB tilt
  expander / gate       measured input -> output level curve (quiet frames down 11-24 dB) with a slow opening
                        time that clips speech onsets after silence; this is what eats short quiet words
  AMR-NB                real codec (sox / opencore), mostly 12.2 kbit/s, 1-2 radio legs with A-law in between
  frame loss            rare, bursty, concealed by the AMR decoder itself (frame quality bit Q=0)
  spectral gate         the far end's noise suppression (time-frequency expander)
  background            m2p: analogue path noise around -54 dB; p2m: digital zeros in pauses
"""
from __future__ import annotations

import functools
import json
import os
from importlib import resources

import numpy as np
import soundfile as sf
from scipy import signal

from .codecs import CodecUnavailable, Scratch, _run, _sox_has_amr, alaw_decode, alaw_encode
from .core import Context, Transform
from .dsp import fit_len, resample

SR = 16000
_AMR_FRAME_BYTES = {0: 13, 1: 14, 2: 16, 3: 18, 4: 20, 5: 21, 6: 27, 7: 32, 8: 6, 15: 1}


@functools.cache
def _channel(d: str) -> dict:
    c = json.loads(resources.files("asraug").joinpath(f"data/gsm_{d}.json").read_text())
    lc = np.array(c["level_curve"])
    return {"f": np.array(c["freq_hz"]), "h": np.array(c["H_db"]), "lin": lc[:, 0], "lout": lc[:, 1],
            "noise": np.array(c["noise_spec_db"])}


def _eq(x, d, rng):
    c = _channel(d)
    f, h = c["f"], c["h"] + rng.uniform(-2, 2) * (c["f"] - 1500) / 2500
    taps = signal.firwin2(255, f / (SR / 2), 10 ** (np.clip(h, -60, 12) / 20))
    return signal.fftconvolve(x, taps, mode="same")


def _frames_db(x, fr):
    n = len(x) // fr
    return 10 * np.log10(np.mean(x[:n * fr].reshape(n, fr) ** 2, 1) + 1e-12)


def _expander(x, d, rng, strength=1.0, attack_ms=None, gate_zero=None, sr=SR):
    """Downward expander following the measured level curve (levels relative to the active speech level).
    Opens slowly (clipped onsets), closes fast. ``gate_zero``: frames below this relative level become digital
    zeros, as the modem delivers them in pauses."""
    c = _channel(d)
    fr = sr // 100
    e = _frames_db(x, fr)
    if len(e) < 3:
        return x
    act = e > e.max() - 35
    rel = e - 10 * np.log10(np.mean(10 ** (e[act] / 10)))
    out = np.interp(rel, c["lin"], c["lout"], left=np.nan, right=np.nan)
    slope_lo = (c["lout"][1] - c["lout"][0]) / (c["lin"][1] - c["lin"][0])
    lo = rel < c["lin"][0]
    out[lo] = c["lout"][0] + (rel[lo] - c["lin"][0]) * slope_lo
    hi = np.isnan(out)
    out[hi] = rel[hi]
    gain = np.minimum(out - rel, 0) * strength
    a_ms = attack_ms if attack_ms is not None else rng.uniform(20, 80)
    ka, kr = np.exp(-10 / a_ms), np.exp(-10 / 15)
    g = np.empty_like(gain)
    s = gain[0]
    for i, v in enumerate(gain):
        k = ka if v > s else kr
        s = k * s + (1 - k) * v
        g[i] = s
    gl = np.repeat(10 ** (g / 20), fr)
    gl = np.concatenate([gl, np.full(len(x) - len(gl), gl[-1])])
    gl = signal.lfilter([0.2], [1, -0.8], gl)
    y = x * gl
    if gate_zero is not None:
        z = np.repeat((rel + g) < gate_zero, fr)
        z = np.concatenate([z, np.full(len(x) - len(z), z[-1])])
        y[z] = 0.0
    return y


def _spectral_gate(x, slope, thr_db, floor_db, sr=SR):
    """Phone-style noise suppression: a per-bin expander relative to the typical speech level in that bin; cells
    more than ``thr_db`` below it drop to ``floor_db``. In the loop measurement the path pulled quiet frames down in
    all bands (1.2-3.6 kHz by 8-12 dB) and removed about 8-9% of time-frequency cells."""
    nf, hop = (512, 128) if sr == SR else (256, 64)
    _, _, Z = signal.stft(x, sr, nperseg=nf, noverlap=nf - hop)
    P = 10 * np.log10(np.abs(Z) ** 2 + 1e-14)
    Ps = signal.convolve2d(P, np.ones((3, 3)) / 9, mode="same", boundary="symm")
    fe = 10 * np.log10(np.mean(np.abs(Z) ** 2, 0) + 1e-14)
    act = fe > fe.max() - 35
    if act.sum() < 3:
        return x
    rel = np.minimum(Ps - np.median(Ps[:, act], axis=1, keepdims=True), 0)
    g = np.where(rel < thr_db, floor_db, (slope - 1) * rel)
    g = signal.lfilter([0.5], [1, -0.5], np.maximum(g, floor_db), axis=1)
    _, y = signal.istft(Z * 10 ** (g / 20), sr, nperseg=nf, noverlap=nf - hop)
    return fit_len(y, len(x))


def _shaped_noise(rng, n, d):
    c = _channel(d)
    w = np.fft.rfft(rng.normal(size=n))
    fr = np.fft.rfftfreq(n, 1 / SR)
    y = np.fft.irfft(w * 10 ** (np.interp(fr, c["f"], c["noise"] - c["noise"].max()) / 20), n)
    return y / (np.sqrt(np.mean(y ** 2)) + 1e-12)


def _gilbert(rng, n, p_loss, burst):
    if p_loss <= 0:
        return np.zeros(n, bool)
    p_bg = 1 / burst
    p_gb = p_loss * p_bg / max(1e-6, 1 - p_loss)
    m = np.zeros(n, bool)
    bad = False
    for i in range(n):
        bad = rng.random() < (1 - p_bg if bad else p_gb)
        m[i] = bad
    return m


def amr_with_loss(x8: np.ndarray, mode: int, lost: np.ndarray | None) -> np.ndarray:
    """AMR-NB round-trip at 8 kHz through sox. Frames flagged in ``lost`` get the quality bit cleared, so the
    decoder's own concealment handles them, as on a real radio link."""
    if not _sox_has_amr():
        raise CodecUnavailable("sox without AMR-NB support (install libsox-fmt-all / opencore-amr)")
    src, enc = Scratch.path(".wav"), Scratch.path(".amr-nb")
    try:
        sf.write(src, np.clip(x8, -1, 1), 8000, subtype="PCM_16")
        _run(["sox", "-q", src, "-C", str(mode), "-t", "amr-nb", enc])
        if lost is not None and lost.any():
            with open(enc, "rb") as fh:
                b = bytearray(fh.read())
            i, k = 6, 0  # skip the "#!AMR\n" header
            while i < len(b):
                ft = (b[i] >> 3) & 15
                if k < len(lost) and lost[k]:
                    b[i] &= ~0x04
                i += _AMR_FRAME_BYTES.get(ft, 1)
                k += 1
            with open(enc, "wb") as fh:
                fh.write(bytes(b))
        out = _run(["sox", "-q", "-t", "amr-nb", enc, "-t", "raw", "-e", "floating-point", "-b", "32", "-c", "1",
                    "-r", "8000", "-"])
    finally:
        for p in (src, enc):
            try:
                os.remove(p)
            except FileNotFoundError:
                pass
    return fit_len(np.frombuffer(out, dtype=np.float32).astype(np.float64), len(x8))


def _amr_legs(x8, rng, mode, p_loss, legs):
    """One or two AMR-NB radio legs with A-law in the core between them (tandem coding)."""
    y = amr_with_loss(x8, mode, _gilbert(rng, len(x8) // 160 + 1, p_loss, rng.uniform(1.5, 4)))
    for _ in range(legs - 1):
        pk = np.abs(y).max() + 1e-9
        y = alaw_decode(alaw_encode(y / pk)).astype(np.float64) * pk
        y = amr_with_loss(y, mode if rng.random() < 0.5 else int(rng.choice([4, 5, 6, 7])),
                          _gilbert(rng, len(y) // 160 + 1, p_loss, rng.uniform(1.5, 4)))
    return y


def gsm_sim(x: np.ndarray, direction: str, rng: np.random.Generator, **kw) -> tuple[np.ndarray, dict]:
    """x: mono float at 16 kHz. Returns (y at 16 kHz, same length; meta). Keyword overrides: strength, attack_ms,
    amr_mode, legs, p_loss, ng=(slope, thr_db, floor_db), bb_scale, zero_db."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    x = x / (np.abs(x).max() + 1e-9) * 0.5
    m2p = direction == "m2p"
    strength = kw.get("strength", rng.uniform(0.6, 1.2) if m2p else rng.uniform(0.35, 0.85))
    slow = rng.random() < (0.2 if m2p else 0.35)
    attack = kw.get("attack_ms", rng.uniform(30, 150 if m2p else 220) if slow else rng.uniform(3, 12))
    mode = kw.get("amr_mode", 7 if rng.random() < 0.75 else int(rng.choice([2, 3, 4, 5, 6])))
    legs = kw.get("legs", 2 if m2p or rng.random() < 0.45 else 1)
    p_loss = kw.get("p_loss", rng.uniform(0.005, 0.03) if rng.random() < 0.25 else 0.0)
    if m2p:
        ng = kw.get("ng", (rng.uniform(1.35, 1.6), rng.uniform(-14, -6), rng.uniform(-30, -22)))
        strength *= kw.get("bb_scale", 0.5)
    else:
        ng = kw.get("ng", (rng.uniform(1.15, 1.35), rng.uniform(-16, -10), rng.uniform(-26, -18)))
        strength *= kw.get("bb_scale", 0.3)
    zero_db = None
    if not m2p:
        y = _expander(_eq(x, "p2m", rng), "p2m", rng, strength, attack)
        y8 = _amr_legs(signal.resample_poly(y, 1, 2), rng, mode, p_loss, legs)
        y8 = _spectral_gate(y8, *ng, sr=8000)
        zero_db = kw.get("zero_db", rng.uniform(-60, -48) if rng.random() < 0.8 else None)
        y8 = _expander(y8, "p2m", rng, 0.0, 10, gate_zero=zero_db, sr=8000)
        y = signal.resample_poly(y8, 2, 1)
    else:
        y8 = _amr_legs(signal.resample_poly(x, 1, 2), rng, mode, p_loss, legs)
        y = _spectral_gate(_eq(signal.resample_poly(y8, 2, 1), "m2p", rng), *ng)
        y = _expander(y, "m2p", rng, strength, attack)
        e = _frames_db(y, 160)
        ref = 10 * np.log10(np.mean(10 ** (e[e > e.max() - 35] / 10)) + 1e-12)
        y = y + _shaped_noise(rng, len(y), "m2p") * 10 ** ((ref + rng.uniform(-58, -50)) / 20)
    y = fit_len(y, n) * 10 ** (rng.normal(0, 3.2) / 20)
    y = y / (np.abs(y).max() + 1e-9) * rng.uniform(0.3, 0.9)
    meta = {"direction": direction, "amr_mode": mode, "legs": legs, "p_loss": p_loss, "attack_ms": attack,
            "expander": strength, "gate": list(ng), "zero_db": zero_db}
    return y.astype(np.float32), meta


class GSMChannel(Transform):
    """The measured GSM path as a transform. ``direction``: "p2m", "m2p" or a list to choose from."""

    def __init__(self, direction=["p2m", "m2p"], p: float = 1.0, **overrides):
        super().__init__(p)
        self.direction, self.overrides = direction, overrides

    def process(self, x, ctx: Context):
        d = ctx.draw(self.direction)
        y, meta = gsm_sim(resample(x, ctx.sr, SR), d, ctx.rng, **self.overrides)
        ctx.log("gsm", meta)
        return fit_len(resample(y, SR, ctx.sr), len(x))
