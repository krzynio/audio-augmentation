"""Telephone channel simulation for ASR training data.

:class:`TelephonyChannel` turns clean 16 kHz speech into something that sounds like a recorded phone call::

  speech
   -> generic ASR perturbation   speed / tempo / pitch, lead & trail padding, ringback lead-in  (training only)
   -> acoustic scene             room reverb (speakerphone), background noise or babble at an SNR, handset mic EQ,
                                 over-aggressive noise suppression
   -> talker / device            gain, AGC compander, rare clipping
   -> network                    NB 300-3400 Hz or WB 50-7000 Hz band, 1-3 codec hops picked from a weighted set of
                                 call profiles (AMR-NB, GSM-FR, G.711, G.726, G.722, Opus, Speex, G.723.1),
                                 bursty frame loss + concealment, short quality dips, jitter-buffer warping
   -> line                       hiss, mains hum, GSM buzz
   -> recording                  storage codec of the call recorder (MP3 8 kHz, GSM 6.10 WAV, A-law)
   -> output                     level normalisation and peak limiting, same rate as the input

Every decision is written to the returned ``meta`` dict, so a manifest row records exactly what was done.

The guiding rule is *augment acoustics, never content*: frame-loss bursts are capped (160 ms by default) so no
word disappears, padding replaces circular shifts, babble stays at least 10 dB under the talker. A transcript that
no longer matches its audio teaches the model to hallucinate or to delete.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .banks import Resources
from .codecs import codec_label, codec_roundtrip
from .core import Choice, Compose, Context, OneOf, Transform
from .dsp import active_rms, db2lin, peak_normalize, resample
from .filters import ShapedNarrowband, bandlimit, handset_eq, noise_suppression_artifacts
from .level import compand, hard_clip, normalize
from .network import Codec, PacketLoss, conceal, frames, gilbert_elliott_mask, quality_dips
from .noise import (
    Crosstalk,
    add_at_snr,
    apply_rir,
    babble,
    call_tone,
    colored_noise,
    gsm_buzz,
    mains_hum,
    synthetic_rir,
)
from .timing import JitterWarp, pitch_shift, speed, tempo

SR = 16000

# ------------------------------------------------------------------------------------------ profiles

#: (weight, name). Default weights describe a European call-centre mix: mostly mobile, PSTN core in A-law.
PROFILES = {
    "mobile_amr": 0.30,       # AMR-NB on the radio leg -> A-law in the core
    "mobile_gsm_fr": 0.07,    # legacy GSM-FR / weak 2G -> A-law
    "landline_pstn": 0.14,    # G.711 end to end
    "voip_opus": 0.12,        # softphone / app, Opus NB or WB
    "voip_g711": 0.10,        # SIP trunk, G.711, with packet loss
    "hd_voice_g722": 0.08,    # wideband G.722
    "dect_g726": 0.05,        # cordless DECT handset (G.726 ADPCM) -> A-law
    "voip_lowrate": 0.04,     # Speex / G.723.1 low-bitrate VoIP
    "mobile_to_voip": 0.10,   # AMR-NB -> A-law -> Opus (tandem transcoding)
}

#: AMR-NB mode probabilities (modes 0-7 = 4.75 ... 12.2 kbit/s); live networks run 12.2 most of the time.
AMR_MODE_WEIGHTS = (0.04, 0.04, 0.06, 0.08, 0.10, 0.10, 0.18, 0.40)


def codec_chain(profile: str, rng: np.random.Generator, p_alaw: float = 0.85):
    """Returns (wideband?, [(codec, opt), ...]) for a call profile."""
    g711 = "g711a" if rng.random() < p_alaw else "g711u"
    amr = int(rng.choice(8, p=np.array(AMR_MODE_WEIGHTS) / sum(AMR_MODE_WEIGHTS)))
    if profile == "mobile_amr":
        return False, [("amr_nb", amr), (g711, None)]
    if profile == "mobile_gsm_fr":
        return False, [("gsm_fr", None), (g711, None)]
    if profile in ("landline_pstn", "voip_g711"):
        return False, [(g711, None)]
    if profile == "voip_opus":
        wb = rng.random() < 0.5
        kbps = int(rng.choice([8, 10, 12, 16, 20, 24])) if wb else int(rng.choice([6, 8, 10, 12, 16]))
        return wb, [("opus", (16000 if wb else 8000, kbps))]
    if profile == "hd_voice_g722":
        return True, [("g722", None)]
    if profile == "dect_g726":
        return False, [("g726", int(rng.choice([24, 32, 32, 40]))), (g711, None)]
    if profile == "voip_lowrate":
        return False, [("speex", int(rng.integers(3, 8)))] if rng.random() < 0.6 else [("g723_1", None)]
    if profile == "mobile_to_voip":
        return False, [("amr_nb", amr), (g711, None), ("opus", (8000, int(rng.choice([8, 12, 16]))))]
    raise ValueError(f"unknown profile {profile!r}; known: {sorted(PROFILES)}")


def sample_profile(rng: np.random.Generator, weights: dict | None = None) -> str:
    w = weights or PROFILES
    names = list(w)
    p = np.array([w[k] for k in names], float)
    return names[int(rng.choice(len(names), p=p / p.sum()))]


# -------------------------------------------------------------------------------------------- config


@dataclass
class TelephonyConfig:
    """Probabilities and ranges of every stage. Presets: :data:`PRESETS`."""
    # generic ASR perturbation (training data only)
    generic_asr: bool = False
    generic_strength: float = 1.0
    rate_match: tuple | None = None   # (median, sigma, lo, hi, p): pitch-preserving speed-up, see below
    faster_only: bool = False         # speed / tempo only upwards (x1.0-1.15)
    p_ringback: float = 0.0           # ringback-tone lead-in
    p_crosstalk: float = 0.0          # quiet second voice / echo, not in the transcript
    p_passthrough: float = 0.0        # clips that only get the generic stage (a clean condition)
    # acoustic scene
    p_reverb: float = 0.12
    p_noise: float = 0.65
    snr_db: tuple = (5.0, 30.0)
    p_babble: float = 0.2             # share of the noisy clips that get babble instead of noise
    p_handset_eq: float = 0.8
    p_noise_suppression: float = 0.0
    # talker / device
    gain_db: tuple = (-8.0, 8.0)
    p_compand: float = 0.4
    p_clip: float = 0.04
    # network
    profiles: dict = field(default_factory=lambda: dict(PROFILES))
    calibrated_band: bool = False     # gentler NB high-pass, duller presence (closer to measured real calls)
    p_loss: float = 0.45
    max_burst_frames: int = 8         # 160 ms: the longest contiguous loss; keeps every word partly audible
    p_dip: float = 0.3
    p_jitter_warp: float = 0.0
    # line and recording
    p_line_noise: float = 0.35
    p_recording_codec: float = 0.45
    out_level_dbfs: tuple = (-32.0, -18.0)

    def replace(self, **kw) -> TelephonyConfig:
        return replace(self, **kw)


PRESETS = {
    # channel only: for building noisy test sets (no speed / padding, so timings stay comparable)
    "channel": TelephonyConfig(),
    # the original training recipe
    "v1": TelephonyConfig(generic_asr=True),
    # calibrated on DiaBiz call-centre measurements: read / TTS speech is ~1.28x slower than spontaneous calls,
    # more low end and a duller presence region, less noise (measured SNR median 18-23 dB), louder output
    "diabiz": TelephonyConfig(generic_asr=True, calibrated_band=True, p_noise=0.55, snr_db=(8.0, 35.0),
                              out_level_dbfs=(-24.0, -12.0), rate_match=(1.28, 0.15, 0.9, 1.6, 0.85),
                              p_passthrough=0.2),
    # v1 + crosstalk / echo + ringback lead-ins (crosstalk later turned out harmful, see Crosstalk)
    "v5": TelephonyConfig(generic_asr=True, p_crosstalk=0.2, p_ringback=0.06),
    # recommended: ringback lead-ins, speed changes only upwards (callers speak faster than read speech), jitter
    # buffer warping, over-aggressive noise suppression; no crosstalk
    "v6": TelephonyConfig(generic_asr=True, p_ringback=0.06, faster_only=True, p_noise_suppression=0.2,
                          p_jitter_warp=0.25),
}


# ------------------------------------------------------------------------------------------- channel


class TelephonyChannel(Transform):
    """The full call simulation. Works internally at 16 kHz; output has the input's sample rate.

    ``profile`` pins the network profile (e.g. keep one per speaker side of a dialogue); otherwise it is drawn
    from ``cfg.profiles``. Output length changes when the generic stage, ringback, crosstalk or jitter warping is
    on (``changes_length``).
    """

    def __init__(self, cfg: TelephonyConfig | str = "v6", resources: Resources | None = None,
                 profile: str | None = None, p: float = 1.0):
        super().__init__(p)
        self.cfg = PRESETS[cfg] if isinstance(cfg, str) else cfg
        self.res = resources or Resources()
        self.profile = profile

    @property
    def changes_length(self):
        c = self.cfg
        return bool(c.generic_asr or c.p_ringback or c.p_crosstalk or c.p_jitter_warp)

    @classmethod
    def from_preset(cls, name: str = "v6", resources: Resources | None = None, **overrides) -> TelephonyChannel:
        return cls(PRESETS[name].replace(**overrides), resources)

    def process(self, x, ctx: Context):
        sr_in = ctx.sr
        ctx.sr = SR
        try:
            y = self._simulate(resample(x, sr_in, SR), ctx)
        finally:
            ctx.sr = sr_in
        return resample(y, SR, sr_in)

    # the stages, in order -------------------------------------------------------------------------

    def _simulate(self, x, ctx: Context):
        cfg, rng, res = self.cfg, ctx.rng, self.res
        x = x - np.mean(x)
        x = x / (active_rms(x) + 1e-9) * db2lin(-26)

        if cfg.generic_asr:
            x = self._generic(x, ctx)
        if cfg.p_crosstalk and res.babble and ctx.chance(cfg.p_crosstalk):
            x = Crosstalk(res.babble).process(x, ctx)
        if cfg.p_passthrough and ctx.chance(cfg.p_passthrough):
            ctx.log("profile", "clean")
            return normalize(x, ctx.draw(cfg.out_level_dbfs))
        n = len(x)

        # acoustic scene
        if ctx.chance(cfg.p_reverb):
            late = rng.uniform(0, 12)
            if res.rir:
                rir, name = res.rir.file(rng)
            else:
                rt = rng.uniform(0.15, 0.6)
                rir, name = synthetic_rir(rng, SR, rt), f"synthetic_rt60={rt:.2f}"
            x = apply_rir(x, rir, SR, late)
            ctx.log("reverb", {"rir": name, "late_atten_db": late})
        if ctx.chance(cfg.p_noise):
            snr = ctx.draw(cfg.snr_db)
            noise = None
            if res.babble and ctx.chance(cfg.p_babble):
                k = int(rng.integers(4, 9))
                noise, src, snr = babble(rng, res.babble, n, k), f"babble{k}", max(snr, 10.0)
            elif res.noise and rng.random() < 0.85:
                noise, src = res.noise.segment(rng, n)
            if noise is None:
                src = str(rng.choice(["white", "pink", "brown"]))
                noise = colored_noise(rng, n, src)
            x = add_at_snr(x, noise, snr)
            ctx.log("noise", {"src": src, "snr_db": snr})
        if ctx.chance(cfg.p_handset_eq):
            x = handset_eq(x, SR, rng, cfg.calibrated_band)
            ctx.log("handset_eq", True)
        if ctx.chance(cfg.p_noise_suppression):
            over, floor = rng.uniform(1.5, 4.0), rng.uniform(0.02, 0.12)
            x = noise_suppression_artifacts(x, SR, over, floor)
            ctx.log("noise_suppression", {"over": over, "floor": floor})

        # talker / device level
        g = ctx.draw(cfg.gain_db)
        x = x * db2lin(g)
        ctx.log("gain_db", g)
        if ctx.chance(cfg.p_compand):
            att, dec, knee, cg = rng.uniform(0.005, 0.03), rng.uniform(0.03, 0.15), rng.uniform(-12, -6), \
                rng.uniform(-2, 4)
            pts = [(-80, -80), (-60, -60), (-30, -10 + knee / 4), (-20, -8 + knee / 6), (-5, -8), (-2, -8), (0, -8)]
            x = compand(x, SR, pts, att, dec, cg, -30.0, att)
            ctx.log("agc", {"attack": att, "decay": dec, "knee_db": knee, "gain_db": cg})
        if ctx.chance(cfg.p_clip):
            frac = rng.uniform(0.002, 0.02)
            x = hard_clip(x, frac)
            ctx.log("clip_frac", frac)

        # network
        profile = self.profile or sample_profile(rng, cfg.profiles)
        wb, chain = codec_chain(profile, rng)
        band = "wb" if wb else "nb"
        x, edges = bandlimit(x, SR, rng, band, cfg.calibrated_band)
        ctx.log("profile", profile)
        ctx.log("band", {"band": band, "hz": edges})
        x = peak_normalize(x, 0.95)
        for c, opt in chain:
            x = codec_roundtrip(x, SR, c, opt)
        ctx.log("codecs", [codec_label(c, o) for c, o in chain])

        lost = np.zeros(frames(n, SR), bool)
        if ctx.chance(cfg.p_loss):
            u = rng.random()
            rate = rng.uniform(0.005, 0.02) if u < 0.6 else rng.uniform(0.02, 0.06) if u < 0.9 else \
                rng.uniform(0.06, 0.12)
            lost = gilbert_elliott_mask(rng, len(lost), rate, rng.uniform(1.0, 3.0), cfg.max_burst_frames)
        if n > SR and ctx.chance(cfg.p_dip):
            x, lost = quality_dips(x, ctx, lost, max_burst=cfg.max_burst_frames)
        if lost.any():
            mode = Choice(["repeat", "zero", "noise"], [0.6, 0.25, 0.15]).sample(rng)
            x = conceal(x, SR, lost, mode, rng)
            ctx.log("loss", {"rate": float(lost.mean()), "plc": mode})
        if ctx.chance(cfg.p_jitter_warp):
            x = JitterWarp().process(x, ctx)
            n = len(x)

        # line impairments
        if ctx.chance(cfg.p_line_noise):
            kind = Choice(["hiss", "hum", "gsm_buzz"], [0.6, 0.25, 0.15]).sample(rng)
            if kind == "hiss":
                ln, lvl = colored_noise(rng, n, "white"), rng.uniform(-60, -42)
            elif kind == "hum":
                ln, lvl = mains_hum(n, rng), rng.uniform(-55, -40)
            else:
                ln, lvl = gsm_buzz(n), rng.uniform(-52, -38)
            x, _ = bandlimit(x + ln * db2lin(lvl), SR, rng, band, cfg.calibrated_band)
            ctx.log("line", {"kind": kind, "dbfs": lvl})

        # recording / storage codec
        if ctx.chance(cfg.p_recording_codec):
            c, opt = [("mp3", int(rng.choice([16, 24, 32]))), ("gsm_ms", None), ("g711a", None)][
                int(rng.choice(3, p=[0.5, 0.25, 0.25]))]
            x = codec_roundtrip(peak_normalize(x, 0.95), SR, c, opt)
            ctx.log("recording", codec_label(c, opt))

        lvl = ctx.draw(cfg.out_level_dbfs)
        ctx.log("level_dbfs", lvl)
        return normalize(x, lvl)

    def _generic(self, x, ctx: Context):
        """Label-safe perturbations in the Kaldi / torchaudio tradition."""
        cfg, rng, s = self.cfg, ctx.rng, self.cfg.generic_strength
        if cfg.faster_only:
            r = rng.random()
            if r < 0.15 * s:
                f = float(rng.choice([1.05, 1.1]))
                x = speed(x, SR, f)
                ctx.log("speed", f)
            elif r < 0.45 * s:
                f = round(float(rng.uniform(1.0, 1.15)), 3)
                x = tempo(x, SR, f)
                ctx.log("tempo", f)
        elif cfg.rate_match is not None:
            # speaking-rate matching: speed most clips up without changing pitch (factor ~ lognormal);
            # a rare small speed perturbation is kept for voice variety
            median, sigma, lo, hi, p = cfg.rate_match
            f_speed = 1.0
            if rng.random() < 0.15:
                f_speed = float(rng.choice([0.95, 1.05]))
                x = speed(x, SR, f_speed)
                ctx.log("speed", f_speed)
            if rng.random() < p:
                f = round(float(np.clip(np.exp(rng.normal(np.log(median), sigma)), lo, hi)) / f_speed, 3)
                alg = "rubberband" if rng.random() < 0.6 else "atempo"
                x = tempo(x, SR, f, alg)
                ctx.log("tempo", {"factor": f, "alg": alg})
        else:
            r = rng.random()
            if r < 0.25 * s:
                f = float(rng.choice([0.9, 0.95, 1.05, 1.1]))
                x = speed(x, SR, f)
                ctx.log("speed", f)
            elif r < 0.35 * s:
                f = round(float(rng.uniform(0.9, 1.12)), 3)
                x = tempo(x, SR, f)
                ctx.log("tempo", f)
        if rng.random() < 0.12 * s:
            st = round(float(rng.uniform(-2, 2)), 2)
            x = pitch_shift(x, SR, st)
            ctx.log("pitch_st", st)
        lead, trail = int(rng.uniform(0.05, 0.6) * SR), int(rng.uniform(0.05, 0.6) * SR)
        head = np.zeros(lead, np.float32)
        if cfg.p_ringback and ctx.chance(cfg.p_ringback):
            tone = call_tone(int(rng.uniform(1.5, 5.0) * SR), rng, "ringback") * db2lin(-26 + rng.uniform(-15, -3))
            head = np.concatenate([tone, head])
            ctx.log("ringback_s", len(tone) / SR)
        ctx.log("pad_s", [len(head) / SR, trail / SR])
        return np.concatenate([head, x, np.zeros(trail, np.float32)])


# ----------------------------------------------------------------------- shaped narrowband channels


def shaped_narrowband_g711(p_mulaw: float = 0.45, p_alaw: float = 0.45) -> Transform:
    """Dull narrowband line (see :class:`ShapedNarrowband`) at 8 kHz, then G.711 and faint hiss."""
    return Compose([
        ShapedNarrowband(),
        _Peak(0.9),
        OneOf([Codec("g711u"), Codec("g711a"), _Identity()], weights=[p_mulaw, p_alaw, 1 - p_mulaw - p_alaw]),
        _Hiss(),
        _Peak((0.3, 0.9)),
    ])


def shaped_narrowband_mixed() -> Transform:
    """As :func:`shaped_narrowband_g711`, then a mix of further codecs and occasional frame loss
    (AMR-NB, GSM 6.10, G.726, Speex, Opus 8 kHz, AMR -> G.726)."""
    return Compose([
        shaped_narrowband_g711(),
        OneOf([
            Codec("amr_nb", Choice(range(8), [.06, .06, .08, .10, .12, .12, .18, .28])),
            Codec("gsm_ms"),
            Codec("g726", [24, 32, 40]),
            Codec("speex", list(range(3, 8))),
            Codec("opus", [(8000, 8), (8000, 12), (8000, 16)]),
            _Chain([("amr_nb", list(range(8))), ("g726", 32)]),
            _Identity(),
        ], weights=[.30, .12, .10, .08, .05, .10, .25]),
        PacketLoss(loss_rate=(0.01, 0.05), mean_burst=2.0, max_burst=4, plc="repeat", p=0.2),
        _Peak((0.3, 0.9)),
    ])


class _Identity(Transform):
    def process(self, x, ctx):
        return x


class _Chain(Transform):
    def __init__(self, chain):
        super().__init__()
        self.codecs = [Codec(c, o) for c, o in chain]

    def process(self, x, ctx):
        for c in self.codecs:
            x = c.process(x, ctx)
        return x


class _Hiss(Transform):
    def process(self, x, ctx):
        return x + ctx.rng.normal(0, db2lin(ctx.rng.uniform(-70, -55)), len(x)).astype(np.float32)


class _Peak(Transform):
    def __init__(self, peak):
        super().__init__()
        self.peak = peak

    def process(self, x, ctx):
        return x / (np.max(np.abs(x)) + 1e-9) * ctx.draw(self.peak)
