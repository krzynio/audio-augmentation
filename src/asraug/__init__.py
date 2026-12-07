"""asraug: audio augmentation for speech recognition, with a full telephone-channel simulator."""
from __future__ import annotations

from .banks import AudioBank, Resources, load_audio, musan, split_of
from .codecs import CODECS, available_codecs, codec_roundtrip
from .core import (
    Choice,
    Compose,
    Context,
    Dist,
    Identity,
    Lambda,
    LogNormal,
    LogUniform,
    OneOf,
    SomeOf,
    Transform,
    Uniform,
    draw,
)
from .filters import BandLimit, HandsetEQ, NoiseSuppression, ShapedNarrowband
from .gsm import GSMChannel, gsm_sim
from .level import Compand, Gain, HardClip, Normalize, PeakLimit
from .nam_channel import NAMChannel
from .network import Codec, CodecChain, PacketLoss, QualityDips
from .noise import AddBabble, AddNoise, Crackle, Crosstalk, LineNoise, Reverb, RingbackLeadIn
from .telephony import (
    PRESETS,
    PROFILES,
    TelephonyChannel,
    TelephonyConfig,
    shaped_narrowband_g711,
    shaped_narrowband_mixed,
)
from .timing import JitterWarp, Pad, PitchShift, Speed, Tempo

__version__ = "0.1.0"

#: every name accepted by :func:`get_pipeline`
PIPELINES = (*PRESETS, "shaped_nb", "shaped_nb_mixed", "gsm", "gsm_p2m", "gsm_m2p", "nam_gsm", "nam_gsm_p2m",
             "nam_gsm_m2p")


def get_pipeline(name: str, resources: Resources | None = None, **overrides) -> Transform:
    """A ready-made pipeline by name.

    TelephonyChannel presets (``channel``, ``v1``, ``diabiz``, ``v5``, ``v6``) accept TelephonyConfig field overrides;
    ``shaped_nb`` / ``shaped_nb_mixed`` are the dull-line G.711 channels; ``gsm``, ``gsm_p2m``, ``gsm_m2p`` the
    measured GSM path (keyword overrides go to :func:`gsm_sim`); ``nam_gsm*`` the NAM models of the same path
    (needs the ``nam`` extra).
    """
    if name in PRESETS:
        return TelephonyChannel.from_preset(name, resources, **overrides)
    if name == "shaped_nb":
        return shaped_narrowband_g711()
    if name == "shaped_nb_mixed":
        return shaped_narrowband_mixed()
    if name in ("gsm", "gsm_p2m", "gsm_m2p"):
        direction = ["p2m", "m2p"] if name == "gsm" else name[4:]
        return GSMChannel(direction, **overrides)
    if name in ("nam_gsm", "nam_gsm_p2m", "nam_gsm_m2p"):
        model = ["gsm_p2m", "gsm_m2p"] if name == "nam_gsm" else name[4:]
        return NAMChannel(model, **overrides)
    raise ValueError(f"unknown pipeline {name!r}; known: {', '.join(PIPELINES)}")


__all__ = [n for n in dir() if not n.startswith("_")]
