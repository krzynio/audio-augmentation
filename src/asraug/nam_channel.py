"""Neural Amp Modeler (NAM) as a channel model.

NAM learns a black-box audio transfer function from input / output pairs. Two models ship with the package, trained
on speech played through the same real GSM loop as :mod:`asraug.gsm` (clean SpokesBiz utterances in, the recording
after the network out, 16 kHz):

  nam_gsm_p2m   phone -> network -> modem
  nam_gsm_m2p   modem -> network -> phone

Measured against the real loop, NAM output is too *easy*: ASR error rates on it are clearly below those on real GSM
recordings, while :class:`~asraug.gsm.GSMChannel` lands close to them (see the README). The models capture the
average colouration and dynamics, but not the codec errors, frame loss and gating that cost the most words. Use NAM
as one more source of channel variety, not as a replacement for the simulator.

Your own ``.nam`` file (any sample rate, e.g. a guitar-amp capture) works too.

Needs the optional dependencies: ``pip install "asraug[nam]"`` (torch + neural-amp-modeler).
"""
from __future__ import annotations

import functools
import json
from importlib import resources
from pathlib import Path

import numpy as np

from .core import Context, Transform
from .dsp import fit_len, resample

BUILTIN = {"gsm_p2m": "nam_gsm_p2m.nam", "gsm_m2p": "nam_gsm_m2p.nam"}


@functools.lru_cache(maxsize=8)
def load_nam(model: str):
    """Load a NAM model by built-in name or path. Returns (torch module, sample rate)."""
    try:
        from nam.models import init_from_nam
    except ImportError as e:
        raise ImportError('NAMChannel needs torch and neural-amp-modeler: pip install "asraug[nam]"') from e
    if model in BUILTIN:
        cfg = json.loads(resources.files("asraug").joinpath("data/" + BUILTIN[model]).read_text())
    else:
        cfg = json.loads(Path(model).read_text())
    sr = int(cfg.get("sample_rate") or 48000)
    if cfg.get("architecture") == "SlimmableContainer":  # several widths in one file: take the largest
        cfg = cfg["config"]["submodels"][-1]["model"]
    return init_from_nam(cfg).eval(), sr


def nam_process(x: np.ndarray, sr: int, model: str = "gsm_p2m") -> np.ndarray:
    import torch

    net, msr = load_nam(model)
    xin = resample(x, sr, msr)
    with torch.no_grad():
        y = net(torch.from_numpy(np.ascontiguousarray(xin, dtype=np.float32)), pad_start=True).numpy()
    return fit_len(resample(np.clip(y, -1, 1).astype(np.float32), msr, sr), len(x))


class NAMChannel(Transform):
    """Run audio through a NAM model. ``model``: "gsm_p2m", "gsm_m2p", a list to choose from, or a .nam path.

    NAM models are level dependent (they learn compression and gating). ``input_dbfs`` (a value or range) sets the
    speech-active input level first; the default None feeds the audio as it is, which is how the built-in models
    were evaluated.
    """

    def __init__(self, model=["gsm_p2m", "gsm_m2p"], input_dbfs=None, p: float = 1.0):
        super().__init__(p)
        self.model, self.input_dbfs = model, input_dbfs

    def process(self, x, ctx: Context):
        from .level import normalize

        m = ctx.draw(self.model)
        lvl = None if self.input_dbfs is None else ctx.draw(self.input_dbfs)
        ctx.log("nam", {"model": m if m in BUILTIN else Path(m).stem, "input_dbfs": lvl})
        if lvl is not None:
            x = normalize(x, lvl, 0.99, ctx.sr)
        return nam_process(x, ctx.sr, m)
