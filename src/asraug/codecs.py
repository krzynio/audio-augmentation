"""Speech codec round-trips: encode + decode, returning audio at the input rate and length.

G.711 (A-law / mu-law) is done in numpy with the reference quantizer (Sun / ITU g711.c), so it costs no
subprocess. Decoding is bit-exact with ffmpeg; ffmpeg's encoder rounds to the nearest level instead of truncating,
so about 1% of samples land one quantization step apart.

Everything else goes through ffmpeg, AMR-NB through sox (opencore-amr).

Why sox for AMR-NB: ffmpeg's native AMR decoder drops DTX / NO_DATA frames, which shortens the decoded audio
by up to a third (pauses vanish, sometimes speech onsets too). sox decodes those frames as comfort noise and keeps
the timing.
"""
from __future__ import annotations

import functools
import os
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass

import numpy as np
import soundfile as sf

from .dsp import fit_len, resample

# ---------------------------------------------------------------------------------- G.711 in numpy

_SEG_AEND = np.array([0x1F, 0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF])
_SEG_UEND = np.array([0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF, 0x1FFF])


def _to_pcm16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 32768.0), -32768, 32767).astype(np.int32)


def alaw_encode(x: np.ndarray) -> np.ndarray:
    """float [-1, 1] -> A-law bytes (uint8)."""
    pcm = _to_pcm16(x) >> 3
    mask = np.where(pcm >= 0, 0xD5, 0x55)
    pcm = np.where(pcm >= 0, pcm, -pcm - 1)
    seg = np.searchsorted(_SEG_AEND, pcm, side="left")
    shift = np.where(seg < 2, 1, seg)
    aval = (np.minimum(seg, 7) << 4) | ((pcm >> np.minimum(shift, 7)) & 0xF)
    aval = np.where(seg >= 8, 0x7F, aval)
    return (aval ^ mask).astype(np.uint8)


def alaw_decode(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.int32) ^ 0x55
    t = (a & 0x0F) << 4
    seg = (a & 0x70) >> 4
    t = np.where(seg == 0, t + 8, t + 0x108)
    t = np.where(seg > 1, t << np.maximum(seg - 1, 0), t)
    t = np.where(a & 0x80, t, -t)
    return (t / 32768.0).astype(np.float32)


def ulaw_encode(x: np.ndarray) -> np.ndarray:
    """float [-1, 1] -> mu-law bytes (uint8)."""
    pcm = _to_pcm16(x) >> 2
    mask = np.where(pcm < 0, 0x7F, 0xFF)
    pcm = np.minimum(np.abs(pcm), 8159) + (0x84 >> 2)
    seg = np.searchsorted(_SEG_UEND, pcm, side="left")
    uval = (np.minimum(seg, 7) << 4) | ((pcm >> (np.minimum(seg, 7) + 1)) & 0xF)
    uval = np.where(seg >= 8, 0x7F, uval)
    return (uval ^ mask).astype(np.uint8)


def ulaw_decode(u: np.ndarray) -> np.ndarray:
    u = ~u.astype(np.int32) & 0xFF
    t = ((u & 0x0F) << 3) + 0x84
    t = t << ((u & 0x70) >> 4)
    t = np.where(u & 0x80, 0x84 - t, t - 0x84)
    return (t / 32768.0).astype(np.float32)


# ---------------------------------------------------------------------------------- external tools


class Scratch:
    """Per-process scratch directory, in RAM (/dev/shm) when available."""
    _dir: str | None = None

    @classmethod
    def path(cls, suffix: str) -> str:
        if cls._dir is None or not os.path.isdir(cls._dir):
            shared = os.environ.get("ASRAUG_TMPDIR")
            if shared and os.path.isdir(shared):
                cls._dir = shared
            else:
                base = "/dev/shm" if os.path.isdir("/dev/shm") else None
                cls._dir = tempfile.mkdtemp(prefix="asraug_", dir=base)
        return os.path.join(cls._dir, f"{os.getpid()}_{uuid.uuid4().hex}{suffix}")

    @classmethod
    def cleanup(cls) -> None:
        if cls._dir and os.path.isdir(cls._dir) and cls._dir != os.environ.get("ASRAUG_TMPDIR"):
            shutil.rmtree(cls._dir, ignore_errors=True)
        cls._dir = None


def _run(cmd, data: bytes | None = None) -> bytes:
    try:
        return subprocess.run(cmd, input=data, check=True, capture_output=True).stdout
    except FileNotFoundError as e:
        raise CodecUnavailable(f"{cmd[0]} is not installed") from e
    except subprocess.CalledProcessError as e:
        raise CodecError(f"{' '.join(cmd[:3])}...: {e.stderr.decode(errors='replace')[-400:]}") from e


class CodecError(RuntimeError):
    pass


class CodecUnavailable(CodecError):
    pass


@functools.cache
def _ffmpeg_encoders() -> frozenset:
    try:
        out = _run(["ffmpeg", "-hide_banner", "-encoders"]).decode()
    except CodecError:
        return frozenset()
    return frozenset(line.split()[1] for line in out.splitlines() if line.startswith(" A"))


@functools.cache
def _sox_has_amr() -> bool:
    try:
        out = _run(["sox", "-h"]).decode()
    except CodecError:
        return False
    return "amr-nb" in out


@functools.cache
def ffmpeg_has_filter(name: str) -> bool:
    try:
        out = _run(["ffmpeg", "-hide_banner", "-filters"]).decode()
    except CodecError:
        return False
    return any(len(p := line.split()) > 1 and p[1] == name for line in out.splitlines())


def ffmpeg_filter(x: np.ndarray, sr: int, af: str, keep_length: bool = True) -> np.ndarray:
    """Run an ffmpeg audio filter graph over x."""
    out = _run(["ffmpeg", "-v", "error", "-nostdin", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
                "-af", af, "-f", "f32le", "-ar", str(sr), "-ac", "1", "pipe:1"], x.astype(np.float32).tobytes())
    y = np.frombuffer(out, dtype=np.float32).copy()
    return fit_len(y, len(x)) if keep_length else y


# ---------------------------------------------------------------------------------- codec registry


@dataclass(frozen=True)
class CodecSpec:
    name: str
    sr: int                  # native sample rate
    description: str
    backend: str             # "numpy" | "ffmpeg" | "sox"
    encoder: str | None = None  # ffmpeg encoder name, for availability checks


CODECS = {
    "g711a": CodecSpec("g711a", 8000, "G.711 A-law, 64 kbit/s (PSTN core in Europe)", "numpy"),
    "g711u": CodecSpec("g711u", 8000, "G.711 mu-law, 64 kbit/s (North America / Japan)", "numpy"),
    "amr_nb": CodecSpec("amr_nb", 8000, "AMR-NB, 4.75-12.2 kbit/s, opt = mode 0-7", "sox"),
    "gsm_fr": CodecSpec("gsm_fr", 8000, "GSM 06.10 full rate, 13 kbit/s", "ffmpeg", "libgsm"),
    "gsm_ms": CodecSpec("gsm_ms", 8000, "GSM 06.10 in WAV (WAV49), common call-recorder format", "ffmpeg", "libgsm_ms"),
    "g726": CodecSpec("g726", 8000, "G.726 ADPCM (DECT), opt = 16/24/32/40 kbit/s", "ffmpeg", "g726"),
    "g722": CodecSpec("g722", 16000, "G.722 wideband (HD voice), 64 kbit/s", "ffmpeg", "g722"),
    "g723_1": CodecSpec("g723_1", 8000, "G.723.1, 6.3 kbit/s", "ffmpeg", "g723_1"),
    "opus": CodecSpec("opus", 16000, "Opus VoIP, opt = (rate, kbit/s)", "ffmpeg", "libopus"),
    "speex": CodecSpec("speex", 8000, "Speex NB, opt = CBR quality 0-10", "ffmpeg", "libspeex"),
    "mp3": CodecSpec("mp3", 8000, "MP3 at 8 kHz, opt = kbit/s (call-recording storage)", "ffmpeg", "libmp3lame"),
}

AMR_MODES_KBPS = [4.75, 5.15, 5.9, 6.7, 7.4, 7.95, 10.2, 12.2]


def available_codecs() -> dict[str, bool]:
    enc = _ffmpeg_encoders()
    out = {}
    for name, spec in CODECS.items():
        if spec.backend == "numpy":
            out[name] = True
        elif spec.backend == "sox":
            out[name] = _sox_has_amr()
        else:
            out[name] = spec.encoder in enc
    return out


def is_available(codec: str) -> bool:
    return available_codecs().get(codec, False)


def codec_label(codec: str, opt=None) -> str:
    if opt is None:
        return codec
    if isinstance(opt, (tuple, list)):
        return f"{codec}@{opt[0] // 1000}k/{opt[1]}kbps"
    return f"{codec}@{opt}"


def _native_sr(codec: str, opt) -> int:
    if codec == "opus" and opt is not None:
        return int(opt[0])
    return CODECS[codec].sr


def _ffmpeg_args(codec: str, opt):
    """(encoder args, container extension, decoder input args)"""
    if codec == "gsm_fr":
        return ["-c:a", "libgsm"], "gsm", []
    if codec == "gsm_ms":
        return ["-c:a", "libgsm_ms"], "wav", []
    if codec == "g726":
        return ["-c:a", "g726", "-b:a", f"{opt or 32}k"], "wav", []
    if codec == "g722":
        return ["-c:a", "g722"], "wav", []
    if codec == "g723_1":
        return ["-c:a", "g723_1", "-b:a", "6.3k", "-f", "g723_1"], "g723_1", ["-f", "g723_1"]
    if codec == "opus":
        _, kbps = opt or (16000, 16)
        return ["-c:a", "libopus", "-b:a", f"{kbps}k", "-application", "voip", "-vbr", "on"], "ogg", []
    if codec == "speex":
        # ffmpeg's native speex decoder breaks on a channel-layout change; use libspeex for decoding too
        return ["-c:a", "libspeex", "-cbr_quality", str(5 if opt is None else opt)], "ogg", ["-c:a", "libspeex"]
    if codec == "mp3":
        return ["-c:a", "libmp3lame", "-b:a", f"{opt or 16}k"], "mp3", []
    raise ValueError(f"unknown codec {codec!r}; known: {sorted(CODECS)}")


def codec_roundtrip(x: np.ndarray, sr: int, codec: str, opt=None) -> np.ndarray:
    """Encode and decode ``x`` (mono float32 at ``sr``) with ``codec``. Output has the input's rate and length.

    ``opt`` is codec specific: AMR-NB mode 0-7, G.726 kbit/s, Speex quality, MP3 kbit/s, Opus ``(rate, kbit/s)``.
    """
    if codec not in CODECS:
        raise ValueError(f"unknown codec {codec!r}; known: {sorted(CODECS)}")
    csr = _native_sr(codec, opt)
    xin = np.clip(resample(x, sr, csr), -1.0, 1.0)
    n_in = len(xin)

    if codec == "g711a":
        y = alaw_decode(alaw_encode(xin))
    elif codec == "g711u":
        y = ulaw_decode(ulaw_encode(xin))
    else:
        xin = np.pad(xin, (0, (-n_in) % 960))  # whole frames for every codec (G.723.1: 240, AMR/GSM: 160)
        src, enc = Scratch.path(".wav"), None
        sf.write(src, xin, csr, subtype="PCM_16")
        try:
            if codec == "amr_nb":
                if not _sox_has_amr():
                    raise CodecUnavailable("sox without AMR-NB support (install libsox-fmt-all / opencore-amr)")
                enc = Scratch.path(".amr-nb")
                _run(["sox", "-q", src, "-C", str(7 if opt is None else int(opt)), enc])
                out = _run(["sox", "-q", enc, "-t", "raw", "-e", "floating-point", "-b", "32", "-c", "1",
                            "-r", str(csr), "-"])
            else:
                if CODECS[codec].encoder not in _ffmpeg_encoders():
                    raise CodecUnavailable(f"ffmpeg has no {CODECS[codec].encoder} encoder")
                eargs, ext, dargs = _ffmpeg_args(codec, opt)
                enc = Scratch.path("." + ext)
                _run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", src, "-ar", str(csr), "-ac", "1", *eargs, enc])
                out = _run(["ffmpeg", "-v", "error", "-nostdin", *dargs, "-i", enc, "-ac", "1", "-ar", str(csr),
                            "-f", "f32le", "pipe:1"])
        finally:
            for p in (src, enc):
                if p:
                    try:
                        os.remove(p)
                    except FileNotFoundError:
                        pass
        y = np.frombuffer(out, dtype=np.float32).copy()
    y = fit_len(y, n_in)
    return fit_len(resample(y, csr, sr), len(x)).astype(np.float32)
