"""Pools of external audio: background noises, room impulse responses, babble / crosstalk speech."""
from __future__ import annotations

import glob
import hashlib
import subprocess
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import soundfile as sf

from .dsp import resample, rms

AUDIO_EXT = (".wav", ".flac", ".ogg", ".mp3", ".opus", ".m4a")


def split_of(path: str, test_frac: float = 0.2) -> str:
    """Deterministic train / test assignment by file name (md5), so benchmark noises never leak into training."""
    h = int(hashlib.md5(Path(path).name.encode()).hexdigest(), 16) % 1000
    return "test" if h < test_frac * 1000 else "train"


def load_audio(path: str, sr: int = 16000) -> np.ndarray:
    """Read any file soundfile can open (falls back to ffmpeg) as mono float32 at ``sr``."""
    try:
        y, fsr = sf.read(str(path), dtype="float32", always_2d=True)
        return resample(y.mean(axis=1), fsr, sr)
    except (sf.LibsndfileError, RuntimeError):
        out = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-ac", "1", "-ar", str(sr),
                              "-f", "f32le", "pipe:1"], check=True, capture_output=True).stdout
        return np.frombuffer(out, dtype=np.float32).copy()


def scan(paths: Iterable[str | Path], ext: tuple = AUDIO_EXT) -> list[str]:
    """Expand files, directories (recursive) and glob patterns into a sorted list of audio files."""
    out = []
    for p in paths:
        p = str(p)
        if any(c in p for c in "*?["):
            out += glob.glob(p, recursive=True)
        elif Path(p).is_dir():
            out += [str(f) for f in Path(p).rglob("*") if f.suffix.lower() in ext]
        elif Path(p).suffix.lower() in (".txt", ".lst"):
            out += [line.strip() for line in open(p) if line.strip()]
        else:
            out.append(p)
    return sorted(set(f for f in out if Path(f).suffix.lower() in ext))


class AudioBank:
    """A lazily read pool of audio files.

    ``split="train"`` / ``"test"`` keeps only files whose name hashes into that split (see :func:`split_of`),
    so the same directory can feed training augmentation and a benchmark without overlap.
    """

    def __init__(self, files: Iterable[str | Path] = (), sr: int = 16000, split: str | None = None,
                 test_frac: float = 0.2):
        files = scan(files)
        if split is not None:
            files = [f for f in files if split_of(f, test_frac) == split]
        self.files = files
        self.sr = sr

    def __len__(self) -> int:
        return len(self.files)

    def __bool__(self) -> bool:
        return bool(self.files)

    def __repr__(self) -> str:
        return f"AudioBank({len(self.files)} files)"

    def segment(self, rng: np.random.Generator, n: int, tries: int = 5):
        """A random ``n``-sample stretch (short files are looped). Returns (audio, file name) or (None, None)."""
        for _ in range(tries):
            f = self.files[int(rng.integers(len(self.files)))]
            try:
                info = sf.info(f)
                if info.samplerate == self.sr and info.frames > n:
                    start = int(rng.integers(0, info.frames - n))
                    y, _ = sf.read(f, start=start, frames=n, dtype="float32", always_2d=True)
                    y = y.mean(axis=1)
                else:
                    y = load_audio(f, self.sr)
            except Exception:
                try:
                    y = load_audio(f, self.sr)
                except Exception:
                    continue
            if len(y) < 160 or rms(y) < 1e-5:
                continue
            if len(y) < n:
                y = np.tile(y, int(np.ceil(n / len(y))))[:n]
            elif len(y) > n:
                start = int(rng.integers(0, len(y) - n))
                y = y[start:start + n]
            return y.astype(np.float32), Path(f).name
        return None, None

    def file(self, rng: np.random.Generator):
        """A whole random file; for multichannel files one random channel. Returns (audio, file name)."""
        f = self.files[int(rng.integers(len(self.files)))]
        y, fsr = sf.read(f, dtype="float32", always_2d=True)
        y = y[:, int(rng.integers(y.shape[1]))]
        return resample(y, fsr, self.sr), Path(f).name


def musan(root: str | Path, subset: str = "noise", vocals: bool | None = None) -> list[str]:
    """Files of one MUSAN subset ("noise", "music" or "speech") under ``root`` (the unpacked ``musan`` directory or
    any parent of it).

    For music, ``vocals=False`` keeps only instrumental pieces, using the vocals column (Y/N) of the
    ``ANNOTATIONS`` files. Sung words are speech that is missing from the transcript, so for ASR training use
    instrumental music only.
    """
    root = Path(root)
    base = root / subset if (root / subset).is_dir() else next(
        (p / subset for p in root.rglob("musan") if (p / subset).is_dir()), None)
    if base is None:
        raise FileNotFoundError(f"no musan/{subset} under {root}")
    files = scan([base])
    if subset != "music" or vocals is None:
        return files
    flag = {}
    for ann in base.rglob("ANNOTATIONS"):
        for line in ann.read_text(errors="replace").splitlines():
            parts = line.split()
            yn = next((t for t in parts[1:] if t in ("Y", "N")), None)  # the vocals column (genre may vary)
            if yn:
                flag[parts[0]] = yn == "Y"
    if not flag:
        raise ValueError(f"no vocals column found in {base}/**/ANNOTATIONS")
    return [f for f in files if flag.get(Path(f).stem) is vocals]


def musan_music_instrumental(root) -> list[str]:
    return musan(root, "music", vocals=False)


class Resources:
    """The external audio a channel simulation may use. Any bank may be empty; stages that need it are skipped
    (noise falls back to synthetic coloured noise, reverb to a synthetic RIR)."""

    def __init__(self, noise: AudioBank | None = None, rir: AudioBank | None = None,
                 babble: AudioBank | None = None):
        self.noise = noise or AudioBank()
        self.rir = rir or AudioBank()
        self.babble = babble or AudioBank()

    @classmethod
    def from_paths(cls, noise=(), rir=(), babble=(), split: str | None = None, sr: int = 16000,
                   test_frac: float = 0.2) -> Resources:
        """Build from lists of files / directories / globs / .txt file lists.

        Babble speakers must not overlap with the speakers you evaluate on; the split is applied to babble too.
        """
        return cls(AudioBank(noise, sr, split, test_frac), AudioBank(rir, sr, split, test_frac),
                   AudioBank(babble, sr, split, test_frac))

    @classmethod
    def from_openslr(cls, root: str | Path, split: str | None = "train", babble=(), sr: int = 16000,
                     music: bool = False) -> Resources:
        """MUSAN noise (OpenSLR 17) + RIRS_NOISES (OpenSLR 28) as unpacked under ``root``:
        ``musan/noise/**``, ``RIRS_NOISES/pointsource_noises``, ``RIRS_NOISES/simulated_rirs/{small,medium}room``.
        Large-room RIRs are left out: a phone call is a near-field recording. ``music=True`` adds the instrumental
        part of ``musan/music`` to the noise bank (hold music, radio in the background)."""
        root = Path(root)
        musan = next((p for p in root.rglob("musan") if (p / "noise").is_dir()), None)
        rirs = next((p for p in root.rglob("RIRS_NOISES") if p.is_dir()), None)
        noise = [musan / "noise"] if musan else []
        if musan and music and (musan / "music").is_dir():
            noise += musan_music_instrumental(musan)
        rir = []
        if rirs:
            noise.append(rirs / "pointsource_noises")
            rir = [rirs / "simulated_rirs" / d for d in ("smallroom", "mediumroom")]
        return cls.from_paths(noise=[p for p in noise if p.exists()], rir=[p for p in rir if p.exists()],
                              babble=babble, split=split, sr=sr)

    def __repr__(self) -> str:
        return f"Resources(noise={len(self.noise)}, rir={len(self.rir)}, babble={len(self.babble)})"
