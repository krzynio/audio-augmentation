"""Transform base class, randomness helpers and composition (Compose / OneOf / SomeOf).

Every transform takes a mono float32 array and a :class:`Context` (sample rate, numpy Generator, metadata dict)
and returns a new array. All randomness comes from ``ctx.rng``: the same seed gives the same output, which makes
augmented datasets reproducible and lets you regenerate a single clip from its manifest row.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .dsp import to_mono_f32

# ------------------------------------------------------------------------------------- distributions


class Dist:
    """A parameter distribution. Plain values are accepted wherever a ``Dist`` is: see :func:`draw`."""

    def sample(self, rng: np.random.Generator) -> Any:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass(frozen=True)
class Uniform(Dist):
    lo: float
    hi: float

    def sample(self, rng):
        return float(rng.uniform(self.lo, self.hi))


@dataclass(frozen=True)
class LogUniform(Dist):
    lo: float
    hi: float

    def sample(self, rng):
        return float(np.exp(rng.uniform(np.log(self.lo), np.log(self.hi))))


@dataclass(frozen=True)
class LogNormal(Dist):
    """exp(N(log(median), sigma)), clipped to [lo, hi]. Good for multiplicative factors such as tempo."""
    median: float
    sigma: float
    lo: float = 0.0
    hi: float = float("inf")

    def sample(self, rng):
        return float(np.clip(np.exp(rng.normal(np.log(self.median), self.sigma)), self.lo, self.hi))


@dataclass(frozen=True)
class Choice(Dist):
    values: tuple
    weights: tuple | None = None

    def __init__(self, values, weights=None):
        object.__setattr__(self, "values", tuple(values))
        object.__setattr__(self, "weights", None if weights is None else tuple(weights))

    def sample(self, rng):
        p = None
        if self.weights is not None:
            w = np.asarray(self.weights, float)
            p = w / w.sum()
        v = self.values[int(rng.choice(len(self.values), p=p))]
        return v.item() if isinstance(v, np.generic) else v


def draw(spec, rng: np.random.Generator):
    """Sample a parameter. ``(lo, hi)`` tuple -> uniform, list -> uniform choice, Dist -> its sampler,
    anything else -> returned as is."""
    if isinstance(spec, Dist):
        return spec.sample(rng)
    if isinstance(spec, tuple) and len(spec) == 2 and all(isinstance(v, (int, float)) for v in spec):
        return float(rng.uniform(spec[0], spec[1]))
    if isinstance(spec, list):
        return Choice(spec).sample(rng)
    return spec


def make_rng(rng=None, seed=None) -> np.random.Generator:
    if rng is not None:
        return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    return np.random.default_rng(seed)


# ------------------------------------------------------------------------------------------ context


@dataclass
class Context:
    sr: int
    rng: np.random.Generator
    meta: dict = field(default_factory=dict)

    def log(self, key: str, value: Any) -> None:
        """Record what a transform did. Repeated keys get a numeric suffix instead of being overwritten."""
        if key in self.meta:
            i = 2
            while f"{key}_{i}" in self.meta:
                i += 1
            key = f"{key}_{i}"
        self.meta[key] = _jsonable(value)

    def draw(self, spec):
        return draw(spec, self.rng)

    def chance(self, p: float) -> bool:
        return p >= 1.0 or (p > 0.0 and self.rng.random() < p)


def _jsonable(v):
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float):
        return round(v, 4)
    return v


# ---------------------------------------------------------------------------------------- transform


def _snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


class Transform:
    """Base class. Subclasses implement :meth:`process`.

    ``p`` is the probability that the transform runs at all. Calling a transform directly::

        y = Reverb(p=0.5)(x, sr=16000, seed=1)
        y, meta = aug(x, sr=16000, rng=rng, return_meta=True)
    """

    #: True for transforms whose output length differs from the input (speed, tempo, padding...).
    changes_length = False

    def __init__(self, p: float = 1.0):
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        self.p = float(p)

    @property
    def name(self) -> str:
        return _snake(type(self).__name__)

    def process(self, x: np.ndarray, ctx: Context) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        if not ctx.chance(self.p):
            return x
        y = self.process(x, ctx)
        return np.asarray(y, dtype=np.float32)

    def __call__(self, x, sr: int = 16000, *, rng=None, seed=None, return_meta: bool = False):
        ctx = Context(int(sr), make_rng(rng, seed))
        y = self.apply(to_mono_f32(x), ctx)
        return (y, ctx.meta) if return_meta else y

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in vars(self).items() if not k.startswith("_"))
        return f"{type(self).__name__}({args})"


class Identity(Transform):
    def process(self, x, ctx):
        return x


class Lambda(Transform):
    """Wrap ``fn(x, ctx) -> y`` as a transform."""

    def __init__(self, fn: Callable[[np.ndarray, Context], np.ndarray], name: str | None = None, p: float = 1.0,
                 changes_length: bool = True):
        super().__init__(p)
        self.fn = fn
        self._name = name or getattr(fn, "__name__", "lambda")
        self.changes_length = changes_length

    @property
    def name(self):
        return self._name

    def process(self, x, ctx):
        return self.fn(x, ctx)


class Compose(Transform):
    """Run transforms in order (optionally shuffled)."""

    def __init__(self, transforms: Sequence[Transform], p: float = 1.0, shuffle: bool = False):
        super().__init__(p)
        self.transforms = list(transforms)
        self.shuffle = shuffle

    @property
    def changes_length(self):
        return any(t.changes_length for t in self.transforms)

    def process(self, x, ctx):
        order = ctx.rng.permutation(len(self.transforms)) if self.shuffle else range(len(self.transforms))
        for i in order:
            x = self.transforms[i].apply(x, ctx)
        return x


class OneOf(Transform):
    """Run exactly one transform, chosen with the given weights."""

    def __init__(self, transforms: Sequence[Transform], weights: Sequence[float] | None = None, p: float = 1.0):
        super().__init__(p)
        self.transforms = list(transforms)
        self.weights = None if weights is None else list(weights)

    @property
    def changes_length(self):
        return any(t.changes_length for t in self.transforms)

    def process(self, x, ctx):
        i = Choice(range(len(self.transforms)), self.weights).sample(ctx.rng)
        t = self.transforms[i]
        # the chosen branch always runs: its own p is ignored, the OneOf's p already decided
        return t.process(x, ctx)


class SomeOf(Transform):
    """Run ``k`` distinct transforms (k fixed or drawn from a (lo, hi) integer range), in random order."""

    def __init__(self, transforms: Sequence[Transform], k=(1, 2), p: float = 1.0):
        super().__init__(p)
        self.transforms = list(transforms)
        self.k = k

    @property
    def changes_length(self):
        return any(t.changes_length for t in self.transforms)

    def process(self, x, ctx):
        k = self.k if isinstance(self.k, int) else int(ctx.rng.integers(self.k[0], self.k[1] + 1))
        k = max(0, min(k, len(self.transforms)))
        for i in ctx.rng.choice(len(self.transforms), size=k, replace=False):
            x = self.transforms[int(i)].apply(x, ctx)
        return x
