"""Slow motion: BiT deblurs sharp sub-frames out of blurred triplets, at any factor. GPU-only; wraps
the cloned repo under ``slow_motion/BiT``. It runs inside the cutout pipeline, before the matte.
"""

from __future__ import annotations

from typing import Callable

from .bit import BiTConfig, BiTInterpolator

INTERPOLATORS: dict[str, Callable[..., object]] = {
    "bit": lambda **kw: BiTInterpolator(cfg=BiTConfig(**kw)),
}

STRATEGIES = tuple(INTERPOLATORS)


def build_interpolator(strategy: str, **opts):
    """Instantiate a named strategy; ``opts`` go to its config."""
    if strategy not in INTERPOLATORS:
        raise ValueError(f"unknown interpolation strategy {strategy!r}; choose from {STRATEGIES}")
    return INTERPOLATORS[strategy](**opts)


def source_frames_for(target_len: int, speed: int) -> int:
    """How many real frames to interpolate up to a ``target_len`` window at ``speed``x.

    Ceil-inverts ``n -> speed * (n - 1) + 1``, so the window spans ~``1/speed`` of the real duration.
    """
    return (target_len - 2) // speed + 2 if target_len >= 2 else target_len
