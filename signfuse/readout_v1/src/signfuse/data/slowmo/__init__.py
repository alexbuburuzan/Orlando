"""Slow-motion / frame interpolation. The learned strategies are GPU-only and wrap cloned repos.

``rife`` and ``amt`` interpolate *between* sharp frames by recursive bisection (power-of-2
factors); ``bit`` deblurs sub-frames *within* one exposure (any factor, sharper, much slower).
``linear`` is a CPU cross-fade for previews — it invents no motion, so never train on it.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .amt import AMTConfig, AMTInterpolator
from .bit import BiTConfig, BiTInterpolator
from .linear import LinearConfig, LinearInterpolator
from .rife import RIFEConfig, RIFEInterpolator

# name -> builder(**opts) -> object with .interpolate(frames, factor, fps)
INTERPOLATORS: dict[str, Callable[..., object]] = {
    "rife": lambda **kw: RIFEInterpolator(cfg=RIFEConfig(**kw)),
    "amt": lambda **kw: AMTInterpolator(cfg=AMTConfig(**kw)),
    "bit": lambda **kw: BiTInterpolator(cfg=BiTConfig(**kw)),
    "linear": lambda **kw: LinearInterpolator(cfg=LinearConfig(**kw)),
}

STRATEGIES = tuple(INTERPOLATORS)


def build_interpolator(strategy: str, **opts):
    """Instantiate a named strategy; ``opts`` go to its config (``RIFEConfig`` / ``AMTConfig`` / ...)."""
    if strategy not in INTERPOLATORS:
        raise ValueError(f"unknown interpolation strategy {strategy!r}; choose from {STRATEGIES}")
    return INTERPOLATORS[strategy](**opts)


def interpolate_frames(
    frames: list[np.ndarray], strategy: str = "amt", factor: int = 2, fps: float = 25.0, **opts
) -> list[np.ndarray]:
    """Run ``strategy`` on RGB frames, returning ``factor * (N - 1) + 1`` frames."""
    return build_interpolator(strategy, **opts).interpolate(frames, factor=factor, fps=fps)


# Dataloader helper: tensor window -> slow-motion tensor window of the same length.


def _tensor_to_frames(video):
    """``[T, C, H, W]`` float in ``[0, 1]`` -> list of ``[H, W, 3]`` uint8 RGB."""
    import torch  # local: keeps the file importable without torch for the CLI path

    assert isinstance(video, torch.Tensor)
    arr = (video.clamp(0, 1) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    return [np.ascontiguousarray(f) for f in arr]


def _frames_to_tensor(frames: list[np.ndarray], like):
    import torch

    stacked = np.stack(frames).astype(np.float32) / 255.0  # [T, H, W, 3]
    out = torch.from_numpy(stacked).permute(0, 3, 1, 2).contiguous()
    return out.to(dtype=like.dtype, device=like.device)


def source_frames_for(target_len: int, speed: int) -> int:
    """How many real frames to interpolate up to a ``target_len`` window at ``speed``x.

    Ceil-inverts ``n -> speed * (n - 1) + 1``, so the window spans ~``1/speed`` of the real duration.
    """
    return (target_len - 2) // speed + 2 if target_len >= 2 else target_len


def slowmo_output_len(num_real: int, speed: int, target_len: int) -> int:
    """Number of genuine (non-padding) frames a slow-mo window carries; the rest is repeat-padding."""
    if speed is None or speed < 2:
        return num_real
    n_src = min(num_real, source_frames_for(target_len, speed))
    if n_src < 2:
        return num_real
    return min(target_len, speed * (n_src - 1) + 1)


def apply_slowmo(
    video,
    speed: int,
    strategy: str = "amt",
    *,
    fps: float = 25.0,
    target_len: int | None = None,
    num_real: int | None = None,
    interpolator: object | None = None,
    **opts,
):
    """Return a ``speed``x slow-motion version of a ``[T, C, H, W]`` float window (``speed <= 1``: no-op).

    Interpolates the first ``source_frames_for(target_len, speed)`` real frames up and slices to
    ``target_len``. Pass a cached ``interpolator`` when running many windows — each build loads a GPU model.
    """
    import torch

    assert isinstance(video, torch.Tensor)
    if speed is None or speed < 2:
        return video
    T = int(video.shape[0])
    target_len = T if target_len is None else target_len

    real = T if num_real is None else min(int(num_real), T)
    n_src = min(real, source_frames_for(target_len, speed))
    if n_src < 2:
        return video

    frames = _tensor_to_frames(video[:n_src])
    if interpolator is not None:
        interp = interpolator.interpolate(frames, factor=speed, fps=fps)
    else:
        interp = interpolate_frames(frames, strategy=strategy, factor=speed, fps=fps, **opts)
    interp = interp[:target_len]
    if len(interp) < target_len:  # short tail: repeat last frame to keep window length
        interp += [interp[-1]] * (target_len - len(interp))
    return _frames_to_tensor(interp, like=video)
