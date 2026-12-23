"""Cross-fade interpolation: no model, no GPU. For previews only — never for training data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LinearConfig:
    pass


@dataclass
class LinearInterpolator:
    """Blends consecutive frames, so motion smears instead of moving; ~1000x faster than ``bit``."""

    cfg: LinearConfig = None

    def interpolate(self, frames: list[np.ndarray], factor: int = 2,
                    fps: float = 25.0) -> list[np.ndarray]:
        if factor < 2 or len(frames) < 2:
            return list(frames)
        out: list[np.ndarray] = []
        for a, b in zip(frames, frames[1:]):
            a32 = a.astype(np.float32)
            step = (b.astype(np.float32) - a32) / factor
            out.extend((a32 + step * k).round().astype(np.uint8) for k in range(factor))
        out.append(frames[-1])
        return out
